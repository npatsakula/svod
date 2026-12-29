//! Structural UOp-template pattern matching.
//!
//! Converts any generic [`UOp`] expression built over placeholder wildcards
//! into a reusable structural DAG matcher ([`UOpMatcher`]).
//!
//! Unlike name-based matching, a [`UOpMatcher`] verifies the actual computation
//! DAG — enforcing input sharing (aliasing), constant values, reduction axes,
//! and op structure while ignoring IR origins/tags and optionally peeling
//! transparent float casts and constant broadcasts.

use std::collections::HashMap;
use std::sync::Arc;

use smallvec::SmallVec;
use svod_dtype::DType;

use crate::{BinaryOp, ConstValue, ConstValueHash, Op, ReduceOp, TernaryOp, UOp, UnaryOp, ops};

type AxisBinding = (&'static str, SmallVec<[usize; 4]>);

/// Result of a successful [`UOpMatcher::match_uop`] call.
#[derive(Debug, Clone)]
pub struct TemplateMatch {
    inputs: SmallVec<[(&'static str, Arc<UOp>); 4]>,
    consts: SmallVec<[(&'static str, ConstValue); 4]>,
    axes: SmallVec<[AxisBinding; 2]>,
}

impl TemplateMatch {
    /// Bound input UOp for `name` (with transparent float casts peeled when
    /// `ignore_float_casts` is enabled on the matcher).
    pub fn input(&self, name: &str) -> Option<&Arc<UOp>> {
        self.inputs.iter().find_map(|(k, v)| (*k == name).then_some(v))
    }

    /// Bound scalar [`ConstValue`] for `name`.
    pub fn const_value(&self, name: &str) -> Option<ConstValue> {
        self.consts.iter().find_map(|(k, v)| (*k == name).then_some(*v))
    }

    /// Bound scalar constant converted to `f64` (supports float, int, uint).
    pub fn const_f64(&self, name: &str) -> Option<f64> {
        const_as_f64(self.const_value(name)?)
    }

    /// Bound sorted axis indices for a [`TemplateBuilder::reduce_axis`] wildcard.
    pub fn axes(&self, name: &str) -> Option<&[usize]> {
        self.axes.iter().find_map(|(k, v)| (*k == name).then_some(v.as_slice()))
    }
}

#[derive(Debug, Clone)]
enum WildcardSpec {
    Input(&'static str),
    ApproxFloat { expected: f64, tol: f64 },
    CaptureConst(&'static str),
    ReduceAxis { src: Arc<UOp>, reduce_op: ReduceOp, axes_name: &'static str },
    Broadcast(Arc<UOp>),
    AnyOf(SmallVec<[Arc<UOp>; 4]>),
}

/// Builder for constructing a generic [`UOp`] template and compiling it into a
/// [`UOpMatcher`].
///
/// Wildcard placeholders are ordinary [`UOp`] values (with `DType::Float32` so
/// standard `UOp` math constructors compose over them naturally) tracked by
/// `uop.id` inside the builder.
#[derive(Debug, Clone)]
pub struct TemplateBuilder {
    next_slot: usize,
    ignore_float_casts: bool,
    wildcards: HashMap<u64, WildcardSpec>,
}

impl Default for TemplateBuilder {
    fn default() -> Self {
        Self::new()
    }
}

impl TemplateBuilder {
    /// Create a new template builder (float-to-float cast peeling enabled by default).
    pub fn new() -> Self {
        Self { next_slot: 0, ignore_float_casts: true, wildcards: HashMap::new() }
    }

    /// Configure whether transparent float-to-float `Op::Cast` nodes are peeled
    /// during matching (default: `true`). Integer/bool casts are never peeled.
    pub fn ignore_float_casts(mut self, ignore: bool) -> Self {
        self.ignore_float_casts = ignore;
        self
    }

    fn alloc_placeholder(&mut self, spec: WildcardSpec) -> Arc<UOp> {
        let slot = self.next_slot;
        self.next_slot += 1;
        // Distinct `DefineVar` names guarantee each placeholder gets a unique
        // interned `UOp::id` without introducing any new `Op` variant.
        let placeholder = UOp::define_var(format!("__svod_tpl_{slot}"), 0, 0).cast(DType::Float32);
        self.wildcards.insert(placeholder.id, spec);
        placeholder
    }

    /// Create an input wildcard bound under `name`.
    ///
    /// Reusing the returned `Arc<UOp>` in multiple places enforces DAG sharing:
    /// every occurrence must match the exact same input UOp.
    pub fn input(&mut self, name: &'static str) -> Arc<UOp> {
        self.alloc_placeholder(WildcardSpec::Input(name))
    }

    /// Create a float constant wildcard matching any scalar constant (including
    /// broadcast `Reshape`/`Expand` wrappers) within `tol` of `expected`.
    pub fn const_f64(&mut self, expected: f64, tol: f64) -> Arc<UOp> {
        self.alloc_placeholder(WildcardSpec::ApproxFloat { expected, tol })
    }

    /// Create a scalar constant wildcard that captures the matched [`ConstValue`]
    /// under `name`. Repeated references to the same `name` require equal values.
    pub fn capture_const(&mut self, name: &'static str) -> Arc<UOp> {
        self.alloc_placeholder(WildcardSpec::CaptureConst(name))
    }

    /// Create an axis-reduction wildcard matching `Op::Reduce` (with Svod's
    /// `Permute` axis-reduction lowering and optional keepdim `Reshape`/`Expand`
    /// broadcast wrappers), capturing the sorted reduced axis indices under
    /// `axes_name`.
    pub fn reduce_axis(&mut self, src: &Arc<UOp>, reduce_op: ReduceOp, axes_name: &'static str) -> Arc<UOp> {
        self.alloc_placeholder(WildcardSpec::ReduceAxis { src: Arc::clone(src), reduce_op, axes_name })
    }

    /// Create an alternation wildcard that succeeds if any of `alternatives`
    /// matches (tried in order with full binding rollback on mismatch).
    pub fn any_of(&mut self, alternatives: &[Arc<UOp>]) -> Arc<UOp> {
        self.alloc_placeholder(WildcardSpec::AnyOf(alternatives.iter().cloned().collect()))
    }

    /// Wrap `inner` so that optional `Expand` / `Reshape` broadcast wrappers
    /// (and float-to-float casts) around `inner` are peeled during matching.
    pub fn broadcast(&mut self, inner: &Arc<UOp>) -> Arc<UOp> {
        self.alloc_placeholder(WildcardSpec::Broadcast(Arc::clone(inner)))
    }

    /// Compile `root` into an immutable, reusable [`UOpMatcher`].
    pub fn compile(self, root: Arc<UOp>) -> UOpMatcher {
        let mut nodes = Vec::new();
        let mut memo = HashMap::new();
        let root_idx = self.compile_node(&root, &mut nodes, &mut memo);
        let root_filter = RootFilter::from_node(root_idx, &nodes);
        UOpMatcher { nodes, root: root_idx, ignore_float_casts: self.ignore_float_casts, root_filter }
    }

    fn compile_node(&self, uop: &Arc<UOp>, nodes: &mut Vec<CompiledNode>, memo: &mut HashMap<u64, usize>) -> usize {
        if let Some(&idx) = memo.get(&uop.id) {
            return idx;
        }
        let compiled = if let Some(spec) = self.wildcards.get(&uop.id) {
            match spec {
                WildcardSpec::Input(name) => CompiledNode::Input(name),
                WildcardSpec::ApproxFloat { expected, tol } => {
                    CompiledNode::ApproxFloat { expected: *expected, tol: *tol }
                }
                WildcardSpec::CaptureConst(name) => CompiledNode::CaptureConst(name),
                WildcardSpec::ReduceAxis { src, reduce_op, axes_name } => {
                    let src_idx = self.compile_node(src, nodes, memo);
                    CompiledNode::ReduceAxis { src: src_idx, reduce_op: *reduce_op, axes_name }
                }
                WildcardSpec::Broadcast(inner) => {
                    let inner_idx = self.compile_node(inner, nodes, memo);
                    CompiledNode::Broadcast(inner_idx)
                }
                WildcardSpec::AnyOf(alts) => {
                    let indices = alts.iter().map(|a| self.compile_node(a, nodes, memo)).collect();
                    CompiledNode::AnyOf(indices)
                }
            }
        } else {
            match uop.op() {
                Op::Const(cv) => CompiledNode::Const(cv.0),
                Op::Unary(op, src) => {
                    let s = self.compile_node(src, nodes, memo);
                    CompiledNode::Unary { op: *op, src: s }
                }
                Op::Binary(op, lhs, rhs) => {
                    let l = self.compile_node(lhs, nodes, memo);
                    let r = self.compile_node(rhs, nodes, memo);
                    CompiledNode::Binary { op: *op, lhs: l, rhs: r, commutative: is_commutative(*op) }
                }
                Op::Ternary(op, a, b, c) => {
                    let ai = self.compile_node(a, nodes, memo);
                    let bi = self.compile_node(b, nodes, memo);
                    let ci = self.compile_node(c, nodes, memo);
                    CompiledNode::Ternary { op: *op, a: ai, b: bi, c: ci }
                }
                Op::Cast(ops::Cast { src, .. }) if self.ignore_float_casts && uop.dtype().is_float() => {
                    return self.compile_node(src, nodes, memo);
                }
                Op::Reshape(ops::Reshape { src, .. }) | Op::Expand(ops::Expand { src, .. }) => {
                    // Constant broadcasts inside templates collapse to the underlying constant.
                    if let Some(cv) = extract_scalar_const(src, self.ignore_float_casts) {
                        CompiledNode::Const(cv)
                    } else {
                        return self.compile_node(src, nodes, memo);
                    }
                }
                other => {
                    panic!("TemplateBuilder::compile does not support template op {other:?}; use a wildcard instead")
                }
            }
        };
        let idx = nodes.len();
        nodes.push(compiled);
        memo.insert(uop.id, idx);
        idx
    }
}

#[derive(Debug, Clone)]
enum CompiledNode {
    Input(&'static str),
    Const(ConstValue),
    ApproxFloat { expected: f64, tol: f64 },
    CaptureConst(&'static str),
    Unary { op: UnaryOp, src: usize },
    Binary { op: BinaryOp, lhs: usize, rhs: usize, commutative: bool },
    Ternary { op: TernaryOp, a: usize, b: usize, c: usize },
    ReduceAxis { src: usize, reduce_op: ReduceOp, axes_name: &'static str },
    Broadcast(usize),
    AnyOf(SmallVec<[usize; 4]>),
}

#[derive(Debug, Clone, Copy)]
enum RootFilter {
    Any,
    Unary(UnaryOp),
    Binary(BinaryOp),
    Ternary(TernaryOp),
    Reduce(ReduceOp),
}

impl RootFilter {
    fn from_node(idx: usize, nodes: &[CompiledNode]) -> Self {
        match &nodes[idx] {
            CompiledNode::Unary { op, .. } => Self::Unary(*op),
            CompiledNode::Binary { op, .. } => Self::Binary(*op),
            CompiledNode::Ternary { op, .. } => Self::Ternary(*op),
            CompiledNode::ReduceAxis { reduce_op, .. } => Self::Reduce(*reduce_op),
            _ => Self::Any,
        }
    }

    #[inline]
    fn quick_accepts(self, op: &Op) -> bool {
        match self {
            Self::Any => true,
            Self::Unary(u) => matches!(op, Op::Unary(o, _) if *o == u),
            Self::Binary(b) => matches!(op, Op::Binary(o, _, _) if *o == b),
            Self::Ternary(t) => matches!(op, Op::Ternary(o, _, _, _) if *o == t),
            Self::Reduce(r) => {
                matches!(
                    op,
                    Op::Reduce(ops::Reduce { reduce_op, .. }) if *reduce_op == r
                ) || matches!(op, Op::Reshape(..) | Op::Expand(..))
            }
        }
    }
}

/// Compiled structural DAG matcher produced by [`TemplateBuilder::compile`].
///
/// Immutable, `Send + Sync`, and safe to store in a `std::sync::LazyLock`.
#[derive(Debug, Clone)]
pub struct UOpMatcher {
    nodes: Vec<CompiledNode>,
    root: usize,
    ignore_float_casts: bool,
    root_filter: RootFilter,
}

impl UOpMatcher {
    /// Attempt to match `target` against this template.
    ///
    /// Performs an O(1) root-op pre-check before allocating bindings.
    pub fn match_uop(&self, target: &Arc<UOp>) -> Option<TemplateMatch> {
        let peeled = if self.ignore_float_casts { peel_float_casts(target) } else { target };
        if !self.root_filter.quick_accepts(peeled.op()) {
            return None;
        }
        let mut state = TemplateMatch { inputs: SmallVec::new(), consts: SmallVec::new(), axes: SmallVec::new() };
        if self.match_node(self.root, target, &mut state) { Some(state) } else { None }
    }

    fn match_node(&self, pat_idx: usize, target: &Arc<UOp>, state: &mut TemplateMatch) -> bool {
        let cur = if self.ignore_float_casts { peel_float_casts(target) } else { target };
        match &self.nodes[pat_idx] {
            CompiledNode::Input(name) => {
                if let Some(existing) = state.input(name) {
                    existing.id == cur.id
                } else {
                    state.inputs.push((*name, Arc::clone(cur)));
                    true
                }
            }
            CompiledNode::Const(expected) => {
                let Some(actual) = extract_scalar_const(cur, self.ignore_float_casts) else {
                    return false;
                };
                const_values_match(*expected, actual)
            }
            CompiledNode::ApproxFloat { expected, tol } => {
                let Some(actual) = extract_scalar_const(cur, self.ignore_float_casts).and_then(const_as_f64) else {
                    return false;
                };
                (actual - expected).abs() <= *tol
            }
            CompiledNode::CaptureConst(name) => {
                let Some(actual) = extract_scalar_const(cur, self.ignore_float_casts) else {
                    return false;
                };
                if let Some(existing) = state.const_value(name) {
                    const_values_match(existing, actual)
                } else {
                    state.consts.push((*name, actual));
                    true
                }
            }
            CompiledNode::Unary { op, src } => {
                let Op::Unary(actual_op, actual_src) = cur.op() else {
                    return false;
                };
                *actual_op == *op && self.match_node(*src, actual_src, state)
            }
            CompiledNode::Binary { op, lhs, rhs, commutative } => {
                let Op::Binary(actual_op, actual_lhs, actual_rhs) = cur.op() else {
                    return false;
                };
                if *actual_op != *op {
                    return false;
                }
                let snap = (state.inputs.len(), state.consts.len(), state.axes.len());
                if self.match_node(*lhs, actual_lhs, state) && self.match_node(*rhs, actual_rhs, state) {
                    return true;
                }
                if *commutative {
                    state.inputs.truncate(snap.0);
                    state.consts.truncate(snap.1);
                    state.axes.truncate(snap.2);
                    if self.match_node(*lhs, actual_rhs, state) && self.match_node(*rhs, actual_lhs, state) {
                        return true;
                    }
                }
                state.inputs.truncate(snap.0);
                state.consts.truncate(snap.1);
                state.axes.truncate(snap.2);
                false
            }
            CompiledNode::Ternary { op, a, b, c } => {
                let Op::Ternary(actual_op, aa, ab, ac) = cur.op() else {
                    return false;
                };
                if *actual_op != *op {
                    return false;
                }
                let snap = (state.inputs.len(), state.consts.len(), state.axes.len());
                if self.match_node(*a, aa, state) && self.match_node(*b, ab, state) && self.match_node(*c, ac, state) {
                    return true;
                }
                state.inputs.truncate(snap.0);
                state.consts.truncate(snap.1);
                state.axes.truncate(snap.2);
                false
            }
            CompiledNode::ReduceAxis { src, reduce_op, axes_name } => {
                let Some((inner, red_axes)) = extract_axis_reduce(cur, *reduce_op, self.ignore_float_casts) else {
                    return false;
                };
                let snap = (state.inputs.len(), state.consts.len(), state.axes.len());
                if let Some(existing) = state.axes(axes_name) {
                    if existing != red_axes.as_slice() {
                        return false;
                    }
                } else {
                    state.axes.push((*axes_name, red_axes));
                }
                if self.match_node(*src, &inner, state) {
                    return true;
                }
                state.inputs.truncate(snap.0);
                state.consts.truncate(snap.1);
                state.axes.truncate(snap.2);
                false
            }
            CompiledNode::Broadcast(inner) => {
                let mut probe = cur;
                loop {
                    let snap = (state.inputs.len(), state.consts.len(), state.axes.len());
                    if self.match_node(*inner, probe, state) {
                        return true;
                    }
                    state.inputs.truncate(snap.0);
                    state.consts.truncate(snap.1);
                    state.axes.truncate(snap.2);
                    match probe.op() {
                        Op::Expand(ops::Expand { src, .. }) | Op::Reshape(ops::Reshape { src, .. }) => {
                            probe = if self.ignore_float_casts { peel_float_casts(src) } else { src };
                        }
                        _ => return false,
                    }
                }
            }
            CompiledNode::AnyOf(alts) => {
                let snap = (state.inputs.len(), state.consts.len(), state.axes.len());
                for &alt in alts {
                    if self.match_node(alt, target, state) {
                        return true;
                    }
                    state.inputs.truncate(snap.0);
                    state.consts.truncate(snap.1);
                    state.axes.truncate(snap.2);
                }
                false
            }
        }
    }
}

#[inline]
fn is_commutative(op: BinaryOp) -> bool {
    matches!(op, BinaryOp::Add | BinaryOp::Mul | BinaryOp::Max)
}

#[inline]
fn peel_float_casts(mut node: &Arc<UOp>) -> &Arc<UOp> {
    while let Op::Cast(ops::Cast { src, dtype }) = node.op() {
        if src.dtype().is_float() && dtype.is_float() {
            node = src;
        } else {
            break;
        }
    }
    node
}

fn extract_scalar_const(mut node: &Arc<UOp>, ignore_float_casts: bool) -> Option<ConstValue> {
    loop {
        if ignore_float_casts {
            node = peel_float_casts(node);
        }
        match node.op() {
            Op::Const(cv) => return Some(cv.0),
            Op::Reshape(ops::Reshape { src, .. }) | Op::Expand(ops::Expand { src, .. }) => node = src,
            _ => return None,
        }
    }
}

fn const_as_f64(cv: ConstValue) -> Option<f64> {
    match cv {
        ConstValue::Float(v) => Some(v),
        ConstValue::Int(v) => Some(v as f64),
        ConstValue::UInt(v) => Some(v as f64),
        ConstValue::Bool(_) | ConstValue::Invalid => None,
    }
}

fn const_values_match(expected: ConstValue, actual: ConstValue) -> bool {
    if ConstValueHash(expected) == ConstValueHash(actual) {
        return true;
    }
    if let (Some(a), Some(b)) = (const_as_f64(expected), const_as_f64(actual)) {
        // Allow fp16/fp32 rounding drift (e.g. `1.0f32` vs `1.0f64`, or `-1/ln2`).
        return (a - b).abs() <= 1e-5 * a.abs().max(1.0);
    }
    false
}

fn extract_axis_reduce(
    mut node: &Arc<UOp>,
    expected_op: ReduceOp,
    ignore_float_casts: bool,
) -> Option<(Arc<UOp>, SmallVec<[usize; 4]>)> {
    loop {
        if ignore_float_casts {
            node = peel_float_casts(node);
        }
        match node.op() {
            Op::Expand(ops::Expand { src, .. }) | Op::Reshape(ops::Reshape { src, .. }) => node = src,
            Op::Reduce(ops::Reduce { src, ranges, reduce_op, num_axes })
                if *reduce_op == expected_op && ranges.is_empty() && *num_axes > 0 =>
            {
                let inner_src = if ignore_float_casts { peel_float_casts(src) } else { src };
                if let Op::Permute(ops::Permute { src: inner, axes: perm }) = inner_src.op() {
                    if *num_axes > perm.len() {
                        return None;
                    }
                    let kept = &perm[*num_axes..];
                    if !kept.windows(2).all(|w| w[0] < w[1]) {
                        return None;
                    }
                    let mut red_axes: SmallVec<[usize; 4]> = perm[..*num_axes].iter().copied().collect();
                    red_axes.sort_unstable();
                    return Some((Arc::clone(inner), red_axes));
                }
                // Direct reduction of the leading `num_axes` without Permute (e.g. axis 0 or full reduce).
                let shape = inner_src.shape().ok().flatten()?;
                if *num_axes <= shape.len() {
                    let red_axes: SmallVec<[usize; 4]> = (0..*num_axes).collect();
                    return Some((Arc::clone(inner_src), red_axes));
                }
                return None;
            }
            _ => return None,
        }
    }
}
