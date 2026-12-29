//! Pre-rangeify [`GraphPlanner`] for Apple Neural Engine (`ANE:0`).
//!
//! Claims maximal static-shape convex subgraphs of ANE-supported ops (`matmul`,
//! elementwise arithmetic, activations, reductions, slicing, padding, stacking,
//! boolean masks) into `Op::Call(Op::OpaqueGraph)`.
//!
//! Unclaimed ops on `ANE:0` (which registers `DeviceClass::has_kernel_backend =
//! false`) are left untouched here and automatically routed onto
//! `companion_device` with explicit `Op::Copy` boundaries by Svod's core
//! scheduler.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::sync::atomic::Ordering;

use smallvec::{SmallVec, smallvec};
use svod_device::{GraphPlanContext, GraphPlanner, Result};
use svod_dtype::{AddrSpace, DType, ScalarDType};
use svod_ir::{BinaryOp, CallInfo, ConstValue, Op, OpaqueGraphInfo, ReduceOp, TernaryOp, UOp, UOpKey, UnaryOp, ops};

use crate::storage::AneMetrics;

/// Planner configuration for [`AneGraphPlanner`].
#[derive(Debug, Clone)]
pub struct AnePlannerConfig {
    /// Planner identity included in Svod's `SCHEDULE_CACHE` key.
    pub planner_id: String,
    /// Minimum estimated FLOPs required to claim a subgraph on ANE (0 = claim all
    /// supported compute subgraphs; raise in production to keep tiny ops on
    /// CPU/Metal below ANE's ~100 µs dispatch floor).
    pub min_flops: u64,
    /// When true, classify static external buffers beyond the first static
    /// activation input as baked `weight_slots` (packed into `weights.bin` and
    /// sealed immutable via `Buffer::mark_immutable()`).
    pub bake_weights: bool,
    /// Soft compute-op budget before materializing an ANE subgraph boundary so
    /// large models (e.g. deep transformers / multi-tap convs) stay within
    /// Apple Neural Engine's on-chip SRAM `RegAlloc` limit without fragmenting
    /// small layers (`0` = unlimited).
    pub max_subgraph_ops: usize,
    /// When true, decline every graph transactionally.
    pub decline: bool,
}

impl Default for AnePlannerConfig {
    fn default() -> Self {
        Self {
            planner_id: "svod-ane-e5rt-v2".to_string(),
            min_flops: 0,
            bake_weights: true,
            max_subgraph_ops: 0,
            decline: false,
        }
    }
}

/// Pre-rangeify [`GraphPlanner`] partitioning graphs for Apple Neural Engine.
pub struct AneGraphPlanner {
    config: AnePlannerConfig,
    metrics: Arc<AneMetrics>,
}

impl AneGraphPlanner {
    pub fn new(config: AnePlannerConfig, metrics: Arc<AneMetrics>) -> Self {
        Self { config, metrics }
    }
}

fn is_ane_float_dtype(dtype: &DType) -> bool {
    matches!(*dtype, DType::Scalar(ScalarDType::Float16 | ScalarDType::Float32))
}

fn is_ane_value_dtype(dtype: &DType) -> bool {
    is_ane_float_dtype(dtype) || *dtype == DType::Bool
}

fn static_shape(node: &Arc<UOp>) -> Option<Vec<usize>> {
    node.shape().ok().flatten().and_then(svod_ir::shape::to_static).map(|s| s.to_vec())
}

fn has_static_i32_shape_arg(uop: &Arc<UOp>) -> bool {
    match uop.op() {
        Op::Cast(ops::Cast { src, .. }) | Op::BitCast(ops::BitCast { src, .. }) => has_static_i32_shape_arg(src),
        Op::Const(cv) => matches!(cv.0, ConstValue::Int(_) | ConstValue::UInt(_)),
        Op::VConst(ops::VConst { values }) => {
            values.iter().all(|v| matches!(v, ConstValue::Int(_) | ConstValue::UInt(_)))
        }
        Op::Stack(ops::Stack { sources }) => sources.iter().all(has_static_i32_shape_arg),
        _ => false,
    }
}

/// Apple Neural Engine hardware limit per individual tensor dimension (16-bit
/// spatial/channel counters reject compute ops with any dim > 65536).
const ANE_MAX_DIM: usize = 65_536;

/// MIL / ANE maximum tensor rank (`reshape`, `transpose`, `tile`, and compute
/// ops all require tensor rank <= 5).
const ANE_MAX_RANK: usize = 5;

fn shape_within_ane_limits(shape: &[usize]) -> bool {
    !shape.contains(&0) && shape.len() <= ANE_MAX_RANK && shape.iter().all(|&d| d <= ANE_MAX_DIM)
}

fn is_supported_compute(node: &Arc<UOp>) -> bool {
    let has_static_nonempty = static_shape(node).is_some_and(|s| !s.is_empty() && shape_within_ane_limits(&s));
    if !has_static_nonempty {
        return false;
    }
    match node.op() {
        Op::Binary(BinaryOp::Add | BinaryOp::Sub | BinaryOp::Mul | BinaryOp::Fdiv | BinaryOp::Max, ..)
            if is_ane_float_dtype(&node.dtype()) =>
        {
            true
        }
        Op::Binary(
            BinaryOp::Lt | BinaryOp::Le | BinaryOp::Eq | BinaryOp::Ne | BinaryOp::Gt | BinaryOp::Ge,
            lhs,
            rhs,
        ) if node.dtype() == DType::Bool && is_ane_float_dtype(&lhs.dtype()) && is_ane_float_dtype(&rhs.dtype()) => {
            true
        }
        Op::Binary(BinaryOp::Eq | BinaryOp::Ne | BinaryOp::And | BinaryOp::Or, lhs, rhs)
            if node.dtype() == DType::Bool && lhs.dtype() == DType::Bool && rhs.dtype() == DType::Bool =>
        {
            true
        }
        Op::Ternary(TernaryOp::Where, cond, t, f)
            if cond.dtype() == DType::Bool
                && is_ane_float_dtype(&t.dtype())
                && is_ane_float_dtype(&f.dtype())
                && is_ane_float_dtype(&node.dtype()) =>
        {
            true
        }
        Op::Unary(
            UnaryOp::Neg
            | UnaryOp::Abs
            | UnaryOp::Exp
            | UnaryOp::Exp2
            | UnaryOp::Log
            | UnaryOp::Log2
            | UnaryOp::Sqrt
            | UnaryOp::Rsqrt
            | UnaryOp::Reciprocal
            | UnaryOp::Square,
            ..,
        ) if is_ane_float_dtype(&node.dtype()) => true,
        Op::Reduce(ops::Reduce { src, ranges, reduce_op: ReduceOp::Add | ReduceOp::Max, num_axes, .. })
            if ranges.is_empty()
                && *num_axes > 0
                && is_ane_float_dtype(&node.dtype())
                && static_shape(src).is_some_and(|s| !s.is_empty() && shape_within_ane_limits(&s)) =>
        {
            true
        }
        Op::ReduceAxis(ops::ReduceAxis { src, reduce_op: ReduceOp::Add | ReduceOp::Max, .. })
            if is_ane_float_dtype(&node.dtype())
                && static_shape(src).is_some_and(|s| !s.is_empty() && shape_within_ane_limits(&s)) =>
        {
            true
        }
        _ => false,
    }
}

fn is_external_leaf(node: &Arc<UOp>) -> bool {
    match node.op() {
        Op::Buffer(..) | Op::Copy(..) | Op::Call(..) | Op::After(..) => true,
        Op::Param(ops::Param { arg, .. }) => arg.addrspace.is_some(),
        _ => false,
    }
}

fn is_supported_glue(node: &Arc<UOp>, strided_slice_internal: &HashSet<u64>) -> bool {
    let valid_glue_shape = |allow_empty: bool, allow_strided_rank: bool| -> bool {
        static_shape(node).is_some_and(|s| {
            (allow_empty || !s.is_empty())
                && !s.contains(&0)
                && s.iter().all(|&d| d <= ANE_MAX_DIM)
                && (s.len() <= ANE_MAX_RANK || (allow_strided_rank && strided_slice_internal.contains(&node.id)))
        })
    };
    match node.op() {
        Op::Const(cv) => is_ane_value_dtype(&node.dtype()) && !matches!(cv.0, ConstValue::Float(v) if v.is_nan()),
        Op::Cast(ops::Cast { src, .. }) => is_ane_value_dtype(&node.dtype()) && is_ane_value_dtype(&src.dtype()),
        Op::Reshape(ops::Reshape { src, .. }) => {
            is_ane_value_dtype(&node.dtype()) && valid_glue_shape(true, true) && is_ane_value_dtype(&src.dtype())
        }
        Op::Expand(ops::Expand { src, .. }) | Op::Permute(ops::Permute { src, .. }) => {
            is_ane_value_dtype(&node.dtype()) && valid_glue_shape(true, false) && is_ane_value_dtype(&src.dtype())
        }
        Op::Shrink(ops::Shrink { src, offsets, sizes }) => {
            is_ane_value_dtype(&node.dtype())
                && valid_glue_shape(false, true)
                && is_ane_value_dtype(&src.dtype())
                && has_static_i32_shape_arg(offsets)
                && has_static_i32_shape_arg(sizes)
        }
        Op::Pad(ops::Pad { src, begin_pads, end_pads }) => {
            is_ane_float_dtype(&node.dtype())
                && valid_glue_shape(false, false)
                && is_ane_float_dtype(&src.dtype())
                && has_static_i32_shape_arg(begin_pads)
                && has_static_i32_shape_arg(end_pads)
        }
        Op::Stack(ops::Stack { sources }) => {
            !sources.is_empty()
                && is_ane_float_dtype(&node.dtype())
                && valid_glue_shape(false, false)
                && sources.iter().all(|s| is_ane_float_dtype(&s.dtype()))
        }
        _ => false,
    }
}

/// Dataflow tensor inputs of a supported op (excludes shape/offset/pad metadata
/// arguments on movement ops so `WeakInt` metadata is never treated as a tensor).
fn dataflow_sources(node: &Arc<UOp>) -> SmallVec<[Arc<UOp>; 4]> {
    match node.op() {
        Op::Reshape(ops::Reshape { src, .. })
        | Op::Expand(ops::Expand { src, .. })
        | Op::Shrink(ops::Shrink { src, .. })
        | Op::Pad(ops::Pad { src, .. }) => smallvec![Arc::clone(src)],
        _ => node.op().sources(),
    }
}

fn replace_dataflow_sources(node: &Arc<UOp>, new_data: Vec<Arc<UOp>>) -> Arc<UOp> {
    match node.op() {
        Op::Reshape(ops::Reshape { new_shape, .. }) => node.with_sources(vec![new_data[0].clone(), new_shape.clone()]),
        Op::Expand(ops::Expand { new_shape, .. }) => node.with_sources(vec![new_data[0].clone(), new_shape.clone()]),
        Op::Shrink(ops::Shrink { offsets, sizes, .. }) => {
            node.with_sources(vec![new_data[0].clone(), offsets.clone(), sizes.clone()])
        }
        Op::Pad(ops::Pad { begin_pads, end_pads, .. }) => {
            node.with_sources(vec![new_data[0].clone(), begin_pads.clone(), end_pads.clone()])
        }
        _ => node.with_sources(new_data),
    }
}

/// Returns `true` if `node` must act as an external runtime boundary (input/weight
/// port) when lowering an `OpaqueGraph` subgraph.
fn is_subgraph_boundary(
    node: &Arc<UOp>,
    target_device: svod_dtype::DeviceSpec,
    strided_slice_internal: &HashSet<u64>,
) -> bool {
    if is_external_leaf(node) {
        return true;
    }
    if node.device_spec().is_some_and(|d| d != target_device) {
        return true;
    }
    if matches!(node.op(), Op::Contiguous(..)) {
        return false;
    }
    !(is_supported_compute(node) || is_supported_glue(node, strided_slice_internal))
}

/// Rough pre-rangeify FLOP estimate for cost-floor gating (`AnePlannerConfig::min_flops`).
fn estimate_subgraph_flops(
    root: &Arc<UOp>,
    target_device: svod_dtype::DeviceSpec,
    strided_slice_internal: &HashSet<u64>,
) -> u64 {
    let mut flops = 0u64;
    let mut visited = HashSet::new();
    let mut stack = vec![Arc::clone(root)];
    while let Some(node) = stack.pop() {
        if !visited.insert(node.id) || is_subgraph_boundary(&node, target_device, strided_slice_internal) {
            continue;
        }
        let numel: u64 = static_shape(&node).map_or(1, |s| s.iter().map(|&d| d as u64).product());
        match node.op() {
            Op::Binary(..) | Op::Unary(..) | Op::Ternary(..) => flops = flops.saturating_add(numel),
            Op::Reduce(ops::Reduce { src, .. }) | Op::ReduceAxis(ops::ReduceAxis { src, .. }) => {
                let src_numel: u64 = static_shape(src).map_or(numel, |s| s.iter().map(|&d| d as u64).product());
                flops = flops.saturating_add(src_numel);
            }
            _ => {}
        }
        for child in dataflow_sources(&node) {
            stack.push(child);
        }
    }
    flops
}

#[derive(Clone)]
struct Lowered {
    node: Arc<UOp>,
    /// True if `node` is an un-materialized supported ANE subgraph containing at
    /// least one supported compute op.
    pending_claim: bool,
}

struct Partitioner<'a> {
    ctx: &'a GraphPlanContext,
    config: &'a AnePlannerConfig,
    metrics: &'a AneMetrics,
    force_boundary: HashSet<u64>,
    strided_slice_internal: HashSet<u64>,
    memo: HashMap<UOpKey, Lowered>,
    opaque_seq: usize,
    changed: bool,
}

impl<'a> Partitioner<'a> {
    fn new(sink: &Arc<UOp>, ctx: &'a GraphPlanContext, config: &'a AnePlannerConfig, metrics: &'a AneMetrics) -> Self {
        let mut force_boundary = HashSet::new();
        let mut strided_slice_internal = HashSet::new();
        let nodes = sink.toposort_call_aware(false);
        for node in &nodes {
            if let Some(ids) = crate::mil::strided_slice_internal_ids(node) {
                strided_slice_internal.extend(ids);
            }
        }
        let mut has_unsupported_consumer: HashSet<u64> = HashSet::new();
        let mut sink_root_ids: HashSet<u64> = HashSet::new();
        let mut consumer_count: HashMap<u64, usize> = HashMap::new();

        if let Op::Sink(ops::Sink { sources, .. }) = sink.op() {
            for src in sources {
                let inner = match src.op() {
                    Op::Contiguous(ops::Contiguous { src: inner, .. }) => inner,
                    _ => src,
                };
                sink_root_ids.insert(inner.id);
            }
        }

        for node in &nodes {
            if matches!(node.op(), Op::Sink(..) | Op::Contiguous(..)) {
                continue;
            }
            let supported = node.device_spec() == Some(ctx.device)
                && (is_supported_compute(node) || is_supported_glue(node, &strided_slice_internal));
            for child in dataflow_sources(node) {
                *consumer_count.entry(child.id).or_insert(0) += 1;
                if !supported {
                    has_unsupported_consumer.insert(child.id);
                }
            }
        }
        for id in has_unsupported_consumer {
            force_boundary.insert(id);
        }
        // If a node is directly requested as a SINK output AND also consumed
        // elsewhere, materialize it as a boundary so all consumers share its buffer.
        for &id in &sink_root_ids {
            if consumer_count.get(&id).copied().unwrap_or(0) > 0 {
                force_boundary.insert(id);
            }
        }

        // If a soft per-subgraph compute-op budget is configured, place cut
        // boundaries in forward topological order at compact (`rank <= 3`,
        // `numel <= 262_144`, `Float16`, non-`Mul`) activation nodes (e.g.
        // transformer residual-stream outputs) BEFORE the diamond pass so we
        // never materialize huge `[B, M, N, K]` matmul outer products or 4D/5D
        // intermediates and shared ancestors are materialized once with zero
        // recomputation.
        if config.max_subgraph_ops > 0 {
            let mut ops_since_cut = 0usize;
            for node in &nodes {
                if node.device_spec() != Some(ctx.device) || !is_supported_compute(node) {
                    continue;
                }
                ops_since_cut += 1;
                if force_boundary.contains(&node.id) {
                    ops_since_cut = 0;
                    continue;
                }
                let is_compact_activation = static_shape(node)
                    .is_some_and(|s| s.len() <= 3 && s.iter().product::<usize>() <= 262_144)
                    && !matches!(node.op(), Op::Binary(BinaryOp::Mul, ..));
                let can_cut = is_compact_activation
                    && ((node.dtype() == DType::Float16 && ops_since_cut >= config.max_subgraph_ops)
                        || (is_ane_float_dtype(&node.dtype()) && ops_since_cut >= config.max_subgraph_ops * 2));
                if can_cut {
                    force_boundary.insert(node.id);
                    ops_since_cut = 0;
                }
            }
        }

        // Prevent cross-subgraph recomputation of shared diamonds (e.g.,
        // frontend output or residual stream feeding multiple distinct
        // OpaqueGraphs): propagate downstream boundary-region IDs in reverse
        // toposort; any supported compute node feeding 2+ distinct regions is
        // materialized once as a shared boundary.
        #[derive(Clone, Copy, PartialEq, Eq)]
        enum Region {
            One(u64),
            Multiple,
        }
        let mut node_region: HashMap<u64, Region> = HashMap::with_capacity(nodes.len());
        let merge_region = |target: u64, incoming: Region, map: &mut HashMap<u64, Region>| {
            map.entry(target)
                .and_modify(|cur| {
                    if *cur != incoming {
                        *cur = Region::Multiple;
                    }
                })
                .or_insert(incoming);
        };
        for &id in &sink_root_ids {
            node_region.insert(id, Region::One(id));
        }
        for node in nodes.iter().rev() {
            if matches!(node.op(), Op::Sink(..)) {
                continue;
            }
            let cur_region = if force_boundary.contains(&node.id) {
                Some(Region::One(node.id))
            } else if matches!(node.op(), Op::Contiguous(..)) {
                node_region.get(&node.id).copied()
            } else {
                let supported = node.device_spec() == Some(ctx.device)
                    && (is_supported_compute(node) || is_supported_glue(node, &strided_slice_internal));
                if !supported {
                    Some(Region::One(node.id))
                } else {
                    let reg = node_region.get(&node.id).copied();
                    if reg == Some(Region::Multiple) && is_supported_compute(node) && is_ane_float_dtype(&node.dtype())
                    {
                        force_boundary.insert(node.id);
                        Some(Region::One(node.id))
                    } else {
                        reg
                    }
                }
            };
            if let Some(reg) = cur_region {
                for child in dataflow_sources(node) {
                    merge_region(child.id, reg, &mut node_region);
                }
            }
        }

        Self {
            ctx,
            config,
            metrics,
            force_boundary,
            strided_slice_internal,
            memo: HashMap::new(),
            opaque_seq: 0,
            changed: false,
        }
    }

    fn lower(&mut self, node: &Arc<UOp>) -> Lowered {
        let key = UOpKey(Arc::clone(node));
        if let Some(existing) = self.memo.get(&key) {
            return existing.clone();
        }

        let lowered = match node.op() {
            Op::Contiguous(ops::Contiguous { src, .. }) => {
                // Inside ANE subgraphs, `Contiguous` (e.g. from `tk::ops::linear::graph`
                // or conv tap loops) is transparent until we hit a forced boundary.
                let inner = self.lower(src);
                if inner.pending_claim {
                    if self.force_boundary.contains(&node.id) { self.try_claim_or_leave(&inner.node) } else { inner }
                } else if Arc::ptr_eq(&inner.node, src) {
                    Lowered { node: Arc::clone(node), pending_claim: false }
                } else {
                    Lowered { node: node.with_sources(vec![inner.node]), pending_claim: false }
                }
            }
            _ if is_external_leaf(node) || node.device_spec() != Some(self.ctx.device) => {
                Lowered { node: Arc::clone(node), pending_claim: false }
            }
            _ if is_supported_compute(node) || is_supported_glue(node, &self.strided_slice_internal) => {
                let old_sources = dataflow_sources(node);
                let mut new_sources = Vec::with_capacity(old_sources.len());
                let mut any_pending_child = false;
                let mut sources_changed = false;

                for src in &old_sources {
                    let child = self.lower(src);
                    if child.pending_claim {
                        any_pending_child = true;
                    }
                    if !Arc::ptr_eq(&child.node, src) {
                        sources_changed = true;
                    }
                    new_sources.push(child.node);
                }

                let rebuilt =
                    if sources_changed { replace_dataflow_sources(node, new_sources) } else { Arc::clone(node) };
                if rebuilt.id != node.id && self.strided_slice_internal.contains(&node.id) {
                    self.strided_slice_internal.insert(rebuilt.id);
                }
                let has_compute = is_supported_compute(&rebuilt) || any_pending_child;

                if has_compute && self.force_boundary.contains(&node.id) && is_ane_float_dtype(&rebuilt.dtype()) {
                    self.try_claim_or_leave(&rebuilt)
                } else {
                    Lowered { node: rebuilt, pending_claim: has_compute }
                }
            }
            _ => {
                // Unclaimed op on `ANE:0`: materialize any pending supported
                // children into `OpaqueGraph`s, then leave this op untouched so
                // Svod's core scheduler routes it to `companion_device`.
                self.metrics.companion_fallbacks.fetch_add(1, Ordering::Relaxed);
                let old_sources = node.op().sources();
                let mut new_sources = Vec::with_capacity(old_sources.len());
                let mut sources_changed = false;
                for src in &old_sources {
                    let child = self.lower(src);
                    let ready =
                        if child.pending_claim { self.try_claim_or_leave(&child.node).node } else { child.node };
                    if !Arc::ptr_eq(&ready, src) {
                        sources_changed = true;
                    }
                    new_sources.push(ready);
                }
                let rebuilt = if sources_changed { node.with_sources(new_sources) } else { Arc::clone(node) };
                Lowered { node: rebuilt, pending_claim: false }
            }
        };

        self.memo.insert(key, lowered.clone());
        lowered
    }

    /// Claim `root` as an `Op::Call(Op::OpaqueGraph)` on `ANE` if it is a float
    /// compute subgraph meeting `config.min_flops` with at least one runtime
    /// input; otherwise leave it unclaimed for core's companion routing.
    fn try_claim_or_leave(&mut self, root: &Arc<UOp>) -> Lowered {
        if !is_ane_float_dtype(&root.dtype()) {
            self.metrics.companion_fallbacks.fetch_add(1, Ordering::Relaxed);
            return Lowered { node: Arc::clone(root), pending_claim: false };
        }
        let est_flops = estimate_subgraph_flops(root, self.ctx.device, &self.strided_slice_internal);
        if est_flops < self.config.min_flops {
            self.metrics.companion_fallbacks.fetch_add(1, Ordering::Relaxed);
            return Lowered { node: Arc::clone(root), pending_claim: false };
        }
        match self.try_materialize_opaque(root) {
            Some(opaque) => Lowered { node: opaque, pending_claim: false },
            None => {
                self.metrics.companion_fallbacks.fetch_add(1, Ordering::Relaxed);
                Lowered { node: Arc::clone(root), pending_claim: false }
            }
        }
    }

    fn try_materialize_opaque(&mut self, root: &Arc<UOp>) -> Option<Arc<UOp>> {
        let shape = static_shape(root)?;
        if shape.is_empty() || !shape_within_ane_limits(&shape) {
            return None;
        }
        let out_buf = self.ctx.new_output_buffer(self.ctx.device, &shape, root.dtype());

        let mut call_args: SmallVec<[Arc<UOp>; 4]> = smallvec![out_buf.clone()];
        let mut leaf_to_slot: HashMap<UOpKey, usize> = HashMap::new();
        let mut rebuilt_sub: HashMap<UOpKey, Arc<UOp>> = HashMap::new();
        let target_device = self.ctx.device;

        fn rewrite_subgraph(
            node: &Arc<UOp>,
            target_device: svod_dtype::DeviceSpec,
            strided_slice_internal: &HashSet<u64>,
            call_args: &mut SmallVec<[Arc<UOp>; 4]>,
            leaf_to_slot: &mut HashMap<UOpKey, usize>,
            rebuilt_sub: &mut HashMap<UOpKey, Arc<UOp>>,
        ) -> Option<Arc<UOp>> {
            let key = UOpKey(Arc::clone(node));
            if let Some(existing) = rebuilt_sub.get(&key) {
                return Some(Arc::clone(existing));
            }
            let out = if is_subgraph_boundary(node, target_device, strided_slice_internal) {
                // Flat 1D external storage leaves (`Op::Buffer` / `Op::After` / `Op::Copy` /
                // `Op::Param`) hold total `numel` in a single dimension (e.g. a `[4096, 1024]`
                // weight matrix has buffer shape `[4_194_304]`) and are reshaped inside the
                // MIL body before any compute op, so only non-1D boundary tensors are constrained
                // by `ANE_MAX_DIM` (`65_536`).
                let boundary_shape_ok = static_shape(node).is_some_and(|s| {
                    !s.is_empty()
                        && !s.contains(&0)
                        && ((is_external_leaf(node) && s.len() == 1) || shape_within_ane_limits(&s))
                });
                if !is_ane_value_dtype(&node.dtype()) || !boundary_shape_ok {
                    return None;
                }
                let slot = if let Some(&slot) = leaf_to_slot.get(&key) {
                    slot
                } else {
                    let slot = call_args.len();
                    call_args.push(Arc::clone(node));
                    leaf_to_slot.insert(key.clone(), slot);
                    slot
                };
                UOp::placeholder_like(node, slot, AddrSpace::Global).ok()?
            } else if let Op::Contiguous(ops::Contiguous { src, .. }) = node.op() {
                rewrite_subgraph(src, target_device, strided_slice_internal, call_args, leaf_to_slot, rebuilt_sub)?
            } else {
                let old_sources = dataflow_sources(node);
                if old_sources.is_empty() {
                    Arc::clone(node)
                } else {
                    let mut new_sources = Vec::with_capacity(old_sources.len());
                    for s in &old_sources {
                        new_sources.push(rewrite_subgraph(
                            s,
                            target_device,
                            strided_slice_internal,
                            call_args,
                            leaf_to_slot,
                            rebuilt_sub,
                        )?);
                    }
                    replace_dataflow_sources(node, new_sources)
                }
            };
            rebuilt_sub.insert(key, Arc::clone(&out));
            Some(out)
        }

        let subgraph = rewrite_subgraph(
            root,
            target_device,
            &self.strided_slice_internal,
            &mut call_args,
            &mut leaf_to_slot,
            &mut rebuilt_sub,
        )?
        .without_origins();

        // Classify external slots into runtime `input_slots` vs baked
        // `weight_slots`. Only bake static float slots that are structurally
        // identified as constant weights/biases (unrolled tap-conv weights/biases)
        // and never consumed as a dynamic activation anywhere else in the
        // subgraph. Never auto-bake raw 2-input `matmul` RHS or arbitrary
        // sliced dynamic inputs.
        let static_float_slots: HashSet<usize> = call_args
            .iter()
            .enumerate()
            .skip(1)
            .filter_map(|(slot, arg)| {
                (matches!(arg.op(), Op::Buffer(..) | Op::Param(..)) && is_ane_float_dtype(&arg.dtype())).then_some(slot)
            })
            .collect();

        let mut structural_weight_slots: HashSet<usize> = HashSet::new();
        let mut dynamic_activation_slots: HashSet<usize> = HashSet::new();
        {
            let mut visited = HashSet::new();
            let mut stack = vec![Arc::clone(&subgraph)];
            while let Some(n) = stack.pop() {
                if !visited.insert(n.id) {
                    continue;
                }
                if let Some((x_input, w_slot, b_slot)) =
                    crate::mil::match_unrolled_tap_conv_weight_slots(&n, &static_float_slots)
                {
                    structural_weight_slots.insert(w_slot);
                    if let Some(bs) = b_slot
                        && static_float_slots.contains(&bs)
                    {
                        structural_weight_slots.insert(bs);
                    }
                    // Only traverse the dynamic activation input `x_input`, so
                    // weight/bias tap subtrees aren't miscounted as dynamic uses.
                    stack.push(x_input);
                    continue;
                }
                if let Op::Param(ops::Param { arg, .. }) = n.op()
                    && arg.addrspace.is_some()
                {
                    dynamic_activation_slots.insert(arg.slot);
                }
                for child in dataflow_sources(&n) {
                    stack.push(child);
                }
            }
        }
        structural_weight_slots.retain(|slot| !dynamic_activation_slots.contains(slot));

        let mut input_slots = Vec::new();
        let mut weight_slots = Vec::new();
        for (slot, _) in call_args.iter().enumerate().skip(1) {
            if self.config.bake_weights && structural_weight_slots.contains(&slot) {
                weight_slots.push(slot);
            } else {
                input_slots.push(slot);
            }
        }
        if input_slots.is_empty() {
            return None;
        }

        let seq = self.opaque_seq;
        self.opaque_seq += 1;
        let label = format!("ane_subgraph_{seq}");
        let body = UOp::opaque_graph(
            subgraph,
            OpaqueGraphInfo {
                target: self.ctx.device,
                planner_id: self.config.planner_id.clone(),
                input_slots,
                weight_slots,
                output_slots: vec![0],
                metadata: label.as_bytes().to_vec(),
            },
        );
        let origin = root.origin();
        let call = body.call(
            call_args,
            CallInfo { name: Some(label), origin, origins: origin.into_iter().collect(), ..Default::default() },
        );

        self.changed = true;
        self.metrics.planner_claims.fetch_add(1, Ordering::Relaxed);
        Some(self.ctx.wrap_output(out_buf, call, &shape))
    }
}

impl GraphPlanner for AneGraphPlanner {
    fn planner_id(&self) -> &str {
        &self.config.planner_id
    }

    fn plan(&self, sink: Arc<UOp>, ctx: &GraphPlanContext) -> Result<Arc<UOp>> {
        self.metrics.planner_calls.fetch_add(1, Ordering::Relaxed);
        if self.config.decline {
            self.metrics.planner_declines.fetch_add(1, Ordering::Relaxed);
            return Ok(sink);
        }

        let Op::Sink(ops::Sink { sources, info }) = sink.op() else {
            self.metrics.planner_declines.fetch_add(1, Ordering::Relaxed);
            return Ok(sink);
        };

        let has_target_compute = sink
            .toposort_call_aware(false)
            .iter()
            .any(|n| n.device_spec() == Some(ctx.device) && is_supported_compute(n));
        if !has_target_compute {
            self.metrics.planner_declines.fetch_add(1, Ordering::Relaxed);
            return Ok(sink);
        }

        let mut part = Partitioner::new(&sink, ctx, &self.config, &self.metrics);
        let mut new_sources = Vec::with_capacity(sources.len());

        for src in sources {
            let lowered = part.lower(src);
            let final_node =
                if lowered.pending_claim { part.try_claim_or_leave(&lowered.node).node } else { lowered.node };
            new_sources.push(final_node);
        }

        if !part.changed {
            self.metrics.planner_declines.fetch_add(1, Ordering::Relaxed);
            return Ok(sink);
        }

        Ok(match info {
            Some(ki) => UOp::sink_with_info(new_sources, (**ki).clone()),
            None => UOp::sink(new_sources),
        })
    }
}
