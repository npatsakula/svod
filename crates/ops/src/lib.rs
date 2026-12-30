//! Sealed semantic `Op::Function` constructors for layout-heavy operators.
//!
//! Each marker type ([`LinearOp`], [`ConvOp`], [`SdpaOp`]) implements
//! [`svod_ir::SemanticOp`] and carries a private `_sealed` field so external
//! code cannot construct a marker with an arbitrary fallback body. The only
//! way to attach one of these markers to an `Op::Function` is through the
//! constructors in this crate ([`linear`], [`conv`], [`sdpa`]), which build
//! the canonical decomposed fallback `UOp` graph alongside the typed marker.
//!
//! Backends and graph planners downcast via [`CallInfo::semantic_as`] instead
//! of matching `CallInfo::name` strings or parsing untyped attribute maps.

use std::any::Any;
use std::hash::{Hash, Hasher};
use std::sync::Arc;

use smallvec::{SmallVec, smallvec};
use svod_dtype::{DType, ScalarDType};
use svod_ir::{CallInfo, ConstValue, ReduceOp, SInt, SemanticOp, SemanticOpRef, UOp, shape::Shape};

// =============================================================================
// Sealed SemanticOp markers
// =============================================================================

/// Sealed semantic marker for linear projection (`x @ weight.T [+ bias]`).
///
/// Arguments in the enclosing `Op::Function`:
/// - `args[0]`: input `x` of shape `[..., in_features]`
/// - `args[1]`: 2D `weight` of shape `[out_features, in_features]`
/// - `args[2]` (when `has_bias()` is true): `bias` broadcastable to `[..., out_features]`
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct LinearOp {
    has_bias: bool,
    _sealed: (),
}

impl LinearOp {
    /// Whether `args[2]` carries an additive bias tensor.
    pub fn has_bias(&self) -> bool {
        self.has_bias
    }
}

impl SemanticOp for LinearOp {
    fn op_name(&self) -> &'static str {
        "svod.linear"
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn hash_payload(&self, mut state: &mut dyn Hasher) {
        self.has_bias.hash(&mut state);
    }

    fn eq_payload(&self, other: &dyn SemanticOp) -> bool {
        other.as_any().downcast_ref::<Self>().is_some_and(|o| o == self)
    }
}

/// Sealed semantic marker for N-D cross-correlation convolution.
///
/// Arguments in the enclosing `Op::Function`:
/// - `args[0]`: input `x` of shape `[N, C_in, *spatial]`
/// - `args[1]`: `weight` of shape `[C_out, C_in / groups, *kernel]`
/// - `args[2]` (when `has_bias()` is true): 1D `bias` of shape `[C_out]`
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct ConvOp {
    strides: SmallVec<[usize; 4]>,
    dilations: SmallVec<[usize; 4]>,
    /// Flattened per-spatial-axis `[before_0, after_0, before_1, after_1, ...]`.
    padding: SmallVec<[usize; 8]>,
    groups: usize,
    has_bias: bool,
    _sealed: (),
}

impl ConvOp {
    /// Per-spatial-axis strides.
    pub fn strides(&self) -> &[usize] {
        &self.strides
    }

    /// Per-spatial-axis dilations.
    pub fn dilations(&self) -> &[usize] {
        &self.dilations
    }

    /// Flattened per-spatial-axis padding `[before_0, after_0, ...]`.
    pub fn padding(&self) -> &[usize] {
        &self.padding
    }

    /// Channel group count.
    pub fn groups(&self) -> usize {
        self.groups
    }

    /// Whether `args[2]` carries an additive bias tensor.
    pub fn has_bias(&self) -> bool {
        self.has_bias
    }
}

impl SemanticOp for ConvOp {
    fn op_name(&self) -> &'static str {
        "svod.conv"
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn hash_payload(&self, mut state: &mut dyn Hasher) {
        self.strides.hash(&mut state);
        self.dilations.hash(&mut state);
        self.padding.hash(&mut state);
        self.groups.hash(&mut state);
        self.has_bias.hash(&mut state);
    }

    fn eq_payload(&self, other: &dyn SemanticOp) -> bool {
        other.as_any().downcast_ref::<Self>().is_some_and(|o| o == self)
    }
}

/// Sealed semantic marker for scaled dot-product attention.
///
/// Arguments in the enclosing `Op::Function`:
/// - `args[0]`: `query` of shape `[..., Q, D]`
/// - `args[1]`: `key` of shape `[..., K, D]`
/// - `args[2]`: `value` of shape `[..., K, Dv]`
/// - `args[3]` (when `has_attn_mask()` is true): bool (`true` = mask out) or float additive mask
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct SdpaOp {
    is_causal: bool,
    has_attn_mask: bool,
    scale_bits: Option<u64>,
    _sealed: (),
}

impl SdpaOp {
    /// Whether causal masking (`k <= q`) is applied.
    pub fn is_causal(&self) -> bool {
        self.is_causal
    }

    /// Whether `args[3]` carries an attention mask tensor.
    pub fn has_attn_mask(&self) -> bool {
        self.has_attn_mask
    }

    /// Optional explicit score scale (`None` means `1 / sqrt(head_dim)`).
    pub fn scale(&self) -> Option<f64> {
        self.scale_bits.map(f64::from_bits)
    }
}

impl SemanticOp for SdpaOp {
    fn op_name(&self) -> &'static str {
        "svod.sdpa"
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn hash_payload(&self, mut state: &mut dyn Hasher) {
        self.is_causal.hash(&mut state);
        self.has_attn_mask.hash(&mut state);
        self.scale_bits.hash(&mut state);
    }

    fn eq_payload(&self, other: &dyn SemanticOp) -> bool {
        other.as_any().downcast_ref::<Self>().is_some_and(|o| o == self)
    }
}

// =============================================================================
// Public sealed Op::Function constructors
// =============================================================================

/// Build a sealed [`LinearOp`] `Op::Function` (selected via `GetTuple(_, 0)`).
///
/// Returns `None` when any argument has a dynamic/zero/unknown shape, weak or
/// pointer dtype, `Op::Multi` sharding, or incompatible shapes — callers should
/// fall back to their general unsealed lowering in that case.
pub fn linear(x: &Arc<UOp>, weight: &Arc<UOp>, bias: Option<&Arc<UOp>>) -> Option<Arc<UOp>> {
    let mut actuals: SmallVec<[&Arc<UOp>; 3]> = smallvec![x, weight];
    if let Some(b) = bias {
        actuals.push(b);
    }
    let (formals, actual_uops) = prepare_formals(&actuals)?;
    let x_shape = static_dims(&formals[0])?;
    let w_shape = static_dims(&formals[1])?;
    if x_shape.is_empty() || w_shape.len() != 2 || *x_shape.last()? != w_shape[1] {
        return None;
    }

    let wt = transpose_last_two(&formals[1])?;
    let mut out = u_matmul(&formals[0], &wt, None)?;
    if bias.is_some() {
        let out_shape = static_dims(&out)?;
        let b_bcast = broadcast_to(&formals[2], &out_shape)?;
        out = u_add(&out, &b_bcast)?;
    }

    let marker = LinearOp { has_bias: bias.is_some(), _sealed: () };
    wrap_sealed(out, actual_uops, marker)
}

/// Build a sealed [`ConvOp`] `Op::Function` (selected via `GetTuple(_, 0)`).
///
/// Returns `None` when shapes are dynamic/zero/incompatible or arguments are
/// sharded/weak-typed.
pub fn conv(
    x: &Arc<UOp>,
    weight: &Arc<UOp>,
    bias: Option<&Arc<UOp>>,
    strides: &[usize],
    dilations: &[usize],
    padding: &[(usize, usize)],
    groups: usize,
) -> Option<Arc<UOp>> {
    let mut actuals: SmallVec<[&Arc<UOp>; 3]> = smallvec![x, weight];
    if let Some(b) = bias {
        actuals.push(b);
    }
    let (formals, actual_uops) = prepare_formals(&actuals)?;
    let x_shape = static_dims(&formals[0])?;
    let w_shape = static_dims(&formals[1])?;
    if x_shape.len() < 3 || x_shape.len() != w_shape.len() {
        return None;
    }
    let n_spatial = x_shape.len() - 2;
    if strides.len() != n_spatial
        || dilations.len() != n_spatial
        || padding.len() != n_spatial
        || groups == 0
        || strides.contains(&0)
        || dilations.contains(&0)
    {
        return None;
    }

    let bs = x_shape[0];
    let cin_total = x_shape[1];
    let cout = w_shape[0];
    let cin = w_shape[1];
    if groups.checked_mul(cin) != Some(cin_total) || !cout.is_multiple_of(groups) {
        return None;
    }
    let hw = &w_shape[2..];
    let rcout = cout / groups;

    let mut cur = Arc::clone(&formals[0]);
    if padding.iter().any(|&(b, e)| b != 0 || e != 0) {
        let mut full_pad: Vec<(SInt, SInt)> = vec![(SInt::Const(0), SInt::Const(0)); 2];
        for &(b, e) in padding {
            full_pad.push((SInt::Const(b), SInt::Const(e)));
        }
        cur = cur.try_pad(&full_pad).ok()?;
    }

    cur = u_pool(&cur, hw, strides, dilations)?;
    let pooled_shape = static_dims(&cur)?;
    let oyx = &pooled_shape[2..2 + n_spatial];

    // Reshape: (bs, groups, cin, 1, *oyx, *hw)
    let mut reshape_dims: Shape = smallvec![bs.into(), groups.into(), cin.into(), 1usize.into()];
    reshape_dims.extend(oyx.iter().map(|&d| SInt::Const(d)));
    reshape_dims.extend(hw.iter().map(|&k| SInt::Const(k)));
    cur = cur.try_reshape(&reshape_dims).ok()?;

    // Expand: (bs, groups, cin, rcout, *oyx, *hw)
    let mut expand_dims = reshape_dims;
    expand_dims[3] = SInt::Const(rcout);
    cur = cur.try_expand(&expand_dims).ok()?;

    // Permute: (bs, groups, rcout, *oyx, cin, *hw)
    let mut perm: Vec<usize> = Vec::with_capacity(4 + 2 * n_spatial);
    perm.extend_from_slice(&[0, 1, 3]);
    for j in 0..n_spatial {
        perm.push(4 + j);
    }
    perm.push(2);
    for j in 0..n_spatial {
        perm.push(4 + n_spatial + j);
    }
    cur = cur.try_permute(perm).ok()?;

    // Reshape weight: (1, groups, rcout, *[1]*n_spatial, cin, *hw)
    let mut w_reshape: Shape = smallvec![1usize.into(), groups.into(), rcout.into()];
    w_reshape.extend(std::iter::repeat_n(SInt::Const(1), n_spatial));
    w_reshape.push(cin.into());
    w_reshape.extend(hw.iter().map(|&k| SInt::Const(k)));
    let w_view = formals[1].try_reshape(&w_reshape).ok()?;

    cur = u_mul(&cur, &w_view)?;

    // Sum over last (1 + n_spatial) dims in sum accumulator dtype, then reshape to (bs, cout, *oyx).
    let total_dims = static_dims(&cur)?.len();
    let reduce_axes: Vec<usize> = ((total_dims - 1 - n_spatial)..total_dims).collect();
    cur = u_sum(&cur, &reduce_axes, true, None)?;

    let mut final_shape: Shape = smallvec![bs.into(), cout.into()];
    final_shape.extend(oyx.iter().map(|&d| SInt::Const(d)));
    cur = cur.try_reshape(&final_shape).ok()?;

    if bias.is_some() {
        let b_shape = static_dims(&formals[2])?;
        if b_shape.iter().product::<usize>() != cout {
            return None;
        }
        let mut bias_shape: Shape = smallvec![1usize.into(), cout.into()];
        bias_shape.extend(std::iter::repeat_n(SInt::Const(1), n_spatial));
        let b_view = formals[2].try_reshape(&bias_shape).ok()?;
        cur = u_add(&cur, &b_view)?;
    }

    let mut flat_padding: SmallVec<[usize; 8]> = SmallVec::with_capacity(padding.len() * 2);
    for &(b, e) in padding {
        flat_padding.push(b);
        flat_padding.push(e);
    }
    let marker = ConvOp {
        strides: SmallVec::from_slice(strides),
        dilations: SmallVec::from_slice(dilations),
        padding: flat_padding,
        groups,
        has_bias: bias.is_some(),
        _sealed: (),
    };
    wrap_sealed(cur, actual_uops, marker)
}

/// Build a sealed [`SdpaOp`] `Op::Function` (selected via `GetTuple(_, 0)`).
///
/// Returns `None` when shapes are dynamic/zero/incompatible, inputs are not
/// floating-point, or arguments are sharded/weak-typed.
pub fn sdpa(
    q: &Arc<UOp>,
    k: &Arc<UOp>,
    v: &Arc<UOp>,
    attn_mask: Option<&Arc<UOp>>,
    scale: Option<f64>,
    is_causal: bool,
) -> Option<Arc<UOp>> {
    let mut actuals: SmallVec<[&Arc<UOp>; 4]> = smallvec![q, k, v];
    if let Some(m) = attn_mask {
        actuals.push(m);
    }
    let (formals, actual_uops) = prepare_formals(&actuals)?;
    let q_dtype = formals[0].dtype();
    if !q_dtype.is_float() || !formals[1].dtype().is_float() || !formals[2].dtype().is_float() {
        return None;
    }
    let q_shape = static_dims(&formals[0])?;
    let k_shape = static_dims(&formals[1])?;
    let v_shape = static_dims(&formals[2])?;
    if q_shape.len() < 2 || k_shape.len() < 2 || v_shape.len() < 2 {
        return None;
    }
    let head_dim = *q_shape.last()?;
    let q_len = q_shape[q_shape.len() - 2];
    let k_len = k_shape[k_shape.len() - 2];
    if *k_shape.last()? != head_dim || v_shape[v_shape.len() - 2] != k_len {
        return None;
    }

    let scale_val = scale.unwrap_or(1.0 / (head_dim as f64).sqrt());
    let scores_dtype = sum_acc_dtype(&q_dtype);

    let kt = transpose_last_two(&formals[1])?;
    let mut scores = u_matmul(&formals[0], &kt, Some(scores_dtype.clone()))?;
    let scale_c = UOp::const_(scores_dtype.clone(), ConstValue::Float(scale_val));
    scores = u_mul(&scores, &scale_c)?;

    let mut keep_mask: Option<Arc<UOp>> = None;
    if is_causal {
        let q_idx = u_arange(q_len)?.try_reshape(&smallvec![SInt::Const(q_len), SInt::Const(1)]).ok()?;
        let k_idx = u_arange(k_len)?;
        let (k_b, q_b) = broadcast_pair(&k_idx, &q_idx)?;
        keep_mask = Some(k_b.try_cmple(&q_b).ok()?);
    }

    let mut float_additive_mask: Option<Arc<UOp>> = None;
    if attn_mask.is_some() {
        let mask = &formals[3];
        if mask.dtype() == DType::Bool {
            let keep = mask.not();
            keep_mask = Some(match keep_mask {
                Some(prev) => {
                    let (a, b) = broadcast_pair(&prev, &keep)?;
                    a.try_and_op(&b).ok()?
                }
                None => keep,
            });
        } else {
            float_additive_mask = Some(Arc::clone(mask));
        }
    }

    if let Some(keep) = keep_mask.as_ref() {
        let neg_large = UOp::const_(scores_dtype.clone(), ConstValue::min(scores_dtype.base()));
        scores = u_where(keep, &scores, &neg_large)?;
    }
    if let Some(additive) = float_additive_mask.as_ref() {
        scores = u_add(&scores, additive)?;
    }

    let mut attn_weights = u_softmax_last(&scores)?;
    if let Some(keep) = keep_mask.as_ref() {
        let zero = UOp::const_(scores_dtype.clone(), ConstValue::zero(scores_dtype.base()));
        let masked_out = keep.not();
        attn_weights = u_where(&masked_out, &zero, &attn_weights)?;
    }
    if scores_dtype != q_dtype {
        attn_weights = attn_weights.cast(q_dtype);
    }
    let out = u_matmul(&attn_weights, &formals[2], None)?;

    let marker =
        SdpaOp { is_causal, has_attn_mask: attn_mask.is_some(), scale_bits: scale.map(f64::to_bits), _sealed: () };
    wrap_sealed(out, actual_uops, marker)
}

// =============================================================================
// Pure-UOp helper builders
// =============================================================================

type UOpArgs = SmallVec<[Arc<UOp>; 4]>;

fn prepare_formals(args: &[&Arc<UOp>]) -> Option<(UOpArgs, UOpArgs)> {
    let mut formals: SmallVec<[Arc<UOp>; 4]> = SmallVec::with_capacity(args.len());
    let mut actuals: SmallVec<[Arc<UOp>; 4]> = SmallVec::with_capacity(args.len());
    for (slot, arg) in args.iter().enumerate() {
        let dtype = arg.dtype();
        if dtype.is_weak() || matches!(dtype, DType::Ptr { .. }) || dtype == DType::Void {
            return None;
        }
        if arg.has_sharding() {
            return None;
        }
        let shape = arg.shape().ok()??;
        if !svod_ir::shape::is_static(shape) || shape.iter().any(|d| d.as_const() == Some(0)) {
            return None;
        }
        formals.push(UOp::function_param(slot, shape, dtype));
        actuals.push(Arc::clone(arg));
    }
    Some((formals, actuals))
}

fn wrap_sealed<T: SemanticOp + 'static>(
    body: Arc<UOp>,
    actuals: SmallVec<[Arc<UOp>; 4]>,
    marker: T,
) -> Option<Arc<UOp>> {
    let name = marker.op_name().to_string();
    let info = CallInfo { name: Some(name), semantic: Some(SemanticOpRef::new(marker)), ..CallInfo::default() };
    let func = body.try_function(actuals, info).ok()?;
    func.try_gettuple(0).ok()
}

fn static_dims(uop: &Arc<UOp>) -> Option<Vec<usize>> {
    let shape = uop.shape().ok()??;
    shape.iter().map(|d| d.as_const()).collect()
}

fn sum_acc_dtype(dtype: &DType) -> DType {
    use ScalarDType::*;
    let Some(scalar) = dtype.scalar() else {
        return dtype.clone();
    };
    match scalar {
        Bool | WeakInt | Int8 | Int16 => DType::Int32,
        UInt8 | UInt16 => DType::UInt32,
        WeakFloat | Float16 | BFloat16 | FP8E4M3 | FP8E4M3FNUZ | FP8E5M2 | FP8E5M2FNUZ => DType::Float32,
        Int32 | Int64 | UInt32 | UInt64 | Float32 | Float64 | Void | Index => dtype.clone(),
    }
}

fn broadcast_shape(a: &[usize], b: &[usize]) -> Option<Vec<usize>> {
    let rank = a.len().max(b.len());
    let mut out = vec![0usize; rank];
    for i in 0..rank {
        let da = if i < rank - a.len() { 1 } else { a[i - (rank - a.len())] };
        let db = if i < rank - b.len() { 1 } else { b[i - (rank - b.len())] };
        out[i] = if da == db {
            da
        } else if da == 1 {
            db
        } else if db == 1 {
            da
        } else {
            return None;
        };
    }
    Some(out)
}

fn broadcast_to(uop: &Arc<UOp>, target: &[usize]) -> Option<Arc<UOp>> {
    let cur_shape = match uop.shape().ok()? {
        Some(s) => s.iter().map(|d| d.as_const()).collect::<Option<Vec<usize>>>()?,
        None => Vec::new(),
    };
    if cur_shape == target {
        return Some(Arc::clone(uop));
    }
    if cur_shape.len() > target.len() {
        return None;
    }
    let mut padded: Shape = SmallVec::with_capacity(target.len());
    let pad_ones = target.len() - cur_shape.len();
    for _ in 0..pad_ones {
        padded.push(SInt::Const(1));
    }
    for &d in &cur_shape {
        padded.push(SInt::Const(d));
    }
    let reshaped = if cur_shape.len() != target.len() { uop.try_reshape(&padded).ok()? } else { Arc::clone(uop) };
    let target_s: Shape = target.iter().map(|&d| SInt::Const(d)).collect();
    if padded == target_s { Some(reshaped) } else { reshaped.try_expand(&target_s).ok() }
}

fn broadcast_pair(a: &Arc<UOp>, b: &Arc<UOp>) -> Option<(Arc<UOp>, Arc<UOp>)> {
    let sa = match a.shape().ok()? {
        Some(s) => s.iter().map(|d| d.as_const()).collect::<Option<Vec<usize>>>()?,
        None => Vec::new(),
    };
    let sb = match b.shape().ok()? {
        Some(s) => s.iter().map(|d| d.as_const()).collect::<Option<Vec<usize>>>()?,
        None => Vec::new(),
    };
    if sa.is_empty() && sb.is_empty() {
        return Some((Arc::clone(a), Arc::clone(b)));
    }
    let target = broadcast_shape(&sa, &sb)?;
    Some((broadcast_to(a, &target)?, broadcast_to(b, &target)?))
}

fn u_add(a: &Arc<UOp>, b: &Arc<UOp>) -> Option<Arc<UOp>> {
    let (a, b) = broadcast_pair(a, b)?;
    a.try_add(&b).ok()
}

fn u_sub(a: &Arc<UOp>, b: &Arc<UOp>) -> Option<Arc<UOp>> {
    let (a, b) = broadcast_pair(a, b)?;
    a.try_sub(&b).ok()
}

fn u_mul(a: &Arc<UOp>, b: &Arc<UOp>) -> Option<Arc<UOp>> {
    let (a, b) = broadcast_pair(a, b)?;
    a.try_mul(&b).ok()
}

fn u_div(a: &Arc<UOp>, b: &Arc<UOp>) -> Option<Arc<UOp>> {
    let (a, b) = broadcast_pair(a, b)?;
    a.try_div(&b).ok()
}

fn u_where(cond: &Arc<UOp>, t: &Arc<UOp>, f: &Arc<UOp>) -> Option<Arc<UOp>> {
    let sc = match cond.shape().ok()? {
        Some(s) => s.iter().map(|d| d.as_const()).collect::<Option<Vec<usize>>>()?,
        None => Vec::new(),
    };
    let st = match t.shape().ok()? {
        Some(s) => s.iter().map(|d| d.as_const()).collect::<Option<Vec<usize>>>()?,
        None => Vec::new(),
    };
    let sf = match f.shape().ok()? {
        Some(s) => s.iter().map(|d| d.as_const()).collect::<Option<Vec<usize>>>()?,
        None => Vec::new(),
    };
    let s1 = broadcast_shape(&sc, &st)?;
    let target = broadcast_shape(&s1, &sf)?;
    let c = broadcast_to(cond, &target)?;
    let tv = broadcast_to(t, &target)?;
    let fv = broadcast_to(f, &target)?;
    UOp::try_where(c, tv, fv).ok()
}

fn transpose_last_two(uop: &Arc<UOp>) -> Option<Arc<UOp>> {
    let ndim = static_dims(uop)?.len();
    if ndim < 2 {
        return None;
    }
    let mut perm: Vec<usize> = (0..ndim).collect();
    perm.swap(ndim - 2, ndim - 1);
    uop.try_permute(perm).ok()
}

fn u_reduce(uop: &Arc<UOp>, op: ReduceOp, axes: &[usize], keepdim: bool) -> Option<Arc<UOp>> {
    let shape = static_dims(uop)?;
    let reduced = uop.try_reduce_axis(op, axes.to_vec()).ok()?;
    if keepdim {
        let mut kd: Shape = shape.iter().map(|&d| SInt::Const(d)).collect();
        for &a in axes {
            kd[a] = SInt::Const(1);
        }
        reduced.try_reshape(&kd).ok()
    } else {
        let mut kept: Shape = SmallVec::new();
        for (i, &d) in shape.iter().enumerate() {
            if !axes.contains(&i) {
                kept.push(SInt::Const(d));
            }
        }
        if kept.is_empty() { Some(reduced) } else { reduced.try_reshape(&kept).ok() }
    }
}

fn u_sum(uop: &Arc<UOp>, axes: &[usize], keepdim: bool, explicit_dtype: Option<DType>) -> Option<Arc<UOp>> {
    let orig_dtype = uop.dtype();
    let acc_dtype = explicit_dtype.clone().unwrap_or_else(|| sum_acc_dtype(&orig_dtype));
    let cast_in = if acc_dtype != orig_dtype { uop.cast(acc_dtype.clone()) } else { Arc::clone(uop) };
    let summed = u_reduce(&cast_in, ReduceOp::Add, axes, keepdim)?;
    if explicit_dtype.is_none() && orig_dtype.is_narrow_float() && acc_dtype != orig_dtype {
        Some(summed.cast(orig_dtype))
    } else {
        Some(summed)
    }
}

fn u_matmul(lhs: &Arc<UOp>, rhs: &Arc<UOp>, dtype: Option<DType>) -> Option<Arc<UOp>> {
    let x_shape = static_dims(lhs)?;
    let w_shape = static_dims(rhs)?;
    let (dx, dw) = (x_shape.len(), w_shape.len());
    if dx == 0 || dw == 0 {
        return None;
    }
    let axis_w = dw - dw.min(2);
    if x_shape[dx - 1] != w_shape[axis_w] {
        return None;
    }
    let broadcast_dims = (dx - 1).min(dw - 1).min(1);

    let mut x_new: Shape = SmallVec::with_capacity(dx + broadcast_dims);
    for &d in &x_shape[..dx - 1] {
        x_new.push(SInt::Const(d));
    }
    for _ in 0..broadcast_dims {
        x_new.push(SInt::Const(1));
    }
    x_new.push(SInt::Const(x_shape[dx - 1]));
    let x_r = lhs.try_reshape(&x_new).ok()?;

    let mut w_new: Shape = SmallVec::with_capacity(dw + broadcast_dims);
    let prefix = dw.saturating_sub(2);
    for &d in &w_shape[..prefix] {
        w_new.push(SInt::Const(d));
    }
    for _ in 0..broadcast_dims {
        w_new.push(SInt::Const(1));
    }
    for &d in &w_shape[axis_w..] {
        w_new.push(SInt::Const(d));
    }
    let w_r = rhs.try_reshape(&w_new).ok()?;

    let w_ndim = w_new.len();
    let w_axis_pos = w_ndim - dw.min(2);
    let mut perm: Vec<usize> = (0..w_ndim).collect();
    perm.swap(w_ndim - 1, w_axis_pos);
    let w_t = w_r.try_permute(perm).ok()?;

    let prod = u_mul(&x_r, &w_t)?;
    let prod_ndim = static_dims(&prod)?.len();
    let out_dtype = prod.dtype();
    if let Some(dt) = dtype {
        u_sum(&prod, &[prod_ndim - 1], false, Some(dt))
    } else {
        let summed = u_sum(&prod, &[prod_ndim - 1], false, None)?;
        if summed.dtype() != out_dtype { Some(summed.cast(out_dtype)) } else { Some(summed) }
    }
}

fn u_softmax_last(x: &Arc<UOp>) -> Option<Arc<UOp>> {
    let ndim = static_dims(x)?.len();
    if ndim == 0 {
        return None;
    }
    let axis = ndim - 1;
    let max_val = u_reduce(x, ReduceOp::Max, &[axis], true)?;
    let shifted = u_sub(x, &max_val)?;
    let exp_shifted = shifted.try_exp().ok()?;
    let sum_exp = u_sum(&exp_shifted, &[axis], true, None)?;
    u_div(&exp_shifted, &sum_exp)
}

fn u_repeat(x: &Arc<UOp>, repeats: &[usize]) -> Option<Arc<UOp>> {
    let shape = static_dims(x)?;
    if shape.len() != repeats.len() {
        return None;
    }
    if repeats.iter().all(|&r| r == 1) {
        return Some(Arc::clone(x));
    }
    let mut interleave: Shape = SmallVec::with_capacity(shape.len() * 2);
    let mut expanded: Shape = SmallVec::with_capacity(shape.len() * 2);
    let mut final_shape: Shape = SmallVec::with_capacity(shape.len());
    for (&d, &r) in shape.iter().zip(repeats.iter()) {
        interleave.push(SInt::Const(1));
        interleave.push(SInt::Const(d));
        expanded.push(SInt::Const(r));
        expanded.push(SInt::Const(d));
        final_shape.push(SInt::Const(r.checked_mul(d)?));
    }
    x.try_reshape(&interleave).ok()?.try_expand(&expanded).ok()?.try_reshape(&final_shape).ok()
}

fn u_pool(x: &Arc<UOp>, kernel: &[usize], stride: &[usize], dilation: &[usize]) -> Option<Arc<UOp>> {
    let shape = static_dims(x)?;
    let ndim = shape.len();
    let n_spatial = kernel.len();
    if ndim < n_spatial || kernel.len() != stride.len() || kernel.len() != dilation.len() {
        return None;
    }
    let n_batch = ndim - n_spatial;
    let i_: &[usize] = &shape[n_batch..];

    let mut o_ = Vec::with_capacity(n_spatial);
    let mut f_ = Vec::with_capacity(n_spatial);
    for j in 0..n_spatial {
        if kernel[j] == 0 || stride[j] == 0 || dilation[j] == 0 {
            return None;
        }
        let span = dilation[j].checked_mul(kernel[j] - 1)?;
        if span >= i_[j] {
            return None;
        }
        let oj = (i_[j] - span).div_ceil(stride[j]);
        let reach = oj.checked_mul(stride[j])?.saturating_sub(dilation[j]);
        let fj = 1usize.max(reach.div_ceil(i_[j]));
        o_.push(oj);
        f_.push(fj);
    }

    let mut repeats = vec![1usize; n_batch];
    for j in 0..n_spatial {
        let needed = kernel[j].checked_mul(i_[j].checked_mul(f_[j])?.checked_add(dilation[j])?)?;
        repeats.push(needed.div_ceil(i_[j]));
    }
    let mut cur = u_repeat(x, &repeats)?;

    let batch_ranges: Vec<(SInt, SInt)> = shape[..n_batch].iter().map(|&d| (SInt::Const(0), SInt::Const(d))).collect();
    let batch_sints: Vec<SInt> = shape[..n_batch].iter().map(|&d| SInt::Const(d)).collect();

    // Shrink to exact needed size.
    let mut shrink = batch_ranges.clone();
    for j in 0..n_spatial {
        let len = kernel[j] * (i_[j] * f_[j] + dilation[j]);
        shrink.push((SInt::Const(0), SInt::Const(len)));
    }
    cur = cur.try_shrink(&shrink).ok()?;

    // Reshape to interleave kernel and spatial dims.
    let mut r1: Shape = batch_sints.iter().cloned().collect();
    for j in 0..n_spatial {
        r1.push(SInt::Const(kernel[j]));
        r1.push(SInt::Const(i_[j] * f_[j] + dilation[j]));
    }
    cur = cur.try_reshape(&r1).ok()?;

    // Shrink for stride.
    let mut s2 = batch_ranges.clone();
    for j in 0..n_spatial {
        s2.push((SInt::Const(0), SInt::Const(kernel[j])));
        s2.push((SInt::Const(0), SInt::Const(o_[j] * stride[j])));
    }
    cur = cur.try_shrink(&s2).ok()?;

    // Reshape to separate stride: K_j, o_j, S_j.
    let mut r2: Shape = batch_sints.iter().cloned().collect();
    for j in 0..n_spatial {
        r2.push(SInt::Const(kernel[j]));
        r2.push(SInt::Const(o_[j]));
        r2.push(SInt::Const(stride[j]));
    }
    cur = cur.try_reshape(&r2).ok()?;

    // Shrink stride dim to 1.
    let mut s3 = batch_ranges;
    for j in 0..n_spatial {
        s3.push((SInt::Const(0), SInt::Const(kernel[j])));
        s3.push((SInt::Const(0), SInt::Const(o_[j])));
        s3.push((SInt::Const(0), SInt::Const(1)));
    }
    cur = cur.try_shrink(&s3).ok()?;

    // Collapse stride dim.
    let mut r3: Shape = batch_sints.into_iter().collect();
    for j in 0..n_spatial {
        r3.push(SInt::Const(kernel[j]));
        r3.push(SInt::Const(o_[j]));
    }
    cur = cur.try_reshape(&r3).ok()?;

    // Permute kernel dims to end.
    let mut perm: Vec<usize> = (0..n_batch).collect();
    for j in 0..n_spatial {
        perm.push(n_batch + j * 2 + 1);
    }
    for j in 0..n_spatial {
        perm.push(n_batch + j * 2);
    }
    cur.try_permute(perm).ok()
}

fn u_arange(n: usize) -> Option<Arc<UOp>> {
    if n == 0 {
        return None;
    }
    let ones = UOp::const_(DType::Int32, ConstValue::Int(1))
        .try_reshape(&smallvec![SInt::Const(1)])
        .ok()?
        .try_expand(&smallvec![SInt::Const(n)])
        .ok()?;
    if n == 1 {
        let zero = UOp::const_(DType::Int32, ConstValue::Int(0)).try_reshape(&smallvec![SInt::Const(1)]).ok()?;
        return Some(zero);
    }
    let padded = ones.try_pad(&[(SInt::Const(n - 1), SInt::Const(0))]).ok()?;
    let pooled = u_pool(&padded, &[n], &[1], &[1])?;
    let cumsum = u_reduce(&pooled, ReduceOp::Add, &[1], false)?;
    let one = UOp::const_(DType::Int32, ConstValue::Int(1));
    u_sub(&cumsum, &one)
}

#[cfg(test)]
mod tests {
    use super::*;
    use svod_ir::{Op, ops};

    fn make_input(slot: usize, dims: &[usize], dtype: DType) -> Arc<UOp> {
        let numel: usize = dims.iter().product();
        let shape: Shape = dims.iter().map(|&d| SInt::Const(d)).collect();
        UOp::param(slot, numel, dtype, None).try_reshape(&shape).unwrap()
    }

    #[test]
    fn sealed_linear_conv_and_sdpa_attach_typed_semantic_markers() {
        let x = make_input(0, &[2, 8, 16], DType::Float32);
        let w = make_input(1, &[32, 16], DType::Float32);
        let b = make_input(2, &[32], DType::Float32);
        let lin = linear(&x, &w, Some(&b)).expect("linear must build");
        let Op::GetTuple(ops::GetTuple { src, index: 0 }) = lin.op() else { panic!("expected GetTuple") };
        let Op::Function(ops::Function { info, .. }) = src.op() else { panic!("expected Function") };
        let lin_op = info.semantic_as::<LinearOp>().expect("expected LinearOp marker");
        assert!(lin_op.has_bias());
        assert!(info.semantic_as::<ConvOp>().is_none());

        let cx = make_input(0, &[1, 4, 8, 8], DType::Float32);
        let cw = make_input(1, &[6, 2, 3, 3], DType::Float32);
        let cb = make_input(2, &[6], DType::Float32);
        let cv = conv(&cx, &cw, Some(&cb), &[1, 2], &[1, 1], &[(1, 1), (0, 2)], 2).expect("conv must build");
        let Op::GetTuple(ops::GetTuple { src, index: 0 }) = cv.op() else { panic!("expected GetTuple") };
        let Op::Function(ops::Function { info, .. }) = src.op() else { panic!("expected Function") };
        let conv_op = info.semantic_as::<ConvOp>().expect("expected ConvOp marker");
        assert_eq!(conv_op.strides(), &[1, 2]);
        assert_eq!(conv_op.dilations(), &[1, 1]);
        assert_eq!(conv_op.padding(), &[1, 1, 0, 2]);
        assert_eq!(conv_op.groups(), 2);
        assert!(conv_op.has_bias());

        let q = make_input(0, &[1, 4, 16, 32], DType::Float16);
        let k = make_input(1, &[1, 4, 16, 32], DType::Float16);
        let v = make_input(2, &[1, 4, 16, 32], DType::Float16);
        let sd = sdpa(&q, &k, &v, None, Some(0.25), true).expect("sdpa must build");
        let Op::GetTuple(ops::GetTuple { src, index: 0 }) = sd.op() else { panic!("expected GetTuple") };
        let Op::Function(ops::Function { info, .. }) = src.op() else { panic!("expected Function") };
        let sdpa_op = info.semantic_as::<SdpaOp>().expect("expected SdpaOp marker");
        assert!(sdpa_op.is_causal());
        assert!(!sdpa_op.has_attn_mask());
        assert_eq!(sdpa_op.scale(), Some(0.25));
    }
}
