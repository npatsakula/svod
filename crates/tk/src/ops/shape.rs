//! Which path an op takes, as pure functions of the operands' dims at
//! capacity, per-axis bound variables ([`Extent::vars`]) and scaled
//! [`LiveDim`]s, the dtypes and the target.

use std::sync::Arc;

use svod_dtype::{DType, ScalarDType};
use svod_ir::{ConstValue, Op, SInt, ops};
use svod_tensor::Tensor;

use super::config::{self, Planner};
use crate::ir::Var;
use crate::kernels::LiveDim;
use crate::kernels::attention::FaCfg;
use crate::kernels::conv::{ConvCfg, ConvGeom};
use crate::kernels::gemm::{Epilogue, GemmCfg};
use crate::kernels::nearest::{Floors, MAX_CANDIDATES, Metric, NearestCfg};
use crate::kernels::rows::NormCfg;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Plan<C> {
    /// The tile configs, ranked by the model: untuned, the first that
    /// compiles without spilling runs; tuned, the shortlist is drawn from the front.
    Kernel(Arc<[C]>),
    Graph(Fallback),
}

/// Why the graph op runs instead of a kernel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fallback {
    /// No tk target for the device.
    Target,
    /// f32 (precision policy) or another type without a kernel on the target.
    Dtype,
    /// A symbolic dim the kernel does not support (unbounded, compound, or on an axis it requires concrete).
    Symbolic,
    /// A shape the kernel does not cover (head dim, row width, reduction dim).
    Shape,
    /// No tile config fits the target.
    Config,
}

/// An operand's dims at capacity and which axes are bound to unpinned runtime
/// variables (`min < max`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Extent {
    pub dims: Vec<usize>,
    /// True at axis `i` when axis `i` is bound to an unpinned runtime variable.
    pub vars: Vec<bool>,
}

impl Extent {
    /// Static dims with no runtime variables.
    pub fn static_dims(dims: impl Into<Vec<usize>>) -> Self {
        let dims = dims.into();
        let vars = vec![false; dims.len()];
        Self { dims, vars }
    }

    /// Whether dim 0 is bound to an unpinned runtime variable.
    pub fn leading_var(&self) -> bool {
        self.vars.first().copied().unwrap_or(false)
    }

    /// Whether axis `axis` is bound to an unpinned runtime variable.
    pub fn has_var_at(&self, axis: usize) -> bool {
        self.vars.get(axis).copied().unwrap_or(false)
    }

    /// Whether any axis past dim 0 is bound to an unpinned runtime variable.
    pub fn has_non_leading_var(&self) -> bool {
        self.vars.iter().skip(1).any(|&v| v)
    }

    /// Whether any axis is bound to an unpinned runtime variable.
    pub fn any_var(&self) -> bool {
        self.vars.iter().any(|&v| v)
    }
}

/// `shape`'s dims at capacity and which axes are bound to unpinned runtime
/// variables (`min < max`); `None` when any symbolic dim is not a bounded
/// variable (e.g. a compound expression or an unbounded var).
pub fn extent(shape: &[SInt]) -> Option<Extent> {
    let mut dims = Vec::with_capacity(shape.len());
    let mut vars = Vec::with_capacity(shape.len());
    for d in shape {
        match d {
            SInt::Const(v) => {
                dims.push(*v);
                vars.push(false);
            }
            SInt::Symbolic(_) => {
                let ld = bound_live_dim(d)?;
                dims.push(ld.try_capacity()?);
                vars.push(!ld.var.pinned());
            }
            SInt::Infer => return None,
        }
    }
    Some(Extent { dims, vars })
}

fn is_lossless_int_cast(src: &DType, dst: &DType) -> bool {
    let (Some(s), Some(d)) = (src.scalar(), dst.scalar()) else {
        return false;
    };
    if !s.is_int() || !d.is_int() {
        return false;
    }
    if s == d {
        return true;
    }
    match (s, d) {
        (ScalarDType::WeakInt, _) | (_, ScalarDType::WeakInt) => false,
        (ScalarDType::Index, _) | (_, ScalarDType::Index) => false,
        _ if s.is_signed() && d.is_signed() => s.bytes() < d.bytes(),
        _ if s.is_unsigned() && d.is_unsigned() => s.bytes() < d.bytes(),
        _ if s.is_unsigned() && d.is_signed() => s.bytes() < d.bytes(),
        _ => false,
    }
}

fn const_pos_usize(mut u: &Arc<svod_ir::UOp>) -> Option<usize> {
    while let Op::Cast(ops::Cast { src, .. }) = u.op() {
        if !is_lossless_int_cast(&src.dtype(), &u.dtype()) {
            return None;
        }
        u = src;
    }
    match u.op() {
        Op::Const(c) => match c.0 {
            ConstValue::Int(v) if v > 0 => Some(v as usize),
            ConstValue::UInt(v) if v > 0 => usize::try_from(v).ok(),
            _ => None,
        },
        _ => None,
    }
}

/// The runtime variable and positive constant scale bound to `dim`
/// (`scale * var`, unwrapping `Bind`, lossless `Cast`, and nested positive
/// constant `Mul` factors); `None` if `dim` is not of that form or its `vmax`
/// does not match `scale * var.max`.
pub fn bound_live_dim(dim: &SInt) -> Option<LiveDim> {
    let SInt::Symbolic(root) = dim else { return None };
    let mut scale = 1usize;
    let mut cur = root;
    loop {
        match cur.op() {
            Op::Bind(ops::Bind { var, .. }) => {
                cur = var;
            }
            Op::Cast(ops::Cast { src, .. }) if is_lossless_int_cast(&src.dtype(), &cur.dtype()) => {
                cur = src;
            }
            Op::Binary(svod_ir::BinaryOp::Mul, lhs, rhs) => {
                let factored = if let Some(k) = const_pos_usize(lhs) {
                    Some((k, rhs))
                } else {
                    const_pos_usize(rhs).map(|k| (k, lhs))
                };
                let (k, next) = factored?;
                scale = scale.checked_mul(k)?;
                cur = next;
            }
            _ => break,
        }
    }
    let int = |v: &ConstValue| match *v {
        ConstValue::Int(v) => Some(v),
        ConstValue::UInt(v) => i64::try_from(v).ok(),
        _ => None,
    };
    let var = match cur.op() {
        Op::DefineVar(ops::DefineVar { name, min_val, max_val }) => {
            Var { name: name.clone(), min: *min_val, max: *max_val }
        }
        Op::Param(ops::Param { arg, .. }) => {
            let (min, max) = arg.vmin_vmax.as_ref()?;
            Var { name: arg.name.clone()?, min: int(&min.0)?, max: int(&max.0)? }
        }
        _ => return None,
    };
    if var.min < 0 || var.max < 0 || var.min > var.max {
        return None;
    }
    let scale = std::num::NonZeroUsize::new(scale)?;
    let ld = LiveDim { var, scale };
    let cap = ld.try_capacity()?;
    (dim.vmax() == Some(cap)).then_some(ld)
}

/// The unpinned scaled runtime dimension bound to `dim`, if any.
pub fn live_dim(dim: &SInt) -> Option<LiveDim> {
    bound_live_dim(dim).filter(|ld| !ld.var.pinned())
}

/// The unpinned runtime variable bound to `dim`, if any.
pub fn live_var(dim: &SInt) -> Option<Var> {
    bound_var(dim).filter(|v| !v.pinned())
}

/// The variable bound to `dim`, as a kernel binds it at launch: `None` for
/// a constant or another expression. Unwraps a single `Bind` (unlike
/// [`bound_live_dim`], which also unwraps lossless `Cast` and positive constant
/// `Mul`).
pub fn bound_var(dim: &SInt) -> Option<Var> {
    let SInt::Symbolic(dim) = dim else { return None };
    let var = match dim.op() {
        Op::Bind(ops::Bind { var, .. }) => var,
        _ => dim,
    };
    let int = |v: &ConstValue| match *v {
        ConstValue::Int(v) => Some(v),
        ConstValue::UInt(v) => i64::try_from(v).ok(),
        _ => None,
    };
    match var.op() {
        Op::DefineVar(ops::DefineVar { name, min_val, max_val }) => {
            Some(Var { name: name.clone(), min: *min_val, max: *max_val })
        }
        Op::Param(ops::Param { arg, .. }) => {
            let (min, max) = arg.vmin_vmax.as_ref()?;
            Some(Var { name: arg.name.clone()?, min: int(&min.0)?, max: int(&max.0)? })
        }
        _ => None,
    }
}

pub(crate) fn shape_of(t: &Tensor) -> svod_tensor::error::Result<Vec<SInt>> {
    Ok(t.shape()?.to_vec())
}

/// The planner when its target runs the nearest family and every operand
/// shares a float type it has a matrix core for.
fn gate<'a>(planner: Option<&'a Planner>, dtypes: &[DType]) -> Result<&'a Planner, Fallback> {
    let planner = planner
        .filter(|p| p.device.target.supports_nearest() && config::has_kernels(&p.device.target))
        .ok_or(Fallback::Target)?;
    let first = dtypes[0].scalar().ok_or(Fallback::Dtype)?;
    let typed = planner.device.target.supports_mma_dtype(first) && dtypes.iter().all(|d| d.scalar() == Some(first));
    typed.then_some(planner).ok_or(Fallback::Dtype)
}

/// Gate for matrix-core ops ([`linear`], [`conv2d`], [`attention`]): admits
/// every dtype the target supports via [`Target::supports_mma_dtype`].
fn gate_mma<'a>(planner: Option<&'a Planner>, dtypes: &[DType]) -> Result<&'a Planner, Fallback> {
    let planner = planner.filter(|p| config::has_kernels(&p.device.target)).ok_or(Fallback::Target)?;
    let first = dtypes[0].scalar().ok_or(Fallback::Dtype)?;
    let typed = planner.device.target.supports_mma_dtype(first) && dtypes.iter().all(|d| d.scalar() == Some(first));
    typed.then_some(planner).ok_or(Fallback::Dtype)
}

/// Gate for row-wise ops ([`norm`], [`heads`]): admits every dtype the target
/// supports via [`Target::supports_row_dtype`].
fn gate_row<'a>(planner: Option<&'a Planner>, dtypes: &[DType]) -> Result<&'a Planner, Fallback> {
    let planner = planner.filter(|p| config::has_kernels(&p.device.target)).ok_or(Fallback::Target)?;
    let first = dtypes[0].scalar().ok_or(Fallback::Dtype)?;
    let typed = planner.device.target.supports_row_dtype(first) && dtypes.iter().all(|d| d.scalar() == Some(first));
    typed.then_some(planner).ok_or(Fallback::Dtype)
}

/// Partition `[lead..., last]` into `(batches, rows, last, live_row_axis)` for
/// the per-batch row-wise op (`norm`); `linear` flattens the batches into
/// the rows instead ([`flat_partition`]).
///
/// - The last (reduced) axis must be concrete.
/// - No unpinned vars: `(1, prod(lead), last, None)`.
/// - Leading var only (dim 0): `(lead[0], prod(lead[1..]), last, None)`.
/// - Single unpinned var at `seq_axis` in `1..lead.len()`, with all trailing
///   axes `lead[seq_axis + 1..]` concrete and (if `seq_axis > 1`) dim 0 also
///   concrete. Outer dims walk grid z (`batches = prod(lead[..seq_axis])`),
///   `inner = prod(lead[seq_axis + 1..])`, and `rows = lead[seq_axis] * inner`
///   with `Some((seq_axis, inner))`.
pub(crate) type RowPartition = (usize, usize, usize, Option<(usize, usize)>);

pub(crate) fn row_partition(x: &Extent) -> Result<RowPartition, Fallback> {
    let n = x.dims.len();
    if n == 0 {
        return Err(Fallback::Shape);
    }
    if x.has_var_at(n - 1) {
        return Err(Fallback::Symbolic);
    }
    let last = x.dims[n - 1];
    let lead = &x.dims[..n - 1];
    let lead_vars = &x.vars[..n - 1];
    if !lead_vars.iter().any(|&v| v) {
        let rows = lead.iter().try_fold(1usize, |a, &b| a.checked_mul(b)).ok_or(Fallback::Shape)?;
        return Ok((1, rows, last, None));
    }
    if lead_vars[0] && !lead_vars[1..].iter().any(|&v| v) {
        let rows = lead[1..].iter().try_fold(1usize, |a, &b| a.checked_mul(b)).ok_or(Fallback::Shape)?;
        return Ok((lead[0], rows, last, None));
    }
    let mut non_lead = (1..lead.len()).filter(|&i| lead_vars[i]);
    let seq_axis = non_lead.next().ok_or(Fallback::Symbolic)?;
    if non_lead.next().is_some() || (seq_axis > 1 && lead_vars[0]) {
        return Err(Fallback::Symbolic);
    }
    let batches = lead[..seq_axis].iter().try_fold(1usize, |a, &b| a.checked_mul(b)).ok_or(Fallback::Shape)?;
    let inner = lead[seq_axis + 1..].iter().try_fold(1usize, |a, &b| a.checked_mul(b)).ok_or(Fallback::Shape)?;
    let rows = lead[seq_axis].checked_mul(inner).ok_or(Fallback::Shape)?;
    Ok((batches, rows, last, Some((seq_axis, inner))))
}

/// The varying axes of a [`flat_partition`]: which of `x`'s lead dims the
/// launch binds, and the rows a batch takes at capacity.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct FlatAxis {
    /// Dim 0 is bound to an unpinned runtime variable.
    pub batch_var: bool,
    /// Dim 0 (with the static dims before a sequence axis) at capacity.
    pub batch_capacity: usize,
    /// The symbolic sequence axis among the lead dims, `None` when only dim 0
    /// varies. A rank-2 `[l, last]` makes dim 0 its sequence axis, under a
    /// single static batch.
    pub seq_axis: Option<usize>,
    /// The static rows a sequence row spans: `prod(lead[seq_axis + 1..])`,
    /// 1 without a sequence axis.
    pub inner: usize,
    /// A batch's rows at capacity: `lead[seq_axis] · inner`, or
    /// `prod(lead[1..])` without a sequence axis.
    pub cap_per_batch: usize,
}

/// `x [lead..., last]` as the rows of one GEMM whose tiles pack rows across
/// the batches: `(rows_total, last, flat)`, `rows_total` the lead dims at
/// capacity and the third the varying axes, `None` when no lead dim is bound.
/// Every batch's rows sit in `[batch, cap_per_batch]` order, so a batch's
/// padding (its rows past its live ones) lies before the next batch's.
///
/// - The last (reduced) axis must be concrete, as must every axis but dim 0
///   and one sequence axis; the sequence axis stands directly after dim 0
///   under a bound batch, as in [`row_partition`].
/// - `[l, last]`: dim 0 the sequence axis, a single static batch.
/// - `[b, L..., last]`: dim 0 the batch, `cap_per_batch` the static `L...`.
/// - `[B, l, ..., last]` / `[b, l, ..., last]`: the sequence axis's rows
///   under `B` static batches (`B` the dims before it) or `b` bound ones.
pub(crate) type FlatPartition = (usize, usize, Option<FlatAxis>);

pub(crate) fn flat_partition(x: &Extent) -> Result<FlatPartition, Fallback> {
    let n = x.dims.len();
    if n == 0 {
        return Err(Fallback::Shape);
    }
    if x.has_var_at(n - 1) {
        return Err(Fallback::Symbolic);
    }
    let last = x.dims[n - 1];
    let lead = &x.dims[..n - 1];
    let lead_vars = &x.vars[..n - 1];
    let prod = |dims: &[usize]| dims.iter().try_fold(1usize, |a, &b| a.checked_mul(b)).ok_or(Fallback::Shape);
    let mut non_lead = (1..lead.len()).filter(|&i| lead_vars[i]);
    let seq_axis = non_lead.next();
    if seq_axis.is_some_and(|ax| ax > 1 && lead_vars[0]) || non_lead.next().is_some() {
        return Err(Fallback::Symbolic);
    }
    let batch_var = lead_vars.first().copied().unwrap_or(false);
    let flat = match (seq_axis, batch_var) {
        (None, false) => return Ok((prod(lead)?, last, None)),
        (Some(ax), batch_var) => {
            let inner = prod(&lead[ax + 1..])?;
            let cap_per_batch = lead[ax].checked_mul(inner).ok_or(Fallback::Shape)?;
            FlatAxis { batch_var, batch_capacity: prod(&lead[..ax])?, seq_axis: Some(ax), inner, cap_per_batch }
        }
        (None, true) if lead.len() == 1 => {
            FlatAxis { batch_var: false, batch_capacity: 1, seq_axis: Some(0), inner: 1, cap_per_batch: lead[0] }
        }
        (None, true) => FlatAxis {
            batch_var: true,
            batch_capacity: lead[0],
            seq_axis: None,
            inner: 1,
            cap_per_batch: prod(&lead[1..])?,
        },
    };
    let rows_total = flat.batch_capacity.checked_mul(flat.cap_per_batch).ok_or(Fallback::Shape)?;
    Ok((rows_total, last, Some(flat)))
}

fn plan<C>(f: impl FnOnce() -> Result<Arc<[C]>, Fallback>) -> Plan<C> {
    f().map_or_else(Plan::Graph, Plan::Kernel)
}

fn candidates<C>(list: Arc<[C]>, none: Fallback) -> Result<Arc<[C]>, Fallback> {
    if list.is_empty() { Err(none) } else { Ok(list) }
}

/// `x [lead..., k] · w [n·halves, k]ᵀ` under `epilogue` (its halves the
/// weight's); `dtypes` are those of every operand. The lead dims are the
/// rows of a single batch ([`flat_partition`]), bound ones at capacity.
pub fn linear(
    planner: Option<&Planner>,
    dtypes: &[DType],
    x: Option<&Extent>,
    n: usize,
    epilogue: &Epilogue,
) -> Plan<GemmCfg> {
    plan(|| {
        let (planner, x) = (gate_mma(planner, dtypes)?, x.ok_or(Fallback::Symbolic)?);
        let (rows, k, _) = flat_partition(x)?;
        // Columns are stored in vector runs: a run never straddles `n`.
        if !n.is_multiple_of(8) || rows == 0 {
            return Err(Fallback::Shape);
        }
        candidates(planner.gemm_ranked(1, rows, n, k, epilogue), Fallback::Config)
    })
}

/// The input channels a convolution's kernel reduces over come in runs of
/// this many; [`super::conv2d`] pads others with zeros.
pub const CONV_CIN: usize = 16;

/// `x [b, h, w, cin]` ⊛ `geom`'s weight; `dtypes` are those of `x`, `w` and
/// the bias, `out` the output type and `residual` the residual's. A static
/// batch folds into the GEMM rows, a bound one walks grid z; the ranking
/// prices `epilogue`.
#[allow(clippy::too_many_arguments)]
pub fn conv2d(
    planner: Option<&Planner>,
    dtypes: &[DType],
    out: DType,
    residual: Option<DType>,
    x: Option<&Extent>,
    geom: &ConvGeom,
    groups: usize,
    epilogue: &Epilogue,
) -> Plan<ConvCfg> {
    plan(|| {
        let (planner, x) = (gate_mma(planner, dtypes)?, x.ok_or(Fallback::Symbolic)?);
        if x.has_non_leading_var() {
            return Err(Fallback::Symbolic);
        }
        let wide = out == DType::Float32;
        if !(out == dtypes[0] || wide) || residual.is_some_and(|r| r != out) {
            return Err(Fallback::Dtype);
        }
        let [ho, wo] = geom.out_hw();
        let pixels = ho * wo;
        // Columns are stored in vector runs: a run never straddles `cout`.
        if groups != 1 || !geom.cout.is_multiple_of(8) || pixels == 0 || x.dims[0] == 0 {
            return Err(Fallback::Shape);
        }
        if !geom.cin.is_multiple_of(CONV_CIN) {
            return Err(Fallback::Shape);
        }
        let (batches, m) = conv_grid(x, geom);
        candidates(planner.conv_ranked(batches, m, geom, epilogue), Fallback::Config)
    })
}

/// A convolution's grid batches and output pixels per batch: a static batch
/// folds into the GEMM rows, a bound one walks grid z.
pub fn conv_grid(x: &Extent, geom: &ConvGeom) -> (usize, usize) {
    let [ho, wo] = geom.out_hw();
    if x.leading_var() { (x.dims[0], ho * wo) } else { (1, x.dims[0] * ho * wo) }
}

/// `q [b, t, h, d]` against `k`/`v [b, tk, h_kv, d]`, `causal` under that mask,
/// `bias` with an additive bias.
pub fn attention(
    planner: Option<&Planner>,
    dtypes: &[DType],
    q: Option<&Extent>,
    k: Option<&Extent>,
    causal: bool,
    bias: bool,
) -> Plan<FaCfg> {
    plan(|| {
        let planner = gate_mma(planner, dtypes)?;
        let (q, k) = (q.ok_or(Fallback::Symbolic)?, k.ok_or(Fallback::Symbolic)?);
        if q.dims.len() != 4 || k.dims.len() != 4 {
            return Err(Fallback::Shape);
        }
        if q.has_var_at(2) || q.has_var_at(3) || k.has_var_at(2) || k.has_var_at(3) {
            return Err(Fallback::Symbolic);
        }
        if q.dims.contains(&0) || k.dims.contains(&0) {
            return Err(Fallback::Shape);
        }
        let [b, t, heads, d] = [q.dims[0], q.dims[1], q.dims[2], q.dims[3]];
        candidates(planner.attention_ranked(b * heads, t, k.dims[1], d, causal, bias), Fallback::Shape)
    })
}

/// `qkv [b, t, slots·d]` into heads of width `d`.
pub fn heads(planner: Option<&Planner>, dtypes: &[DType], x: Option<&Extent>, d: usize) -> Plan<NormCfg> {
    plan(|| {
        let planner = gate_row(planner, dtypes)?;
        let x = x.ok_or(Fallback::Symbolic)?;
        if x.dims.len() != 3 || x.dims.contains(&0) {
            return Err(Fallback::Shape);
        }
        if x.has_var_at(2) {
            return Err(Fallback::Symbolic);
        }
        candidates(config::heads_candidates_for(&planner.device.target, d).into(), Fallback::Shape)
    })
}

/// A norm over the last dim of `x`.
pub fn norm(planner: Option<&Planner>, dtypes: &[DType], x: Option<&Extent>) -> Plan<NormCfg> {
    plan(|| {
        let planner = gate_row(planner, dtypes)?;
        let x = x.ok_or(Fallback::Symbolic)?;
        let (batches, rows, d, _) = row_partition(x)?;
        if batches * rows * d == 0 || x.dims.contains(&0) {
            return Err(Fallback::Shape);
        }
        candidates(config::norm_candidates_for(&planner.device.target, d).into(), Fallback::Shape)
    })
}

/// `x [n, d]` against the candidates `c [m, d]`, each row's cheapest by
/// `metric` above `floors` (under `groups`); `dtypes` are those of `x` and
/// `c`: 16-bit floats, or 8-bit integers on a target with an 8-bit core
/// (rows scaled per row, [`crate::kernels::nearest::nearest`]). Any depth runs,
/// padded with zeros to the matrix core's ([`Planner::nearest_depth`]), and
/// rows bound to a variable, planned at its bound (as is a list's `k`); bound
/// candidates are not, nor are more than the f32 index holds.
#[allow(clippy::too_many_arguments)]
pub fn nearest(
    planner: Option<&Planner>,
    dtypes: &[DType],
    x: Option<&Extent>,
    c: Option<&Extent>,
    metric: Metric,
    floors: Floors,
    groups: bool,
    k: usize,
) -> Plan<NearestCfg> {
    plan(|| {
        let int8 = dtypes.iter().all(|d| d.scalar() == Some(ScalarDType::Int8));
        let planner = match int8 {
            true => planner
                .filter(|p| p.device.target.supports_nearest() && config::has_kernels(&p.device.target))
                .ok_or(Fallback::Target)?
                .device
                .target
                .geometry_of(ScalarDType::Int8)
                .and(planner)
                .ok_or(Fallback::Dtype)?,
            false => gate(planner, dtypes)?,
        };
        let dtype = dtypes[0].scalar().ok_or(Fallback::Dtype)?;
        let (x, c) = (x.ok_or(Fallback::Symbolic)?, c.ok_or(Fallback::Symbolic)?);
        if x.has_non_leading_var() || c.any_var() {
            return Err(Fallback::Symbolic);
        }
        let ([n, d], [m, _]) = (dims2(x)?, dims2(c)?);
        if n * m * d * k == 0 || m > MAX_CANDIDATES {
            return Err(Fallback::Shape);
        }
        let d = planner.nearest_depth(d, dtype).ok_or(Fallback::Target)?;
        let p = config::NearestProblem { n, m, d, dtype, metric, floors, groups, k };
        candidates(planner.nearest_ranked(p), Fallback::Config)
    })
}

fn dims2(x: &Extent) -> Result<[usize; 2], Fallback> {
    x.dims[..].try_into().map_err(|_| Fallback::Shape)
}
