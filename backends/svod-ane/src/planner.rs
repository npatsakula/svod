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

pub(crate) type SemanticFunctionRef<'a> = (&'a str, &'a CallInfo, &'a SmallVec<[Arc<UOp>; 4]>);

fn norm_param_compatible(param_shape: &[usize], norm_shape: &[usize]) -> bool {
    let p_numel: usize = param_shape.iter().product();
    let n_numel: usize = norm_shape.iter().product();
    if p_numel == n_numel {
        return true;
    }
    if param_shape.len() > norm_shape.len() {
        return false;
    }
    let pad = norm_shape.len() - param_shape.len();
    param_shape.iter().enumerate().all(|(i, &p)| p == 1 || p == norm_shape[pad + i])
}

fn peel_to_static_leaf(mut node: &Arc<UOp>) -> &Arc<UOp> {
    loop {
        match node.op() {
            Op::Reshape(ops::Reshape { src, .. })
            | Op::Cast(ops::Cast { src, .. })
            | Op::Contiguous(ops::Contiguous { src, .. })
            | Op::Permute(ops::Permute { src, .. })
            | Op::Shrink(ops::Shrink { src, .. })
            | Op::Expand(ops::Expand { src, .. })
            | Op::Flip(ops::Flip { src, .. }) => node = src,
            _ => return node,
        }
    }
}

fn is_bakeable_conv_weight(node: &Arc<UOp>, bake_weights: bool, target: Option<svod_dtype::DeviceSpec>) -> bool {
    let mut cur = node;
    loop {
        if !is_ane_float_dtype(&cur.dtype()) {
            return false;
        }
        if let Some(shape) = static_shape(cur) {
            let Some(bytes) =
                shape.iter().try_fold(1usize, |acc, &d| acc.checked_mul(d)).and_then(|n| n.checked_mul(2))
            else {
                return false;
            };
            if bytes > crate::mil::MAX_FOLDED_WEIGHT_BYTES {
                return false;
            }
        }
        match cur.op() {
            Op::Reshape(ops::Reshape { src, .. }) => {
                if crate::mil::is_strided_slice(cur) {
                    return false;
                }
                cur = src;
            }
            Op::Shrink(ops::Shrink { src, offsets, sizes }) => {
                if !has_static_i32_shape_arg(offsets) || !has_static_i32_shape_arg(sizes) {
                    return false;
                }
                cur = src;
            }
            Op::Cast(ops::Cast { src, .. })
            | Op::Contiguous(ops::Contiguous { src, .. })
            | Op::Permute(ops::Permute { src, .. })
            | Op::Expand(ops::Expand { src, .. })
            | Op::Flip(ops::Flip { src, .. }) => cur = src,
            Op::Const(cv) => return !matches!(cv.0, ConstValue::Float(v) if v.is_nan()),
            Op::Buffer(..) => return bake_weights && target.is_none_or(|t| cur.device_spec() == Some(t)),
            Op::Param(ops::Param { arg, .. }) if arg.addrspace.is_some() => {
                return bake_weights && target.is_none_or(|t| cur.device_spec() == Some(t));
            }
            _ => return false,
        }
    }
}

/// Match a named `"svod.*"` semantic `Op::Function` wrapped in `Op::GetTuple(_, 0)`
/// that `svod-ane` lowers directly to native MIL `ios18` ops without inspecting
/// its decomposed fallback body.
pub(crate) fn as_supported_semantic_function(node: &Arc<UOp>) -> Option<SemanticFunctionRef<'_>> {
    as_supported_semantic_function_with_bake(node, true, None)
}

fn as_supported_semantic_function_with_bake(
    node: &Arc<UOp>,
    bake_weights: bool,
    target: Option<svod_dtype::DeviceSpec>,
) -> Option<SemanticFunctionRef<'_>> {
    let Op::GetTuple(ops::GetTuple { src, index: 0 }) = node.op() else {
        return None;
    };
    let Op::Function(ops::Function { args, info, .. }) = src.op() else {
        return None;
    };
    let name = info.name.as_deref()?;
    if !matches!(
        name,
        "svod.silu"
            | "svod.sigmoid"
            | "svod.tanh"
            | "svod.gelu"
            | "svod.softmax"
            | "svod.layernorm"
            | "svod.rmsnorm"
            | "svod.conv"
            | "svod.linear"
            | "svod.sdpa"
    ) {
        return None;
    }
    if !is_ane_float_dtype(&node.dtype()) {
        return None;
    }
    let out_shape = static_shape(node)?;
    if out_shape.is_empty() || !shape_within_ane_limits(&out_shape) {
        return None;
    }

    let mut arg_shapes: SmallVec<[Vec<usize>; 4]> = SmallVec::with_capacity(args.len());
    for arg in args {
        let s = static_shape(arg)?;
        if s.is_empty() || !shape_within_ane_limits(&s) {
            return None;
        }
        arg_shapes.push(s);
    }

    match name {
        "svod.silu" | "svod.sigmoid" | "svod.tanh" | "svod.gelu" => {
            if args.len() != 1 || !is_ane_float_dtype(&args[0].dtype()) {
                return None;
            }
        }
        "svod.softmax" => {
            if args.len() != 1 || !is_ane_float_dtype(&args[0].dtype()) {
                return None;
            }
            let axis = info.attr_int("axis")?;
            let rank = arg_shapes[0].len() as i64;
            let norm_axis = if axis < 0 { axis + rank } else { axis };
            if norm_axis < 0 || norm_axis >= rank {
                return None;
            }
        }
        "svod.layernorm" => {
            let has_weight = info.attr_bool("has_weight").unwrap_or(false);
            let has_bias = info.attr_bool("has_bias").unwrap_or(false);
            let expected = 1 + usize::from(has_weight) + usize::from(has_bias);
            if args.len() != expected || !args.iter().all(|a| is_ane_float_dtype(&a.dtype())) {
                return None;
            }
            let axis = info.attr_int("axis")?;
            let eps = info.attr_f64("eps").unwrap_or(1e-5);
            if !eps.is_finite() || eps < 0.0 {
                return None;
            }
            let rank = arg_shapes[0].len() as i64;
            let norm_axis = if axis < 0 { axis + rank } else { axis };
            if norm_axis < 0 || norm_axis >= rank {
                return None;
            }
            let norm_shape = &out_shape[norm_axis as usize..];
            if !arg_shapes[1..].iter().all(|s| norm_param_compatible(s, norm_shape)) {
                return None;
            }
        }
        "svod.rmsnorm" => {
            let has_weight = info.attr_bool("has_weight").unwrap_or(false);
            let expected = 1 + usize::from(has_weight);
            if args.len() != expected || !args.iter().all(|a| is_ane_float_dtype(&a.dtype())) {
                return None;
            }
            let axis = info.attr_int("axis")?;
            let eps = info.attr_f64("eps").unwrap_or(1e-5);
            if !eps.is_finite() || eps < 0.0 {
                return None;
            }
            let rank = arg_shapes[0].len() as i64;
            let norm_axis = if axis < 0 { axis + rank } else { axis };
            if norm_axis < 0 || norm_axis >= rank {
                return None;
            }
            let norm_shape = &out_shape[norm_axis as usize..];
            if !arg_shapes[1..].iter().all(|s| norm_param_compatible(s, norm_shape)) {
                return None;
            }
        }
        "svod.conv" => {
            let has_bias = info.attr_bool("has_bias").unwrap_or(false);
            let expected = 2 + usize::from(has_bias);
            if args.len() != expected || !args.iter().all(|a| is_ane_float_dtype(&a.dtype())) {
                return None;
            }
            let strides = info.attr_ints("strides")?;
            let dilations = info.attr_ints("dilations")?;
            let padding = info.attr_ints("padding")?;
            let groups = info.attr_int("groups")?;
            if !(strides.len() == 1 || strides.len() == 2)
                || dilations.len() != strides.len()
                || padding.len() != strides.len() * 2
                || groups < 1
                || strides.iter().any(|&s| s < 1)
                || dilations.iter().any(|&d| d < 1)
                || padding.iter().any(|&p| p < 0)
            {
                return None;
            }
            let expected_rank = strides.len() + 2;
            if arg_shapes[0].len() != expected_rank || arg_shapes[1].len() != expected_rank {
                return None;
            }
            // Apple H16C `ios18.conv` rejects huge DSP-scale kernels/strides
            // (e.g., 512-tap / stride-160 STFT convolutions). Keep neural conv
            // shapes (up to K=32, stride=16; covers Conformer K=31 & FSMN K=20).
            if strides.iter().any(|&s| s > ANE_MAX_CONV_STRIDE)
                || arg_shapes[1][2..].iter().any(|&k| k == 0 || k > ANE_MAX_CONV_KERNEL)
            {
                return None;
            }
            if has_bias && arg_shapes[2].iter().product::<usize>() != arg_shapes[1][0] {
                return None;
            }
            // If explicit MIL `concat` padding will be emitted for asymmetric/large
            // padding, verify padded spatial extents stay within ANE's per-dim limit.
            for i in 0..strides.len() {
                let p_lo = padding[2 * i] as usize;
                let p_hi = padding[2 * i + 1] as usize;
                let k = arg_shapes[1][2 + i];
                if (p_lo != p_hi || p_lo >= k || p_hi >= k || p_lo > 15 || p_hi > 15)
                    && arg_shapes[0][2 + i].saturating_add(p_lo).saturating_add(p_hi) > ANE_MAX_DIM
                {
                    return None;
                }
            }
            if !is_bakeable_conv_weight(&args[1], bake_weights, target) {
                return None;
            }
            // Avoid baking the same leaf buffer used as the activation input.
            let x_leaf = peel_to_static_leaf(&args[0]);
            let w_leaf = peel_to_static_leaf(&args[1]);
            if !matches!(w_leaf.op(), Op::Const(..)) && x_leaf.id == w_leaf.id {
                return None;
            }
        }
        "svod.linear" => {
            let has_bias = info.attr_bool("has_bias").unwrap_or(false);
            let expected = 2 + usize::from(has_bias);
            if args.len() != expected || !args.iter().all(|a| is_ane_float_dtype(&a.dtype())) {
                return None;
            }
            if arg_shapes[1].len() != 2 || arg_shapes[0].last() != arg_shapes[1].last() {
                return None;
            }
            if has_bias && arg_shapes[2].iter().product::<usize>() != arg_shapes[1][0] {
                return None;
            }
        }
        "svod.sdpa" => {
            let has_attn_mask = info.attr_bool("has_attn_mask").unwrap_or(false);
            let expected = 3 + usize::from(has_attn_mask);
            if args.len() != expected {
                return None;
            }
            if !args[..3].iter().all(|a| is_ane_float_dtype(&a.dtype())) {
                return None;
            }
            if has_attn_mask && (!is_ane_value_dtype(&args[3].dtype()) || arg_shapes[3].len() > 4) {
                return None;
            }
            let q_rank = arg_shapes[0].len();
            if !(q_rank == 3 || q_rank == 4) || arg_shapes[1].len() != q_rank || arg_shapes[2].len() != q_rank {
                return None;
            }
            let to_4d = |s: &[usize]| -> [usize; 4] {
                if s.len() == 3 { [1, s[0], s[1], s[2]] } else { [s[0], s[1], s[2], s[3]] }
            };
            let q4 = to_4d(&arg_shapes[0]);
            let k4 = to_4d(&arg_shapes[1]);
            let v4 = to_4d(&arg_shapes[2]);
            if (k4[0] != 1 && k4[0] != q4[0])
                || (v4[0] != 1 && v4[0] != q4[0])
                || k4[1] == 0
                || !q4[1].is_multiple_of(k4[1])
                || v4[1] != k4[1]
                || k4[2] != v4[2]
                || q4[3] != k4[3]
            {
                return None;
            }
        }
        _ => return None,
    }

    Some((name, info, args))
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

/// Conservative `ios18.conv` spatial kernel / stride ceiling accepted by Apple
/// `ANECompiler` (covers vision CNNs, FireRedVAD K=20, and Conformer K=31,
/// while cleanly declining DSP-scale STFT convs such as K=512, stride=160).
const ANE_MAX_CONV_KERNEL: usize = 32;
const ANE_MAX_CONV_STRIDE: i64 = 16;

/// MIL / ANE maximum tensor rank (`reshape`, `transpose`, `tile`, and compute
/// ops all require tensor rank <= 5).
const ANE_MAX_RANK: usize = 5;

/// Conservative external-input port budget per ANE subgraph so deep CNNs (e.g.
/// DenseNet-121 with 300+ BatchNorm parameters) never exceed Apple ANE's
/// hardware input-surface limit (~128–255 ports per `e5rt` request).
const ANE_MAX_SUBGRAPH_INPUTS: usize = 64;

fn shape_within_ane_limits(shape: &[usize]) -> bool {
    !shape.contains(&0) && shape.len() <= ANE_MAX_RANK && shape.iter().all(|&d| d <= ANE_MAX_DIM)
}

fn is_supported_compute(node: &Arc<UOp>, bake_weights: bool, target: svod_dtype::DeviceSpec) -> bool {
    if as_supported_semantic_function_with_bake(node, bake_weights, Some(target)).is_some() {
        return true;
    }
    let has_static_nonempty = static_shape(node).is_some_and(|s| !s.is_empty() && shape_within_ane_limits(&s));
    if !has_static_nonempty {
        return false;
    }
    match node.op() {
        Op::Binary(
            BinaryOp::Add | BinaryOp::Sub | BinaryOp::Mul | BinaryOp::Fdiv | BinaryOp::Max | BinaryOp::Pow,
            ..,
        ) if is_ane_float_dtype(&node.dtype()) => true,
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
            | UnaryOp::Square
            | UnaryOp::Erf
            | UnaryOp::Sin
            | UnaryOp::Cos
            | UnaryOp::Floor
            | UnaryOp::Ceil
            | UnaryOp::Round
            | UnaryOp::Trunc
            | UnaryOp::Sign,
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
        Op::Const(cv) => is_ane_value_dtype(&node.dtype()) && !matches!(cv.0, ConstValue::Float(v) if !v.is_finite()),
        Op::Cast(ops::Cast { src, .. }) => is_ane_value_dtype(&node.dtype()) && is_ane_value_dtype(&src.dtype()),
        Op::Reshape(ops::Reshape { src, .. }) => {
            is_ane_value_dtype(&node.dtype()) && valid_glue_shape(true, true) && is_ane_value_dtype(&src.dtype())
        }
        Op::Expand(ops::Expand { src, .. })
        | Op::Permute(ops::Permute { src, .. })
        | Op::Flip(ops::Flip { src, .. }) => {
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
/// arguments on movement ops and fallback bodies of `Op::Function` so `WeakInt`
/// metadata and high-rank im2col fallback bodies never enter the planner).
fn dataflow_sources(
    node: &Arc<UOp>,
    bake_weights: bool,
    target: Option<svod_dtype::DeviceSpec>,
) -> SmallVec<[Arc<UOp>; 4]> {
    if let Some((_, _, args)) = as_supported_semantic_function_with_bake(node, bake_weights, target) {
        return args.clone();
    }
    match node.op() {
        Op::Reshape(ops::Reshape { src, .. })
        | Op::Expand(ops::Expand { src, .. })
        | Op::Shrink(ops::Shrink { src, .. })
        | Op::Pad(ops::Pad { src, .. }) => smallvec![Arc::clone(src)],
        Op::Function(ops::Function { args, .. }) => args.clone(),
        _ => node.op().sources(),
    }
}

fn replace_dataflow_sources(
    node: &Arc<UOp>,
    new_data: Vec<Arc<UOp>>,
    bake_weights: bool,
    target: Option<svod_dtype::DeviceSpec>,
) -> Arc<UOp> {
    if as_supported_semantic_function_with_bake(node, bake_weights, target).is_some()
        && let Op::GetTuple(ops::GetTuple { src, index: 0 }) = node.op()
        && let Op::Function(ops::Function { body, info, .. }) = src.op()
    {
        let new_fn = body.function(SmallVec::from_vec(new_data), (**info).clone());
        return new_fn.try_gettuple(0).expect("Op::Function body is a Tuple with index 0").rorigin(node.origin());
    }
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
fn is_on_target_or_deviceless(node: &Arc<UOp>, target: svod_dtype::DeviceSpec) -> bool {
    node.device_spec().is_none_or(|d| d == target)
}

fn is_subgraph_boundary(
    node: &Arc<UOp>,
    target_device: svod_dtype::DeviceSpec,
    strided_slice_internal: &HashSet<u64>,
    bake_weights: bool,
) -> bool {
    if matches!(node.op(), Op::Const(..)) && is_supported_glue(node, strided_slice_internal) {
        return false;
    }
    if is_external_leaf(node) {
        return true;
    }
    if node.device_spec().is_some_and(|d| d != target_device) {
        return true;
    }
    if matches!(node.op(), Op::Contiguous(..)) {
        return false;
    }
    !(is_supported_compute(node, bake_weights, target_device) || is_supported_glue(node, strided_slice_internal))
}

/// Rough pre-rangeify FLOP estimate for cost-floor gating (`AnePlannerConfig::min_flops`).
fn estimate_subgraph_flops(
    root: &Arc<UOp>,
    target_device: svod_dtype::DeviceSpec,
    strided_slice_internal: &HashSet<u64>,
    bake_weights: bool,
) -> u64 {
    let mut flops = 0u64;
    let mut visited = HashSet::new();
    let mut stack = vec![Arc::clone(root)];
    while let Some(node) = stack.pop() {
        if !visited.insert(node.id) || is_subgraph_boundary(&node, target_device, strided_slice_internal, bake_weights)
        {
            continue;
        }
        let numel: u64 = static_shape(&node).map_or(1, |s| s.iter().map(|&d| d as u64).product());
        if let Some((name, _, args)) =
            as_supported_semantic_function_with_bake(&node, bake_weights, Some(target_device))
        {
            let op_flops = match name {
                "svod.linear" => {
                    let k = static_shape(&args[1]).and_then(|s| s.last().copied()).unwrap_or(1) as u64;
                    2u64.saturating_mul(numel).saturating_mul(k)
                }
                "svod.conv" => {
                    let k_prod: u64 =
                        static_shape(&args[1]).map(|s| s.iter().skip(1).map(|&d| d as u64).product()).unwrap_or(1);
                    2u64.saturating_mul(numel).saturating_mul(k_prod)
                }
                "svod.sdpa" => {
                    let q_s = static_shape(&args[0]).unwrap_or_default();
                    let k_s = static_shape(&args[1]).unwrap_or_default();
                    let v_s = static_shape(&args[2]).unwrap_or_default();
                    if q_s.len() >= 2 && k_s.len() >= 2 && v_s.len() >= 2 {
                        let batch: u64 = q_s[..q_s.len() - 2].iter().map(|&d| d as u64).product();
                        let q_len = q_s[q_s.len() - 2] as u64;
                        let d = q_s[q_s.len() - 1] as u64;
                        let k_len = k_s[k_s.len() - 2] as u64;
                        let dv = v_s[v_s.len() - 1] as u64;
                        2u64.saturating_mul(batch)
                            .saturating_mul(q_len)
                            .saturating_mul(k_len)
                            .saturating_mul(d.saturating_add(dv))
                    } else {
                        numel.saturating_mul(4)
                    }
                }
                _ => numel.saturating_mul(4),
            };
            flops = flops.saturating_add(op_flops);
        } else {
            match node.op() {
                Op::Binary(..) | Op::Unary(..) | Op::Ternary(..) => flops = flops.saturating_add(numel),
                Op::Reduce(ops::Reduce { src, .. }) | Op::ReduceAxis(ops::ReduceAxis { src, .. }) => {
                    let src_numel: u64 = static_shape(src).map_or(numel, |s| s.iter().map(|&d| d as u64).product());
                    flops = flops.saturating_add(src_numel);
                }
                _ => {}
            }
        }
        for child in dataflow_sources(&node, bake_weights, Some(target_device)) {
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
    supported_function_ids: HashSet<u64>,
    memo: HashMap<UOpKey, Lowered>,
    opaque_seq: usize,
    changed: bool,
}

impl<'a> Partitioner<'a> {
    fn new(sink: &Arc<UOp>, ctx: &'a GraphPlanContext, config: &'a AnePlannerConfig, metrics: &'a AneMetrics) -> Self {
        let mut force_boundary = HashSet::new();
        let mut strided_slice_internal = HashSet::new();
        let mut supported_function_ids = HashSet::new();
        let nodes = sink.toposort_call_aware(false);
        for node in &nodes {
            if let Some(ids) = crate::mil::strided_slice_internal_ids(node) {
                strided_slice_internal.extend(ids);
            }
            if node.device_spec() == Some(ctx.device)
                && as_supported_semantic_function_with_bake(node, config.bake_weights, Some(ctx.device)).is_some()
                && let Op::GetTuple(ops::GetTuple { src, .. }) = node.op()
            {
                supported_function_ids.insert(src.id);
            }
        }
        let mut has_unsupported_consumer: HashSet<u64> = HashSet::new();
        let mut sink_root_ids: HashSet<u64> = HashSet::new();
        let mut consumer_count: HashMap<u64, usize> = HashMap::new();

        if let Op::Sink(ops::Sink { sources, .. }) = sink.op() {
            for src in sources {
                let mut inner = src;
                while let Op::Contiguous(ops::Contiguous { src: next, .. }) = inner.op() {
                    inner = next;
                }
                sink_root_ids.insert(inner.id);
            }
        }

        for node in &nodes {
            if matches!(node.op(), Op::Sink(..) | Op::Contiguous(..)) || supported_function_ids.contains(&node.id) {
                continue;
            }
            let supported = is_on_target_or_deviceless(node, ctx.device)
                && (is_supported_compute(node, config.bake_weights, ctx.device)
                    || is_supported_glue(node, &strided_slice_internal));
            for child in dataflow_sources(node, config.bake_weights, Some(ctx.device)) {
                *consumer_count.entry(child.id).or_insert(0) += 1;
                if !supported && child.device_spec() == Some(ctx.device) {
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
                if node.device_spec() != Some(ctx.device)
                    || !is_supported_compute(node, config.bake_weights, ctx.device)
                {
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

        // Precompute leaf UOp IDs that will be baked into `weights.bin` when
        // `config.bake_weights` is enabled so only actual runtime input ports
        // count toward `ANE_MAX_SUBGRAPH_INPUTS`.
        let mut bakeable_weight_ids: HashSet<u64> = HashSet::new();
        if config.bake_weights {
            let mut structural_weight_ids: HashSet<u64> = HashSet::new();
            let mut dynamic_leaf_ids: HashSet<u64> = HashSet::new();
            let mut visited = HashSet::with_capacity(nodes.len());
            let mut stack: Vec<Arc<UOp>> = match sink.op() {
                Op::Sink(ops::Sink { sources, .. }) => sources.iter().cloned().collect(),
                _ => vec![Arc::clone(sink)],
            };
            while let Some(n) = stack.pop() {
                if !visited.insert(n.id) {
                    continue;
                }
                if matches!(n.op(), Op::Buffer(..) | Op::Param(..))
                    && is_ane_float_dtype(&n.dtype())
                    && ctx.is_immutable_buffer(n.id)
                {
                    bakeable_weight_ids.insert(n.id);
                }
                if let Some((name, _, args)) =
                    as_supported_semantic_function_with_bake(&n, config.bake_weights, Some(ctx.device))
                    && matches!(name, "svod.linear" | "svod.conv" | "svod.layernorm" | "svod.rmsnorm")
                {
                    let act_leaf_id = peel_to_static_leaf(&args[0]).id;
                    for arg in args.iter().skip(1) {
                        let leaf = peel_to_static_leaf(arg);
                        if matches!(leaf.op(), Op::Buffer(..) | Op::Param(..))
                            && is_ane_float_dtype(&leaf.dtype())
                            && leaf.id != act_leaf_id
                        {
                            structural_weight_ids.insert(leaf.id);
                        }
                    }
                    // Only traverse `args[0]` as dynamic activation so weight/bias
                    // leaves aren't miscounted as dynamic uses.
                    stack.push(Arc::clone(&args[0]));
                    continue;
                }
                if matches!(n.op(), Op::Buffer(..) | Op::Param(..)) {
                    dynamic_leaf_ids.insert(n.id);
                }
                for child in dataflow_sources(&n, config.bake_weights, Some(ctx.device)) {
                    stack.push(child);
                }
            }
            for id in structural_weight_ids {
                if !dynamic_leaf_ids.contains(&id) {
                    bakeable_weight_ids.insert(id);
                }
            }
        }

        // Enforce Apple ANE's per-program runtime input-port budget by
        // propagating per-node runtime-input sets bottom-up along the DAG so
        // baked weights don't trigger unnecessary splits while deep models with
        // hundreds of non-baked external parameters (e.g. DenseNet-121
        // BatchNorm tensors) split cleanly without cutting inside fused chains.
        {
            let merge_sorted_ids = |dst: &mut Vec<u64>, src: &[u64]| {
                if src.is_empty() {
                    return;
                }
                dst.extend_from_slice(src);
                dst.sort_unstable();
                dst.dedup();
            };
            let insert_sorted_id = |dst: &mut Vec<u64>, id: u64| {
                if let Err(pos) = dst.binary_search(&id) {
                    dst.insert(pos, id);
                }
            };
            let mut node_rt_inputs: HashMap<u64, Vec<u64>> = HashMap::with_capacity(nodes.len());
            for node in &nodes {
                if matches!(node.op(), Op::Sink(..)) || supported_function_ids.contains(&node.id) {
                    continue;
                }
                if let Op::Contiguous(ops::Contiguous { src, .. }) = node.op() {
                    if force_boundary.contains(&node.id) {
                        node_rt_inputs.insert(node.id, Vec::new());
                    } else if let Some(prev) = node_rt_inputs.get(&src.id).cloned() {
                        node_rt_inputs.insert(node.id, prev);
                    }
                    continue;
                }
                if !is_on_target_or_deviceless(node, ctx.device) {
                    continue;
                }
                let is_comp = is_supported_compute(node, config.bake_weights, ctx.device);
                let is_gl = is_supported_glue(node, &strided_slice_internal);
                if !is_comp && !is_gl {
                    continue;
                }
                let mut cur_inputs: Vec<u64> = Vec::new();
                let semantic_weight_op =
                    as_supported_semantic_function_with_bake(node, config.bake_weights, Some(ctx.device)).is_some_and(
                        |(name, _, _)| matches!(name, "svod.linear" | "svod.conv" | "svod.layernorm" | "svod.rmsnorm"),
                    );
                for (child_idx, child) in
                    dataflow_sources(node, config.bake_weights, Some(ctx.device)).into_iter().enumerate()
                {
                    if semantic_weight_op
                        && child_idx > 0
                        && bakeable_weight_ids.contains(&peel_to_static_leaf(&child).id)
                    {
                        continue;
                    }
                    if matches!(child.op(), Op::Const(..)) {
                        continue;
                    }
                    let mut unwrapped = &child;
                    while let Op::Contiguous(ops::Contiguous { src, .. }) = unwrapped.op() {
                        if force_boundary.contains(&unwrapped.id) {
                            break;
                        }
                        unwrapped = src;
                    }
                    if is_subgraph_boundary(unwrapped, ctx.device, &strided_slice_internal, config.bake_weights)
                        || force_boundary.contains(&unwrapped.id)
                    {
                        if !bakeable_weight_ids.contains(&unwrapped.id) {
                            insert_sorted_id(&mut cur_inputs, unwrapped.id);
                        }
                    } else if let Some(child_inputs) = node_rt_inputs.get(&unwrapped.id) {
                        merge_sorted_ids(&mut cur_inputs, child_inputs);
                    }
                }
                if force_boundary.contains(&node.id) {
                    node_rt_inputs.insert(node.id, Vec::new());
                    continue;
                }
                let inside_fused_chain = matches!(
                    node.op(),
                    Op::Binary(BinaryOp::Mul, ..)
                        | Op::Unary(UnaryOp::Exp | UnaryOp::Rsqrt, ..)
                        | Op::Reduce(..)
                        | Op::ReduceAxis(..)
                ) || (matches!(node.op(), Op::Binary(BinaryOp::Add, ..))
                    && dataflow_sources(node, config.bake_weights, Some(ctx.device))
                        .iter()
                        .any(|c| matches!(c.op(), Op::Shrink(..))));
                if is_comp
                    && node.device_spec() == Some(ctx.device)
                    && cur_inputs.len() >= ANE_MAX_SUBGRAPH_INPUTS
                    && is_ane_float_dtype(&node.dtype())
                    && !inside_fused_chain
                    && static_shape(node).is_some_and(|s| !s.is_empty() && shape_within_ane_limits(&s))
                {
                    force_boundary.insert(node.id);
                    node_rt_inputs.insert(node.id, Vec::new());
                } else {
                    node_rt_inputs.insert(node.id, cur_inputs);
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
            if matches!(node.op(), Op::Sink(..)) || supported_function_ids.contains(&node.id) {
                continue;
            }
            let cur_region = if force_boundary.contains(&node.id) {
                Some(Region::One(node.id))
            } else if matches!(node.op(), Op::Contiguous(..)) {
                node_region.get(&node.id).copied()
            } else {
                let supported = is_on_target_or_deviceless(node, ctx.device)
                    && (is_supported_compute(node, config.bake_weights, ctx.device)
                        || is_supported_glue(node, &strided_slice_internal));
                if !supported {
                    Some(Region::One(node.id))
                } else {
                    let reg = node_region.get(&node.id).copied();
                    if reg == Some(Region::Multiple)
                        && node.device_spec() == Some(ctx.device)
                        && is_supported_compute(node, config.bake_weights, ctx.device)
                        && is_ane_float_dtype(&node.dtype())
                    {
                        force_boundary.insert(node.id);
                        Some(Region::One(node.id))
                    } else {
                        reg
                    }
                }
            };
            if let Some(reg) = cur_region {
                for child in dataflow_sources(node, config.bake_weights, Some(ctx.device)) {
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
            supported_function_ids,
            memo: HashMap::new(),
            opaque_seq: 0,
            changed: false,
        }
    }

    /// Iteratively lower `root` and all its reachable dependencies in topological
    /// order (zero recursion — safe on arbitrarily deep graphs like ResNet-50 /
    /// DenseNet-121 even on small worker thread stacks).
    fn lower(&mut self, root: &Arc<UOp>) -> Lowered {
        let root_key = UOpKey(Arc::clone(root));
        if let Some(existing) = self.memo.get(&root_key) {
            return existing.clone();
        }
        let nodes = root.toposort_call_aware(false);
        for node in &nodes {
            if self.supported_function_ids.contains(&node.id) {
                continue;
            }
            let key = UOpKey(Arc::clone(node));
            if self.memo.contains_key(&key) {
                continue;
            }
            let lowered = self.lower_one(node);
            self.memo.insert(key, lowered);
        }
        self.memo.get(&root_key).cloned().unwrap_or_else(|| Lowered { node: Arc::clone(root), pending_claim: false })
    }

    fn lower_one(&mut self, node: &Arc<UOp>) -> Lowered {
        let child_lowered = |memo: &HashMap<UOpKey, Lowered>, src: &Arc<UOp>| -> Lowered {
            memo.get(&UOpKey(Arc::clone(src)))
                .cloned()
                .unwrap_or_else(|| Lowered { node: Arc::clone(src), pending_claim: false })
        };

        match node.op() {
            Op::Contiguous(ops::Contiguous { src, .. }) => {
                let inner = child_lowered(&self.memo, src);
                let rebuilt =
                    if Arc::ptr_eq(&inner.node, src) { Arc::clone(node) } else { node.with_sources(vec![inner.node]) };
                if inner.pending_claim {
                    if self.force_boundary.contains(&node.id) {
                        self.try_claim_or_leave(&rebuilt)
                    } else {
                        Lowered { node: rebuilt, pending_claim: true }
                    }
                } else {
                    Lowered { node: rebuilt, pending_claim: false }
                }
            }
            _ if is_external_leaf(node) || !is_on_target_or_deviceless(node, self.ctx.device) => {
                Lowered { node: Arc::clone(node), pending_claim: false }
            }
            _ if is_supported_compute(node, self.config.bake_weights, self.ctx.device)
                || is_supported_glue(node, &self.strided_slice_internal) =>
            {
                let old_sources = dataflow_sources(node, self.config.bake_weights, Some(self.ctx.device));
                let mut new_sources = Vec::with_capacity(old_sources.len());
                let mut any_pending_child = false;
                let mut sources_changed = false;

                for src in &old_sources {
                    let child = child_lowered(&self.memo, src);
                    if child.pending_claim {
                        any_pending_child = true;
                    }
                    if !Arc::ptr_eq(&child.node, src) {
                        sources_changed = true;
                    }
                    new_sources.push(child.node);
                }

                let rebuilt = if sources_changed {
                    replace_dataflow_sources(node, new_sources, self.config.bake_weights, Some(self.ctx.device))
                } else {
                    Arc::clone(node)
                };
                if rebuilt.id != node.id && self.strided_slice_internal.contains(&node.id) {
                    self.strided_slice_internal.insert(rebuilt.id);
                }
                let has_compute = (rebuilt.device_spec() == Some(self.ctx.device)
                    && is_supported_compute(&rebuilt, self.config.bake_weights, self.ctx.device))
                    || any_pending_child;

                if has_compute && self.force_boundary.contains(&node.id) && is_ane_float_dtype(&rebuilt.dtype()) {
                    self.try_claim_or_leave(&rebuilt)
                } else {
                    Lowered { node: rebuilt, pending_claim: has_compute }
                }
            }
            Op::Function(ops::Function { body, args, info }) => {
                // Unclaimed `Op::Function`: lower actual arguments without
                // recursing into the formal parameter `body`.
                let mut new_args = SmallVec::<[Arc<UOp>; 4]>::with_capacity(args.len());
                let mut args_changed = false;
                for arg in args {
                    let child = child_lowered(&self.memo, arg);
                    let ready =
                        if child.pending_claim { self.try_claim_or_leave(&child.node).node } else { child.node };
                    if !Arc::ptr_eq(&ready, arg) {
                        args_changed = true;
                    }
                    new_args.push(ready);
                }
                let rebuilt = if args_changed {
                    body.function(new_args, (**info).clone()).rorigin(node.origin())
                } else {
                    Arc::clone(node)
                };
                Lowered { node: rebuilt, pending_claim: false }
            }
            _ => {
                // Unclaimed op on `ANE:0`: materialize any pending supported
                // children into `OpaqueGraph`s, then leave this op untouched so
                // Svod's core scheduler routes it to `companion_device`.
                if node.device_spec() == Some(self.ctx.device) {
                    self.metrics.companion_fallbacks.fetch_add(1, Ordering::Relaxed);
                }
                let old_sources = node.op().sources();
                let mut new_sources = Vec::with_capacity(old_sources.len());
                let mut sources_changed = false;
                for src in &old_sources {
                    let child = child_lowered(&self.memo, src);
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
        }
    }

    /// Claim `root` as an `Op::Call(Op::OpaqueGraph)` on `ANE` if it is a float
    /// compute subgraph meeting `config.min_flops` with at least one runtime
    /// input; otherwise leave it unclaimed for core's companion routing.
    fn try_claim_or_leave(&mut self, root: &Arc<UOp>) -> Lowered {
        if !is_ane_float_dtype(&root.dtype()) {
            self.metrics.companion_fallbacks.fetch_add(1, Ordering::Relaxed);
            return Lowered { node: Arc::clone(root), pending_claim: false };
        }
        let est_flops =
            estimate_subgraph_flops(root, self.ctx.device, &self.strided_slice_internal, self.config.bake_weights);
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

        // Iteratively rewrite `root` into an `OpaqueGraph` subgraph with
        // `Op::Param` placeholders at every external boundary (zero recursion).
        let bake_weights = self.config.bake_weights;
        let mut stack: Vec<(Arc<UOp>, bool)> = vec![(Arc::clone(root), false)];
        while let Some((node, expanded)) = stack.pop() {
            let key = UOpKey(Arc::clone(&node));
            if rebuilt_sub.contains_key(&key) {
                continue;
            }
            if is_subgraph_boundary(&node, target_device, &self.strided_slice_internal, bake_weights) {
                // Deviceless pure-constant nodes (`Const`, `Expand(Const)`, etc.)
                // cannot become runtime `Op::Call` buffer arguments.
                if matches!(node.op(), Op::Const(..)) || node.device_spec().is_none() {
                    return None;
                }
                let boundary_shape_ok = static_shape(&node).is_some_and(|s| {
                    !s.is_empty()
                        && !s.contains(&0)
                        && ((is_external_leaf(&node) && s.len() == 1) || shape_within_ane_limits(&s))
                });
                if !is_ane_value_dtype(&node.dtype()) || !boundary_shape_ok {
                    return None;
                }
                let slot = if let Some(&slot) = leaf_to_slot.get(&key) {
                    slot
                } else {
                    let slot = call_args.len();
                    call_args.push(Arc::clone(&node));
                    leaf_to_slot.insert(key.clone(), slot);
                    slot
                };
                let ph = UOp::placeholder_like(&node, slot, AddrSpace::Global).ok()?;
                rebuilt_sub.insert(key, ph);
                continue;
            }
            if !expanded {
                stack.push((Arc::clone(&node), true));
                if let Op::Contiguous(ops::Contiguous { src, .. }) = node.op() {
                    if !rebuilt_sub.contains_key(&UOpKey(Arc::clone(src))) {
                        stack.push((Arc::clone(src), false));
                    }
                } else {
                    for s in dataflow_sources(&node, bake_weights, Some(target_device)).into_iter().rev() {
                        if !rebuilt_sub.contains_key(&UOpKey(Arc::clone(&s))) {
                            stack.push((s, false));
                        }
                    }
                }
            } else {
                let out = if let Op::Contiguous(ops::Contiguous { src, .. }) = node.op() {
                    Arc::clone(rebuilt_sub.get(&UOpKey(Arc::clone(src)))?)
                } else {
                    let old_sources = dataflow_sources(&node, bake_weights, Some(target_device));
                    if old_sources.is_empty() {
                        Arc::clone(&node)
                    } else {
                        let mut new_sources = Vec::with_capacity(old_sources.len());
                        for s in &old_sources {
                            new_sources.push(Arc::clone(rebuilt_sub.get(&UOpKey(Arc::clone(s)))?));
                        }
                        replace_dataflow_sources(&node, new_sources, bake_weights, Some(target_device))
                    }
                };
                rebuilt_sub.insert(key, out);
            }
        }

        let subgraph = Arc::clone(rebuilt_sub.get(&UOpKey(Arc::clone(root)))?).without_origins();

        // Classify external slots into runtime `input_slots` vs baked
        // `weight_slots`.
        // 1. Honor explicit `Buffer::mark_immutable()` via `ctx.is_immutable_buffer`.
        // 2. Identify structural weight/bias slots from named `Op::Function` ops
        //    (`svod.linear`, `svod.conv`, `svod.layernorm`, `svod.rmsnorm`) and
        //    unrolled tap-conv patterns — never if that same slot is also
        //    consumed as a dynamic activation anywhere else in the subgraph.
        // 3. Never auto-bake raw 2-input `matmul` RHS or arbitrary sliced
        //    dynamic inputs unless explicitly marked immutable.
        let static_float_slots: HashSet<usize> = call_args
            .iter()
            .enumerate()
            .skip(1)
            .filter_map(|(slot, arg)| {
                (matches!(arg.op(), Op::Buffer(..) | Op::Param(..)) && is_ane_float_dtype(&arg.dtype())).then_some(slot)
            })
            .collect();

        let explicit_immutable_slots: HashSet<usize> = call_args
            .iter()
            .enumerate()
            .skip(1)
            .filter_map(|(slot, arg)| {
                (static_float_slots.contains(&slot) && self.ctx.is_immutable_buffer(arg.id)).then_some(slot)
            })
            .collect();

        fn peel_to_param_slot(mut node: &Arc<UOp>) -> Option<usize> {
            loop {
                match node.op() {
                    Op::Param(ops::Param { arg, .. }) if arg.addrspace.is_some() => return Some(arg.slot),
                    Op::Reshape(ops::Reshape { src, .. })
                    | Op::Cast(ops::Cast { src, .. })
                    | Op::Contiguous(ops::Contiguous { src, .. })
                    | Op::Permute(ops::Permute { src, .. })
                    | Op::Shrink(ops::Shrink { src, .. })
                    | Op::Expand(ops::Expand { src, .. })
                    | Op::Flip(ops::Flip { src, .. }) => node = src,
                    _ => return None,
                }
            }
        }

        let mut structural_weight_slots: HashSet<usize> = HashSet::new();
        let mut dynamic_activation_slots: HashSet<usize> = HashSet::new();
        {
            let mut visited = HashSet::new();
            let mut stack = vec![Arc::clone(&subgraph)];
            while let Some(n) = stack.pop() {
                if !visited.insert(n.id) {
                    continue;
                }
                if let Some((name, _, args)) =
                    as_supported_semantic_function_with_bake(&n, self.config.bake_weights, None)
                    && matches!(name, "svod.linear" | "svod.conv" | "svod.layernorm" | "svod.rmsnorm")
                {
                    let act_slot = peel_to_param_slot(&args[0]);
                    for arg in args.iter().skip(1) {
                        if let Some(slot) = peel_to_param_slot(arg)
                            && static_float_slots.contains(&slot)
                            && act_slot != Some(slot)
                        {
                            structural_weight_slots.insert(slot);
                        }
                    }
                    // Only traverse `args[0]` as a dynamic activation so weight/bias
                    // subtrees aren't miscounted as dynamic activation uses.
                    stack.push(Arc::clone(&args[0]));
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
                    stack.push(x_input);
                    continue;
                }
                if let Op::Param(ops::Param { arg, .. }) = n.op()
                    && arg.addrspace.is_some()
                {
                    dynamic_activation_slots.insert(arg.slot);
                }
                for child in dataflow_sources(&n, self.config.bake_weights, None) {
                    stack.push(child);
                }
            }
        }
        structural_weight_slots.retain(|slot| !dynamic_activation_slots.contains(slot));

        let mut input_slots = Vec::new();
        let mut weight_slots = Vec::new();
        for (slot, _) in call_args.iter().enumerate().skip(1) {
            if !self.config.bake_weights || !static_float_slots.contains(&slot) {
                input_slots.push(slot);
                continue;
            }
            if explicit_immutable_slots.contains(&slot) || structural_weight_slots.contains(&slot) {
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
        let mut origin_node = root;
        while let Op::Contiguous(ops::Contiguous { src, .. }) = origin_node.op() {
            origin_node = src;
        }
        let origin = origin_node.origin().or_else(|| root.origin());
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

        let has_target_compute = sink.toposort_call_aware(false).iter().any(|n| {
            n.device_spec() == Some(ctx.device) && is_supported_compute(n, self.config.bake_weights, ctx.device)
        });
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
