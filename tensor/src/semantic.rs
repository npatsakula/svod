//! Named `Op::Function` wrapping for high-level tensor operators.
//!
//! Wraps high-level ops (`"svod.silu"`, `"svod.sigmoid"`, `"svod.tanh"`,
//! `"svod.gelu"`, `"svod.softmax"`, `"svod.layernorm"`, `"svod.rmsnorm"`,
//! `"svod.conv"`, `"svod.linear"`, `"svod.sdpa"`) in an `Op::Function` carrying
//! generic `CallInfo { name, attrs, .. }` metadata while preserving the exact
//! decomposed primitive UOp graph as the function body.
//!
//! - Pre-rangeify [`svod_device::GraphPlanner`] hooks inspect the named
//!   `Op::Function` directly and can claim it into an `Op::OpaqueGraph` for
//!   native accelerator lowering (e.g. ANE MIL, QNN HTP, RKNN).
//! - Any unclaimed `Op::Function` (on CPU/Metal/CUDA/AMD or declined by a
//!   planner) is inlined transparently by `resolve_calls` into the exact
//!   decomposed fallback graph.

use smallvec::SmallVec;
use svod_dtype::DType;
use svod_ir::{CallAttr, CallInfo, UOp};

use crate::{Result, Tensor};

/// Wrap a high-level operator in a named `Op::Function` with generic
/// [`CallAttr`] attributes whose body is built by `build_body` over formal
/// value parameters.
///
/// Falls back directly to `build_body(args)` when any argument has an unknown,
/// symbolic, or zero-sized shape, a weak/pointer/void dtype, an `Op::Multi`
/// layout, or a non-`None` buffer axis, ensuring zero regressions on dynamic,
/// scalar-symbolic, or multi-device graphs.
#[track_caller]
pub(crate) fn wrap_function(
    name: &'static str,
    attrs: SmallVec<[(String, CallAttr); 4]>,
    args: &[&Tensor],
    build_body: impl Fn(&[Tensor]) -> Result<Tensor>,
) -> Result<Tensor> {
    let fallback = || {
        let owned: SmallVec<[Tensor; 4]> = args.iter().map(|t| (*t).clone()).collect();
        build_body(&owned)
    };

    let mut formal_tensors: SmallVec<[Tensor; 4]> = SmallVec::with_capacity(args.len());
    let mut actual_uops: SmallVec<[std::sync::Arc<UOp>; 4]> = SmallVec::with_capacity(args.len());

    for (slot, arg) in args.iter().enumerate() {
        let uop = arg.uop();
        let dtype = uop.dtype();
        if dtype.is_weak() || matches!(dtype, DType::Ptr { .. }) || dtype == DType::Void {
            return fallback();
        }
        if uop.has_sharding() {
            return fallback();
        }
        let Ok(Some(shape)) = uop.shape() else {
            return fallback();
        };
        if !svod_ir::shape::is_static(shape) || shape.iter().any(|d| d.as_const() == Some(0)) {
            return fallback();
        }
        let formal_uop = UOp::function_param(slot, shape, dtype);
        formal_tensors.push(Tensor::from_lazy(formal_uop));
        actual_uops.push(uop);
    }

    let body_tensor = build_body(&formal_tensors)?;
    let info = CallInfo { name: Some(name.into()), attrs, ..CallInfo::default() };
    let Ok(func) = body_tensor.uop().try_function(actual_uops, info) else {
        return fallback();
    };
    let Ok(selected) = func.try_gettuple(0) else {
        return fallback();
    };
    Ok(Tensor::from_lazy(selected))
}
