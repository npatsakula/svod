//! Conformance test suites grouped by functional domain.

pub mod activations;
pub mod blocks;
pub mod elementwise;
pub mod matmul_conv;
pub mod plan;
pub mod reduce;
pub mod storage;

use svod_dtype::{DType, ScalarDType};
use svod_tensor::Tensor;

pub(crate) use crate::capabilities::{
    BackendCapabilities, decode_float_bytes, decode_realized_to_f32, encode_float_bytes,
};

/// Deterministic pseudo-random f32 sequence in `[lo, hi]` without RNG dependencies.
pub(crate) fn det_f32(len: usize, seed: u64, lo: f32, hi: f32) -> Vec<f32> {
    let mut state = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let u = ((state >> 33) as f32) / ((1u64 << 31) as f32); // [0, 1)
        out.push(lo + u * (hi - lo));
    }
    out
}

/// Resolve the backend's primary floating-point dtype or return an error.
pub(crate) fn primary_float(caps: &BackendCapabilities) -> Result<DType, String> {
    caps.primary_float_dtype()
        .ok_or_else(|| "backend does not advertise any primary float dtype (f32, f16, or bf16)".to_string())
}

/// Create a reshaped `f32` tensor on the active default device from deterministic values.
pub(crate) fn tensor_f32(shape: &[usize], seed: u64, lo: f32, hi: f32) -> Result<Tensor, String> {
    let numel: usize = shape.iter().product();
    let data = det_f32(numel, seed, lo, hi);
    Tensor::from_slice(data).try_reshape(shape.iter().copied()).map_err(|e| format!("try_reshape failed: {e}"))
}

/// Create a reshaped `f16` tensor on the active default device from deterministic values.
pub(crate) fn tensor_f16(shape: &[usize], seed: u64, lo: f32, hi: f32) -> Result<Tensor, String> {
    let numel: usize = shape.iter().product();
    let data = det_f32(numel, seed, lo, hi);
    let bytes = encode_float_bytes(&DType::Float16, &data)?;
    Tensor::from_raw_bytes(&bytes, shape, DType::Float16).map_err(|e| format!("from_raw_bytes f16 failed: {e}"))
}

/// Create a reshaped `bf16` tensor on the active default device from deterministic values.
pub(crate) fn tensor_bf16(shape: &[usize], seed: u64, lo: f32, hi: f32) -> Result<Tensor, String> {
    let numel: usize = shape.iter().product();
    let data = det_f32(numel, seed, lo, hi);
    let bytes = encode_float_bytes(&DType::BFloat16, &data)?;
    Tensor::from_raw_bytes(&bytes, shape, DType::BFloat16).map_err(|e| format!("from_raw_bytes bf16 failed: {e}"))
}

/// Create a reshaped floating-point tensor (`Float32`, `Float16`, or `BFloat16`)
/// on the active default device from deterministic values.
pub(crate) fn tensor_float(dtype: &DType, shape: &[usize], seed: u64, lo: f32, hi: f32) -> Result<Tensor, String> {
    match dtype.base() {
        ScalarDType::Float32 => tensor_f32(shape, seed, lo, hi),
        ScalarDType::Float16 => tensor_f16(shape, seed, lo, hi),
        ScalarDType::BFloat16 => tensor_bf16(shape, seed, lo, hi),
        other => Err(format!("tensor_float: unsupported float dtype {other:?}")),
    }
}

/// Create a reshaped floating-point tensor (`Float32`, `Float16`, or `BFloat16`)
/// on the active default device from explicit `f32` values.
pub(crate) fn tensor_float_from_slice(dtype: &DType, vals: &[f32], shape: &[usize]) -> Result<Tensor, String> {
    match dtype.base() {
        ScalarDType::Float32 => Tensor::from_slice(vals)
            .try_reshape(shape.iter().copied())
            .map_err(|e| format!("try_reshape f32 failed: {e}")),
        ScalarDType::Float16 | ScalarDType::BFloat16 => {
            let bytes = encode_float_bytes(dtype, vals)?;
            Tensor::from_raw_bytes(&bytes, shape, dtype.clone())
                .map_err(|e| format!("from_raw_bytes {dtype:?} failed: {e}"))
        }
        other => Err(format!("tensor_float_from_slice: unsupported float dtype {other:?}")),
    }
}

/// Compare a graph built by `build` on the target backend against the CPU reference
/// configured on `caps`.
///
/// For non-CPU targets, this also asserts that the prepared plan actually executes
/// at least one kernel or compiled graph on `caps.device`, preventing silent companion
/// CPU fallbacks from passing as accelerator execution.
pub(crate) fn check_against_cpu(
    caps: &BackendCapabilities,
    dtype: &DType,
    ctx: &str,
    build: impl Fn() -> Result<Tensor, String>,
) -> Result<(), String> {
    let actual_t = build()?;
    let owned = if actual_t.uop().has_buffer_identity() { actual_t } else { actual_t.contiguous() };
    let plan = owned.prepare_with(&caps.prepare_config).map_err(|e| format!("{ctx}: prepare_with failed: {e}"))?;

    if !caps.device.is_cpu() {
        let kernels = plan.prepared_kernels();
        let graphs = plan.prepared_graphs();
        let ran_on_target =
            kernels.iter().any(|k| k.device == caps.device) || graphs.iter().any(|g| g.device == caps.device);
        if !ran_on_target {
            return Err(format!(
                "{ctx}: expected at least one prepared kernel or graph to execute on {:?}, but 0 ops targeted {:?} (kernels={}, graphs={})",
                caps.device,
                caps.device,
                kernels.len(),
                graphs.len(),
            ));
        }
    }

    plan.execute().map_err(|e| format!("{ctx}: execute failed: {e}"))?;
    let actual = decode_realized_to_f32(&owned)?;

    let mut ref_err: Option<String> = None;
    let expected = caps.cpu_reference(|| match build() {
        Ok(t) => t,
        Err(e) => {
            ref_err = Some(e);
            Tensor::from_slice([0.0f32])
        }
    })?;
    if let Some(e) = ref_err {
        return Err(format!("{ctx}: cpu reference build failed: {e}"));
    }
    caps.assert_close_f32(dtype, &actual, &expected, ctx)
}
