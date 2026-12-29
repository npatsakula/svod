use svod_ane::{AneConfig, ane_device};
use svod_conformance::{BackendCapabilities, ConformanceTarget, DTypeSet, FeatureFlags};
use svod_dtype::DType;
use svod_tensor::PrepareConfig;

pub struct AneTarget;

fn ane_atol(_dtype: &DType) -> f32 {
    // ANE executes all MIL math in native fp16; allow fp16 accumulation tolerance.
    5e-2
}

fn ane_rtol(_dtype: &DType) -> f32 {
    2e-2
}

/// Official ONNX `node/` cases that intrinsically require IEEE-754 fp32 range
/// or exact integer-valued transcendental precision beyond Apple ANE's native
/// fp16 arithmetic (`max = 65504.0`, 10-bit mantissa).
const ANE_UNSUPPORTED_ONNX_CASES: &[(&str, &str)] = &[
    (
        "onnx::node::test_softmax_large_number",
        "ANE native fp16 ULP=8 at 10000 collapses [10000..10003] to equal values",
    ),
    (
        "onnx::node::test_softmax_large_number_expanded",
        "ANE native fp16 ULP=8 at 10000 collapses [10000..10003] to equal values",
    ),
    (
        "onnx::node::test_softmax_large_number_expanded_ver18",
        "ANE native fp16 ULP=8 at 10000 collapses [10000..10003] to equal values",
    ),
    (
        "onnx::node::test_logsoftmax_large_number",
        "ANE native fp16 ULP=8 at 10000 collapses [10000..10003] to equal values",
    ),
    (
        "onnx::node::test_logsoftmax_large_number_expanded",
        "ANE native fp16 ULP=8 at 10000 collapses [10000..10003] to equal values",
    ),
    (
        "onnx::node::test_logsoftmax_large_number_expanded_ver18",
        "ANE native fp16 ULP=8 at 10000 collapses [10000..10003] to equal values",
    ),
    ("onnx::node::test_pow_types_int32_float32", "ANE native fp16 pow(3, 6) = 728.5 truncates to int 728 != 729"),
    ("onnx::node::test_pow_types_int64_float32", "ANE native fp16 pow(3, 6) = 728.5 truncates to int 728 != 729"),
    (
        "onnx::node::test_gridsample_reflection_padding",
        "ANE native fp16 real_div(6, 6) = 6 * fp16(1/6) < 1.0 shifts floor(1) -> 0",
    ),
];

impl ConformanceTarget for AneTarget {
    fn name(&self) -> &str {
        "ane"
    }

    fn init(&self) -> Result<BackendCapabilities, String> {
        svod_cpu::register();
        if !svod_ane::has_devices() {
            return Err(svod_ane::ffi::runtime_unavailable_reason()
                .unwrap_or_else(|| "Apple Neural Engine runtime is unavailable on this host".into()));
        }
        let cache_dir = std::env::temp_dir().join("svod_ane_conformance_cache");
        let mut cfg = AneConfig::default().with_cache_dir(cache_dir);
        // Exercise ANE offload even on small conformance shapes.
        cfg.planner.min_flops = 1;
        svod_ane::register_with_config(cfg);

        let device = ane_device(0);
        Ok(BackendCapabilities {
            device,
            prepare_config: PrepareConfig::from_env(),
            reference_config: None,
            dtypes: DTypeSet::from_registry(&device).unwrap_or(DTypeSet::F16 | DTypeSet::F32 | DTypeSet::BOOL),
            features: FeatureFlags::PROFILING
                | FeatureFlags::REPLICATE
                | FeatureFlags::MUTATING_INPUTS
                | FeatureFlags::BAKED_WEIGHTS
                | FeatureFlags::COMPANION_FALLBACK,
            atol: ane_atol,
            rtol: ane_rtol,
            unsupported_cases: ANE_UNSUPPORTED_ONNX_CASES,
        })
    }
}
