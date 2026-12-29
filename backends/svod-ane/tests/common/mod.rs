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
                | FeatureFlags::COMPANION_FALLBACK,
            atol: ane_atol,
            rtol: ane_rtol,
            unsupported_cases: &[
                (
                    "matmul_conv::conv1d_depthwise_bias",
                    "svod-tensor conv1d currently lowers via rank-6 im2col exceeding ANE MIL rank-5 limit",
                ),
                (
                    "matmul_conv::conv2d_3x3_bias",
                    "svod-tensor conv2d currently lowers via rank-8 im2col exceeding ANE MIL rank-5 limit",
                ),
            ],
        })
    }
}
