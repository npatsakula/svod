use svod_conformance::{BackendCapabilities, ConformanceTarget, DTypeSet, FeatureFlags, default_atol, default_rtol};
use svod_dtype::DeviceSpec;
use svod_tensor::PrepareConfig;

pub struct MetalTarget;

impl ConformanceTarget for MetalTarget {
    fn name(&self) -> &str {
        "metal"
    }

    fn init(&self) -> Result<BackendCapabilities, String> {
        svod_cpu::register();
        svod_metal::register();
        if !svod_metal::has_devices() {
            return Err("no Metal GPU detected on this host".to_string());
        }
        let device = DeviceSpec::metal(0);
        Ok(BackendCapabilities {
            device,
            prepare_config: PrepareConfig::from_env(),
            reference_config: None,
            dtypes: DTypeSet::from_registry(&device).unwrap_or(DTypeSet::METAL_ALL),
            features: FeatureFlags::KERNEL_BACKEND_ALL,
            atol: default_atol,
            rtol: default_rtol,
            unsupported_cases: &[],
        })
    }
}
