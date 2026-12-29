use svod_conformance::{BackendCapabilities, ConformanceTarget, DTypeSet, FeatureFlags, default_atol, default_rtol};
use svod_dtype::DeviceSpec;
use svod_tensor::PrepareConfig;

pub struct AmdTarget;

impl ConformanceTarget for AmdTarget {
    fn name(&self) -> &str {
        "amd"
    }

    fn init(&self) -> Result<BackendCapabilities, String> {
        svod_cpu::register();
        svod_amd::register();
        if !svod_amd::has_devices() {
            return Err("no AMD GPU detected on this host (/dev/kfd unavailable)".to_string());
        }
        let device = DeviceSpec::amd(0);
        let _arch = svod_amd::resolve_amd_arch_from_topology(0)
            .map_err(|e| format!("failed to resolve supported AMD GPU arch for device 0: {e}"))?;
        let dtypes = DTypeSet::from_registry(&device).unwrap_or(DTypeSet::AMD_ALL);
        Ok(BackendCapabilities {
            device,
            prepare_config: PrepareConfig::from_env(),
            reference_config: None,
            dtypes,
            features: FeatureFlags::KERNEL_BACKEND_ALL,
            atol: default_atol,
            rtol: default_rtol,
            unsupported_cases: &[],
        })
    }
}
