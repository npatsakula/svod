use std::process::ExitCode;

use svod_conformance::{BackendCapabilities, ConformanceTarget, DTypeSet, FeatureFlags, default_atol, default_rtol};
use svod_dtype::DeviceSpec;
use svod_tensor::PrepareConfig;

struct AmdTarget;

impl ConformanceTarget for AmdTarget {
    fn name(&self) -> &str {
        "amd"
    }

    fn init(&self) -> Result<BackendCapabilities, String> {
        if !svod_device::amd::topology::has_devices() {
            return Err("no AMD GPU detected on this host (/dev/kfd unavailable)".to_string());
        }
        svod_device::registry::resolve_amd_arch_from_topology(0)
            .map_err(|e| format!("failed to resolve supported AMD GPU arch for device 0: {e}"))?;
        Ok(BackendCapabilities {
            device: DeviceSpec::amd(0),
            prepare_config: PrepareConfig::from_env(),
            reference_config: None,
            dtypes: DTypeSet::AMD_ALL,
            features: FeatureFlags::KERNEL_BACKEND_ALL,
            atol: default_atol,
            rtol: default_rtol,
            unsupported_cases: &[],
        })
    }
}

fn main() -> ExitCode {
    svod_conformance::run(AmdTarget)
}
