use std::process::ExitCode;

use svod_conformance::{BackendCapabilities, ConformanceTarget, DTypeSet, FeatureFlags, default_atol, default_rtol};
use svod_dtype::DeviceSpec;
use svod_tensor::PrepareConfig;

struct MetalTarget;

impl ConformanceTarget for MetalTarget {
    fn name(&self) -> &str {
        "metal"
    }

    fn init(&self) -> Result<BackendCapabilities, String> {
        if !svod_device::metal::has_devices() {
            return Err("no Metal GPU detected on this host".to_string());
        }
        Ok(BackendCapabilities {
            device: DeviceSpec::metal(0),
            prepare_config: PrepareConfig::from_env(),
            reference_config: None,
            dtypes: DTypeSet::METAL_ALL,
            features: FeatureFlags::KERNEL_BACKEND_ALL,
            atol: default_atol,
            rtol: default_rtol,
            unsupported_cases: &[],
        })
    }
}

fn main() -> ExitCode {
    svod_conformance::run(MetalTarget)
}
