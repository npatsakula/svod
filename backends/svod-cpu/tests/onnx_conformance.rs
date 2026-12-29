use std::process::ExitCode;

use svod_conformance::{BackendCapabilities, ConformanceTarget, DTypeSet, FeatureFlags, default_atol, default_rtol};
use svod_dtype::DeviceSpec;
use svod_tensor::PrepareConfig;

struct CpuTarget;

impl ConformanceTarget for CpuTarget {
    fn name(&self) -> &str {
        "cpu"
    }

    fn init(&self) -> Result<BackendCapabilities, String> {
        svod_cpu::register();
        let device = DeviceSpec::cpu();
        svod_runtime::DEVICE_FACTORIES
            .device(&device, svod_device::registry::registry())
            .map_err(|e| format!("failed to initialize CPU backend: {e}"))?;
        Ok(BackendCapabilities {
            device,
            prepare_config: PrepareConfig::from_env(),
            reference_config: None,
            dtypes: DTypeSet::from_registry(&device).unwrap_or(DTypeSet::CPU_ALL),
            features: FeatureFlags::KERNEL_BACKEND_ALL,
            atol: default_atol,
            rtol: default_rtol,
            unsupported_cases: &[],
        })
    }
}

fn main() -> ExitCode {
    svod_conformance::run_onnx(CpuTarget)
}
