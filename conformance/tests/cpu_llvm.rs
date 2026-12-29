use std::process::ExitCode;

use svod_conformance::{BackendCapabilities, ConformanceTarget, DTypeSet, FeatureFlags, default_atol, default_rtol};
use svod_dtype::DeviceSpec;
use svod_runtime::CpuBackend;
use svod_tensor::PrepareConfig;

struct CpuLlvmTarget;

impl ConformanceTarget for CpuLlvmTarget {
    fn name(&self) -> &str {
        "cpu_llvm"
    }

    fn init(&self) -> Result<BackendCapabilities, String> {
        svod_runtime::cpu_device_with_backend(svod_device::registry::registry(), CpuBackend::Llvm)
            .map_err(|e| format!("failed to initialize CPU LLVM backend: {e}"))?;
        Ok(BackendCapabilities {
            device: DeviceSpec::cpu(),
            prepare_config: PrepareConfig::for_cpu_backend(CpuBackend::Llvm),
            reference_config: None,
            dtypes: DTypeSet::CPU_ALL,
            features: FeatureFlags::KERNEL_BACKEND_ALL,
            atol: default_atol,
            rtol: default_rtol,
            unsupported_cases: &[],
        }
        .with_reference_config(PrepareConfig::for_cpu_backend(CpuBackend::Clang)))
    }
}

fn main() -> ExitCode {
    svod_conformance::run(CpuLlvmTarget)
}
