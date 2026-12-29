use std::process::ExitCode;

use svod_conformance::{BackendCapabilities, ConformanceTarget, DTypeSet, FeatureFlags, default_atol, default_rtol};
use svod_dtype::DeviceSpec;
use svod_tensor::PrepareConfig;

struct CudaTarget;

impl ConformanceTarget for CudaTarget {
    fn name(&self) -> &str {
        "cuda"
    }

    fn init(&self) -> Result<BackendCapabilities, String> {
        if !svod_device::cuda::has_devices() {
            return Err("no CUDA GPU detected on this host".to_string());
        }
        let arch = svod_device::registry::resolve_cuda_arch(0)
            .map_err(|e| format!("failed to resolve CUDA device 0 arch: {e}"))?;
        let mut dtypes = DTypeSet::CUDA_ALL;
        if arch.major < 8 {
            dtypes = dtypes.without(DTypeSet::BF16);
        }
        Ok(BackendCapabilities {
            device: DeviceSpec::cuda(0),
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

fn main() -> ExitCode {
    svod_conformance::run(CudaTarget)
}
