use svod_conformance::{BackendCapabilities, ConformanceTarget, DTypeSet, FeatureFlags, default_atol, default_rtol};
use svod_dtype::DeviceSpec;
use svod_tensor::PrepareConfig;

pub struct CudaTarget;

impl ConformanceTarget for CudaTarget {
    fn name(&self) -> &str {
        "cuda"
    }

    fn init(&self) -> Result<BackendCapabilities, String> {
        svod_cpu::register();
        svod_cuda::register();
        if !svod_cuda::has_devices() {
            return Err("no CUDA GPU detected on this host".to_string());
        }
        let device = DeviceSpec::cuda(0);
        let arch = svod_cuda::resolve_cuda_arch(0).map_err(|e| format!("failed to resolve CUDA device 0 arch: {e}"))?;
        let dtypes = DTypeSet::from_registry(&device).unwrap_or_else(|| {
            if arch.major < 8 { DTypeSet::CUDA_ALL.without(DTypeSet::BF16) } else { DTypeSet::CUDA_ALL }
        });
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
