use super::*;

use svod_runtime::CpuBackend;
use test_case::test_case;

/// `for_cpu_backend` resolves a CPU device per schedule item; the toolchain
/// probe behind it must run once per backend, i.e. resolves must be memoized.
#[test_case(CpuBackend::Clang; "clang")]
#[test_case(CpuBackend::Llvm; "llvm")]
fn resolve_device_is_memoized_per_backend(backend: CpuBackend) {
    let config = PrepareConfig::for_cpu_backend(backend);
    let registry = svod_device::registry::registry();

    let first = config.resolve_device(&DeviceSpec::cpu(), registry).expect("resolve");
    let second = config.resolve_device(&DeviceSpec::cpu(), registry).expect("resolve");
    assert!(Arc::ptr_eq(&first, &second), "repeated resolves must share one device");

    // A second config over the same backend sees the same process-wide device.
    let other = PrepareConfig::for_cpu_backend(backend).resolve_device(&DeviceSpec::cpu(), registry).expect("resolve");
    assert!(Arc::ptr_eq(&first, &other));
}

#[test]
fn resolve_device_separates_backends() {
    let registry = svod_device::registry::registry();
    let clang = PrepareConfig::for_cpu_backend(CpuBackend::Clang).resolve_device(&DeviceSpec::cpu(), registry).unwrap();
    let llvm = PrepareConfig::for_cpu_backend(CpuBackend::Llvm).resolve_device(&DeviceSpec::cpu(), registry).unwrap();
    assert!(!Arc::ptr_eq(&clang, &llvm));
    assert_ne!(
        clang.require_kernel().unwrap().compiler.cache_key(),
        llvm.require_kernel().unwrap().compiler.cache_key()
    );
}

#[test]
fn storage_dtype_support_follows_the_device_family() {
    use svod_dtype::{DeviceSpec, ScalarDType};
    for spec in [DeviceSpec::cpu(), DeviceSpec::amd(0), DeviceSpec::cuda(0)] {
        assert!(device_supports_storage_dtype(&spec, ScalarDType::Float64), "{spec:?}");
    }
    for spec in [DeviceSpec::metal(0), DeviceSpec::webgpu()] {
        assert!(!device_supports_storage_dtype(&spec, ScalarDType::Float64), "{spec:?}");
        assert!(device_supports_storage_dtype(&spec, ScalarDType::Float32), "{spec:?}");
    }
}

#[test]
fn public_device_resolver_overrides_device_resolution() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct CountingCpuResolver(Arc<AtomicUsize>);

    impl DeviceResolver for CountingCpuResolver {
        fn resolve(
            &self,
            _spec: &DeviceSpec,
            registry: &svod_device::registry::DeviceRegistry,
        ) -> crate::Result<Arc<svod_device::device::Device>> {
            self.0.fetch_add(1, Ordering::SeqCst);
            Ok(svod_runtime::cpu_device_with_backend(registry, CpuBackend::Llvm).expect("cpu llvm"))
        }
    }

    let calls = Arc::new(AtomicUsize::new(0));
    let config = PrepareConfig::default().with_resolver(Arc::new(CountingCpuResolver(Arc::clone(&calls))));
    let reg = svod_device::registry::registry();
    let dev = config.resolve_device(&DeviceSpec::indexed("CUSTOM_RESOLVER_DEV", 0), reg).expect("resolved");
    assert!(dev.device.is_cpu());
    assert_eq!(calls.load(Ordering::SeqCst), 1);
}
