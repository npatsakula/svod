use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use svod_device::registry::DeviceRegistry;
use svod_dtype::DeviceSpec;

use crate::device_registry::DeviceFactoryRegistry;
use crate::{CpuBackend, Error};

#[test]
fn registry_registers_custom_device_and_codegen_factories() {
    let alloc_reg = DeviceRegistry::new();
    let factories = DeviceFactoryRegistry::new();

    assert!(factories.has_factory("CPU"));
    assert!(!factories.has_factory("STUB_ACCEL"));

    // Unregistered device returns typed UnsupportedDevice error.
    let stub0 = DeviceSpec::indexed("STUB_ACCEL", 0);
    let err = factories.device(&stub0, &alloc_reg).err().expect("expected UnsupportedDevice");
    assert!(matches!(err, Error::UnsupportedDevice { ref device } if device == "STUB_ACCEL"), "{err:?}");

    let err = factories.codegen(&stub0, None, "key").err().expect("expected UnsupportedDevice");
    assert!(matches!(err, Error::UnsupportedDevice { ref device } if device == "STUB_ACCEL"), "{err:?}");

    // Registering a custom device factory makes it resolvable and cached per spec.
    let calls = Arc::new(AtomicUsize::new(0));
    let calls_ref = Arc::clone(&calls);
    factories.register_factory(
        "stub_accel",
        Arc::new(move |_spec, reg| {
            calls_ref.fetch_add(1, Ordering::SeqCst);
            crate::create_cpu_device_with_backend(reg, CpuBackend::Llvm)
        }),
    );
    assert!(factories.has_factory("STUB_ACCEL"));

    let d1 = factories.device(&stub0, &alloc_reg).expect("custom device resolves");
    let d2 = factories.device(&stub0, &alloc_reg).expect("cached custom device");
    assert!(Arc::ptr_eq(&d1, &d2));
    assert_eq!(calls.load(Ordering::SeqCst), 1);

    // Re-registering drops cached entries for that family.
    factories.register_factory(
        "STUB_ACCEL",
        Arc::new(|_spec, reg| crate::create_cpu_device_with_backend(reg, CpuBackend::Llvm)),
    );
    let d3 = factories.device(&stub0, &alloc_reg).expect("re-registered custom device");
    assert!(!Arc::ptr_eq(&d1, &d3));

    // Registering a custom codegen factory works through the same API and receives opaque target_arch.
    let seen_arch = Arc::new(parking_lot::Mutex::new(None::<String>));
    let seen_arch_ref = Arc::clone(&seen_arch);
    factories.register_codegen_factory(
        "stub_accel",
        Arc::new(move |_, arch, _| {
            *seen_arch_ref.lock() = arch.map(str::to_string);
            crate::create_cpu_codegen(CpuBackend::Llvm)
        }),
    );
    let (_ren, comp) = factories.codegen(&stub0, Some("stub_v3"), "ignored").expect("custom codegen resolves");
    assert!(!comp.cache_key().is_empty());
    assert_eq!(seen_arch.lock().as_deref(), Some("stub_v3"));
}

#[test]
fn object_cache_schema_stays_compatible_across_device_id_migration() {
    assert_eq!(
        crate::object_cache::OBJECT_CACHE_SCHEMA,
        1,
        "OBJECT_CACHE_SCHEMA must not be bumped by DeviceId migration"
    );
}
