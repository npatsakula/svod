use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use crate::allocator::{Allocator, CpuAllocator};
use crate::registry::{DeviceClass, DeviceRegistry, DeviceSpec, DeviceSpecExt};

#[test]
fn test_registry_cpu() {
    let allocator = crate::cpu().unwrap();
    assert_eq!(allocator.name(), "CPU");
}

#[test]
fn test_max_buffers_cpu() {
    let spec = DeviceSpec::cpu();
    assert_eq!(spec.max_buffers(), None, "CPU should have no buffer limit");
}

#[test]
fn test_max_buffers_cuda() {
    let spec = DeviceSpec::cuda(0);
    assert_eq!(spec.max_buffers(), Some(128));
}

#[test]
fn test_max_buffers_metal() {
    let spec = DeviceSpec::metal(0);
    assert_eq!(spec.max_buffers(), Some(31), "Metal should have 31 buffer limit");
}

#[test]
fn test_max_buffers_webgpu() {
    let spec = DeviceSpec::webgpu();
    assert_eq!(spec.max_buffers(), Some(8), "WebGPU should have 8 buffer limit");
}

#[test]
fn device_spec_json_serde_round_trips_known_and_unknown_devices() {
    let specs = [
        (DeviceSpec::cpu(), "\"CPU\""),
        (DeviceSpec::cuda(0), "\"CUDA:0\""),
        (DeviceSpec::amd(2), "\"AMD:2\""),
        (DeviceSpec::metal(1), "\"Metal:1\""),
        (DeviceSpec::webgpu(), "\"WebGPU\""),
        (DeviceSpec::disk("Data/日本.bin"), "\"DISK:Data/日本.bin\""),
        (DeviceSpec::indexed("ANE", 0), "\"ANE:0\""),
        (DeviceSpec::indexed("ASCEND", 3), "\"ASCEND:3\""),
        (DeviceSpec::named("CUSTOM_NPU", "Core/A"), "\"CUSTOM_NPU:Core/A\""),
        (DeviceSpec::singleton("MY_ACCEL"), "\"MY_ACCEL\""),
    ];

    for (spec, expected_json) in specs {
        let json = serde_json::to_string(&spec).expect("serialize DeviceSpec");
        assert_eq!(json, expected_json, "canonical JSON for {spec}");
        let decoded: DeviceSpec = serde_json::from_str(&json).expect("deserialize DeviceSpec");
        assert_eq!(decoded, spec);
        assert_eq!(decoded.canonical(), spec.canonical());
    }

    assert!(serde_json::from_str::<DeviceSpec>("\"\"").is_err());
    assert!(serde_json::from_str::<DeviceSpec>("\":0\"").is_err());
    assert!(serde_json::from_str::<DeviceSpec>("\"ANE:\"").is_err());
}

#[test]
fn custom_device_class_registration_and_reregistration() {
    let reg = DeviceRegistry::new();
    let calls = Arc::new(AtomicUsize::new(0));
    let calls_ref = Arc::clone(&calls);

    reg.register_class(DeviceClass {
        name: "TESTNPU",
        aliases: &["TNPU"],
        max_buffers: Some(17),
        parse_instance: None,
        create_allocator: Arc::new(move |_| {
            calls_ref.fetch_add(1, Ordering::SeqCst);
            Ok(Arc::new(CpuAllocator))
        }),
        use_buffer_pool: false,
        has_kernel_backend: false,
        supported_storage_dtypes: None,
        preferred_compute_dtype: None,
    });

    assert_eq!(reg.parse_spec("testnpu").unwrap(), DeviceSpec::indexed("TESTNPU", 0));
    assert!(!reg.has_kernel_backend(&DeviceSpec::indexed("TESTNPU", 0)));
    assert_eq!(reg.parse_spec("TNPU:3").unwrap(), DeviceSpec::indexed("TESTNPU", 3));
    assert!(reg.parse_spec("TESTNPU:bad").is_err());
    assert_eq!(reg.max_buffers(&DeviceSpec::indexed("TESTNPU", 0)), Some(Some(17)));

    let a1 = reg.get_device("tnpu:1").unwrap();
    let a2 = reg.get(&DeviceSpec::indexed("TESTNPU", 1)).unwrap();
    assert!(Arc::ptr_eq(&a1, &a2));
    assert_eq!(calls.load(Ordering::SeqCst), 1);

    // Re-registering replaces factory and invalidates cached instances for this class.
    let calls2 = Arc::new(AtomicUsize::new(0));
    let calls2_ref = Arc::clone(&calls2);
    reg.register_class(DeviceClass {
        name: "TESTNPU",
        aliases: &["TNPU"],
        max_buffers: Some(24),
        parse_instance: None,
        create_allocator: Arc::new(move |_| {
            calls2_ref.fetch_add(1, Ordering::SeqCst);
            Ok(Arc::new(CpuAllocator))
        }),
        use_buffer_pool: true,
        has_kernel_backend: true,
        supported_storage_dtypes: None,
        preferred_compute_dtype: None,
    });

    let a3 = reg.get(&DeviceSpec::indexed("TESTNPU", 1)).unwrap();
    assert!(!Arc::ptr_eq(&a1, &a3));
    assert_eq!(calls2.load(Ordering::SeqCst), 1);
    assert_eq!(reg.max_buffers(&DeviceSpec::indexed("TESTNPU", 0)), Some(Some(24)));

    // Direct allocator registration overrides for a specific spec.
    let direct: Arc<dyn Allocator> = Arc::new(CpuAllocator);
    reg.register_allocator(DeviceSpec::indexed("TESTNPU", 9), Arc::clone(&direct));
    assert!(Arc::ptr_eq(&reg.get(&DeviceSpec::indexed("TESTNPU", 9)).unwrap(), &direct));
}

#[test]
fn global_device_class_hooks_into_dtype_max_buffers_and_env_parser() {
    crate::register_device_class(DeviceClass {
        name: "GLOBAL_TEST_NPU",
        aliases: &["GTNPU"],
        max_buffers: Some(19),
        parse_instance: None,
        create_allocator: Arc::new(|_| Ok(Arc::new(CpuAllocator))),
        use_buffer_pool: false,
        has_kernel_backend: true,
        supported_storage_dtypes: None,
        preferred_compute_dtype: None,
    });

    let parsed = DeviceSpec::parse("gtnpu:2").expect("global DeviceClass alias should parse");
    assert_eq!(parsed, DeviceSpec::indexed("GLOBAL_TEST_NPU", 2));
    assert_eq!(parsed.max_buffers(), Some(19));

    // `svod-dtype`'s env parser must also see classes registered via `svod-device`.
    let env_parsed = svod_dtype::default_device::parse_env_device("GLOBAL_TEST_NPU:4")
        .expect("SVOD_DEVICE parser must see globally registered DeviceClass");
    assert_eq!(env_parsed, DeviceSpec::indexed("GLOBAL_TEST_NPU", 4));
    assert!(svod_dtype::default_device::parse_env_device("UNREGISTERED_XYZ:0").is_err());
}

#[test]
fn allocator_factory_can_reentrantly_query_other_device() {
    let reg = Arc::new(DeviceRegistry::new());
    let reg_for_factory = Arc::clone(&reg);
    reg.register_class(DeviceClass {
        name: "REENTRANT_NPU",
        aliases: &[],
        max_buffers: None,
        parse_instance: None,
        create_allocator: Arc::new(move |_| {
            // Must not deadlock when initializing a companion device inside create_allocator.
            let _cpu = reg_for_factory.get(&DeviceSpec::cpu())?;
            Ok(Arc::new(CpuAllocator))
        }),
        use_buffer_pool: false,
        has_kernel_backend: true,
        supported_storage_dtypes: None,
        preferred_compute_dtype: None,
    });

    let alloc = reg.get(&DeviceSpec::indexed("REENTRANT_NPU", 0)).unwrap();
    assert_eq!(alloc.name(), "CPU");
}

#[test]
fn device_class_storage_and_compute_dtype_hooks_work_for_builtins_and_custom_classes() {
    use std::collections::HashSet;
    use svod_dtype::{DType, ScalarDType};

    let reg = DeviceRegistry::new();

    // Built-in storage dtypes match per-family hardware support.
    assert!(reg.supported_storage_dtypes(&DeviceSpec::cpu()).unwrap().contains(&ScalarDType::Float64));
    assert!(!reg.supported_storage_dtypes(&DeviceSpec::metal(0)).unwrap().contains(&ScalarDType::Float64));
    assert!(reg.supported_storage_dtypes(&DeviceSpec::metal(0)).unwrap().contains(&ScalarDType::Float32));
    assert!(!reg.supported_storage_dtypes(&DeviceSpec::webgpu()).unwrap().contains(&ScalarDType::Float16));
    assert_eq!(reg.preferred_compute_dtype(&DeviceSpec::cpu()), Some(DType::BFloat16));
    assert_eq!(reg.preferred_compute_dtype(&DeviceSpec::metal(0)), Some(DType::BFloat16));

    // Custom class hooks override both storage dtypes and preferred compute dtype.
    reg.register_class(DeviceClass {
        name: "CUSTOM_CAP",
        aliases: &[],
        max_buffers: Some(16),
        parse_instance: None,
        create_allocator: Arc::new(|_| Ok(Arc::new(CpuAllocator))),
        use_buffer_pool: false,
        has_kernel_backend: true,
        supported_storage_dtypes: Some(Arc::new(|_| HashSet::from([ScalarDType::Float16, ScalarDType::Float32]))),
        preferred_compute_dtype: Some(Arc::new(|_| DType::Float16)),
    });

    let custom = DeviceSpec::indexed("CUSTOM_CAP", 0);
    let dtypes = reg.supported_storage_dtypes(&custom).expect("custom storage dtypes");
    assert!(dtypes.contains(&ScalarDType::Float16));
    assert!(!dtypes.contains(&ScalarDType::Float64));
    assert_eq!(reg.preferred_compute_dtype(&custom), Some(DType::Float16));
}
