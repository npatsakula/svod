use svod_device::registry::DeviceSpecExt;
use svod_dtype::{DType, DeviceSpec, ScalarDType};

use crate::{DEVICE_NAME, has_devices, register};

#[test]
fn register_is_idempotent_and_populates_device_class_and_aliases() {
    register();
    register();

    let class = svod_device::device_class(DEVICE_NAME).expect("AMD DeviceClass registered");
    assert_eq!(class.name, "AMD");
    assert_eq!(class.aliases, &["HIP"]);
    assert_eq!(class.max_buffers, Some(128));
    assert!(class.has_kernel_backend);

    assert_eq!(DeviceSpec::parse("amd").unwrap(), DeviceSpec::amd(0));
    assert_eq!(DeviceSpec::parse("AMD:1").unwrap(), DeviceSpec::amd(1));
    assert_eq!(DeviceSpec::parse("hip:2").unwrap(), DeviceSpec::amd(2));
    assert_eq!(DeviceSpec::amd(0).max_buffers(), Some(128));
    assert_eq!(DeviceSpec::amd(0).base_type(), "AMD");

    let dtypes = svod_device::supported_storage_dtypes(&DeviceSpec::amd(0)).expect("AMD storage dtypes");
    assert!(dtypes.contains(&ScalarDType::Float32));
    assert!(dtypes.contains(&ScalarDType::Float64));
    assert!(dtypes.contains(&ScalarDType::Float16));
    assert!(dtypes.contains(&ScalarDType::BFloat16));
    assert_eq!(svod_device::preferred_compute_dtype(&DeviceSpec::amd(0)), Some(DType::BFloat16));
}

/// Opening AMD must never panic: without a GPU, on an unsupported arch (e.g.
/// RDNA2/gfx1036), or without permissions it returns a typed error instead.
#[test]
fn amd_allocator_open_returns_a_clean_result_on_every_host() {
    register();
    use svod_device::Error;
    match svod_device::registry::registry().get(&DeviceSpec::amd(0)) {
        Ok(allocator) => {
            assert_eq!(allocator.name(), "AMD");
            assert!(has_devices());
        }
        Err(Error::DeviceUnavailable { .. } | Error::OutOfMemory { .. } | Error::Backend { backend: "AMD", .. }) => {}
        Err(other) => panic!("unexpected AMD open error: {other:?}"),
    }
}

/// The `AMD` runtime factory is registered iff a supported AMD GPU is present.
/// Does not open `/dev/kfd` or instantiate `AMD:0` inside unit tests.
#[test]
fn factory_registered_iff_device_present() {
    register();
    assert_eq!(svod_runtime::DEVICE_FACTORIES.has_factory(DEVICE_NAME), has_devices());
}

/// The AMD BEAM codegen factory needs the gfx target arch on the wire:
/// without it (or with an unknown arch) it refuses cleanly instead of guessing.
#[test]
fn codegen_factory_requires_valid_target_arch() {
    register();
    let Err(error) = svod_runtime::DEVICE_FACTORIES.codegen(&DeviceSpec::amd(0), None, "amd-clang:none") else {
        panic!("no arch on the wire")
    };
    assert!(error.to_string().contains("target architecture"), "{error}");

    let Err(error) = svod_runtime::DEVICE_FACTORIES.codegen(&DeviceSpec::amd(0), Some("not_an_arch"), "amd-clang:x")
    else {
        panic!("invalid arch must fail")
    };
    assert!(error.to_string().contains("unrecognized AMD target architecture"), "{error}");
}
