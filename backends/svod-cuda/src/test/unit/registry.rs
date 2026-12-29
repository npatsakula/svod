use svod_device::registry::DeviceSpecExt;
use svod_dtype::{DType, DeviceSpec, ScalarDType};

use crate::{DEVICE_NAME, has_devices, register};

#[test]
fn register_is_idempotent_and_populates_device_class_and_aliases() {
    register();
    register();

    let class = svod_device::device_class(DEVICE_NAME).expect("CUDA DeviceClass registered");
    assert_eq!(class.name, "CUDA");
    assert_eq!(class.aliases, &["GPU"]);
    assert_eq!(class.max_buffers, Some(128));
    assert!(class.has_kernel_backend);

    assert_eq!(DeviceSpec::parse("cuda").unwrap(), DeviceSpec::cuda(0));
    assert_eq!(DeviceSpec::parse("CUDA:1").unwrap(), DeviceSpec::cuda(1));
    assert_eq!(DeviceSpec::parse("GPU:2").unwrap(), DeviceSpec::cuda(2));
    assert_eq!(DeviceSpec::cuda(0).max_buffers(), Some(128));
    assert_eq!(DeviceSpec::cuda(0).base_type(), "CUDA");

    let dtypes = svod_device::supported_storage_dtypes(&DeviceSpec::cuda(0)).expect("CUDA storage dtypes");
    assert!(dtypes.contains(&ScalarDType::Float32));
    assert!(dtypes.contains(&ScalarDType::Float64));
    assert!(dtypes.contains(&ScalarDType::Float16));
    let preferred = svod_device::preferred_compute_dtype(&DeviceSpec::cuda(0));
    assert!(preferred == Some(DType::BFloat16) || preferred == Some(DType::Float32), "{preferred:?}");
}

/// Opening CUDA must never panic: without the driver library, without a GPU,
/// or on a driver failure it returns a typed error; with a GPU it succeeds
/// and `has_devices` agrees.
#[test]
fn cuda_allocator_open_returns_a_clean_result_on_every_host() {
    register();
    use svod_device::Error;
    match svod_device::registry::registry().get(&DeviceSpec::cuda(0)) {
        Ok(allocator) => {
            assert_eq!(allocator.name(), "CUDA");
            assert!(has_devices());
        }
        Err(Error::DeviceUnavailable { .. }) => {
            assert!(!has_devices());
        }
        Err(Error::Backend { backend: "CUDA", .. }) => {}
        Err(other) => panic!("unexpected CUDA open error: {other:?}"),
    }
}

/// The `CUDA` runtime factory is registered iff a CUDA device is present.
/// Does not instantiate `CUDA:0` (which requires an NVPTX-capable `clang`).
#[test]
fn factory_registered_iff_device_present() {
    register();
    assert_eq!(svod_runtime::DEVICE_FACTORIES.has_factory(DEVICE_NAME), has_devices());
}

/// The CUDA BEAM codegen factory needs the compute capability on the wire:
/// without it (or with an unknown arch) it refuses cleanly instead of guessing.
#[test]
fn codegen_factory_requires_valid_target_arch() {
    register();
    let Err(error) = svod_runtime::DEVICE_FACTORIES.codegen(&DeviceSpec::cuda(0), None, "nvptx-clang:none") else {
        panic!("no arch on the wire")
    };
    assert!(error.to_string().contains("target architecture"), "{error}");

    let Err(error) = svod_runtime::DEVICE_FACTORIES.codegen(&DeviceSpec::cuda(0), Some("not_an_arch"), "nvptx-clang:x")
    else {
        panic!("invalid arch must fail")
    };
    assert!(error.to_string().contains("unrecognized CUDA target architecture"), "{error}");
}
