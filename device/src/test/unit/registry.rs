use crate::DeviceSpec;
use crate::registry::DeviceSpecExt;
use test_case::test_case;

#[test]
fn test_registry_cpu() {
    let allocator = crate::cpu().unwrap();
    assert_eq!(allocator.name(), "CPU");
}

#[test]
fn test_max_buffers_cpu() {
    let spec = DeviceSpec::Cpu;
    assert_eq!(spec.max_buffers(), None, "CPU should have no buffer limit");
}

#[test]
fn test_max_buffers_cuda() {
    let spec = DeviceSpec::Cuda { device_id: 0 };
    assert_eq!(spec.max_buffers(), Some(128));
}

#[test]
fn test_max_buffers_metal() {
    let spec = DeviceSpec::Metal { device_id: 0 };
    assert_eq!(spec.max_buffers(), Some(31), "Metal should have 31 buffer limit");
}

#[test]
fn test_max_buffers_webgpu() {
    let spec = DeviceSpec::WebGpu;
    assert_eq!(spec.max_buffers(), Some(8), "WebGPU should have 8 buffer limit");
}

#[test_case("ASCEND", 0; "default device")]
#[test_case("ascend:2", 2; "explicit device case insensitive")]
fn parse_ascend(input: &str, device_id: usize) {
    assert_eq!(DeviceSpec::parse(input).unwrap(), DeviceSpec::Ascend { device_id });
}

#[test_case("NPU"; "no NPU alias")]
#[test_case("NPU:0"; "no indexed NPU alias")]
#[test_case("ASCEND:"; "missing device id")]
#[test_case("ASCEND:zero"; "invalid device id")]
fn reject_invalid_ascend_specs(input: &str) {
    assert!(matches!(DeviceSpec::parse(input), Err(crate::Error::InvalidDevice { .. })));
}

#[test]
fn ascend_is_cleanly_unavailable_without_cpu_fallback() {
    if crate::ascend::has_devices() {
        let allocator = crate::registry::DeviceRegistry::default().get_device("ASCEND:0").unwrap();
        assert_eq!(allocator.name(), "ASCEND");
        return;
    }
    let registry = crate::registry::DeviceRegistry::default();
    let error = registry.get_device("ASCEND:0").unwrap_err();
    assert!(
        matches!(error, crate::Error::DeviceUnavailable { .. } | crate::Error::NoAscendDevice { .. }),
        "expected an Ascend availability error, got {error:?}"
    );
}
