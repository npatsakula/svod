use svod_dtype::DeviceSpec;

use crate::device_registry::DeviceFactoryRegistry;

#[test]
fn ascend_factory_is_registered_iff_a_supported_device_is_present() {
    let registry = DeviceFactoryRegistry::new();
    let result = registry.device(&DeviceSpec::Ascend { device_id: 0 }, svod_device::registry::registry());
    if svod_device::ascend::has_devices() {
        assert!(!matches!(&result, Err(crate::Error::UnsupportedDevice { .. })), "Ascend factory is not registered");
        if let Ok(device) = result {
            assert_eq!(device.device, DeviceSpec::Ascend { device_id: 0 });
        }
    } else {
        assert!(matches!(result, Err(crate::Error::UnsupportedDevice { device }) if device == "ASCEND"));
    }
}
