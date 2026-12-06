use super::*;

#[test]
fn ascend_selector_canonicalizes_without_architecture() {
    let spec = DeviceSpec::Ascend { device_id: 2 };
    assert_eq!(spec.canonicalize(), "ASCEND:2");
    assert_eq!(spec.base_type(), "ASCEND");
    assert_eq!(spec.max_buffers(), None);
    assert!(!spec.is_disk());
}

#[test]
fn ascend_gpu_arch_has_typed_accessors_and_target_name() {
    let arch = GpuArch::Ascend(AscendArch::Ascend910B);
    assert_eq!(arch.ascend(), Some(AscendArch::Ascend910B));
    assert_eq!(arch.amd(), None);
    assert_eq!(arch.cuda(), None);
    assert_eq!(arch.metal(), None);
    assert_eq!(arch.target_name(), "Ascend910B");

    let cuda = GpuArch::Cuda(CudaArch::from_compute_capability(8, 0));
    assert_eq!(cuda.ascend(), None);
}
