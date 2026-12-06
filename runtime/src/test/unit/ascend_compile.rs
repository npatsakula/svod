use super::*;

#[test]
fn project_uses_the_deployed_cann_fatbin_helper() {
    let project = cmake_project(Path::new("/opt/Ascend CANN"), Some("Ascend910B2"));
    assert!(project.contains("ascendc_fatbin_library(svod_kernel"));
    assert!(project.contains("compiler/tikcpp/ascendc_kernel_cmake/ascendc.cmake"));
    assert!(project.contains("tools/tikcpp/ascendc_kernel_cmake/ascendc.cmake"));
    assert!(project.contains("list(APPEND CMAKE_MODULE_PATH \"${ASCENDC_CMAKE_DIR}/asc_modules\")"));
    assert!(project.contains("find_package(ASC REQUIRED)"));
    assert!(project.contains("project(svod_ascend_fatbin LANGUAGES ASC CXX)"));
    assert!(project.contains("--npu-arch=${CMAKE_ASC_ARCHITECTURES}"));
    assert!(project.contains("install(TARGETS svod_kernel LIBRARY DESTINATION \"fatbin/svod_kernel\")"));
    assert!(project.contains("set(CMAKE_ASC_ARCHITECTURES \"dav-2201\")"));
    assert!(project.contains("set(SOC_VERSION \"Ascend910B2\")"));
    assert!(project.contains("\"/opt/Ascend CANN\""));
    assert!(!project.contains("bisheng -c"));
}

#[test]
fn commands_install_the_documented_fatbin_object() {
    let args = configure_arguments(Path::new("/tmp/svod out"), None);
    assert!(args.contains(&"-DCMAKE_INSTALL_PREFIX=/tmp/svod out".into()));
    assert!(args.contains(&"-DCMAKE_ASC_ARCHITECTURES=dav-2201".into()));
    assert!(args.contains(&"-DSOC_VERSION=Ascend910B1".into()));
    assert_eq!(fatbin_path(Path::new("/tmp/out")), PathBuf::from("/tmp/out/fatbin/svod_kernel/svod_kernel.o"));
}

#[test]
fn structural_validation_rejects_truncated_or_non_elf_objects() {
    assert!(validate_elf(b"not an object", "kernel").is_err());
    let mut elf = vec![0u8; 64];
    elf[..4].copy_from_slice(b"\x7fELF");
    elf[4] = 2;
    validate_elf(&elf, "kernel").unwrap();
    elf[40..48].copy_from_slice(&65u64.to_le_bytes());
    assert!(validate_elf(&elf, "kernel").is_err());
}
