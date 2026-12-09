use super::*;

#[test]
fn cache_identity_covers_the_soc_toolchain_flags_and_fatbin_abi() {
    let toolchain = AscendToolchain::fake();
    let identity = ascend_compiler_identity(AscendArch::Ascend910B, Some("Ascend910B2"), &toolchain);
    assert_eq!(identity.backend, "ascend-cann-cmake");
    assert!(identity.target_architecture.contains("dav-2201"));
    assert!(identity.target_architecture.contains("Ascend910B2"));
    assert!(identity.toolchain.contains("CANN test-version"));
    assert!(identity.toolchain.contains("BiSheng test-version"));
    assert!(identity.flags.contains(&"--npu-arch=dav-2201".into()));
    assert!(identity.abi.contains("native-scalar-widths"));
    assert!(identity.abi.contains(&format!("physical-plan-v{}", svod_codegen::ascend::plan::PHYSICAL_PLAN_VERSION)));
    assert!(identity.object_format.contains("fatbin"));

    let stale = crate::object_cache::CompilerIdentity {
        abi: identity.abi.replace(
            &format!("physical-plan-v{}", svod_codegen::ascend::plan::PHYSICAL_PLAN_VERSION),
            "physical-plan-v0",
        ),
        ..identity.clone()
    };
    assert_ne!(identity.cache_key(), stale.cache_key(), "a fatbin of another physical-plan contract is never reused");

    let other = ascend_compiler_identity(AscendArch::Ascend910B, Some("Ascend910B3"), &toolchain);
    assert_ne!(identity.cache_key(), other.cache_key());
    let cuda = crate::object_cache::CompilerIdentity { backend: "nvptx-clang".into(), ..identity.clone() };
    assert_ne!(identity.cache_key(), cuda.cache_key());
}
