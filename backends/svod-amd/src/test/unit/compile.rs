use svod_dtype::AmdArch;
use svod_runtime::clang::clang_major_version;
use svod_runtime::object_cache::{CompilerIdentity, OBJECT_CACHE_SCHEMA, ObjectCacheKey};

use crate::compile::{amd_object_flags, amd_object_key, amd_sinks_wmma, check_amd_clang};

/// The ROCm device libraries are only searched when the IR still calls an f64
/// `__ocml_*` entry point; everything else is an `@llvm.*` intrinsic the
/// AMDGPU backend selects on its own.
#[test_case::test_case("  %r = call float @llvm.exp2.f32(float %v)" => true; "llvm intrinsics only")]
#[test_case::test_case("  %r = call double @__ocml_exp2_f64(double %v)" => false; "f64 ocml transcendental")]
fn nogpulib_tracks_device_library_use(body: &str) -> bool {
    amd_object_flags(body, AmdArch::Gfx1100, Some(23)).iter().any(|flag| flag == "-nogpulib")
}

/// clang 20 compiles some spilling AMDGPU kernels to wrong values, so the AMD
/// backend refuses a clang older than 22 and names the one it found; a version
/// string it cannot read passes.
#[test_case::test_case("Ubuntu clang version 20.1.2 (0ubuntu1~24.04.3)\nTarget: x86_64-pc-linux-gnu" => false; "ubuntu 20")]
#[test_case::test_case("Ubuntu clang version 22.1.8 (++20260714014902+ca7933e47d3a-1~exp1)" => true; "ubuntu 22")]
#[test_case::test_case("a vendor compiler, build 7" => true; "unreadable passes")]
fn amd_refuses_a_clang_older_than_22(version: &str) -> bool {
    check_amd_clang(version)
        .inspect_err(|error| {
            let found = version.lines().next().unwrap();
            assert!(error.to_string().contains(found), "the error names {found:?}: {error}");
        })
        .is_ok()
}

/// AMD kernels narrow f32 to bf16 in integers under a clang older than LLVM 21,
/// or one whose version cannot be read, and leave it to the backend from 21 on.
#[test_case::test_case(None => true; "unknown version")]
#[test_case::test_case(Some(18) => true; "llvm 18")]
#[test_case::test_case(Some(20) => true; "llvm 20")]
#[test_case::test_case(Some(21) => false; "llvm 21")]
#[test_case::test_case(Some(22) => false; "llvm 22")]
fn amd_bf16_narrowing_follows_the_llvm_version(major: Option<u32>) -> bool {
    crate::runtime::amd_bf16_casts_in_integers(major)
}

/// Machine sinking is off for every clang whose matrix instructions it may
/// sink, read from its banner (ROCm's `AMD clang version 22.0.0git` included),
/// and for one whose version it cannot read; only IR holding a matrix product
/// loses it.
#[test_case::test_case("AMD clang version 22.0.0git (https://github.com/RadeonOpenCompute/llvm-project roc-7.2.4 f58b06dc)" => true; "rocm 7.2")]
#[test_case::test_case("Ubuntu clang version 22.1.8 (++20260714014902+ca7933e47d3a-1~exp1)" => true; "ubuntu 22")]
#[test_case::test_case("clang version 23.1.4" => false; "llvm 23")]
#[test_case::test_case("a vendor compiler, build 7" => true; "unreadable")]
fn machine_sinking_is_off_where_it_sinks_a_matrix_product(version: &str) -> bool {
    let major = clang_major_version(version);
    let sinks = |ir| amd_object_flags(ir, AmdArch::Gfx1151, major).iter().any(|flag| flag == "-disable-machine-sink");
    assert!(!sinks("define void @f() { ret void }"), "IR without a matrix product keeps machine sinking");
    for product in ["@llvm.amdgcn.wmma.f32.16x16x16.f16", "@llvm.amdgcn.mfma.f32.16x16x16f16"] {
        assert_eq!(sinks(product), amd_sinks_wmma(major), "{product}");
    }
    amd_sinks_wmma(major)
}

/// A kernel's object key carries the flags it compiles with: the same IR keyed
/// under a flag policy that sank its matrix product never matches.
#[test]
fn an_object_key_carries_the_kernels_own_flags() {
    let identity = CompilerIdentity {
        schema: OBJECT_CACHE_SCHEMA,
        backend: "amd-clang".into(),
        target_architecture: "amdgcn-amd-amdhsa/gfx1151".into(),
        toolchain: "clang".into(),
        flags: amd_object_flags("", AmdArch::Gfx1151, Some(22)),
        abi: String::new(),
        object_format: String::new(),
    };
    let ir = "call @llvm.amdgcn.wmma.f32.16x16x16.f16";
    let key = amd_object_key(&identity, ir, AmdArch::Gfx1151, Some(22));
    assert!(key.compiler.flags.iter().any(|flag| flag == "-disable-machine-sink"));
    assert_ne!(key.digest(), ObjectCacheKey::new(ir.as_bytes(), identity).digest());
}
