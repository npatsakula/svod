//! Build script: optional bindgen for `cuda.h`.
//!
//! Where a CUDA toolkit is installed, its `cuda.h` is bindgen'd — never
//! vendored, it is NVIDIA proprietary — for the parity test over the
//! hand-written `src/sys.rs`; without one nothing is emitted for it.

use std::env;
use std::path::PathBuf;

fn main() {
    println!("cargo::rustc-check-cfg=cfg(svod_cuda_toolkit)");
    let out_dir: PathBuf = env::var("OUT_DIR").expect("OUT_DIR set by cargo").into();

    // The CUDA driver header, for the parity test over the hand-written
    // `sys.rs`: wherever a toolkit's `cuda.h` is, under the `CUDA_PATH`
    // the ptxas and CUPTI paths already read or the two default prefixes.
    // `option_env!` rather than `env::var`: the compile-time read puts the
    // variable into this script's dep-info, so cargo re-runs it when the
    // value changes or the variable goes away. Only the enums and the two
    // structs `sys.rs` mirrors are emitted, as `ModuleConsts` so each header
    // value is reached by its own name — under the tag `cuda.h` gives it,
    // `cudaError_enum::CUDA_SUCCESS` for `CUresult`. The `CU_MEMHOSTALLOC_*`
    // flags are `#define`s there, not an enum, so they are allowlisted as
    // vars and land at the module root (`CU_MEMHOSTALLOC_PORTABLE`).
    let toolkit = option_env!("CUDA_PATH")
        .map(PathBuf::from)
        .into_iter()
        .chain([PathBuf::from("/opt/cuda"), PathBuf::from("/usr/local/cuda")])
        .map(|root| root.join("include"))
        .find(|include| include.join("cuda.h").is_file());
    if let Some(include) = toolkit {
        println!("cargo:rerun-if-changed={}", include.join("cuda.h").display());
        let cuda = bindgen::Builder::default()
            .header(include.join("cuda.h").to_string_lossy().into_owned())
            .clang_arg(format!("-I{}", include.display()))
            .allowlist_type("CUresult")
            .allowlist_type("CUdevice_attribute")
            .allowlist_type("CUfunction_attribute")
            .allowlist_type("CUjit_option")
            .allowlist_type("CUtensorMap.*")
            .allowlist_type("CUstream_flags|CUevent_flags|CUmemAttach_flags|CUpointer_attribute")
            .allowlist_var("CU_MEMHOSTALLOC_.*")
            .allowlist_type("CUDA_KERNEL_NODE_PARAMS_v2")
            .default_enum_style(bindgen::EnumVariation::ModuleConsts)
            .layout_tests(false)
            .generate_comments(false)
            .generate()
            .expect("bindgen cuda.h");
        cuda.write_to_file(out_dir.join("cuda_sys.rs")).expect("write cuda_sys.rs");
        println!("cargo:rustc-env=SVOD_CUDA_INCLUDE={}", include.display());
        println!("cargo:rustc-cfg=svod_cuda_toolkit");
    }
}
