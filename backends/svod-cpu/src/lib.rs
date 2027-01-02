//! Host CPU execution backend for Svod.
//!
//! Provides two JIT codegen paths over host memory (`svod_device::CpuAllocator`):
//! - **LLVM** (default): LLVM IR compiled in-process through dynamically loaded
//!   `libLLVM` (falling back to `clang -x ir -c`) and loaded via the in-memory
//!   ELF JIT loader.
//! - **Clang**: C source compiled by `clang -c` (or `clang -shared` under
//!   `dlopen-fallback`) and dispatched via `libffi` + `rayon`.
//!
//! Call [`register`] once at startup to register the `"CPU"` runtime device
//! factory and BEAM codegen factory with [`svod_runtime::DEVICE_FACTORIES`].
//! The host-neutral `"CPU"` allocator class lives in `svod-device`.

pub mod clang;
pub mod codegen;
pub mod dispatch;
pub mod isa;
pub mod jit_loader;
pub mod llvm;
pub mod llvm_inprocess;
pub mod runtime;

#[cfg(test)]
mod test;

use std::sync::{Arc, Once};

use svod_device::Error;

pub use clang::ClangKernel;
pub use codegen::{CpuTargetHooks, cpu_renderer, render_cpu_llvm};
pub use jit_loader::JitKernel;
pub use llvm::LlvmKernel;
pub use runtime::{
    CpuBackend, cpu_device_for_node_with_backend, cpu_device_with_backend, create_cpu_codegen,
    create_cpu_codegen_for_node, create_cpu_device, create_cpu_device_for_node, create_cpu_device_with_backend,
};

/// Canonical uppercase device family name for the host CPU backend.
pub const DEVICE_NAME: &str = "CPU";

static REGISTERED: Once = Once::new();

/// Idempotently register the CPU backend with [`svod_runtime::DEVICE_FACTORIES`]:
/// - runtime device factory for `"CPU"` (honoring `SVOD_CPU_BACKEND`, defaulting to LLVM)
/// - device-disabled BEAM codegen factory for `"CPU"` (matching Clang or LLVM compiler identity)
pub fn register() {
    REGISTERED.call_once(|| {
        if !svod_runtime::DEVICE_FACTORIES.has_factory(DEVICE_NAME) {
            svod_runtime::DEVICE_FACTORIES.register_factory(
                DEVICE_NAME,
                Arc::new(|spec, alloc_reg| {
                    create_cpu_device_for_node(alloc_reg, spec.device_id().unwrap_or(0), CpuBackend::from_env())
                }),
            );
        }

        svod_runtime::DEVICE_FACTORIES.register_codegen_factory(
            DEVICE_NAME,
            Arc::new(|spec, _target_arch, compiler_key| {
                let node_id = spec.device_id().unwrap_or(0);
                let mut last_err: Option<Error> = None;
                for backend in [CpuBackend::Clang, CpuBackend::Llvm] {
                    match create_cpu_codegen_for_node(node_id, backend) {
                        Ok(candidate) if candidate.1.cache_key() == compiler_key => return Ok(candidate),
                        Ok(_) => {}
                        Err(err) => last_err = Some(err),
                    }
                }
                Err(last_err.unwrap_or_else(|| Error::DeviceUnavailable {
                    reason: format!("no CPU backend matches compiler identity {compiler_key}"),
                }))
            }),
        );
        // SAFETY: `svod_cpu_register_backend` is an exported `extern "C" fn()`
        // symbol in this crate with no parameters and idempotent registration behavior.
        unsafe {
            svod_runtime::DEVICE_FACTORIES.register_worker_init_symbol(DEVICE_NAME, "svod_cpu_register_backend");
        }
    });
}

/// Exported C-ABI hook invoked by spawned BEAM workers via `dlsym` to register
/// the CPU backend before `main()` runs.
#[unsafe(no_mangle)]
pub extern "C" fn svod_cpu_register_backend() {
    register();
}

/// On Linux, register the lazy CPU factories before `svod-tensor`'s BEAM worker
/// constructor (`.init_array.65535`) so spawned worker processes see `"CPU"`
/// even when the executable is not linked with `-rdynamic`.
#[cfg(target_os = "linux")]
#[used]
#[unsafe(link_section = ".init_array.65000")]
static CPU_BEAM_REGISTER: extern "C" fn() = svod_cpu_register_backend;
