//! NVIDIA CUDA backend for Svod.
//!
//! Compiled on every host: the driver (`libcuda.so.1`) and CUPTI are bound at
//! runtime with `libloading`, so where the driver is absent [`has_devices`] is
//! `false` and [`register`] never installs a live `"CUDA"` device factory —
//! the same "always compiled, hardware detected at runtime" contract as
//! `svod-metal`.
//!
//! Call [`register`] once at startup to register the `"CUDA"` device class
//! (with alias `"GPU"`), runtime device factory (when a CUDA GPU is present),
//! and BEAM codegen factory through Svod's open backend registries.

/// Declares a runtime-bound C API: a doc line, the library name for
/// diagnostics, the result type every entry point returns, the error type
/// `bind` fails with and how a loader message becomes one; then the Rust
/// field name, the exact export resolved with `dlsym`, and the C prototype
/// of each entry point.
macro_rules! dl_api {
    ($doc:literal, $library:expr, $result:ty, $error:ty, $wrap:expr;
     $($field:ident = $symbol:literal: fn($($arg:ty),* $(,)?);)*) => {
        #[doc = $doc]
        pub struct Api {
            $(pub $field: unsafe extern "C" fn($($arg),*) -> $result,)*
            // Declared last so the function pointers never outlive the library.
            _library: Library,
        }

        impl Api {
            fn bind(library: Library) -> std::result::Result<Self, $error> {
                Ok(Self {
                    $($field: svod_device::error::dlsym(&library, $library, $symbol.as_bytes()).map_err($wrap)?,)*
                    _library: library,
                })
            }
        }

        /// `(Rust name, dlsym symbol)` of every bound entry point.
        pub const SYMBOLS: &[(&str, &str)] = &[$((stringify!($field), $symbol)),*];
    };
}

/// The `.const` `u32` a kernel module exports when its shared memory is
/// dynamic: the bytes to opt the function into and pass at every launch.
pub const DYNAMIC_SHARED_BYTES_SYMBOL: &str = "svod_dynamic_shared_bytes";

pub mod allocator;
pub mod compile;
pub mod cupti;
pub mod device;
pub mod graph;
pub mod nvptx;
pub mod program;
pub mod runtime;
pub mod sync;
#[doc(hidden)]
pub mod sys;
mod tensor_map;

#[cfg(test)]
mod test;

use std::collections::HashSet;
use std::sync::{Arc, Once};

use svod_device::{DeviceClass, Error, Result};
use svod_dtype::{CudaArch, DType, DeviceSpec, ScalarDType};

pub use allocator::{CudaAllocator, CudaMemory, CudaStorage};
pub use compile::{assemble_ptx, compile_ir_to_ptx, has_nvptx_target, has_ptxas};
pub use device::{CudaDevice, CudaEvent, CudaLimits, CudaStream, has_devices};
pub use graph::CudaGraph;
pub use nvptx::{NvptxTargetHooks, nvptx_extra_matcher, nvptx_renderer};
pub use program::{CudaProgram, Launch, check_ptx_entry_abi, is_cubin, validate_cubin};
pub use runtime::{create_cuda_codegen, create_cuda_device, create_cuda_program};
pub use sync::{CudaCompletionToken, CudaDispatchTimestamps, CudaPlanCtx};

/// Canonical uppercase device family name for NVIDIA CUDA.
pub const DEVICE_NAME: &str = "CUDA";

static REGISTERED: Once = Once::new();

fn common_cuda_storage_dtypes() -> HashSet<ScalarDType> {
    use ScalarDType::*;
    [Bool, Int8, UInt8, Int16, UInt16, Int32, UInt32, Int64, UInt64, Float16, BFloat16, Float32, Float64]
        .into_iter()
        .collect()
}

fn pre_bf16_cuda_storage_dtypes() -> HashSet<ScalarDType> {
    let mut ret = common_cuda_storage_dtypes();
    ret.remove(&ScalarDType::BFloat16);
    ret
}

fn require_cuda_device_id(spec: &DeviceSpec) -> Result<usize> {
    if spec.base_type() != DEVICE_NAME {
        return Err(Error::DeviceUnavailable { reason: format!("CUDA factory called with non-CUDA spec: {spec}") });
    }
    spec.device_id()
        .ok_or_else(|| Error::DeviceUnavailable { reason: format!("CUDA factory requires numeric device id: {spec}") })
}

/// Idempotently register the CUDA backend with Svod's open registries:
/// - `svod_device::register_device_class` (`"CUDA"`, alias `"GPU"`,
///   `max_buffers: Some(128)`, arch-aware storage/compute dtype hooks, `CudaAllocator`)
/// - `svod_runtime::DEVICE_FACTORIES.register_factory` (when a CUDA GPU is present)
/// - `svod_runtime::DEVICE_FACTORIES.register_codegen_factory`
pub fn register() {
    REGISTERED.call_once(|| {
        svod_device::register_device_class(DeviceClass {
            name: DEVICE_NAME,
            aliases: &["GPU"],
            max_buffers: Some(128),
            parse_instance: None,
            create_allocator: Arc::new(|spec| {
                let device_id = spec.device_id().ok_or_else(|| Error::InvalidDevice { device: spec.canonicalize() })?;
                Ok(Arc::new(CudaAllocator::new(device_id)?))
            }),
            use_buffer_pool: true,
            has_kernel_backend: true,
            supported_storage_dtypes: Some(Arc::new(|spec| {
                if let Some(device_id) = spec.device_id()
                    && let Ok(arch) = resolve_cuda_arch(device_id)
                    && !arch.has_bf16_mma()
                {
                    pre_bf16_cuda_storage_dtypes()
                } else {
                    common_cuda_storage_dtypes()
                }
            })),
            preferred_compute_dtype: Some(Arc::new(|spec| {
                if let Some(device_id) = spec.device_id() {
                    match resolve_cuda_arch(device_id) {
                        Ok(arch) if arch.has_bf16_mma() => DType::BFloat16,
                        _ => DType::Float32,
                    }
                } else {
                    DType::BFloat16
                }
            })),
        });

        if has_devices() {
            svod_runtime::DEVICE_FACTORIES.register_factory(
                DEVICE_NAME,
                Arc::new(|spec, alloc_reg| {
                    let device_id = require_cuda_device_id(spec)?;
                    let arch = resolve_cuda_arch(device_id)?;
                    create_cuda_device(alloc_reg, device_id, arch)
                }),
            );
        }

        svod_runtime::DEVICE_FACTORIES.register_codegen_factory(
            DEVICE_NAME,
            Arc::new(|spec, target_arch, _compiler_key| {
                let device_id = require_cuda_device_id(spec)?;
                let arch =
                    target_arch.and_then(|s| s.parse::<CudaArch>().ok()).ok_or_else(|| Error::DeviceUnavailable {
                        reason: match target_arch {
                            Some(raw) => format!("unrecognized CUDA target architecture: {raw:?}"),
                            None => "CUDA codegen initialization has no target architecture".into(),
                        },
                    })?;
                create_cuda_codegen(device_id, arch)
            }),
        );
        // SAFETY: `svod_cuda_register_backend` is an exported `extern "C" fn()`
        // symbol in this crate with no parameters and idempotent registration behavior.
        unsafe {
            svod_runtime::DEVICE_FACTORIES.register_worker_init_symbol(DEVICE_NAME, "svod_cuda_register_backend");
        }
    });
}

/// Exported C-ABI hook invoked by spawned BEAM workers via `dlsym` to register
/// the CUDA backend before `main()` runs.
#[unsafe(no_mangle)]
pub extern "C" fn svod_cuda_register_backend() {
    register();
}

#[cfg(target_os = "linux")]
extern "C" fn cuda_beam_worker_init() {
    // Only register inside spawned BEAM worker processes so normal binaries never
    // `dlopen("libcuda.so.1")` or call `cuInit(0)` before `main()` under the loader lock.
    if std::env::var_os("SVOD_BEAM_WORKER_SOCKET").is_some_and(|v| !v.is_empty()) {
        register();
    }
}

/// On Linux, register the lazy CUDA factories before `svod-tensor`'s BEAM worker
/// constructor (`.init_array.65535`) when running as a spawned worker so workers
/// see `"CUDA"` even when the executable is not linked with `-rdynamic`.
#[cfg(target_os = "linux")]
#[used]
#[unsafe(link_section = ".init_array.65000")]
static CUDA_BEAM_REGISTER: extern "C" fn() = cuda_beam_worker_init;

/// The compute capability of CUDA device `device_id`, read from the opened
/// (cached) device.
pub fn resolve_cuda_arch(device_id: usize) -> Result<CudaArch> {
    Ok(CudaDevice::open(device_id)?.arch())
}

/// The bytes of memory CUDA device `device_id` holds in all, read from the
/// opened (cached) device.
pub fn resolve_cuda_memory(device_id: usize) -> Result<usize> {
    Ok(CudaDevice::open(device_id)?.memory_info()?.1)
}

/// The static limits of CUDA device `device_id`, read from the opened
/// (cached) device.
pub fn resolve_cuda_limits(device_id: usize) -> Result<CudaLimits> {
    Ok(*CudaDevice::open(device_id)?.limits())
}

/// The driver's name for CUDA device `device_id`, read from the opened
/// (cached) device.
pub fn resolve_cuda_name(device_id: usize) -> Result<String> {
    Ok(CudaDevice::open(device_id)?.name().to_string())
}
