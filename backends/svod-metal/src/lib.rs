//! Apple Metal backend for Svod.
//!
//! Compiled on every host: all Apple frameworks are bound at runtime with
//! `libloading`, so on Linux the dlopen fails and [`has_devices`] is `false`.
//!
//! Call [`register`] once at startup to register the `"METAL"` device class,
//! runtime device factory (when a Metal GPU is present), and BEAM codegen
//! factory through Svod's open backend registries.

pub mod allocator;
pub mod compile;
pub mod device;
pub mod dialect;
pub mod graph;
pub mod mtl4;
#[doc(hidden)]
pub mod objc;
pub mod program;
pub mod runtime;

#[cfg(test)]
mod test;

use std::collections::HashSet;
use std::sync::{Arc, Once};

use svod_device::{DeviceClass, Error, Result};
use svod_dtype::{DType, DeviceSpec, MetalFamily, ScalarDType};

pub use allocator::{MetalAllocator, MetalStorage};
pub use device::{MetalDevice, has_devices};
pub use dialect::{
    MetalDialect, metal_renderer, metal_renderer_for_family, reject_unsupported_metal_dtypes, render_metal,
    simd_shuffle, simd_shuffle_xor, simdgroup_barrier,
};
pub use graph::MetalGraph;
pub use mtl4::Mtl4Profiler;
pub use program::{MetalDispatchTimestamps, MetalProgram};
pub use runtime::{create_metal_codegen, create_metal_device, create_metal_program};

/// Canonical uppercase device family name for Apple Metal.
pub const DEVICE_NAME: &str = "METAL";

static REGISTERED: Once = Once::new();

fn metal_storage_dtypes() -> HashSet<ScalarDType> {
    use ScalarDType::*;
    [Bool, Int8, UInt8, Int16, UInt16, Int32, UInt32, Int64, UInt64, Float16, BFloat16, Float32].into_iter().collect()
}

fn require_metal_device_id(spec: &DeviceSpec) -> Result<usize> {
    if spec.base_type() != DEVICE_NAME {
        return Err(Error::DeviceUnavailable { reason: format!("METAL factory called with non-METAL spec: {spec}") });
    }
    spec.device_id()
        .ok_or_else(|| Error::DeviceUnavailable { reason: format!("METAL factory requires numeric device id: {spec}") })
}

/// Idempotently register the Metal backend with Svod's open registries:
/// - `svod_device::register_device_class` (`"METAL"`, `max_buffers: Some(31)`,
///   Metal storage/compute dtype hooks, `MetalAllocator`)
/// - `svod_runtime::DEVICE_FACTORIES.register_factory` (when a Metal GPU is present)
/// - `svod_runtime::DEVICE_FACTORIES.register_codegen_factory`
pub fn register() {
    REGISTERED.call_once(|| {
        svod_device::register_device_class(DeviceClass {
            name: DEVICE_NAME,
            aliases: &[],
            max_buffers: Some(31),
            parse_instance: None,
            create_allocator: Arc::new(|spec| {
                let device_id = spec.device_id().ok_or_else(|| Error::InvalidDevice { device: spec.canonicalize() })?;
                Ok(Arc::new(MetalAllocator::new(device_id)?))
            }),
            use_buffer_pool: true,
            has_kernel_backend: true,
            supported_storage_dtypes: Some(Arc::new(|_| metal_storage_dtypes())),
            preferred_compute_dtype: Some(Arc::new(|_| DType::BFloat16)),
        });

        if has_devices() {
            svod_runtime::DEVICE_FACTORIES.register_factory(
                DEVICE_NAME,
                Arc::new(|spec, alloc_reg| {
                    let device_id = require_metal_device_id(spec)?;
                    create_metal_device(alloc_reg, device_id)
                }),
            );
        }

        svod_runtime::DEVICE_FACTORIES.register_codegen_factory(
            DEVICE_NAME,
            Arc::new(|spec, target_arch, _compiler_key| {
                let device_id = require_metal_device_id(spec)?;
                if let Some(raw) = target_arch
                    && MetalFamily::parse(raw).is_none()
                {
                    return Err(Error::DeviceUnavailable {
                        reason: format!("unrecognized Metal target architecture: {raw:?}"),
                    });
                }
                create_metal_codegen(device_id)
            }),
        );
        // SAFETY: `svod_metal_register_backend` is an exported `extern "C" fn()`
        // symbol in this crate with no parameters and idempotent registration behavior.
        unsafe {
            svod_runtime::DEVICE_FACTORIES.register_worker_init_symbol(DEVICE_NAME, "svod_metal_register_backend");
        }
    });
}

/// Exported C-ABI hook invoked by spawned BEAM workers via `dlsym` to register
/// the Metal backend before `main()` runs.
#[unsafe(no_mangle)]
pub extern "C" fn svod_metal_register_backend() {
    register();
}

/// The Apple GPU family of Metal device `device_id`, read from the opened
/// (cached) device.
pub fn resolve_metal_family(device_id: usize) -> Result<MetalFamily> {
    Ok(MetalDevice::open(device_id)?.family())
}
