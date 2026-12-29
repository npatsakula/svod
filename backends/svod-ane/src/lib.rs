//! Apple Neural Engine (`ANE`) graph-offload backend for Svod.
//!
//! Built strictly on Svod's public plugin boundaries (`DeviceClass`, `Storage`,
//! `Allocator`, `Device::without_kernel`, `GraphPlanner`, `GraphCompiler`,
//! `CompiledGraph`) with zero internal crate dependencies:
//! - Handle-only `IOSurfaceRef` storage (`supports_views() == false`, no raw VA)
//! - Direct unified-memory `try_copy_from_foreign` from host-mapped CPU/Metal buffers
//! - Pre-rangeify MIL partitioner with companion-device `Op::Copy` fallback
//! - Espresso `e5rt` ANE-only compiler (`mask = 0x4`) with persistent `H16C.bundle`
//!   disk caching and per-replica `e5rt_execution_stream` replay state

pub mod compiler;
pub mod ffi;
pub mod mil;
pub(crate) mod patterns;
pub mod planner;
pub mod storage;

#[cfg(test)]
mod test;

use std::path::PathBuf;
use std::sync::Arc;

use svod_device::device::Device;
use svod_device::{DeviceClass, Error, register_device_class};
use svod_dtype::DeviceSpec;
use svod_runtime::DEVICE_FACTORIES;

pub use compiler::{AneCompiledGraph, AneCompilerConfig, AneGraphCompiler, AneReplayState};
pub use ffi::has_ane_runtime;
pub use mil::{
    EmittedMil, MilPortSpec, WeightBlobBuilder, convert_f16_bytes_to_f32_slice, convert_f32_slice_to_f16_bytes,
    emit_mil, f16_bits_to_f32, f32_to_f16_bits,
};
pub use planner::{AneGraphPlanner, AnePlannerConfig};
pub use storage::{AneAllocator, AneMetrics, AneSurfaceStorage};

/// Canonical uppercase device class name for Apple Neural Engine.
pub const DEVICE_NAME: &str = "ANE";

/// Build a [`DeviceSpec`] targeting `ANE:<id>`.
pub fn ane_device(id: usize) -> DeviceSpec {
    DeviceSpec::indexed(DEVICE_NAME, id)
}

/// Whether Apple's ANE runtime (`CoreFoundation` + `IOSurface` + Espresso `e5rt`)
/// is available on the current host.
pub fn has_devices() -> bool {
    ffi::has_ane_runtime()
}

/// Combined configuration for [`register_with_config`].
#[derive(Debug, Clone, Default)]
pub struct AneConfig {
    pub planner: AnePlannerConfig,
    pub compiler: AneCompilerConfig,
}

impl AneConfig {
    pub fn with_cache_dir(mut self, dir: impl Into<PathBuf>) -> Self {
        self.compiler.cache_dir = Some(dir.into());
        self
    }

    pub fn with_min_flops(mut self, min_flops: u64) -> Self {
        self.planner.min_flops = min_flops;
        self
    }

    pub fn with_planner_id(mut self, id: impl Into<String>) -> Self {
        self.planner.planner_id = id.into();
        self
    }
}

/// Register the `ANE` device class, allocator factory, graph planner, and
/// graph-only `Device` factory with Svod's global registries.
///
/// Safe to call more than once: re-registration replaces the class, factory, and
/// planner cleanly and drops any cached device instances.
pub fn register() -> Arc<AneMetrics> {
    register_with_config(AneConfig::default())
}

/// Register `ANE` with explicit [`AneConfig`].
pub fn register_with_config(config: AneConfig) -> Arc<AneMetrics> {
    let metrics = AneMetrics::new();
    register_with_metrics(config, Arc::clone(&metrics));
    metrics
}

/// Register `ANE` using caller-provided [`AneMetrics`].
pub fn register_with_metrics(config: AneConfig, metrics: Arc<AneMetrics>) {
    let alloc_metrics = Arc::clone(&metrics);
    register_device_class(DeviceClass {
        name: DEVICE_NAME,
        aliases: &[],
        max_buffers: None,
        parse_instance: None,
        create_allocator: Arc::new(move |spec| {
            let id = spec.device_id().ok_or_else(|| Error::InvalidDevice { device: spec.canonicalize() })?;
            if id != 0 {
                return Err(Error::DeviceUnavailable {
                    reason: format!("ANE only exposes device index 0, got ANE:{id}"),
                });
            }
            if !has_devices() {
                return Err(Error::DeviceUnavailable {
                    reason: "Apple Neural Engine runtime is unavailable on this host".into(),
                });
            }
            Ok(Arc::new(AneAllocator::new(*spec, Arc::clone(&alloc_metrics))))
        }),
        use_buffer_pool: true,
        has_kernel_backend: false,
        supported_storage_dtypes: Some(Arc::new(|_| {
            [svod_dtype::ScalarDType::Float16, svod_dtype::ScalarDType::Float32, svod_dtype::ScalarDType::Bool]
                .into_iter()
                .collect()
        })),
        preferred_compute_dtype: Some(Arc::new(|_| svod_dtype::DType::Float16)),
    });

    let planner: Arc<dyn svod_device::GraphPlanner> =
        Arc::new(AneGraphPlanner::new(config.planner, Arc::clone(&metrics)));
    let compiler: Arc<dyn svod_device::GraphCompiler> =
        Arc::new(AneGraphCompiler::new(config.compiler, Arc::clone(&metrics)));

    DEVICE_FACTORIES.register_graph_planner(DEVICE_NAME, Arc::clone(&planner));
    DEVICE_FACTORIES.register_factory(
        DEVICE_NAME,
        Arc::new(move |spec, alloc_reg| {
            if spec.base_type() != DEVICE_NAME {
                return Err(Error::DeviceUnavailable {
                    reason: format!("{DEVICE_NAME} factory called with unexpected spec {spec}"),
                });
            }
            let allocator = alloc_reg.get(spec)?;
            Ok(Device::without_kernel(*spec, allocator)
                .with_graph_planner(Arc::clone(&planner))
                .with_graph_compiler(Arc::clone(&compiler)))
        }),
    );
}
