//! Device factory registry for runtime device creation and caching.
//!
//! This module provides a registry for full `Device` objects (renderer + compiler + runtime + allocator)
//! and device-disabled codegen factories (renderer + compiler, used by BEAM worker processes).
//! It is separate from `svod_device::registry::DeviceRegistry` (which manages device classes and allocators)
//! to avoid circular dependencies between `device` and `runtime` crates.

use std::collections::HashMap;
use std::sync::{Arc, LazyLock};

use parking_lot::RwLock;
use svod_device::Result as DeviceResult;
use svod_device::device::{Compiler, Device, Renderer};
use svod_device::registry::DeviceRegistry;
use svod_dtype::DeviceSpec;

use crate::error::{Result, UnsupportedDeviceSnafu};

/// Factory function that creates a `Device` for a given `DeviceSpec`.
///
/// The factory receives both the device specification and the allocator registry,
/// allowing it to obtain the correct allocator for the device.
pub type DeviceFactory = Arc<dyn Fn(&DeviceSpec, &DeviceRegistry) -> DeviceResult<Device> + Send + Sync>;

/// Pair of `(Renderer, Compiler)` constructed without opening an exclusive device context.
pub type CodegenPair = (Arc<dyn Renderer>, Arc<dyn Compiler>);

/// Factory function creating device-disabled `(Renderer, Compiler)` pairs for BEAM workers.
///
/// Receives the target [`DeviceSpec`], optional opaque target architecture string
/// (e.g. `"sm_89"`, `"gfx1201"`, `"Apple9"`), and parent compiler cache key.
pub type CodegenFactory = Arc<dyn Fn(&DeviceSpec, Option<&str>, &str) -> DeviceResult<CodegenPair> + Send + Sync>;

/// Per-spec construction slot: the mutex serializes same-spec construction
/// outside the map locks; `None` means not yet (or unsuccessfully) built.
type DeviceSlot = Arc<parking_lot::Mutex<Option<Arc<Device>>>>;

/// Registry for full `Device` objects and BEAM codegen factories with caching
/// and open factory registration.
pub struct DeviceFactoryRegistry {
    /// Cached device instances (`DeviceSpec -> Device`)
    devices: RwLock<HashMap<DeviceSpec, DeviceSlot>>,
    /// Registered factories (uppercase device family -> factory function)
    factories: RwLock<HashMap<String, DeviceFactory>>,
    /// Registered codegen-only factories (uppercase device family -> codegen factory)
    codegen_factories: RwLock<HashMap<String, CodegenFactory>>,
    /// Registered pre-rangeify graph planners (uppercase device family -> planner),
    /// queried during `SCHEDULE_CACHE` keying without opening hardware contexts.
    graph_planners: RwLock<HashMap<String, Arc<dyn svod_device::GraphPlanner>>>,
    /// Optional C-ABI symbol names (`extern "C" fn()`) registered by backend crates
    /// so spawned BEAM worker processes (which intercept before `main()`) can
    /// self-register the target backend on demand via `dlsym`.
    worker_init_symbols: RwLock<HashMap<String, &'static str>>,
}

impl DeviceFactoryRegistry {
    /// Create a new registry with built-in device and codegen factories registered
    /// through the public registration API.
    pub fn new() -> Self {
        let registry = Self {
            devices: RwLock::new(HashMap::new()),
            factories: RwLock::new(HashMap::new()),
            codegen_factories: RwLock::new(HashMap::new()),
            graph_planners: RwLock::new(HashMap::new()),
            worker_init_symbols: RwLock::new(HashMap::new()),
        };

        register_builtin_factories(&registry);
        register_builtin_codegen_factories(&registry);

        registry
    }

    /// Register a device factory for a device family.
    ///
    /// The device type string is case-insensitive (converted to uppercase).
    /// Replaces any previously registered factory for the same family and drops
    /// cached device instances for that family.
    pub fn register_factory(&self, device_type: &str, factory: DeviceFactory) {
        let canonical = device_type.to_ascii_uppercase();
        self.factories.write().insert(canonical.clone(), factory);
        self.devices.write().retain(|spec, _| spec.base_type() != canonical);
    }

    /// Register a device-disabled codegen factory for a device family (used by BEAM workers).
    pub fn register_codegen_factory(&self, device_type: &str, factory: CodegenFactory) {
        self.codegen_factories.write().insert(device_type.to_ascii_uppercase(), factory);
    }

    /// Register an exported `extern "C" fn()` symbol name for `device_type` so
    /// spawned BEAM workers can invoke backend registration before `main()`.
    ///
    /// # Safety
    ///
    /// `symbol` must name an exported `extern "C" fn()` function present in the
    /// current process image (resolvable via `dlsym(RTLD_DEFAULT, symbol)`) whose
    /// execution is sound when invoked during BEAM worker initialization.
    pub unsafe fn register_worker_init_symbol(&self, device_type: &str, symbol: &'static str) {
        self.worker_init_symbols.write().insert(device_type.to_ascii_uppercase(), symbol);
    }

    /// Look up the BEAM worker init symbol for `spec`, if registered.
    pub fn worker_init_symbol(&self, spec: &DeviceSpec) -> Option<&'static str> {
        self.worker_init_symbols.read().get(spec.base_type()).copied()
    }

    /// Register a pre-rangeify graph planner for a device family (case-insensitive).
    ///
    /// Queried by schedule caching and pre-rangeify planning without opening
    /// heavy SIMT compilers or hardware contexts.
    pub fn register_graph_planner(&self, device_type: &str, planner: Arc<dyn svod_device::GraphPlanner>) {
        self.graph_planners.write().insert(device_type.to_ascii_uppercase(), planner);
    }

    /// Remove any registered pre-rangeify graph planner for `device_type`.
    pub fn unregister_graph_planner(&self, device_type: &str) {
        self.graph_planners.write().remove(&device_type.to_ascii_uppercase());
    }

    /// Look up a pre-rangeify graph planner for `spec` without opening or
    /// constructing an uninitialized device.
    pub fn graph_planner(&self, spec: &DeviceSpec) -> Option<Arc<dyn svod_device::GraphPlanner>> {
        if let Some(planner) = self.graph_planners.read().get(spec.base_type()).cloned() {
            return Some(planner);
        }
        let slot = self.devices.read().get(spec).cloned()?;
        let cell = slot.lock();
        cell.as_ref().and_then(|device| device.graph_planner().cloned())
    }

    /// Whether a device factory is registered for `device_type` (case-insensitive).
    pub fn has_factory(&self, device_type: &str) -> bool {
        self.factories.read().contains_key(&device_type.to_ascii_uppercase())
    }

    /// Construct a device-disabled `(Renderer, Compiler)` pair for BEAM candidate compilation.
    pub fn codegen(&self, spec: &DeviceSpec, target_arch: Option<&str>, compiler_key: &str) -> Result<CodegenPair> {
        let device_type = spec.base_type();
        let factory = self
            .codegen_factories
            .read()
            .get(device_type)
            .cloned()
            .ok_or_else(|| UnsupportedDeviceSnafu { device: device_type.to_string() }.build())?;
        Ok(factory(spec, target_arch, compiler_key)?)
    }

    /// Get or create a `Device` for the given specification.
    ///
    /// Construction (KFD open, toolchain probe) runs OUTSIDE the map locks,
    /// serialized per-spec on a slot mutex: concurrent first-touches of
    /// different devices construct in parallel, same-spec racers construct
    /// exactly once, and a failed construction leaves the slot empty so a
    /// later call retries.
    pub fn device(&self, spec: &DeviceSpec, alloc_registry: &DeviceRegistry) -> Result<Arc<Device>> {
        let slot = {
            let devices = self.devices.read();
            devices.get(spec).cloned()
        };
        let slot = match slot {
            Some(slot) => slot,
            None => {
                let mut devices = self.devices.write();
                devices.entry(*spec).or_default().clone()
            }
        };

        let mut cell = slot.lock();
        if let Some(device) = cell.as_ref() {
            return Ok(Arc::clone(device));
        }

        let device_type = spec.base_type();
        let factory = self
            .factories
            .read()
            .get(device_type)
            .cloned()
            .ok_or_else(|| UnsupportedDeviceSnafu { device: device_type.to_string() }.build())?;

        // Construct under the per-spec slot lock only; an error leaves the
        // slot empty so the next caller retries.
        let device = Arc::new(factory(spec, alloc_registry)?);
        *cell = Some(Arc::clone(&device));
        Ok(device)
    }
}

fn require_indexed(spec: &DeviceSpec, expected: &str) -> DeviceResult<usize> {
    if spec.base_type() != expected {
        return Err(svod_device::Error::DeviceUnavailable {
            reason: format!("{expected} factory called with non-{expected} spec: {spec}"),
        });
    }
    spec.device_id().ok_or_else(|| svod_device::Error::DeviceUnavailable {
        reason: format!("{expected} factory requires numeric device id: {spec}"),
    })
}

fn register_builtin_factories(registry: &DeviceFactoryRegistry) {
    // Built-in CPU factory
    registry.register_factory("CPU", Arc::new(|_spec, alloc_reg| crate::devices::cpu::create_cpu_device(alloc_reg)));

    // AMD factory (KFD-direct). Always compiled; registered as an execution
    // provider only when a supported GPU is actually present.
    if svod_device::amd::has_devices() {
        registry.register_factory(
            "AMD",
            Arc::new(|spec, alloc_reg| {
                let device_id = require_indexed(spec, "AMD")?;
                let arch = svod_device::registry::resolve_amd_arch_from_topology(device_id)?;
                crate::devices::amd::create_amd_device(alloc_reg, device_id, arch)
            }),
        );
    }

    // Metal factory. Always compiled; registered only when Apple frameworks load
    // and a default GPU exists.
    if svod_device::metal::has_devices() {
        registry.register_factory(
            "METAL",
            Arc::new(|spec, alloc_reg| {
                let device_id = require_indexed(spec, "METAL")?;
                crate::devices::metal::create_metal_device(alloc_reg, device_id)
            }),
        );
    }

    // CUDA factory. Always compiled; registered only when `libcuda.so.1` loads
    // and reports a device.
    if svod_device::cuda::has_devices() {
        registry.register_factory(
            "CUDA",
            Arc::new(|spec, alloc_reg| {
                let device_id = require_indexed(spec, "CUDA")?;
                let arch = svod_device::registry::resolve_cuda_arch(device_id)?;
                crate::devices::cuda::create_cuda_device(alloc_reg, device_id, arch)
            }),
        );
    }
}

fn register_builtin_codegen_factories(registry: &DeviceFactoryRegistry) {
    registry.register_codegen_factory(
        "CPU",
        Arc::new(|_spec, _target_arch, compiler_key| {
            for backend in [crate::CpuBackend::Clang, crate::CpuBackend::Llvm] {
                let candidate = crate::create_cpu_codegen(backend)?;
                if candidate.1.cache_key() == compiler_key {
                    return Ok(candidate);
                }
            }
            Err(svod_device::Error::DeviceUnavailable {
                reason: format!("no CPU backend matches compiler identity {compiler_key}"),
            })
        }),
    );

    registry.register_codegen_factory(
        "AMD",
        Arc::new(|spec, target_arch, _compiler_key| {
            let device_id = require_indexed(spec, "AMD")?;
            let arch = target_arch.and_then(svod_dtype::AmdArch::parse).ok_or_else(|| {
                svod_device::Error::DeviceUnavailable {
                    reason: match target_arch {
                        Some(raw) => format!("unrecognized AMD target architecture: {raw:?}"),
                        None => "AMD codegen initialization has no target architecture".into(),
                    },
                }
            })?;
            crate::create_amd_codegen(device_id, arch)
        }),
    );

    registry.register_codegen_factory(
        "METAL",
        Arc::new(|spec, target_arch, _compiler_key| {
            let device_id = require_indexed(spec, "METAL")?;
            if let Some(raw) = target_arch
                && svod_dtype::MetalFamily::parse(raw).is_none()
            {
                return Err(svod_device::Error::DeviceUnavailable {
                    reason: format!("unrecognized Metal target architecture: {raw:?}"),
                });
            }
            crate::create_metal_codegen(device_id)
        }),
    );

    registry.register_codegen_factory(
        "CUDA",
        Arc::new(|spec, target_arch, _compiler_key| {
            let device_id = require_indexed(spec, "CUDA")?;
            let arch = target_arch.and_then(|s| s.parse::<svod_dtype::CudaArch>().ok()).ok_or_else(|| {
                svod_device::Error::DeviceUnavailable {
                    reason: match target_arch {
                        Some(raw) => format!("unrecognized CUDA target architecture: {raw:?}"),
                        None => "CUDA codegen initialization has no target architecture".into(),
                    },
                }
            })?;
            crate::create_cuda_codegen(device_id, arch)
        }),
    );
}

impl Default for DeviceFactoryRegistry {
    fn default() -> Self {
        Self::new()
    }
}

/// Global device factory registry.
///
/// Lazily initialized on first access with built-in device and codegen factories
/// registered through the public registration API.
///
/// # Example
///
/// ```ignore
/// let device = svod_runtime::DEVICE_FACTORIES
///     .device(&DeviceSpec::cpu(), svod_device::registry::registry())?;
/// ```
pub static DEVICE_FACTORIES: LazyLock<DeviceFactoryRegistry> = LazyLock::new(DeviceFactoryRegistry::new);
