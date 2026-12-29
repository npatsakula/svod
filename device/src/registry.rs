use std::collections::{HashMap, HashSet};
use std::sync::{Arc, LazyLock};

use parking_lot::{Mutex, RwLock};
use snafu::OptionExt;

pub use svod_dtype::DeviceSpec;
use svod_dtype::{DType, ScalarDType};

use crate::allocator::{Allocator, BufferPool, CpuAllocator, DiskAllocator};
use crate::error::{DeviceUnavailableSnafu, InvalidDeviceSnafu, Result};

/// Factory creating a base [`Allocator`] for a [`DeviceSpec`].
pub type AllocatorFactory = Arc<dyn Fn(&DeviceSpec) -> Result<Arc<dyn Allocator>> + Send + Sync>;

/// Parser for the raw suffix after the first `':'` in a device specification string.
pub type InstanceParser = fn(Option<&str>) -> Result<DeviceSpec>;

/// Hook reporting the set of scalar storage dtypes supported by a [`DeviceSpec`].
pub type StorageDTypesHook = Arc<dyn Fn(&DeviceSpec) -> HashSet<ScalarDType> + Send + Sync>;

/// Hook reporting the preferred default compute [`DType`] for a [`DeviceSpec`].
pub type PreferredComputeDTypeHook = Arc<dyn Fn(&DeviceSpec) -> DType + Send + Sync>;

/// Registration metadata and allocator factory for a device family.
///
/// Built-in backends (`CPU`, `CUDA`, `AMD`, `METAL`, `WEBGPU`, `DISK`) and
/// out-of-tree accelerator plugins register through this exact struct via
/// [`register_device_class`].
#[derive(Clone)]
pub struct DeviceClass {
    /// Canonical uppercase device family name (e.g. `"CPU"`, `"AMD"`, `"ANE"`).
    pub name: &'static str,
    /// Case-insensitive aliases that resolve to this class (e.g. `&["HIP"]` for `"AMD"`).
    pub aliases: &'static [&'static str],
    /// Maximum buffer arguments per kernel, or `None` if unlimited.
    pub max_buffers: Option<usize>,
    /// Optional custom parser for the raw suffix after the first `':'` (preserving case).
    /// When `None`, defaults to indexed devices: `NAME` -> index 0, `NAME:N` -> index `N`.
    pub parse_instance: Option<InstanceParser>,
    /// Allocator constructor for a [`DeviceSpec`] belonging to this class.
    pub create_allocator: AllocatorFactory,
    /// Whether [`DeviceRegistry`] wraps the allocator in [`BufferPool`].
    pub use_buffer_pool: bool,
    /// Whether devices in this class provide a SIMT `KernelBackend`.
    ///
    /// `true` for CPU, GPU (CUDA/AMD/Metal/WebGPU), and hybrid accelerators that
    /// compile both kernels and whole subgraphs. `false` for graph-only NPUs
    /// (e.g. Apple Neural Engine) and storage-only classes (`DISK`): Svod's
    /// core scheduler automatically routes any unclaimed ops on `false`
    /// devices to `companion_device` with explicit `Op::Copy` boundaries.
    pub has_kernel_backend: bool,
    /// Optional hook returning the scalar storage dtypes supported by a device
    /// in this class. When `None`, callers fall back to the default CPU set.
    pub supported_storage_dtypes: Option<StorageDTypesHook>,
    /// Optional hook returning the preferred default compute dtype for a device
    /// in this class (e.g. `BFloat16` on bf16-capable hardware, `Float32` on
    /// pre-Ampere CUDA). When `None`, callers fall back to `BFloat16`.
    pub preferred_compute_dtype: Option<PreferredComputeDTypeHook>,
}

impl std::fmt::Debug for DeviceClass {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DeviceClass")
            .field("name", &self.name)
            .field("aliases", &self.aliases)
            .field("max_buffers", &self.max_buffers)
            .field("use_buffer_pool", &self.use_buffer_pool)
            .field("has_kernel_backend", &self.has_kernel_backend)
            .finish_non_exhaustive()
    }
}

/// Extension trait for [`DeviceSpec`] to add registry-backed parsing.
///
/// Lives in the device crate because parsing queries registered [`DeviceClass`]es
/// and reports this crate's error type.
pub trait DeviceSpecExt {
    /// Parse a device string into a [`DeviceSpec`] using the global [`DeviceRegistry`].
    ///
    /// Examples:
    /// - `"CPU"` -> `DeviceSpec::cpu()`
    /// - `"CUDA:0"` -> `DeviceSpec::cuda(0)`
    /// - `"cuda"` -> `DeviceSpec::cuda(0)` (default to device 0)
    /// - `"HIP:1"` -> `DeviceSpec::amd(1)`
    /// - `"DISK:/path/to/file"` -> `DeviceSpec::disk("/path/to/file")`
    fn parse(s: &str) -> Result<DeviceSpec>;
}

impl DeviceSpecExt for DeviceSpec {
    fn parse(s: &str) -> Result<Self> {
        registry().parse_spec(s)
    }
}

type AllocatorSlot = Arc<Mutex<Option<Arc<dyn Allocator>>>>;

pub struct DeviceRegistry {
    devices: RwLock<HashMap<DeviceSpec, AllocatorSlot>>,
    classes: RwLock<HashMap<String, Arc<DeviceClass>>>,
}

impl Default for DeviceRegistry {
    fn default() -> Self {
        Self::new()
    }
}

impl DeviceRegistry {
    /// Create a registry populated with all built-in device classes through the
    /// same [`register_class`](Self::register_class) API used by external plugins.
    pub fn new() -> Self {
        let reg = Self { devices: RwLock::new(HashMap::new()), classes: RwLock::new(HashMap::new()) };
        register_builtin_classes(&reg);
        reg
    }

    /// Register (or replace) a [`DeviceClass`] and all of its aliases.
    pub fn register_class(&self, class: DeviceClass) {
        let canonical = class.name.to_ascii_uppercase();
        let entry = Arc::new(class);
        {
            let mut classes = self.classes.write();
            classes.insert(canonical.clone(), Arc::clone(&entry));
            for alias in entry.aliases {
                classes.insert(alias.to_ascii_uppercase(), Arc::clone(&entry));
            }
        }
        // Drop any cached allocators for this class so a re-registered factory takes effect.
        self.devices.write().retain(|spec, _| spec.base_type() != canonical);
    }

    /// Look up a registered [`DeviceClass`] by canonical name or alias (case-insensitive).
    pub fn class(&self, name: &str) -> Option<Arc<DeviceClass>> {
        self.classes.read().get(&name.to_ascii_uppercase()).cloned()
    }

    /// Directly register a pre-constructed allocator instance for `spec`.
    pub fn register_allocator(&self, spec: DeviceSpec, allocator: Arc<dyn Allocator>) {
        self.devices.write().insert(spec, Arc::new(Mutex::new(Some(allocator))));
    }

    /// Parse a device specification string against this registry's classes.
    pub fn parse_spec(&self, s: &str) -> Result<DeviceSpec> {
        let (raw_kind, raw_suffix) = match s.split_once(':') {
            Some((kind, suffix)) => (kind, Some(suffix)),
            None => (s, None),
        };
        if raw_kind.is_empty() || !raw_kind.is_ascii() {
            return InvalidDeviceSnafu { device: s }.fail();
        }
        let kind_upper = raw_kind.to_ascii_uppercase();
        let class = self.classes.read().get(&kind_upper).cloned().context(InvalidDeviceSnafu { device: s })?;

        if let Some(parse) = class.parse_instance {
            return parse(raw_suffix);
        }

        let device_id = match raw_suffix {
            None => 0,
            Some(id_str) => id_str.parse::<usize>().ok().context(InvalidDeviceSnafu { device: s })?,
        };
        Ok(DeviceSpec::indexed(class.name, device_id))
    }

    /// Query `max_buffers` for a device from its registered [`DeviceClass`].
    ///
    /// Returns `Some(limit)` if the device's class is registered, or `None` if unknown.
    pub fn max_buffers(&self, spec: &DeviceSpec) -> Option<Option<usize>> {
        self.classes.read().get(spec.base_type()).map(|class| class.max_buffers)
    }

    /// Query whether `spec`'s registered [`DeviceClass`] provides a SIMT
    /// `KernelBackend` (defaults to `true` for unregistered test classes).
    pub fn has_kernel_backend(&self, spec: &DeviceSpec) -> bool {
        self.classes.read().get(spec.base_type()).is_none_or(|class| class.has_kernel_backend)
    }

    /// Query the supported scalar storage dtypes for `spec` from its registered
    /// [`DeviceClass`] hook, or `None` if the class is unregistered or provides no hook.
    pub fn supported_storage_dtypes(&self, spec: &DeviceSpec) -> Option<HashSet<ScalarDType>> {
        let hook = self.classes.read().get(spec.base_type())?.supported_storage_dtypes.clone()?;
        Some(hook(spec))
    }

    /// Query the preferred compute dtype for `spec` from its registered
    /// [`DeviceClass`] hook, or `None` if the class is unregistered or provides no hook.
    pub fn preferred_compute_dtype(&self, spec: &DeviceSpec) -> Option<DType> {
        let hook = self.classes.read().get(spec.base_type())?.preferred_compute_dtype.clone()?;
        Some(hook(spec))
    }

    /// Get or create a device allocator.
    pub fn get(&self, spec: &DeviceSpec) -> Result<Arc<dyn Allocator>> {
        let slot = {
            let devices = self.devices.read();
            devices.get(spec).cloned()
        };
        let slot = match slot {
            Some(slot) => slot,
            None => {
                let mut devices = self.devices.write();
                Arc::clone(devices.entry(*spec).or_insert_with(|| Arc::new(Mutex::new(None))))
            }
        };

        let mut guard = slot.lock();
        if let Some(allocator) = guard.as_ref() {
            return Ok(Arc::clone(allocator));
        }

        let allocator = self.create_allocator(spec)?;
        *guard = Some(Arc::clone(&allocator));
        Ok(allocator)
    }

    /// Get a device by parsing a device string.
    pub fn get_device(&self, device: &str) -> Result<Arc<dyn Allocator>> {
        let spec = self.parse_spec(device)?;
        self.get(&spec)
    }

    fn create_allocator(&self, spec: &DeviceSpec) -> Result<Arc<dyn Allocator>> {
        let class = self
            .classes
            .read()
            .get(spec.base_type())
            .cloned()
            .with_context(|| InvalidDeviceSnafu { device: spec.canonicalize() })?;

        let base = (class.create_allocator)(spec)?;
        if class.use_buffer_pool { Ok(Arc::new(BufferPool::new(base))) } else { Ok(base) }
    }
}

fn parse_cpu_instance(suffix: Option<&str>) -> Result<DeviceSpec> {
    match suffix {
        None | Some("0") => Ok(DeviceSpec::cpu()),
        Some(other) => InvalidDeviceSnafu { device: format!("CPU:{other}") }.fail(),
    }
}

fn parse_webgpu_instance(suffix: Option<&str>) -> Result<DeviceSpec> {
    match suffix {
        None => Ok(DeviceSpec::webgpu()),
        Some(other) => InvalidDeviceSnafu { device: format!("WEBGPU:{other}") }.fail(),
    }
}

fn parse_disk_instance(suffix: Option<&str>) -> Result<DeviceSpec> {
    match suffix {
        Some(path) => Ok(DeviceSpec::disk(path)),
        None => InvalidDeviceSnafu { device: "DISK" }.fail(),
    }
}

fn common_storage_dtypes() -> HashSet<ScalarDType> {
    use ScalarDType::*;
    [Bool, Int8, UInt8, Int16, UInt16, Int32, UInt32, Int64, UInt64, Float16, BFloat16, Float32, Float64]
        .into_iter()
        .collect()
}

fn fp8_storage_dtypes() -> HashSet<ScalarDType> {
    let mut ret = common_storage_dtypes();
    ret.extend([ScalarDType::FP8E4M3, ScalarDType::FP8E5M2]);
    ret
}

fn pre_bf16_storage_dtypes() -> HashSet<ScalarDType> {
    let mut ret = common_storage_dtypes();
    ret.remove(&ScalarDType::BFloat16);
    ret
}

fn metal_storage_dtypes() -> HashSet<ScalarDType> {
    let mut ret = common_storage_dtypes();
    ret.remove(&ScalarDType::Float64);
    ret
}

fn webgpu_storage_dtypes() -> HashSet<ScalarDType> {
    use ScalarDType::*;
    [Bool, Int8, UInt8, Int16, UInt16, Int32, UInt32, Float32].into_iter().collect()
}

fn register_builtin_classes(reg: &DeviceRegistry) {
    let bf16_compute: PreferredComputeDTypeHook = Arc::new(|_| DType::BFloat16);

    reg.register_class(DeviceClass {
        name: "CPU",
        aliases: &[],
        max_buffers: None,
        parse_instance: Some(parse_cpu_instance),
        create_allocator: Arc::new(|_| Ok(Arc::new(CpuAllocator))),
        use_buffer_pool: true,
        has_kernel_backend: true,
        supported_storage_dtypes: Some(Arc::new(|_| common_storage_dtypes())),
        preferred_compute_dtype: Some(Arc::clone(&bf16_compute)),
    });

    reg.register_class(DeviceClass {
        name: "CUDA",
        aliases: &["GPU"],
        max_buffers: Some(128),
        parse_instance: None,
        create_allocator: Arc::new(|spec| {
            let device_id = spec.device_id().with_context(|| InvalidDeviceSnafu { device: spec.canonicalize() })?;
            Ok(Arc::new(crate::cuda::CudaAllocator::new(device_id)?))
        }),
        use_buffer_pool: true,
        has_kernel_backend: true,
        supported_storage_dtypes: Some(Arc::new(|spec| {
            if let Some(device_id) = spec.device_id()
                && let Ok(arch) = resolve_cuda_arch(device_id)
                && !arch.has_bf16_mma()
            {
                pre_bf16_storage_dtypes()
            } else {
                common_storage_dtypes()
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

    reg.register_class(DeviceClass {
        name: "AMD",
        aliases: &["HIP"],
        max_buffers: Some(128),
        parse_instance: None,
        create_allocator: Arc::new(|spec| {
            let device_id = spec.device_id().with_context(|| InvalidDeviceSnafu { device: spec.canonicalize() })?;
            Ok(Arc::new(crate::amd::AmdAllocator::new(device_id)?))
        }),
        use_buffer_pool: true,
        has_kernel_backend: true,
        supported_storage_dtypes: Some(Arc::new(|spec| {
            if let Some(device_id) = spec.device_id()
                && let Ok(arch) = resolve_amd_arch_from_topology(device_id)
                && (matches!(arch, svod_dtype::AmdArch::Gfx942 | svod_dtype::AmdArch::Gfx950) || arch.is_rdna4())
            {
                fp8_storage_dtypes()
            } else {
                common_storage_dtypes()
            }
        })),
        preferred_compute_dtype: Some(Arc::clone(&bf16_compute)),
    });

    reg.register_class(DeviceClass {
        name: "METAL",
        aliases: &[],
        max_buffers: Some(31),
        parse_instance: None,
        create_allocator: Arc::new(|spec| {
            let device_id = spec.device_id().with_context(|| InvalidDeviceSnafu { device: spec.canonicalize() })?;
            Ok(Arc::new(crate::metal::MetalAllocator::new(device_id)?))
        }),
        use_buffer_pool: true,
        has_kernel_backend: true,
        supported_storage_dtypes: Some(Arc::new(|_| metal_storage_dtypes())),
        preferred_compute_dtype: Some(Arc::clone(&bf16_compute)),
    });

    reg.register_class(DeviceClass {
        name: "WEBGPU",
        aliases: &[],
        max_buffers: Some(8),
        parse_instance: Some(parse_webgpu_instance),
        create_allocator: Arc::new(|_| {
            DeviceUnavailableSnafu { reason: "WebGPU allocator is not yet implemented" }.fail()
        }),
        use_buffer_pool: false,
        has_kernel_backend: true,
        supported_storage_dtypes: Some(Arc::new(|_| webgpu_storage_dtypes())),
        preferred_compute_dtype: Some(Arc::clone(&bf16_compute)),
    });

    reg.register_class(DeviceClass {
        name: "DISK",
        aliases: &[],
        max_buffers: None,
        parse_instance: Some(parse_disk_instance),
        create_allocator: Arc::new(|spec| {
            let path = spec.disk_path().with_context(|| InvalidDeviceSnafu { device: spec.canonicalize() })?;
            Ok(Arc::new(DiskAllocator::new(path.to_path_buf())))
        }),
        use_buffer_pool: false,
        has_kernel_backend: false,
        supported_storage_dtypes: Some(Arc::new(|_| common_storage_dtypes())),
        preferred_compute_dtype: Some(bf16_compute),
    });
}

fn parse_env_from_registry(s: &str) -> std::result::Result<DeviceSpec, String> {
    registry().parse_spec(s).map_err(|e| e.to_string())
}

fn max_buffers_from_registry(spec: &DeviceSpec) -> Option<Option<usize>> {
    registry().max_buffers(spec)
}

/// Global device registry instance.
static REGISTRY: LazyLock<DeviceRegistry> = LazyLock::new(|| {
    let reg = DeviceRegistry::new();
    svod_dtype::set_max_buffers_hook(max_buffers_from_registry);
    svod_dtype::default_device::set_device_parser(parse_env_from_registry);
    reg
});

/// Get the global device registry.
pub fn registry() -> &'static DeviceRegistry {
    &REGISTRY
}

/// Register a [`DeviceClass`] in the global device registry.
///
/// Automatically connects `svod-dtype`'s `SVOD_DEVICE` parser and `max_buffers`
/// hooks to the registry so external device classes work everywhere once registered.
pub fn register_device_class(class: DeviceClass) {
    registry().register_class(class);
}

/// Look up a registered [`DeviceClass`] by name or alias in the global registry.
pub fn device_class(name: &str) -> Option<Arc<DeviceClass>> {
    registry().class(name)
}

/// Query whether `spec`'s registered [`DeviceClass`] provides a SIMT
/// `KernelBackend` (defaults to `true` for unregistered test classes).
pub fn has_kernel_backend(spec: &DeviceSpec) -> bool {
    registry().has_kernel_backend(spec)
}

/// Query the supported scalar storage dtypes for `spec` from its registered
/// [`DeviceClass`] hook, or `None` if unregistered or unspecified.
pub fn supported_storage_dtypes(spec: &DeviceSpec) -> Option<HashSet<ScalarDType>> {
    registry().supported_storage_dtypes(spec)
}

/// Query the preferred compute dtype for `spec` from its registered
/// [`DeviceClass`] hook, or `None` if unregistered or unspecified.
pub fn preferred_compute_dtype(spec: &DeviceSpec) -> Option<DType> {
    registry().preferred_compute_dtype(spec)
}

/// Directly register an allocator instance for `spec` in the global registry.
pub fn register_allocator(spec: DeviceSpec, allocator: Arc<dyn Allocator>) {
    registry().register_allocator(spec, allocator);
}

/// Convenience function to get a device allocator by string.
pub fn get_device(device: &str) -> Result<Arc<dyn Allocator>> {
    registry().get_device(device)
}

/// Convenience function to get CPU allocator.
pub fn cpu() -> Result<Arc<dyn Allocator>> {
    registry().get(&DeviceSpec::cpu())
}

/// Read the gfx arch of AMD device `device_id` from KFD topology.
pub fn resolve_amd_arch_from_topology(device_id: usize) -> Result<svod_dtype::AmdArch> {
    let nodes = crate::amd::topology::enumerate();
    let node = nodes.get(device_id).ok_or_else(|| crate::error::Error::NoAmdGpu {
        reason: format!("device_id {device_id} out of range; {} GPU node(s) present", nodes.len()),
    })?;
    svod_dtype::AmdArch::from_gfx_target_version(node.gfx_target_version).ok_or_else(|| {
        crate::error::Error::DeviceUnavailable {
            reason: format!("unsupported gfx_target_version {} on AMD device {device_id}", node.gfx_target_version),
        }
    })
}

/// The compute capability of CUDA device `device_id`, read from the opened
/// (cached) device; the CUDA counterpart of [`resolve_amd_arch_from_topology`].
pub fn resolve_cuda_arch(device_id: usize) -> Result<svod_dtype::CudaArch> {
    Ok(crate::cuda::CudaDevice::open(device_id)?.arch())
}

/// The Apple GPU family of Metal device `device_id`, read from the opened
/// (cached) device; the Metal counterpart of [`resolve_amd_arch_from_topology`].
pub fn resolve_metal_family(device_id: usize) -> Result<svod_dtype::MetalFamily> {
    Ok(crate::metal::MetalDevice::open(device_id)?.family())
}

/// The bytes of memory CUDA device `device_id` holds in all, read from the
/// opened (cached) device.
pub fn resolve_cuda_memory(device_id: usize) -> Result<usize> {
    Ok(crate::cuda::CudaDevice::open(device_id)?.memory_info()?.1)
}

/// The static limits of CUDA device `device_id`, read from the opened
/// (cached) device.
pub fn resolve_cuda_limits(device_id: usize) -> Result<crate::cuda::CudaLimits> {
    Ok(*crate::cuda::CudaDevice::open(device_id)?.limits())
}

/// The driver's name for CUDA device `device_id`, read from the opened
/// (cached) device.
pub fn resolve_cuda_name(device_id: usize) -> Result<String> {
    Ok(crate::cuda::CudaDevice::open(device_id)?.name().to_string())
}
