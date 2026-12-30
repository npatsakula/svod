//! CPU device implementation with selectable JIT backends.
//!
//! This module provides a Device instance for CPU execution using either:
//! - LLVM IR codegen (default): compiled in-process through libLLVM, falling
//!   back to `clang -x ir` when the library is not found
//! - Clang C codegen: human-readable source, useful for debugging kernels
//!
//! The backend can be selected via:
//! - `SVOD_CPU_BACKEND` environment variable ("clang" or "llvm")
//! - Explicit `create_cpu_device_with_backend()` call

use std::collections::HashMap;
use std::sync::Arc;

use parking_lot::RwLock;
use std::sync::LazyLock;
use svod_device::Result;
use svod_device::cpu_profile::CpuNodeProfile;
use svod_device::device::{Compiler, Device, OptimizerProfile, Program, ProgramSpec, Renderer, RuntimeFactory};
use svod_device::registry::DeviceRegistry;
use svod_dtype::DeviceSpec;
use svod_ir::UOp;

use svod_runtime::clang::ClangToolchain;
use svod_runtime::object_cache::{CompilerIdentity, OBJECT_CACHE_SCHEMA, ObjectCache, ObjectCacheKey};

use crate::LlvmKernel;
use crate::clang::{ClangKernel, c_object_flags, compile_c_object, validate_c_object};
use crate::dispatch::KernelCif;

/// CPU backend selection.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum CpuBackend {
    /// Clang C codegen backend: C source compiled by `clang -c`.
    Clang,
    /// LLVM IR backend (default): in-process libLLVM, or `clang -x ir` as fallback.
    #[default]
    Llvm,
}

impl CpuBackend {
    /// Accepted `SVOD_CPU_BACKEND` spellings.
    const SPELLINGS: &str = "clang, CLANG, llvm, LLVM";

    /// Parse a `SVOD_CPU_BACKEND` value; `None` for anything but `SPELLINGS`.
    pub fn parse(value: &str) -> Option<Self> {
        match value {
            "clang" | "CLANG" => Some(CpuBackend::Clang),
            "llvm" | "LLVM" => Some(CpuBackend::Llvm),
            _ => None,
        }
    }

    /// Select the backend from `SVOD_CPU_BACKEND`. Unset or empty selects the
    /// default (LLVM); an unrecognised value warns and selects it too.
    pub fn from_env() -> Self {
        let value = std::env::var_os("SVOD_CPU_BACKEND").unwrap_or_default();
        let value = value.to_string_lossy();
        if value.is_empty() {
            return Self::default();
        }
        Self::parse(&value).unwrap_or_else(|| {
            tracing::warn!(
                %value,
                accepted = Self::SPELLINGS,
                "unrecognised SVOD_CPU_BACKEND, using the default {:?} backend",
                Self::default()
            );
            Self::default()
        })
    }
}

// =============================================================================
// Per-node scoped thread pool & parallel execution
// =============================================================================

/// Build a scoped `rayon::ThreadPool` owned by a single `CPU:k` device.
///
/// Worker threads are pinned to `profile.p_cores` (Linux `sched_setaffinity` +
/// `set_mempolicy(MPOL_PREFERRED, node_k)` on multi-NUMA hosts; macOS
/// `QOS_CLASS_USER_INTERACTIVE` so Apple Silicon keeps workers on P-cores).
fn build_node_thread_pool(profile: &CpuNodeProfile) -> Result<Arc<rayon::ThreadPool>> {
    let num_threads = profile.effective_threads().max(1);
    let node_id = profile.numa_node;
    let total_nodes = profile.total_numa_nodes;
    let p_cores = profile.p_cores.clone();

    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(num_threads)
        .thread_name(move |idx| format!("svod-cpu{node_id}-{idx}"))
        .start_handler(move |idx| {
            pin_worker_thread(node_id, total_nodes, &p_cores, idx);
        })
        .build()
        .map_err(|e| svod_device::Error::Runtime {
            message: format!("failed to build thread pool for CPU:{node_id}: {e}"),
        })?;
    Ok(Arc::new(pool))
}

#[cfg(target_os = "linux")]
fn pin_worker_thread(numa_node: u32, total_nodes: u32, p_cores: &[u32], worker_idx: usize) {
    if !p_cores.is_empty() {
        let cpu_id = p_cores[worker_idx % p_cores.len()] as usize;
        if cpu_id < (libc::CPU_SETSIZE as usize) {
            unsafe {
                let mut set: libc::cpu_set_t = std::mem::zeroed();
                libc::CPU_ZERO(&mut set);
                libc::CPU_SET(cpu_id, &mut set);
                let _ = libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &set);
            }
        }
    }
    if total_nodes > 1 {
        const MPOL_PREFERRED: libc::c_int = 1;
        let bits_per_word = usize::BITS as usize;
        let word_idx = (numa_node as usize) / bits_per_word;
        let bit_idx = (numa_node as usize) % bits_per_word;
        let mut mask = vec![0usize; word_idx + 1];
        mask[word_idx] = 1usize << bit_idx;
        let maxnode = ((numa_node as usize) + 2) as libc::c_ulong;
        unsafe {
            let _ = libc::syscall(libc::SYS_set_mempolicy, MPOL_PREFERRED, mask.as_ptr(), maxnode);
        }
    }
}

#[cfg(target_os = "macos")]
fn pin_worker_thread(_numa_node: u32, _total_nodes: u32, _p_cores: &[u32], _worker_idx: usize) {
    // Request P-core scheduling on Apple Silicon hybrid CPUs so E-core stragglers
    // do not stall parallel dispatches.
    unsafe {
        let _ = libc::pthread_set_qos_class_self_np(libc::qos_class_t::QOS_CLASS_USER_INTERACTIVE, 0);
    }
}

#[cfg(not(any(target_os = "linux", target_os = "macos")))]
fn pin_worker_thread(_numa_node: u32, _total_nodes: u32, _p_cores: &[u32], _worker_idx: usize) {}

/// Execute a kernel function pointer in parallel across `pool`.
///
/// # Safety
///
/// Buffer safety is guaranteed by the shift_to() transformation:
/// - Each core_id maps to disjoint output indices
/// - Index formula: `output[core_id * chunk_size + local_idx]`
///
/// Same buffer pointers can be safely passed to all threads because:
/// 1. Input buffers: Read-only access (no data race)
/// 2. Output buffers: Disjoint write regions per thread
unsafe fn execute_parallel(
    pool: &rayon::ThreadPool,
    cif: &KernelCif,
    fn_ptr: *const (),
    buffers: &[u64],
    vals: &[i64],
    var_names: &[String],
    core_count: usize,
) -> Result<()> {
    use rayon::prelude::*;

    let core_id_idx = var_names.iter().position(|n| n == "core_id").ok_or_else(|| svod_device::Error::Runtime {
        message: "parallel CPU launch requires core_id runtime variable".to_string(),
    })?;
    let fn_ptr_usize = fn_ptr as usize;

    // Nested parallelism policy: if we're already inside any rayon worker
    // thread (this pool, the global pool, or a caller's custom pool), run
    // inline instead of calling `pool.install(...)`. Crossing pools from a
    // rayon worker invokes `Registry::in_worker_cross`, which steals unrelated
    // tasks from the caller's pool on the same stack and can self-deadlock any
    // non-reentrant lock held by the caller.
    if pool.current_thread_index().is_some() || rayon::current_thread_index().is_some() {
        for core_id in 0..core_count {
            unsafe {
                cif.dispatch(fn_ptr_usize as *const (), buffers, vals, Some((core_id_idx, core_id)))?;
            }
        }
        return Ok(());
    }

    pool.install(|| {
        (0..core_count).into_par_iter().try_for_each(|core_id| -> Result<()> {
            unsafe {
                cif.dispatch(fn_ptr_usize as *const (), buffers, vals, Some((core_id_idx, core_id)))?;
            }
            Ok(())
        })
    })?;

    Ok(())
}

// =============================================================================
// Shared kernel execution
// =============================================================================

/// Execute a kernel: parallel if global_size > 1, otherwise single-threaded.
unsafe fn execute_kernel(
    pool: &rayon::ThreadPool,
    cif: &KernelCif,
    fn_ptr: *const (),
    buffers: &[u64],
    vals: &[i64],
    var_names: &[String],
    global_size: Option<[usize; 3]>,
) -> Result<()> {
    let core_count = global_size.map(|[tc, _, _]| tc).filter(|&tc| tc > 1);
    if let Some(count) = core_count {
        unsafe { execute_parallel(pool, cif, fn_ptr, buffers, vals, var_names, count) }
    } else {
        unsafe { cif.dispatch(fn_ptr, buffers, vals, None)? };
        Ok(())
    }
}

// =============================================================================
// Clang Backend
// =============================================================================

/// Clang program wrapper implementing the Program trait.
struct ClangProgram {
    kernel: ClangKernel,
    pool: Arc<rayon::ThreadPool>,
}

impl Program for ClangProgram {
    unsafe fn execute(
        &self,
        buffers: &[u64],
        vals: &[i64],
        global_size: Option<[usize; 3]>,
        _local_size: Option<[usize; 3]>,
        _wait: bool,
    ) -> Result<()> {
        unsafe {
            execute_kernel(
                &self.pool,
                self.kernel.cif(),
                self.kernel.fn_ptr(),
                buffers,
                vals,
                self.kernel.var_names(),
                global_size,
            )
        }
    }

    fn name(&self) -> &str {
        self.kernel.name()
    }
}

/// Clang renderer wrapper implementing the Renderer trait.
struct ClangRendererWrapper {
    device: DeviceSpec,
    profile: Arc<CpuNodeProfile>,
}

fn renderer_supported_ops() -> svod_ir::RendererOps {
    let mut ops = svod_ir::RendererOps::all();
    ops.binary.remove(&svod_ir::BinaryOp::Threefry);
    ops.binary.remove(&svod_ir::BinaryOp::Max);
    ops
}

fn llvm_renderer_supported_ops() -> svod_ir::RendererOps {
    let mut ops = renderer_supported_ops();
    ops.unary.remove(&svod_ir::UnaryOp::Erf);
    ops
}

impl Renderer for ClangRendererWrapper {
    fn render(&self, ast: &Arc<UOp>, name: Option<&str>) -> Result<ProgramSpec> {
        let rendered = svod_codegen::c::render(ast, name.or(Some("kernel")))
            .map_err(|e| svod_device::Error::Runtime { message: format!("C rendering failed: {}", e) })?;

        Ok(svod_runtime::devices::program_spec(&rendered, &self.device, ast))
    }

    fn device(&self) -> &DeviceSpec {
        &self.device
    }

    fn supported_ops(&self) -> svod_ir::RendererOps {
        renderer_supported_ops()
    }

    fn optimizer_spec(&self) -> Option<svod_device::OptimizerSpec> {
        Some(svod_schedule::OptimizerRenderer::cpu_for_profile(&self.profile).to_spec(false))
    }
}

/// Clang compiler. Unlike LLVM JIT, this boundary emits reusable object bytes;
/// the runtime factory only validates and loads those bytes.
struct ClangCompiler {
    cache: Option<Arc<ObjectCache>>,
    toolchain: ClangToolchain,
    flags: Vec<String>,
    identity: CompilerIdentity,
    cache_key: String,
}

impl Compiler for ClangCompiler {
    fn compile(&self, spec: &ProgramSpec) -> Result<svod_device::device::CompiledSpec> {
        let key = ObjectCacheKey::new(spec.src.as_bytes(), self.identity.clone());
        let bytes = if let Some(cache) = &self.cache {
            cache.get_or_compile(
                &key,
                |bytes| validate_c_object(bytes, &spec.name),
                || compile_c_object(&self.toolchain, &spec.src, &self.flags),
            )
        } else {
            compile_c_object(&self.toolchain, &spec.src, &self.flags)
                .and_then(|bytes| validate_c_object(&bytes, &spec.name).map(|()| bytes))
        }
        .map_err(runtime_as_device)?;
        let mut compiled = svod_device::device::CompiledSpec::from_bytes(
            spec.name.clone(),
            bytes,
            spec.ast.clone(),
            spec.abi.clone(),
        )?;
        compiled.global_size = spec.global_size.clone();
        compiled.local_size = spec.local_size.clone();
        Ok(compiled)
    }

    fn cache_key(&self) -> &str {
        &self.cache_key
    }
}

/// Runtime factory for creating Clang programs.
fn create_clang_program(
    pool: &Arc<rayon::ThreadPool>,
    spec: &svod_device::device::CompiledSpec,
) -> Result<Box<dyn Program>> {
    svod_device::device::validate_abi_descriptors(&spec.abi, spec.buf_count, &spec.var_names)?;
    if spec.bytes.is_empty() {
        return Err(svod_device::Error::Runtime { message: "Clang backend requires compiled object bytes".into() });
    }
    let kernel = ClangKernel::load_object_with_abi(&spec.bytes, &spec.name, spec.var_names.clone(), &spec.abi)
        .map_err(|e| svod_device::Error::Runtime { message: format!("Clang object load failed: {e}") })?;

    Ok(Box::new(ClangProgram { kernel, pool: Arc::clone(pool) }))
}

// =============================================================================
// LLVM Backend
// =============================================================================

/// LLVM program wrapper implementing the Program trait.
struct LlvmProgram {
    kernel: LlvmKernel,
    pool: Arc<rayon::ThreadPool>,
}

impl Program for LlvmProgram {
    unsafe fn execute(
        &self,
        buffers: &[u64],
        vals: &[i64],
        global_size: Option<[usize; 3]>,
        _local_size: Option<[usize; 3]>,
        _wait: bool,
    ) -> Result<()> {
        unsafe {
            execute_kernel(
                &self.pool,
                self.kernel.cif(),
                self.kernel.fn_ptr(),
                buffers,
                vals,
                self.kernel.var_names(),
                global_size,
            )
        }
    }

    fn name(&self) -> &str {
        self.kernel.name()
    }
}

/// LLVM-text compiler; objects come from libLLVM in process or from clang.
struct LlvmCompiler {
    cache: Option<Arc<ObjectCache>>,
    producer: crate::llvm::LlvmObjectProducer,
    identity: CompilerIdentity,
    cache_key: String,
}

impl Compiler for LlvmCompiler {
    fn compile(&self, spec: &svod_device::device::ProgramSpec) -> Result<svod_device::device::CompiledSpec> {
        let key = ObjectCacheKey::new(spec.src.as_bytes(), self.identity.clone());
        let bytes = if let Some(cache) = &self.cache {
            cache.get_or_compile(
                &key,
                |bytes| crate::clang::validate_relocatable_object(bytes, &spec.name),
                || self.producer.compile(&spec.src),
            )
        } else {
            self.producer
                .compile(&spec.src)
                .and_then(|bytes| crate::clang::validate_relocatable_object(&bytes, &spec.name).map(|()| bytes))
        }
        .map_err(runtime_as_device)?;
        let mut compiled = svod_device::device::CompiledSpec::from_bytes(
            spec.name.clone(),
            bytes,
            spec.ast.clone(),
            spec.abi.clone(),
        )?;
        compiled.global_size = spec.global_size.clone();
        compiled.local_size = spec.local_size.clone();
        Ok(compiled)
    }

    fn cache_key(&self) -> &str {
        &self.cache_key
    }
}

/// LLVM renderer wrapper implementing the Renderer trait.
struct LlvmRendererWrapper {
    device: DeviceSpec,
    profile: Arc<CpuNodeProfile>,
}

impl Renderer for LlvmRendererWrapper {
    fn render(&self, ast: &Arc<UOp>, name: Option<&str>) -> Result<ProgramSpec> {
        let rendered = svod_codegen::llvm::text::render(ast, name.or(Some("kernel")))
            .map_err(|e| svod_device::Error::Runtime { message: format!("LLVM rendering failed: {}", e) })?;

        Ok(svod_runtime::devices::program_spec(&rendered, &self.device, ast))
    }

    fn device(&self) -> &DeviceSpec {
        &self.device
    }

    fn supported_ops(&self) -> svod_ir::RendererOps {
        llvm_renderer_supported_ops()
    }

    fn extra_matcher(&self) -> Option<svod_ir::pattern::TypedPatternMatcher<()>> {
        Some(svod_codegen::llvm::cpu_extra_matcher())
    }

    fn optimizer_spec(&self) -> Option<svod_device::OptimizerSpec> {
        Some(svod_schedule::OptimizerRenderer::cpu_for_profile(&self.profile).to_spec(false))
    }
}

/// Runtime factory for creating LLVM programs.
fn create_llvm_program(
    pool: &Arc<rayon::ThreadPool>,
    spec: &svod_device::device::CompiledSpec,
) -> Result<Box<dyn Program>> {
    svod_device::device::validate_abi_descriptors(&spec.abi, spec.buf_count, &spec.var_names)?;
    if spec.bytes.is_empty() {
        return Err(svod_device::Error::Runtime { message: "LLVM backend requires compiled object bytes".into() });
    }
    let kernel =
        crate::LlvmKernel::load_object_with_abi(&spec.bytes, &spec.name, &spec.name, spec.var_names.clone(), &spec.abi)
            .map_err(|e| svod_device::Error::Runtime { message: format!("LLVM JIT compilation failed: {}", e) })?;

    Ok(Box::new(LlvmProgram { kernel, pool: Arc::clone(pool) }))
}

// =============================================================================
// Public API
// =============================================================================

/// Create the default `CPU:0` device with the backend selected by [`CpuBackend::from_env`].
pub fn create_cpu_device(registry: &DeviceRegistry) -> Result<Device> {
    create_cpu_device_for_node(registry, 0, CpuBackend::from_env())
}

/// Create `CPU:0` with a specific backend.
pub fn create_cpu_device_with_backend(registry: &DeviceRegistry, backend: CpuBackend) -> Result<Device> {
    create_cpu_device_for_node(registry, 0, backend)
}

/// Create a `CPU:{node_id}` device owning its own probed [`CpuNodeProfile`],
/// scoped P-core/NUMA-pinned thread pool, and NUMA-bound allocator.
pub fn create_cpu_device_for_node(registry: &DeviceRegistry, node_id: usize, backend: CpuBackend) -> Result<Device> {
    let device_spec = DeviceSpec::cpu_node(node_id);
    let profile = Arc::new(CpuNodeProfile::probe(node_id)?);
    let allocator = registry.get(&device_spec)?;
    let (renderer, compiler) = create_cpu_codegen_with_profile(device_spec, Arc::clone(&profile), backend)?;
    let pool = build_node_thread_pool(&profile)?;
    let runtime: RuntimeFactory = match backend {
        CpuBackend::Clang => Arc::new(move |spec| create_clang_program(&pool, spec)),
        CpuBackend::Llvm => Arc::new(move |spec| create_llvm_program(&pool, spec)),
    };
    let opt_profile = OptimizerProfile::from_cpu_profile(&profile);
    Ok(Device::new(device_spec, allocator, renderer, compiler, runtime)
        .with_cpu_profile(profile)
        .with_optimizer_profile(opt_profile))
}

type CpuDeviceCache = RwLock<HashMap<(usize, CpuBackend), Arc<Device>>>;

/// CPU devices memoized per `(numa_node, backend)` for the process-global allocator registry.
static CPU_DEVICES: LazyLock<CpuDeviceCache> = LazyLock::new(Default::default);

/// Get or create the shared `CPU:0` device for `backend`.
pub fn cpu_device_with_backend(registry: &DeviceRegistry, backend: CpuBackend) -> Result<Arc<Device>> {
    cpu_device_for_node_with_backend(registry, 0, backend)
}

/// Get or create the shared `CPU:{node_id}` device for `backend`.
pub fn cpu_device_for_node_with_backend(
    registry: &DeviceRegistry,
    node_id: usize,
    backend: CpuBackend,
) -> Result<Arc<Device>> {
    if !std::ptr::eq(registry, svod_device::registry::registry()) {
        return Ok(Arc::new(create_cpu_device_for_node(registry, node_id, backend)?));
    }
    let key = (node_id, backend);
    if let Some(device) = CPU_DEVICES.read().get(&key) {
        return Ok(Arc::clone(device));
    }
    let mut devices = CPU_DEVICES.write();
    if let Some(device) = devices.get(&key) {
        return Ok(Arc::clone(device));
    }
    let device = Arc::new(create_cpu_device_for_node(registry, node_id, backend)?);
    devices.insert(key, Arc::clone(&device));
    Ok(device)
}

/// Construct CPU:0 renderer/compiler components without creating an allocator or
/// executable runtime. Clean BEAM workers use this device-disabled path.
pub fn create_cpu_codegen(backend: CpuBackend) -> Result<(Arc<dyn Renderer>, Arc<dyn Compiler>)> {
    create_cpu_codegen_for_node(0, backend)
}

/// Construct `CPU:{node_id}` renderer/compiler components without opening an
/// allocator or thread pool.
pub fn create_cpu_codegen_for_node(
    node_id: usize,
    backend: CpuBackend,
) -> Result<(Arc<dyn Renderer>, Arc<dyn Compiler>)> {
    let device_spec = DeviceSpec::cpu_node(node_id);
    let profile = Arc::new(CpuNodeProfile::probe(node_id)?);
    create_cpu_codegen_with_profile(device_spec, profile, backend)
}

fn create_cpu_codegen_with_profile(
    device_spec: DeviceSpec,
    profile: Arc<CpuNodeProfile>,
    backend: CpuBackend,
) -> Result<(Arc<dyn Renderer>, Arc<dyn Compiler>)> {
    match backend {
        CpuBackend::Clang => {
            let cache = ObjectCache::from_env().map_err(runtime_as_device)?.map(Arc::new);
            let toolchain = ClangToolchain::discover(cache.as_deref()).map_err(runtime_as_device)?;
            let flags = c_object_flags();
            let probe_flags = crate::clang::c_target_probe_flags();
            let target_architecture =
                toolchain.target_identity(cache.as_deref(), &probe_flags).map_err(runtime_as_device)?;
            let identity = CompilerIdentity {
                schema: OBJECT_CACHE_SCHEMA,
                backend: "cpu-clang".into(),
                target_architecture,
                toolchain: toolchain.identity().into(),
                flags: flags.clone(),
                abi: format!(
                    "svod-c-kernel-abi-v1;pointer-width={};endian={}",
                    usize::BITS,
                    if cfg!(target_endian = "little") { "little" } else { "big" }
                ),
                object_format: if cfg!(feature = "dlopen-fallback") {
                    if cfg!(target_os = "macos") {
                        "macho-shared-dlopen-v1".into()
                    } else {
                        "elf-shared-dlopen-v1".into()
                    }
                } else {
                    "elf-relocatable-svod-jit-loader-v1".into()
                },
            };
            let cache_key = identity.cache_key();
            Ok((
                Arc::new(ClangRendererWrapper { device: device_spec, profile }),
                Arc::new(ClangCompiler { cache, toolchain, flags, identity, cache_key }),
            ))
        }
        CpuBackend::Llvm => {
            let cache = ObjectCache::from_env().map_err(runtime_as_device)?.map(Arc::new);
            let (producer, identity) =
                crate::llvm::llvm_object_producer_for_profile(cache.as_deref(), &profile).map_err(runtime_as_device)?;
            let cache_key = identity.cache_key();
            Ok((
                Arc::new(LlvmRendererWrapper { device: device_spec, profile }),
                Arc::new(LlvmCompiler { cache, producer, identity, cache_key }),
            ))
        }
    }
}

fn runtime_as_device(error: svod_runtime::Error) -> svod_device::Error {
    svod_device::Error::Runtime { message: error.to_string() }
}
