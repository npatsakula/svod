//! AMD GPU device factory.
//!
//! Wires together:
//! - [`crate::codegen::amd_renderer`] for IR emission.
//! - [`crate::compile::compile_ir_to_amd_object`] for clang amdgcn compile.
//! - [`crate::AmdProgram`] for ELF load + AQL/PM4 dispatch.
//!
//! Construction returns `Err(DeviceUnavailable)` cleanly on hosts that don't have a
//! supported AMD GPU; never panics.

use std::sync::Arc;

use svod_device::Result;
use svod_device::device::{
    CompiledSpec, Compiler, Device, Graph, GraphFactory, GraphKernel, Program, ProgramSpec, Renderer, RuntimeFactory,
};
use svod_device::registry::DeviceRegistry;
use svod_dtype::{AmdArch, DeviceSpec};
use svod_ir::UOp;
use svod_runtime::clang::ClangToolchain;
use svod_runtime::devices::{gpu_supported_ops, program_spec};
use svod_runtime::object_cache::{CompilerIdentity, OBJECT_CACHE_SCHEMA, ObjectCache};

use crate::codegen::{amd_extra_matcher, amd_renderer};
use crate::compile;
#[cfg(unix)]
use crate::{AmdAllocator, AmdCopyQueue, AmdGraph, AmdProgram, SignalPool};

/// Create an `AMD:N` device end-to-end (allocator + renderer + compiler +
/// runtime). The arch is queried from KFD topology at device-open time and
/// stored on the opened `AmdDevice` (NOT in the `DeviceSpec`). The
/// `arch` parameter is the cache-key hint — kept so the compiler can emit
/// the right `-mcpu`.
#[cfg(unix)]
pub fn create_amd_device(registry: &DeviceRegistry, device_id: usize, arch: AmdArch) -> Result<Device> {
    let spec = DeviceSpec::amd(device_id);
    let allocator = registry.get(&spec)?;
    let (renderer, compiler) = create_amd_codegen(device_id, arch)?;
    // Build the per-device process-shared state: the signal pool (singleton
    // per physical AMD:N, lives on AmdDeviceCore). Each `ExecutionPlan` /
    // `AmdGraph` / per-call `Program::execute` leases a `PoolQueue` from the
    // core's queue pool (own KFD ring + scratch + timeline, sharing the
    // device's kernarg ring), so no compute queue or arena is pre-built here.
    let amd_alloc = AmdAllocator::new(device_id)?;
    let device_handle = Arc::clone(&amd_alloc.dev);
    let proximity = device_handle.core().node.proximity_domain;
    let host_affinity = if proximity == 0 {
        DeviceSpec::cpu()
    } else if svod_device::CpuNodeProfile::online_numa_nodes().contains(&proximity)
        && svod_device::CpuNodeProfile::probe(proximity as usize).is_ok()
    {
        DeviceSpec::cpu_node(proximity as usize)
    } else {
        DeviceSpec::cpu()
    };
    // Signal-pool sizing: per-op AQL dispatch needs only a few slots, but a
    // captured DAG graph reserves one slot per kernel (low hundreds) for its
    // lifetime, across several concurrent owners; the pool rounds up to whole
    // 64-slot pages. Sized for the worst combination: a captured graph reserves a slot per
    // kernel for its lifetime while a profiled execution holds every
    // dispatch's signal until harvest. Slots are 64 B each — 4096 is 256 KiB
    // of GTT, cheap insurance against `SignalPool exhausted`.
    let signal_pool = SignalPool::new(&amd_alloc, 4096)?;
    // Seed the pool onto the device core so `PoolQueue::new_with_resources`
    // can acquire its PM4 counter signal.
    device_handle.core().install_signal_pool(signal_pool);
    // Bring up SDMA so buffers can be device-local. Without it every buffer is
    // forced host-visible and each readback is an uncached read through the
    // VRAM BAR. Must decide before any _alloc, which reads has_sdma_queue to
    // select buffer visibility.
    let copy_queue =
        if std::env::var_os("AMD_DISABLE_SDMA").is_some() { None } else { Some(AmdCopyQueue::create(&amd_alloc)) };
    match copy_queue {
        Some(Ok(copy_queue)) => {
            device_handle.core().install_copy_queue(copy_queue);
            device_handle.core().set_has_sdma_queue(true);
        }
        Some(Err(e)) => {
            tracing::warn!(error = %e, "SDMA copy queue unavailable; AMD buffers stay host-visible");
        }
        None => {}
    }
    // PM4 graph capture is opt-in via `SVOD_PM4_GRAPH=1` (default OFF). Parse
    // the env ONCE here into the per-device flag so the capture path reads a
    // plain bool: only "1" enables; "0", empty or unset stay OFF, and there is
    // no per-capture env lookup to race with test toggles.
    if std::env::var("SVOD_PM4_GRAPH").as_deref() == Ok("1") {
        device_handle.core().set_pm4_graph(true);
    }
    // No default queue: every dispatcher leases its own `PoolQueue`
    // (`Program::execute` leases per call; plans/graphs hold one for their
    // lifetime). The pool starts empty and warms on first lease.
    let runtime: RuntimeFactory = Arc::new(move |compiled: &CompiledSpec| -> Result<Box<dyn Program>> {
        svod_device::device::validate_abi_descriptors(&compiled.abi, compiled.buf_count, &compiled.var_names)?;
        // `CompiledSpec.bytes` is the clang-produced amdgcn ELF.
        if compiled.bytes.is_empty() {
            return Err(svod_device::Error::Runtime {
                message: "AMD RuntimeFactory: CompiledSpec has empty ELF bytes".into(),
            });
        }
        // We need an AmdAllocator inside the closure for AmdProgram::load
        // (it allocates the code-object VRAM buffer). Constructing a fresh
        // one is cheap — the shared DEVICE_CACHE returns the same
        // Arc<AmdDevice>, so no kernel ioctls re-execute.
        let alloc = AmdAllocator::new(device_id)?;
        let prg = AmdProgram::load(Arc::clone(&device_handle), &alloc, &compiled.bytes, &compiled.name, &compiled.abi)?;
        Ok(Box::new(prg) as Box<dyn Program>)
    });

    // Graph factory: pre-build the command stream for a captured kernel chain
    // and replay it with one doorbell (`svod_device::amd::AmdGraph`). AQL
    // queues capture by default; PM4 queues only with `SVOD_PM4_GRAPH=1`.
    // Returns `Ok(None)` when the chain isn't graphable (PM4 without the
    // opt-in, non-AMD program), so the caller falls back to per-call dispatch. A fresh
    // AmdAllocator shares the cached `Arc<AmdDevice>`, so capture allocates the
    // IB page through the same KFD VM with no extra device open.
    let graph: GraphFactory = Arc::new(move |kernels: &[GraphKernel]| -> Result<Option<Box<dyn Graph>>> {
        let alloc = AmdAllocator::new(device_id)?;
        AmdGraph::capture(&alloc, kernels)
    });

    Ok(Device::new(spec, allocator, renderer, compiler, runtime).with_host_affinity(host_affinity).with_graph(graph))
}

#[cfg(not(unix))]
pub fn create_amd_device(_registry: &DeviceRegistry, _device_id: usize, _arch: AmdArch) -> Result<Device> {
    Err(svod_device::Error::DeviceUnavailable { reason: "AMD KFD backend requires Unix".into() })
}

/// Construct AMD renderer/compiler components without opening KFD or creating
/// queues. Clean BEAM workers use this path with device usage disabled.
pub fn create_amd_codegen(device_id: usize, arch: AmdArch) -> Result<(Arc<dyn Renderer>, Arc<dyn Compiler>)> {
    let spec = DeviceSpec::amd(device_id);
    let cache = ObjectCache::from_env().map_err(runtime_as_device)?.map(Arc::new);
    let toolchain = compile::amd_toolchain(cache.as_deref()).map_err(runtime_as_device)?;
    let integer_bf16 = amd_bf16_casts_in_integers(toolchain.llvm_major());
    let renderer = Arc::new(AmdRendererWrapper { device: spec, arch, integer_bf16 });
    // The compiler-level identity records the flags of IR without device
    // library calls or matrix products; each kernel's object key carries its
    // own flags (`AmdCompiler::compile`).
    let flags = compile::amd_object_flags("", arch, toolchain.llvm_major());
    let identity = CompilerIdentity {
        schema: OBJECT_CACHE_SCHEMA,
        backend: "amd-clang".into(),
        target_architecture: format!("amdgcn-amd-amdhsa/{}", arch.mcpu()),
        toolchain: toolchain.identity().into(),
        flags,
        abi: format!("amdhsa-kernel-abi-v1;wave-size={}", arch.wave_size()),
        object_format: "elf64-amdgpu-code-object-relocatable-v1".into(),
    };
    let cache_key = identity.cache_key();
    let compiler = Arc::new(AmdCompiler { arch, cache, toolchain, identity, cache_key });
    Ok((renderer, compiler))
}

/// The oldest LLVM whose amdgcn backend is taken to select a plain f32 → bf16
/// `fptrunc` ([`svod_ir::decompositions::bf16_integer_cast_patterns`]).
const AMD_NATIVE_BF16_CAST_LLVM: u32 = 21;

/// Whether kernels for a clang of LLVM `major` narrow f32 to bf16 in integers:
/// below [`AMD_NATIVE_BF16_CAST_LLVM`], or when the version is unknown. The AMD
/// backend refuses a readable version that old
/// ([`crate::amd::compile::MIN_AMD_CLANG_MAJOR`]), so in practice only an
/// unreadable one takes the integer path.
pub(crate) fn amd_bf16_casts_in_integers(major: Option<u32>) -> bool {
    major.is_none_or(|major| major < AMD_NATIVE_BF16_CAST_LLVM)
}

pub(crate) struct AmdRendererWrapper {
    pub(crate) device: DeviceSpec,
    pub(crate) arch: AmdArch,
    /// Narrow f32 to bf16 in integers ([`amd_bf16_casts_in_integers`]).
    pub(crate) integer_bf16: bool,
}

impl Renderer for AmdRendererWrapper {
    fn render(&self, ast: &Arc<UOp>, name: Option<&str>) -> Result<ProgramSpec> {
        render_amd(&amd_renderer(self.arch), &self.device, ast, name)
    }

    fn device(&self) -> &DeviceSpec {
        &self.device
    }

    fn gpu_arch(&self) -> Option<svod_dtype::GpuArch> {
        Some(svod_dtype::GpuArch::Amd(self.arch))
    }

    fn target_arch(&self) -> Option<String> {
        Some(self.arch.to_string())
    }

    fn optimizer_spec(&self) -> Option<svod_device::OptimizerSpec> {
        svod_codegen::Renderer::optimizer_spec(&amd_renderer(self.arch))
    }

    fn supported_ops(&self) -> svod_ir::RendererOps {
        amd_supported_ops()
    }

    fn decompositor(&self) -> Option<svod_ir::pattern::TypedPatternMatcher<()>> {
        // Target Exp2/Log2/Sin/Sqrt selection is centralized in the scheduler.
        // This matcher handles Svod's additional transcendental ops, and the
        // bf16 narrowing an old amdgcn backend cannot select.
        let patterns = svod_ir::decompositions::amd_decomposition_patterns();
        Some(if self.integer_bf16 {
            patterns + svod_ir::decompositions::bf16_integer_cast_patterns()
        } else {
            patterns
        })
    }

    fn extra_matcher(&self) -> Option<svod_ir::pattern::TypedPatternMatcher<()>> {
        Some(amd_extra_matcher())
    }
}

/// The operations an AMD renderer takes without decomposition.
fn amd_supported_ops() -> svod_ir::RendererOps {
    // Sin must decompose (tinygrad `llvmir.py` `llvm_intrinsics` is exactly
    // {sqrt, log2, exp2}): `@llvm.sin.f32` lowers to the hardware
    // `v_sin_f32` behind an f32 `1/(2π)` pre-scale, which is only accurate
    // for small arguments — sin(±1e6) comes back as ±sin(π/8) because the
    // reduction happens in f32 revolutions. `v_exp_f32`/`v_log_f32`/
    // `v_sqrt_f32` are ~1-ulp and stay native.
    gpu_supported_ops(&[
        svod_ir::UnaryOp::Exp,
        svod_ir::UnaryOp::Log,
        svod_ir::UnaryOp::Sin,
        svod_ir::UnaryOp::Cos,
        svod_ir::UnaryOp::Tan,
        svod_ir::UnaryOp::Erf,
    ])
}

/// The renderer of an AMD device of `arch`, its text carrying a line table over `listing`
/// ([`svod_codegen::llvm::LlvmTextRenderer::locations`]): what a pre-linearized kernel's SOURCE
/// stage is rendered with ([`svod_codegen::program_pipeline::do_render`]) before the PROGRAM
/// reaches the device, whose own render then skips it. It renders as the device's renderer does,
/// and only renders: its program is past decomposition.
pub struct LocatedAmd {
    device: DeviceSpec,
    arch: AmdArch,
    renderer: svod_codegen::llvm::LlvmTextRenderer,
}

impl LocatedAmd {
    pub fn new(
        device: DeviceSpec,
        arch: AmdArch,
        locations: std::collections::HashMap<u64, svod_codegen::llvm::Location>,
        listing: String,
    ) -> Self {
        Self { device, arch, renderer: amd_renderer(arch).locations(locations, listing) }
    }
}

impl Renderer for LocatedAmd {
    fn render(&self, ast: &Arc<UOp>, name: Option<&str>) -> Result<ProgramSpec> {
        render_amd(&self.renderer, &self.device, ast, name)
    }

    fn device(&self) -> &DeviceSpec {
        &self.device
    }

    fn gpu_arch(&self) -> Option<svod_dtype::GpuArch> {
        Some(svod_dtype::GpuArch::Amd(self.arch))
    }

    fn supported_ops(&self) -> svod_ir::RendererOps {
        amd_supported_ops()
    }

    fn target_arch(&self) -> Option<String> {
        svod_codegen::Renderer::target_arch(&self.renderer)
    }

    fn optimizer_spec(&self) -> Option<svod_device::OptimizerSpec> {
        svod_codegen::Renderer::optimizer_spec(&self.renderer)
    }
}

fn render_amd(
    renderer: &svod_codegen::llvm::LlvmTextRenderer,
    device: &DeviceSpec,
    ast: &Arc<UOp>,
    name: Option<&str>,
) -> Result<ProgramSpec> {
    let rendered = svod_codegen::Renderer::render(renderer, ast, name.or(Some("kernel")))
        .map_err(|e| svod_device::Error::Runtime { message: format!("AMD IR rendering failed: {e}") })?;
    Ok(program_spec(&rendered, device, ast))
}

struct AmdCompiler {
    arch: AmdArch,
    cache: Option<Arc<ObjectCache>>,
    toolchain: ClangToolchain,
    identity: CompilerIdentity,
    cache_key: String,
}

impl Compiler for AmdCompiler {
    fn compile(&self, spec: &ProgramSpec) -> Result<CompiledSpec> {
        compile::dump_amd(&self.toolchain, &spec.src, self.arch);
        let key = compile::amd_object_key(&self.identity, &spec.src, self.arch, self.toolchain.llvm_major());
        let bytes = if let Some(cache) = &self.cache {
            cache.get_or_compile(
                &key,
                |bytes| compile::validate_amd_object(bytes, self.arch, &spec.name),
                || compile::compile_ir_to_amd_object_with(&self.toolchain, &spec.src, self.arch),
            )
        } else {
            compile::compile_ir_to_amd_object_with(&self.toolchain, &spec.src, self.arch)
                .and_then(|bytes| compile::validate_amd_object(&bytes, self.arch, &spec.name).map(|()| bytes))
        }
        .map_err(runtime_as_device)?;
        let mut compiled = CompiledSpec::from_bytes(spec.name.clone(), bytes, spec.ast.clone(), spec.abi.clone())?;
        compiled.global_size = spec.global_size.clone();
        compiled.local_size = spec.local_size.clone();
        Ok(compiled)
    }

    fn cache_key(&self) -> &str {
        &self.cache_key
    }
}

fn runtime_as_device(error: svod_runtime::Error) -> svod_device::Error {
    svod_device::Error::Runtime { message: error.to_string() }
}
