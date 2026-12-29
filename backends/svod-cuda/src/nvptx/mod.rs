//! NVIDIA GPU LLVM IR text generation (NVPTX).
//!
//! Composed against [`svod_codegen::llvm::cpu::render_uop`] as the base and
//! plugged into [`svod_codegen::llvm::LlvmTextRenderer`] via
//! [`NvptxTargetHooks`]: NVPTX-specific ops (`Special`, `Barrier`, LOCAL
//! buffers, `Log2`, `Wmma`) are intercepted here, while everything else (ALU,
//! INDEX, LOAD, STORE, CAST, RANGE) falls through to the CPU emitter unchanged.
//! clang lowers the module to PTX text (`--target=nvptx64-nvidia-cuda
//! -march=sm_XY`), which `ptxas` or the CUDA driver turns into SASS.
//!
//! `ops` and `smem` also export typed `Op::Custom` builders for the warp and
//! shared-memory primitives a tile kernel composes by hand (`shfl.sync`,
//! `cp.async`, `ldmatrix`); the text renderer refuses them on other targets.

pub mod ops;
pub mod probe;
pub mod smem;
pub mod wgmma;
pub mod wmma;

use std::sync::Arc;

use svod_codegen::llvm::LlvmTextRenderer;
use svod_codegen::llvm::common::gpu::{local_bounds, strip_approx_fdiv_flags, synthesize_call_declarations};
use svod_codegen::llvm::common::{LlvmTargetHooks, RenderContext};
use svod_dtype::{AddrSpace, CudaArch};
use svod_ir::UOp;

pub use ops::{ShflMode, clock64, globaltimer, red_add, render_uop, shfl, shfl_bfly, shfl_down, shfl_idx, shfl_up};
pub use probe::{PROBE_KERNEL, intrinsic_probe};
pub use smem::{
    CpAsyncCache, cp_async, cp_async_16, cp_async_commit, cp_async_wait, cp_async_wait_all, ld_global_cg_16, ldmatrix,
};

/// NVPTX [`LlvmTargetHooks`] implementation for a concrete [`CudaArch`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct NvptxTargetHooks {
    arch: CudaArch,
}

impl NvptxTargetHooks {
    pub fn new(arch: CudaArch) -> Self {
        Self { arch }
    }

    pub fn arch(&self) -> CudaArch {
        self.arch
    }
}

impl LlvmTargetHooks for NvptxTargetHooks {
    fn target_name(&self) -> String {
        self.arch.to_string()
    }

    fn backend_name(&self) -> &str {
        "nvptx"
    }

    fn target_arch(&self) -> Option<String> {
        Some(self.arch.to_string())
    }

    fn optimizer_spec(&self) -> Option<svod_device::OptimizerSpec> {
        Some(svod_schedule::OptimizerRenderer::for_cuda_arch(self.arch).to_spec(true))
    }

    fn addr_space_num(&self, addrspace: AddrSpace) -> u32 {
        match addrspace {
            AddrSpace::Global => 1,
            AddrSpace::Local => 3,
            AddrSpace::Reg => 5,
            AddrSpace::Swizzled { .. } => 7,
        }
    }

    fn supports_tensor_map_params(&self) -> bool {
        true
    }

    fn prepare_body(
        &self,
        _abi_params: &[Arc<UOp>],
        nodes: &[Arc<UOp>],
        ctx: &mut RenderContext,
        _kernel: &mut Vec<String>,
    ) {
        ops::plan_shared_memory(nodes, ctx);
    }

    fn is_foreign_intrinsic(&self, intrinsic_name: &str) -> bool {
        intrinsic_name.starts_with("llvm.amdgcn.")
    }

    fn render_uop(&self, node: &Arc<UOp>, ctx: &mut RenderContext, kernel: &mut Vec<String>) -> Option<()> {
        ops::render_uop(node, ctx, kernel, self.arch)
    }

    fn postprocess_kernel(&self, kernel: &mut [String]) {
        strip_approx_fdiv_flags(kernel);
    }

    fn calling_convention(&self) -> &'static str {
        // `ptx_kernel` alone yields `.visible .entry`; no `!nvvm.annotations`.
        "ptx_kernel void"
    }

    fn function_attributes(&self, nodes: &[Arc<UOp>]) -> String {
        // `nvvm.maxntid` is the PTX `.maxntid` launch bound: ptxas budgets
        // registers per thread against it instead of the 1024-thread worst
        // case. It is per axis (`.maxntid nx, ny, nz`, the rest defaulting to
        // 1), so a 2-D block is declared as such rather than as a flat product
        // ptxas could take as `(n, 1, 1)`. Older LLVMs ignore the unknown
        // string attribute (they only read the `!nvvm.annotations` form),
        // which merely costs the hint.
        match local_bounds(nodes) {
            Some(bounds) => {
                let used = bounds.iter().rposition(|&bound| bound > 1).map_or(1, |last| last + 1);
                let list = bounds[..used].iter().map(u64::to_string).collect::<Vec<_>>().join(",");
                format!("nounwind \"no-builtins\" \"no-trapping-math\"=\"true\" \"nvvm.maxntid\"=\"{list}\"")
            }
            None => "nounwind \"no-builtins\" \"no-trapping-math\"=\"true\"".to_string(),
        }
    }

    fn target_header(&self) -> String {
        // clang overrides a mismatching module datalayout silently, so the
        // line exists for tools that parse the module standalone (`llvm-as`,
        // `opt`, IR dumps) and would otherwise assume the host layout. This is
        // clang 22's default for nvptx64, and every spec in it (`p6` = the
        // 32-bit `.param` space, `i256`) parses on older LLVMs as well.
        "target datalayout = \"e-p6:32:32-i64:64-i128:128-i256:256-v16:16-v32:32-n16:32:64\"\n\
         target triple = \"nvptx64-nvidia-cuda\"\n"
            .to_string()
    }

    fn target_intrinsic_declarations(&self, kernel: &[String], kernel_str: &str, decls: &mut Vec<String>) {
        // Scalar nvvm intrinsics referenced by `nvptx::ops`. Names are exact:
        // a misspelt nvvm intrinsic (`lg2.approx.f32`) is emitted as an
        // external call and only fails inside ptxas.
        for (pattern, decl) in [
            ("@llvm.nvvm.barrier0", "declare void @llvm.nvvm.barrier0()"),
            ("@llvm.nvvm.lg2.approx.f", "declare float @llvm.nvvm.lg2.approx.f(float)"),
            ("@llvm.nvvm.read.ptx.sreg.ctaid.x", "declare i32 @llvm.nvvm.read.ptx.sreg.ctaid.x()"),
            ("@llvm.nvvm.read.ptx.sreg.ctaid.y", "declare i32 @llvm.nvvm.read.ptx.sreg.ctaid.y()"),
            ("@llvm.nvvm.read.ptx.sreg.ctaid.z", "declare i32 @llvm.nvvm.read.ptx.sreg.ctaid.z()"),
            ("@llvm.nvvm.read.ptx.sreg.tid.x", "declare i32 @llvm.nvvm.read.ptx.sreg.tid.x()"),
            ("@llvm.nvvm.read.ptx.sreg.tid.y", "declare i32 @llvm.nvvm.read.ptx.sreg.tid.y()"),
            ("@llvm.nvvm.read.ptx.sreg.tid.z", "declare i32 @llvm.nvvm.read.ptx.sreg.tid.z()"),
        ] {
            if kernel_str.contains(pattern) {
                decls.push(decl.to_string());
            }
        }
        synthesize_call_declarations(kernel, &["@llvm.nvvm.mma."], decls);
    }
}

/// Construct an [`LlvmTextRenderer`] configured for NVPTX at `arch`.
pub fn nvptx_renderer(arch: CudaArch) -> LlvmTextRenderer {
    LlvmTextRenderer::with_hooks(Arc::new(NvptxTargetHooks::new(arch)))
}

/// PTX bools are predicate registers but bytes in memory, so NVPTX shares the
/// CPU renderer's byte-storage rewrite (tinygrad `ptx.py` `ptx_matcher`).
pub fn nvptx_extra_matcher() -> svod_ir::pattern::TypedPatternMatcher<()> {
    svod_schedule::devectorize::bool_storage_patterns().clone()
}

/// The PTX ISA the emitted module declares, hence the oldest driver that
/// JITs it: 7.8 (CUDA 11.8 / R520) carries every `mma.sync` shape the
/// profiles select up to sm_90; the fp8 shapes of sm_89 and newer (Hopper
/// included) exist from 8.4 (CUDA 12.4 / R550); each Blackwell target then
/// needs the ISA that introduced it (8.6 for sm_100/101, 8.7 for sm_120, 8.8
/// for sm_103/121), and anything newer the latest one clang knows. Pinned
/// rather than left to clang, whose default follows whatever CUDA toolkit it
/// finds (none: too old for any tensor core).
pub fn ptx_isa(arch: CudaArch) -> u32 {
    match (arch.major, arch.minor) {
        (10, 0..=2) => 86,
        (12, 0) => 87,
        (10.., _) => 88,
        _ if arch.has_fp8() => 84,
        _ => 78,
    }
}

/// The `-march` of `arch`: Hopper takes its architecture-specific feature
/// set (`sm_90a`), which the warpgroup products of [`wgmma`] need and which
/// runs on sm_90 alone, where every kernel is JIT-compiled for the device
/// at hand anyway.
pub fn march(arch: CudaArch) -> String {
    match (arch.major, arch.minor) {
        (9, 0) => "sm_90a".to_string(),
        _ => arch.to_string(),
    }
}

/// Clang flags compiling rendered IR on stdin to PTX text on stdout for
/// `arch`. `-Wno-override-module` silences the note about the module's own
/// `target triple` (the renderer sets it to match).
pub fn clang_flags(arch: CudaArch) -> Vec<String> {
    let mut flags: Vec<String> = ["-x", "ir", "-S", "-O3", "--target=nvptx64-nvidia-cuda"].map(str::to_string).into();
    flags.push(format!("-march={}", march(arch)));
    flags.push(format!("--cuda-feature=+ptx{}", ptx_isa(arch)));
    flags.extend(["-Wno-override-module", "-", "-o", "-"].map(str::to_string));
    flags
}
