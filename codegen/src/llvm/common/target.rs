//! LLVM target selection and open extension hooks for [`crate::llvm::LlvmTextRenderer`].
//!
//! [`LlvmTargetHooks`] captures every point where an LLVM IR target (CPU, AMD
//! GPU, or an external backend crate such as `svod-cuda`'s NVPTX target)
//! diverges from the shared [`crate::llvm::LlvmTextRenderer`] skeleton.

use std::collections::HashSet;
use std::sync::Arc;

use svod_dtype::{AddrSpace, AmdArch};
use svod_ir::UOp;

use crate::llvm::amd;
use crate::llvm::common::RenderContext;
use crate::llvm::common::gpu::{local_bounds, strip_approx_fdiv_flags, synthesize_call_declarations};
use crate::llvm::cpu;
use crate::llvm::sched;

/// Open target hooks for [`crate::llvm::LlvmTextRenderer`].
///
/// Built-in [`LlvmTarget`] (`Cpu` and `Amd`) implements this trait, and
/// external backend crates (such as `svod-cuda`) supply their own LLVM target
/// via [`crate::llvm::LlvmTextRenderer::with_hooks`].
pub trait LlvmTargetHooks: Send + Sync {
    /// Human-readable target identifier (e.g. `"cpu"`, `"gfx942"`, `"sm_89"`),
    /// used in error messages.
    fn target_name(&self) -> String;

    /// Short backend name returned by [`crate::Renderer::backend_name`]
    /// (e.g. `"llvm-text"`, `"nvptx"`).
    fn backend_name(&self) -> &str {
        "llvm-text"
    }

    /// Concrete architecture string reported by [`crate::Renderer::target_arch`]
    /// (e.g. `Some("gfx942")`, `Some("sm_89")`, or `None` for host CPU).
    fn target_arch(&self) -> Option<String> {
        None
    }

    /// Optimizer specification reported by [`crate::Renderer::optimizer_spec`].
    fn optimizer_spec(&self) -> Option<svod_device::OptimizerSpec> {
        None
    }

    /// Numeric LLVM address space for `addrspace` on this target.
    fn addr_space_num(&self, addrspace: AddrSpace) -> u32 {
        match addrspace {
            AddrSpace::Global => 0,
            AddrSpace::Local => 3,
            AddrSpace::Reg => 5,
            AddrSpace::Swizzled { .. } => 7,
        }
    }

    /// Optional pre-render pass over linearized nodes (e.g. CDNA pipeline
    /// scheduling controls).
    fn preprocess_nodes(&self, nodes: Vec<Arc<UOp>>) -> Vec<Arc<UOp>> {
        nodes
    }

    /// Configure loop unroll/rolled metadata hints on `ctx`.
    fn configure_loop_hints(&self, _nodes: &[Arc<UOp>], rolled: &HashSet<u64>, ctx: &mut RenderContext) {
        if !rolled.is_empty() {
            ctx.set_rolled_hint(amd::ROLLED_HINT, rolled.clone());
        }
    }

    /// Whether this target accepts `TensorMap` (`byval` `nvvm.grid_constant`)
    /// kernel parameters.
    fn supports_tensor_map_params(&self) -> bool {
        false
    }

    /// Optional prologue hook invoked after parameters are registered and
    /// before the node render loop (e.g. swizzled descriptor setup or dynamic
    /// shared-memory planning).
    fn prepare_body(
        &self,
        _abi_params: &[Arc<UOp>],
        _nodes: &[Arc<UOp>],
        _ctx: &mut RenderContext,
        _kernel: &mut Vec<String>,
    ) {
    }

    /// Return `true` when `intrinsic_name` (stripped of its leading `@`, e.g.
    /// `"llvm.nvvm.shfl.sync.idx.i32"`) belongs to a different LLVM target and
    /// must be rejected before clang turns it into an extern call.
    fn is_foreign_intrinsic(&self, intrinsic_name: &str) -> bool {
        intrinsic_name.starts_with("llvm.nvvm.") || intrinsic_name.starts_with("llvm.amdgcn.")
    }

    /// Render a single linearized UOp into `kernel`.
    fn render_uop(&self, node: &Arc<UOp>, ctx: &mut RenderContext, kernel: &mut Vec<String>) -> Option<()>;

    /// Optional post-processing pass over rendered body lines before `ret void`.
    fn postprocess_kernel(&self, _kernel: &mut [String]) {}

    /// Calling convention + return type prefix for `define <cc> @<name>(...)`.
    fn calling_convention(&self) -> &'static str {
        "void"
    }

    /// Body of `attributes #0 = { ... }`.
    fn function_attributes(&self, _nodes: &[Arc<UOp>]) -> String {
        "nounwind \"no-builtins\" \"no-trapping-math\"=\"true\"".to_string()
    }

    /// Module-level `target datalayout` / `target triple` lines (empty or
    /// trailing-newline-terminated).
    fn target_header(&self) -> String {
        String::new()
    }

    /// Append target-specific `declare ...` lines for intrinsics referenced in
    /// `kernel` / `kernel_str`.
    fn target_intrinsic_declarations(&self, _kernel: &[String], _kernel_str: &str, _decls: &mut Vec<String>) {}

    /// Optional extra module-level helper block emitted before `ctx.module_prefix()`.
    fn extra_module_prefix(&self, _nodes: &[Arc<UOp>]) -> Option<String> {
        None
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum LlvmTarget {
    /// Host CPU. Uses x86/AArch64 ELF triple, generic LLVM IR.
    Cpu,
    /// AMD GPU at the named `gfx{family}` target. Uses
    /// `amdgcn-amd-amdhsa` triple, `amdgpu_kernel` calling convention,
    /// and amdgcn-specific intrinsics for SPECIAL/BARRIER/WMMA.
    Amd(AmdArch),
}

impl LlvmTarget {
    pub fn is_amd(&self) -> bool {
        matches!(self, Self::Amd(_))
    }

    pub fn amd_arch(&self) -> Option<AmdArch> {
        match self {
            Self::Amd(a) => Some(*a),
            Self::Cpu => None,
        }
    }
}

impl std::fmt::Display for LlvmTarget {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Cpu => f.write_str("cpu"),
            Self::Amd(arch) => write!(f, "{arch}"),
        }
    }
}

/// Numeric address space encoded in LLVM IR pointer types for this target.
///
/// CPU: addrspace(0) is the generic flat space; LLVM's IR-level distinction
/// between Global and Local doesn't really apply (we use `alloca` for Local).
/// AMD: AMDGPU mandates explicit address spaces — Global=1, Constant=4,
/// Local=3, Private=5, Generic=0. Kernel-arg pointers are passed unannotated
/// (`ptr`) and the backend implicitly promotes to addrspace(1).
///
/// See <https://llvm.org/docs/AMDGPUUsage.html#address-spaces>.
pub fn addr_space_num(target: LlvmTarget, addrspace: AddrSpace) -> u32 {
    match (target, addrspace) {
        (LlvmTarget::Cpu, AddrSpace::Global) => 0,
        (LlvmTarget::Cpu, AddrSpace::Local) => 3,
        (LlvmTarget::Cpu, AddrSpace::Reg) => 5,
        (LlvmTarget::Amd(_), AddrSpace::Global) => 1,
        (LlvmTarget::Amd(_), AddrSpace::Local) => 3,
        (LlvmTarget::Amd(_), AddrSpace::Reg) => 5,
        (_, AddrSpace::Swizzled { .. }) => 7,
    }
}

impl LlvmTargetHooks for LlvmTarget {
    fn target_name(&self) -> String {
        self.to_string()
    }

    fn backend_name(&self) -> &str {
        "llvm-text"
    }

    fn target_arch(&self) -> Option<String> {
        match self {
            Self::Cpu => None,
            Self::Amd(arch) => Some(arch.to_string()),
        }
    }

    fn optimizer_spec(&self) -> Option<svod_device::OptimizerSpec> {
        let (renderer, parallel_beam_compile) = match self {
            Self::Cpu => (svod_schedule::OptimizerRenderer::cpu(), false),
            Self::Amd(arch) => (svod_schedule::OptimizerRenderer::for_amd_arch(*arch), true),
        };
        Some(renderer.to_spec(parallel_beam_compile))
    }

    fn addr_space_num(&self, addrspace: AddrSpace) -> u32 {
        addr_space_num(*self, addrspace)
    }

    fn preprocess_nodes(&self, nodes: Vec<Arc<UOp>>) -> Vec<Arc<UOp>> {
        sched::apply_pipeline_scheduling(nodes, *self)
    }

    fn configure_loop_hints(&self, nodes: &[Arc<UOp>], rolled: &HashSet<u64>, ctx: &mut RenderContext) {
        if self.is_amd() {
            ctx.set_loop_hint(
                amd::LOOP_HINT,
                amd::ROLLED_HINT,
                amd::register_indexing_ranges(nodes),
                rolled.iter().copied().chain(amd::product_ranges(nodes)).collect(),
            );
        } else if !rolled.is_empty() {
            ctx.set_rolled_hint(amd::ROLLED_HINT, rolled.clone());
        }
    }

    fn prepare_body(
        &self,
        abi_params: &[Arc<UOp>],
        _nodes: &[Arc<UOp>],
        ctx: &mut RenderContext,
        kernel: &mut Vec<String>,
    ) {
        if self.is_amd() {
            amd::ops::render_swizzled_params(abi_params, ctx, kernel);
        }
    }

    fn is_foreign_intrinsic(&self, intrinsic_name: &str) -> bool {
        match self {
            Self::Cpu => intrinsic_name.starts_with("llvm.nvvm.") || intrinsic_name.starts_with("llvm.amdgcn."),
            Self::Amd(_) => intrinsic_name.starts_with("llvm.nvvm."),
        }
    }

    fn render_uop(&self, node: &Arc<UOp>, ctx: &mut RenderContext, kernel: &mut Vec<String>) -> Option<()> {
        match self {
            Self::Cpu => cpu::render_uop(node, ctx, kernel),
            Self::Amd(_) => amd::render_uop(node, ctx, kernel, *self),
        }
    }

    fn postprocess_kernel(&self, kernel: &mut [String]) {
        if self.is_amd() {
            strip_approx_fdiv_flags(kernel);
        }
    }

    fn calling_convention(&self) -> &'static str {
        match self {
            Self::Cpu => "void",
            Self::Amd(_) => "amdgpu_kernel void",
        }
    }

    fn function_attributes(&self, nodes: &[Arc<UOp>]) -> String {
        match self {
            Self::Cpu => "nounwind \"no-builtins\" \"no-trapping-math\"=\"true\"".to_string(),
            // Tinygrad `llvmir.py:259-263`: include the upper bound on the local
            // workgroup size so the AMDGPU backend can size scratch allocations /
            // waves correctly.
            Self::Amd(_) => format!(
                "alwaysinline nounwind \"no-builtins\" \"amdgpu-flat-work-group-size\"=\"1,{}\" \
                 \"no-trapping-math\"=\"true\"",
                local_bounds(nodes).map_or(1024, |bounds| bounds.iter().product::<u64>())
            ),
        }
    }

    fn target_header(&self) -> String {
        match self {
            Self::Cpu => String::new(),
            Self::Amd(_) => "target triple = \"amdgcn-amd-amdhsa\"\n".to_string(),
        }
    }

    fn target_intrinsic_declarations(&self, kernel: &[String], kernel_str: &str, decls: &mut Vec<String>) {
        if !self.is_amd() {
            return;
        }
        // Only the f64 transcendentals the AMDGPU backend cannot select stay on
        // ROCm device libraries; everything else is an `@llvm.*` intrinsic
        // declared by the generic loop. See `amd::ops::render_float_unary`.
        for op in ["log2", "exp2"] {
            let name = format!("@__ocml_{op}_f64");
            if kernel_str.contains(&name) {
                decls.push(format!("declare double {name}(double)"));
            }
        }
        // Scalar (non-mangled) amdgcn intrinsics; declared whenever referenced
        // in the kernel body. Source: AMDGPU LLVM intrinsic reference.
        for (pattern, decl) in [
            ("@llvm.amdgcn.s.barrier", "declare void @llvm.amdgcn.s.barrier()"),
            ("@llvm.amdgcn.workgroup.id.x", "declare i32 @llvm.amdgcn.workgroup.id.x()"),
            ("@llvm.amdgcn.workgroup.id.y", "declare i32 @llvm.amdgcn.workgroup.id.y()"),
            ("@llvm.amdgcn.workgroup.id.z", "declare i32 @llvm.amdgcn.workgroup.id.z()"),
            ("@llvm.amdgcn.workitem.id.x", "declare i32 @llvm.amdgcn.workitem.id.x()"),
            ("@llvm.amdgcn.workitem.id.y", "declare i32 @llvm.amdgcn.workitem.id.y()"),
            ("@llvm.amdgcn.workitem.id.z", "declare i32 @llvm.amdgcn.workitem.id.z()"),
            ("@llvm.amdgcn.cvt.f32.fp8", "declare float @llvm.amdgcn.cvt.f32.fp8(i32, i32)"),
            ("@llvm.amdgcn.cvt.f32.bf8", "declare float @llvm.amdgcn.cvt.f32.bf8(i32, i32)"),
            ("@llvm.amdgcn.cvt.pk.fp8.f32", "declare i32 @llvm.amdgcn.cvt.pk.fp8.f32(float, float, i32, i1)"),
            ("@llvm.amdgcn.cvt.pk.bf8.f32", "declare i32 @llvm.amdgcn.cvt.pk.bf8.f32(float, float, i32, i1)"),
            ("@llvm.amdgcn.fmed3.f32", "declare float @llvm.amdgcn.fmed3.f32(float, float, float)"),
        ] {
            if kernel_str.contains(pattern) {
                decls.push(decl.to_string());
            }
        }
        synthesize_call_declarations(kernel, &["@llvm.amdgcn.wmma.", "@llvm.amdgcn.mfma."], decls);
    }

    fn extra_module_prefix(&self, nodes: &[Arc<UOp>]) -> Option<String> {
        self.is_amd().then(|| amd::ops::fp8_helper_prefix(nodes).map(str::to_string)).flatten()
    }
}
