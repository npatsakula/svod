//! LLVM target selection and open extension hooks for [`crate::llvm::LlvmTextRenderer`].
//!
//! [`LlvmTargetHooks`] captures every point where an LLVM IR target (CPU, or an
//! external backend crate such as `svod-cuda`'s NVPTX target or `svod-amd`'s
//! AMDGPU target) diverges from the shared [`crate::llvm::LlvmTextRenderer`]
//! skeleton.

use std::collections::HashSet;
use std::sync::Arc;

use svod_dtype::AddrSpace;
use svod_ir::UOp;

use crate::llvm::common::RenderContext;
use crate::llvm::cpu;

/// LLVM loop metadata disabling unrolling for explicitly rolled loops.
pub const ROLLED_HINT: &str = "!{!\"llvm.loop.unroll.disable\"}";

/// Open target hooks for [`crate::llvm::LlvmTextRenderer`].
///
/// Built-in [`LlvmTarget::Cpu`] implements this trait, and external backend
/// crates (such as `svod-cuda` and `svod-amd`) supply their own LLVM targets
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
            ctx.set_rolled_hint(ROLLED_HINT, rolled.clone());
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

    /// Pointer alignment attribute (in bytes) emitted on buffer parameters.
    fn param_align(&self) -> usize {
        32
    }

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
}

impl std::fmt::Display for LlvmTarget {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Cpu => f.write_str("cpu"),
        }
    }
}

/// Numeric address space encoded in LLVM IR pointer types for the built-in target.
pub fn addr_space_num(target: LlvmTarget, addrspace: AddrSpace) -> u32 {
    match (target, addrspace) {
        (LlvmTarget::Cpu, AddrSpace::Global) => 0,
        (LlvmTarget::Cpu, AddrSpace::Local) => 3,
        (LlvmTarget::Cpu, AddrSpace::Reg) => 5,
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
        None
    }

    fn optimizer_spec(&self) -> Option<svod_device::OptimizerSpec> {
        Some(svod_schedule::OptimizerRenderer::cpu().to_spec(false))
    }

    fn addr_space_num(&self, addrspace: AddrSpace) -> u32 {
        addr_space_num(*self, addrspace)
    }

    fn param_align(&self) -> usize {
        64
    }

    fn function_attributes(&self, _nodes: &[Arc<UOp>]) -> String {
        // Drop `"no-builtins"` on CPU so LLVM can lower bulk copy/zero loops
        // to libc `memcpy` / `memset` (GPU targets keep `"no-builtins"`, and
        // any custom emitter that requires `"no-builtins"`, ISA function
        // attributes, or `"target-features"` hoists them via `; fn_attr:` /
        // `; target_feature:` directives in `Op::Custom`).
        "nounwind \"no-trapping-math\"=\"true\"".to_string()
    }

    fn render_uop(&self, node: &Arc<UOp>, ctx: &mut RenderContext, kernel: &mut Vec<String>) -> Option<()> {
        match self {
            Self::Cpu => cpu::render_uop(node, ctx, kernel),
        }
    }

    fn postprocess_kernel(&self, kernel: &mut [String]) {
        // Restore `reassoc` strictly on `float` (f32) and `double` (f64) `fadd`
        // and `@llvm.fmuladd` so CPU f32/f64 row reductions (`c_sq`, `sum`,
        // `mean`, `matvec`) vectorize cleanly under LLVM LoopVectorize without
        // reintroducing `half`/`bfloat` precision drift or touching `fmul`.
        for line in kernel.iter_mut() {
            if let Some(pos) = line.find("= fadd nsz arcp contract afn ") {
                let ty_rest = &line[pos + "= fadd nsz arcp contract afn ".len()..];
                if is_f32_or_f64_llvm_type(ty_rest) {
                    *line = line.replacen("= fadd nsz arcp contract afn ", "= fadd reassoc nsz arcp contract afn ", 1);
                }
            } else if line.contains("@llvm.fmuladd.")
                && !line.contains("reassoc")
                && let Some(pos) = line.find("= call ")
            {
                let ty_rest = &line[pos + "= call ".len()..];
                if is_f32_or_f64_llvm_type(ty_rest) {
                    *line = line.replacen("= call ", "= call reassoc ", 1);
                }
            }
        }
    }
}

fn is_f32_or_f64_llvm_type(rest: &str) -> bool {
    if rest.starts_with("float ") || rest.starts_with("double ") {
        return true;
    }
    if let Some(after_lt) = rest.strip_prefix('<')
        && let Some((inner, _)) = after_lt.split_once('>')
    {
        return inner.ends_with(" x float") || inner.ends_with(" x double");
    }
    false
}
