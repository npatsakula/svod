//! AMD GPU LLVM IR text generation (AMDGPU).
//!
//! Composed against [`svod_codegen::llvm::cpu::render_uop`] as the base and
//! plugged into [`svod_codegen::llvm::LlvmTextRenderer`] via
//! [`AmdTargetHooks`]: AMD-specific ops (`Special`, `Barrier`, `DefineLocal`,
//! `DefineReg`, fp8 `Cast`, `Wmma`, float unaries) are intercepted here, while
//! everything else (ALU, INDEX, LOAD, STORE, CAST, RANGE) falls through to the
//! CPU emitter unchanged.

pub mod ops;
pub mod tr;
pub mod wmma;

use std::collections::HashSet;
use std::sync::Arc;

use svod_codegen::llvm::LlvmTextRenderer;
use svod_codegen::llvm::common::gpu::{local_bounds, strip_approx_fdiv_flags, synthesize_call_declarations};
use svod_codegen::llvm::common::{LlvmTargetHooks, RenderContext};
use svod_codegen::llvm::sched;
use svod_dtype::{AddrSpace, AmdArch};
use svod_ir::{Op, UOp, ops as uops};

pub use ops::render_uop;
pub use svod_codegen::llvm::common::target::ROLLED_HINT;

/// The unroll hint a loop carries: the AMDGPU target's own default threshold,
/// which also caps the boosts its unroll preferences stack on it, and the same
/// value as the loop's partial-unroll threshold, above the target's default.
///
/// The optimizer has already decided what to unroll. The boost that would fire
/// on its loops is the one per conditional branch on the loop's own index —
/// every gated load of a padded or concatenated operand — and it lifts a whole
/// reduce loop past the threshold into a spill. The deeper partial unroll is a
/// gain of its own, and the plans tuned under the hint rely on it.
pub const LOOP_HINT: &str = "!{!\"amdgpu.loop.unroll.threshold\", i32 300}";

/// The ranges whose body issues a matrix-core product, every loop around
/// one: [`ROLLED_HINT`]'s.
pub fn product_ranges(nodes: &[Arc<UOp>]) -> HashSet<u64> {
    let (mut open, mut rolled) = (Vec::new(), HashSet::new());
    for node in nodes {
        match node.op() {
            Op::Range(..) => open.push(node.id),
            Op::End(uops::End { ranges, .. }) => open.retain(|id| ranges.iter().all(|r| r.id != *id)),
            Op::Wmma(..) => rolled.extend(open.iter().copied()),
            _ => {}
        }
    }
    rolled
}

/// The ranges whose counter indexes a register array, which [`LOOP_HINT`]
/// leaves alone: LLVM has to unroll such a loop before SROA can keep the array
/// in registers, and its private-memory boost exists for exactly that. tk's
/// register tiles are indexed this way — capped, they stay in scratch — while
/// the optimizer indexes its accumulators by constant.
pub fn register_indexing_ranges(nodes: &[Arc<UOp>]) -> HashSet<u64> {
    nodes
        .iter()
        .filter_map(|node| match node.op() {
            Op::Index(uops::Index { buffer, indices, .. }) if buffer.addrspace() == Some(AddrSpace::Reg) => {
                Some(indices)
            }
            _ => None,
        })
        .flat_map(|indices| indices.iter().flat_map(|index| index.toposort()))
        .filter(|uop| matches!(uop.op(), Op::Range(..)))
        .map(|range| range.id)
        .collect()
}

/// AMDGPU [`LlvmTargetHooks`] implementation for a concrete [`AmdArch`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct AmdTargetHooks {
    arch: AmdArch,
}

impl AmdTargetHooks {
    pub fn new(arch: AmdArch) -> Self {
        Self { arch }
    }

    pub fn arch(&self) -> AmdArch {
        self.arch
    }
}

impl LlvmTargetHooks for AmdTargetHooks {
    fn target_name(&self) -> String {
        self.arch.to_string()
    }

    fn backend_name(&self) -> &str {
        "llvm-text"
    }

    fn target_arch(&self) -> Option<String> {
        Some(self.arch.to_string())
    }

    fn optimizer_spec(&self) -> Option<svod_device::OptimizerSpec> {
        Some(svod_schedule::OptimizerRenderer::for_amd_arch(self.arch).to_spec(true))
    }

    fn addr_space_num(&self, addrspace: AddrSpace) -> u32 {
        match addrspace {
            AddrSpace::Global => 1,
            AddrSpace::Local => 3,
            AddrSpace::Reg => 5,
            AddrSpace::Swizzled { .. } => 7,
        }
    }

    fn preprocess_nodes(&self, nodes: Vec<Arc<UOp>>) -> Vec<Arc<UOp>> {
        if self.arch.is_cdna() { sched::apply_cdna_pipeline_scheduling(nodes) } else { nodes }
    }

    fn configure_loop_hints(&self, nodes: &[Arc<UOp>], rolled: &HashSet<u64>, ctx: &mut RenderContext) {
        ctx.set_loop_hint(
            LOOP_HINT,
            ROLLED_HINT,
            register_indexing_ranges(nodes),
            rolled.iter().copied().chain(product_ranges(nodes)).collect(),
        );
    }

    fn prepare_body(
        &self,
        abi_params: &[Arc<UOp>],
        _nodes: &[Arc<UOp>],
        ctx: &mut RenderContext,
        kernel: &mut Vec<String>,
    ) {
        ops::render_swizzled_params(abi_params, ctx, kernel);
    }

    fn is_foreign_intrinsic(&self, intrinsic_name: &str) -> bool {
        intrinsic_name.starts_with("llvm.nvvm.")
    }

    fn render_uop(&self, node: &Arc<UOp>, ctx: &mut RenderContext, kernel: &mut Vec<String>) -> Option<()> {
        ops::render_uop(node, ctx, kernel, self.arch)
    }

    fn postprocess_kernel(&self, kernel: &mut [String]) {
        strip_approx_fdiv_flags(kernel);
    }

    fn calling_convention(&self) -> &'static str {
        "amdgpu_kernel void"
    }

    fn function_attributes(&self, nodes: &[Arc<UOp>]) -> String {
        // Tinygrad `llvmir.py:259-263`: include the upper bound on the local
        // workgroup size so the AMDGPU backend can size scratch allocations /
        // waves correctly.
        format!(
            "alwaysinline nounwind \"no-builtins\" \"amdgpu-flat-work-group-size\"=\"1,{}\" \
             \"no-trapping-math\"=\"true\"",
            local_bounds(nodes).map_or(1024, |bounds| bounds.iter().product::<u64>())
        )
    }

    fn target_header(&self) -> String {
        "target triple = \"amdgcn-amd-amdhsa\"\n".to_string()
    }

    fn target_intrinsic_declarations(&self, kernel: &[String], kernel_str: &str, decls: &mut Vec<String>) {
        // Only the f64 transcendentals the AMDGPU backend cannot select stay on
        // ROCm device libraries; everything else is an `@llvm.*` intrinsic
        // declared by the generic loop. See `ops::render_float_unary`.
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
        ops::fp8_helper_prefix(nodes).map(str::to_string)
    }
}

/// Construct an [`LlvmTextRenderer`] configured for AMDGPU at `arch`.
pub fn amd_renderer(arch: AmdArch) -> LlvmTextRenderer {
    LlvmTextRenderer::with_hooks(Arc::new(AmdTargetHooks::new(arch)))
}

/// AMD-specific extra rewrite matcher (widens non-native OCP FP8 ALU ops to f32
/// while keeping FP8 storage, conversions, and MFMA operands intact).
pub fn amd_extra_matcher() -> svod_ir::pattern::TypedPatternMatcher<()> {
    svod_schedule::devectorize::amd_non_native_fp8_patterns().clone()
}
