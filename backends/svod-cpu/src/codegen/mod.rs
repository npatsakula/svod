//! CPU-specific LLVM IR target hooks (`CpuTargetHooks`).
//!
//! Wraps [`svod_codegen::llvm::LlvmTarget::Cpu`] and adds CPU-only lowerings:
//! - Value-level CPU SIMD dot-product `Op::Wmma` intrinsics (`neon.sdot`,
//!   `neon.bfdot`, `avx512.vpdpbusd`, `avx512.vdpbf16ps`) with automatic
//!   `target-features` and `declare` hoisting.
//! - NaN-preserving integer IEEE RNE `BFloat16` `Op::Cast` lowering (isolated
//!   to CPU so NVPTX/AMDGPU keep native GPU `fptrunc`/`fpext`).

use std::sync::Arc;

use svod_codegen::common::shaped_dtype;
use svod_codegen::llvm::LlvmTextRenderer;
use svod_codegen::llvm::common::{LlvmTarget, LlvmTargetHooks, RenderContext, lcast, ldt};
use svod_codegen::llvm::cpu;
use svod_codegen::{RenderedKernel, Renderer, Result};
use svod_dtype::{AddrSpace, DType, ScalarDType};
use svod_ir::{Op, RendererDevice, UOp, WmmaMetadata, ops};

/// Host CPU [`LlvmTargetHooks`] extending [`LlvmTarget::Cpu`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct CpuTargetHooks;

/// Construct an [`LlvmTextRenderer`] configured with [`CpuTargetHooks`].
pub fn cpu_renderer() -> LlvmTextRenderer {
    LlvmTextRenderer::with_hooks(Arc::new(CpuTargetHooks))
}

/// Render a linearized UOp graph to CPU LLVM IR text via [`CpuTargetHooks`].
pub fn render_cpu_llvm(ast: &Arc<UOp>, name: Option<&str>) -> Result<RenderedKernel> {
    cpu_renderer().render(ast, name)
}

impl LlvmTargetHooks for CpuTargetHooks {
    fn target_name(&self) -> String {
        LlvmTarget::Cpu.target_name()
    }

    fn backend_name(&self) -> &str {
        LlvmTarget::Cpu.backend_name()
    }

    fn target_arch(&self) -> Option<String> {
        LlvmTarget::Cpu.target_arch()
    }

    fn optimizer_spec(&self) -> Option<svod_device::OptimizerSpec> {
        LlvmTarget::Cpu.optimizer_spec()
    }

    fn addr_space_num(&self, addrspace: AddrSpace) -> u32 {
        LlvmTarget::Cpu.addr_space_num(addrspace)
    }

    fn param_align(&self) -> usize {
        LlvmTarget::Cpu.param_align()
    }

    fn function_attributes(&self, nodes: &[Arc<UOp>]) -> String {
        LlvmTarget::Cpu.function_attributes(nodes)
    }

    fn postprocess_kernel(&self, kernel: &mut [String]) {
        LlvmTarget::Cpu.postprocess_kernel(kernel);
    }

    fn render_uop(&self, node: &Arc<UOp>, ctx: &mut RenderContext, kernel: &mut Vec<String>) -> Option<()> {
        match node.op() {
            Op::Wmma(ops::Wmma { a, b, c, metadata }) if metadata.device == RendererDevice::Cpu => {
                render_wmma_cpu(node, a, b, c, metadata, ctx, kernel)
            }
            Op::Cast(ops::Cast { src, dtype })
                if src.dtype().base() == ScalarDType::BFloat16 || dtype.base() == ScalarDType::BFloat16 =>
            {
                render_bf16_cast_cpu(node, src, ctx, kernel)
            }
            _ => cpu::render_uop(node, ctx, kernel),
        }
    }
}

/// Lower CPU SIMD dot-product `Op::Wmma` intrinsics (`RendererDevice::Cpu`).
fn render_wmma_cpu(
    uop: &Arc<UOp>,
    a: &Arc<UOp>,
    b: &Arc<UOp>,
    c: &Arc<UOp>,
    metadata: &WmmaMetadata,
    ctx: &mut RenderContext,
    kernel: &mut Vec<String>,
) -> Option<()> {
    let (feats, decl, intrinsic, lanes, c_ty, op_ty) = match metadata.name.as_str() {
        "cpu.neon.sdot" => (
            "+dotprod",
            "declare <4 x i32> @llvm.aarch64.neon.sdot.v4i32.v16i8(<4 x i32>, <16 x i8>, <16 x i8>)",
            "@llvm.aarch64.neon.sdot.v4i32.v16i8",
            4usize,
            "<4 x i32>",
            "<16 x i8>",
        ),
        "cpu.neon.bfdot" => (
            "+bf16",
            "declare <4 x float> @llvm.aarch64.neon.bfdot.v4f32.v8bf16(<4 x float>, <8 x bfloat>, <8 x bfloat>)",
            "@llvm.aarch64.neon.bfdot.v4f32.v8bf16",
            4usize,
            "<4 x float>",
            "<8 x bfloat>",
        ),
        "cpu.avx512.vpdpbusd" => (
            "+avx512f,+avx512vnni",
            "declare <16 x i32> @llvm.x86.avx512.vpdpbusd.512(<16 x i32>, <16 x i32>, <16 x i32>)",
            "@llvm.x86.avx512.vpdpbusd.512",
            16usize,
            "<16 x i32>",
            "<16 x i32>",
        ),
        "cpu.avx512.vdpbf16ps" => (
            "+avx512f,+avx512bf16",
            "declare <16 x float> @llvm.x86.avx512bf16.dpbf16ps.512(<16 x float>, <32 x bfloat>, <32 x bfloat>)",
            "@llvm.x86.avx512bf16.dpbf16ps.512",
            16usize,
            "<16 x float>",
            "<32 x bfloat>",
        ),
        other => {
            ctx.set_unsupported_op(format!("CPU WMMA intrinsic `{other}`"));
            return None;
        }
    };

    ctx.push_target_features(feats);
    if !ctx.module_prefix().iter().any(|l| l == decl) {
        ctx.push_module_prefix(decl.to_string());
    }

    let is_vnni = metadata.name == "cpu.avx512.vpdpbusd";
    let dst = ctx.name(uop);
    let a_val =
        adapt_dot_operand(ctx.get(a), &ldt(&shaped_dtype(a)), op_ty, lanes, is_vnni, &format!("{dst}_a"), kernel);
    let b_val = adapt_dot_operand(ctx.get(b), &ldt(&shaped_dtype(b)), op_ty, lanes, false, &format!("{dst}_b"), kernel);
    let c_val = adapt_dot_operand(ctx.get(c), &ldt(&shaped_dtype(c)), c_ty, lanes, false, &format!("{dst}_c"), kernel);

    kernel.push(format!("  {dst} = call {c_ty} {intrinsic}({c_ty} {c_val}, {op_ty} {a_val}, {op_ty} {b_val})"));
    Some(())
}

/// Adapt an `Op::Wmma` operand to its LLVM intrinsic wire type:
/// - exact match: zero instructions;
/// - single 32-bit K-group (`<2 x bfloat>`, `<4 x i8>`, `i32`): optional scalar
///   GPR XOR `0x8080_8080` (`vnni_sign_flip`), broadcast across `lanes` (folds
///   to `vpbroadcastd` / `dup`), and bitcast to `to_ty`;
/// - same-size vector with different element packing (e.g. `<64 x i8>` -> `<16 x i32>`): bitcast.
fn adapt_dot_operand(
    val: &str,
    from_ty: &str,
    to_ty: &str,
    lanes: usize,
    vnni_sign_flip: bool,
    hint: &str,
    kernel: &mut Vec<String>,
) -> String {
    if from_ty == to_ty {
        return val.to_string();
    }
    if matches!(from_ty, "<2 x bfloat>" | "<4 x i8>" | "i32") {
        let mut word = if from_ty == "i32" {
            val.to_string()
        } else {
            let w = format!("{hint}_w");
            kernel.push(format!("  {w} = bitcast {from_ty} {val} to i32"));
            w
        };
        if vnni_sign_flip {
            let x = format!("{hint}_xor");
            kernel.push(format!("  {x} = xor i32 {word}, -2139062144"));
            word = x;
        }
        let ins = format!("{hint}_ins");
        let splat = format!("{hint}_splat");
        let splat_ty = format!("<{lanes} x i32>");
        kernel.push(format!("  {ins} = insertelement <1 x i32> poison, i32 {word}, i32 0"));
        kernel.push(format!(
            "  {splat} = shufflevector <1 x i32> {ins}, <1 x i32> poison, <{lanes} x i32> zeroinitializer"
        ));
        if splat_ty == to_ty {
            return splat;
        }
        kernel.push(format!("  {hint} = bitcast {splat_ty} {splat} to {to_ty}"));
        return hint.to_string();
    }
    kernel.push(format!("  {hint} = bitcast {from_ty} {val} to {to_ty}"));
    hint.to_string()
}

fn llvm_vec_ty(scalar_ty: &str, vcount: usize) -> String {
    if vcount > 1 { format!("<{vcount} x {scalar_ty}>") } else { scalar_ty.to_string() }
}

fn llvm_vec_const(scalar_ty: &str, lit: &str, vcount: usize) -> String {
    if vcount > 1 {
        let mut s = String::from("<");
        for i in 0..vcount {
            if i > 0 {
                s.push_str(", ");
            }
            s.push_str(scalar_ty);
            s.push(' ');
            s.push_str(lit);
        }
        s.push('>');
        s
    } else {
        lit.to_string()
    }
}

/// Emit NaN-preserving integer IEEE RNE `f32 -> bf16` on scalar or `<N x T>`.
fn emit_f32_to_bf16(src_val: &str, vcount: usize, dst: &str, kernel: &mut Vec<String>) {
    let f32_ty = llvm_vec_ty("float", vcount);
    let i32_ty = llvm_vec_ty("i32", vcount);
    let i16_ty = llvm_vec_ty("i16", vcount);
    let i1_ty = llvm_vec_ty("i1", vcount);
    let bf16_ty = llvm_vec_ty("bfloat", vcount);
    let c16 = llvm_vec_const("i32", "16", vcount);
    let c1 = llvm_vec_const("i32", "1", vcount);
    let cbias = llvm_vec_const("i32", "32767", vcount); // 0x7FFF
    let cabs = llvm_vec_const("i32", "2147483647", vcount); // 0x7FFF_FFFF
    let cexp = llvm_vec_const("i32", "2139095040", vcount); // 0x7F80_0000
    let cqnan = llvm_vec_const("i32", "64", vcount); // 0x0040

    kernel.push(format!("  {dst}_bits = bitcast {f32_ty} {src_val} to {i32_ty}"));
    kernel.push(format!("  {dst}_hi = lshr {i32_ty} {dst}_bits, {c16}"));
    kernel.push(format!("  {dst}_lsb = and {i32_ty} {dst}_hi, {c1}"));
    kernel.push(format!("  {dst}_b1 = add {i32_ty} {dst}_bits, {cbias}"));
    kernel.push(format!("  {dst}_b2 = add {i32_ty} {dst}_b1, {dst}_lsb"));
    kernel.push(format!("  {dst}_rnd = lshr {i32_ty} {dst}_b2, {c16}"));
    kernel.push(format!("  {dst}_abs = and {i32_ty} {dst}_bits, {cabs}"));
    kernel.push(format!("  {dst}_nan = icmp ugt {i32_ty} {dst}_abs, {cexp}"));
    kernel.push(format!("  {dst}_qnan = or {i32_ty} {dst}_hi, {cqnan}"));
    kernel.push(format!("  {dst}_sel = select {i1_ty} {dst}_nan, {i32_ty} {dst}_qnan, {i32_ty} {dst}_rnd"));
    kernel.push(format!("  {dst}_i16 = trunc {i32_ty} {dst}_sel to {i16_ty}"));
    kernel.push(format!("  {dst} = bitcast {i16_ty} {dst}_i16 to {bf16_ty}"));
}

/// Emit exact `bf16 -> f32` via integer shift on scalar or `<N x T>`.
fn emit_bf16_to_f32(src_val: &str, vcount: usize, dst: &str, kernel: &mut Vec<String>) {
    let bf16_ty = llvm_vec_ty("bfloat", vcount);
    let i16_ty = llvm_vec_ty("i16", vcount);
    let i32_ty = llvm_vec_ty("i32", vcount);
    let f32_ty = llvm_vec_ty("float", vcount);
    let c16 = llvm_vec_const("i32", "16", vcount);

    kernel.push(format!("  {dst}_i16 = bitcast {bf16_ty} {src_val} to {i16_ty}"));
    kernel.push(format!("  {dst}_i32 = zext {i16_ty} {dst}_i16 to {i32_ty}"));
    kernel.push(format!("  {dst}_shl = shl {i32_ty} {dst}_i32, {c16}"));
    kernel.push(format!("  {dst} = bitcast {i32_ty} {dst}_shl to {f32_ty}"));
}

/// Lower CPU `Op::Cast` involving `BFloat16` via integer bitcasts/shifts so
/// both x86_64 AVX2 and AArch64 streaming SVE avoid fragile LLVM `v*bf16`
/// `fptrunc`/`fpext` SelectionDAG paths.
fn render_bf16_cast_cpu(
    uop: &Arc<UOp>,
    src: &Arc<UOp>,
    ctx: &mut RenderContext,
    kernel: &mut Vec<String>,
) -> Option<()> {
    let src_sd = shaped_dtype(src);
    let dst_sd = shaped_dtype(uop);
    let src_llvm = ldt(&src_sd);
    let dst_llvm = ldt(&dst_sd);
    if src_llvm == dst_llvm || matches!(uop.dtype(), DType::Ptr { .. }) {
        ctx.alias(uop.id, ctx.get(src).to_string());
        return None;
    }

    let s = ctx.get(src).to_string();
    let dst = ctx.name(uop);
    let vcount = dst_sd.vcount().max(1);
    let from = src_sd.base();
    let to = dst_sd.base();

    match (from, to) {
        (ScalarDType::Float32, ScalarDType::BFloat16) => {
            emit_f32_to_bf16(&s, vcount, &dst, kernel);
        }
        (ScalarDType::BFloat16, ScalarDType::Float32) => {
            emit_bf16_to_f32(&s, vcount, &dst, kernel);
        }
        (ScalarDType::BFloat16, other) => {
            let f32_val = format!("{dst}_f32");
            emit_bf16_to_f32(&s, vcount, &f32_val, kernel);
            let f32_ty = llvm_vec_ty("float", vcount);
            if other == ScalarDType::Bool {
                kernel.push(format!("  {dst} = fcmp nsz arcp contract afn une {f32_ty} {f32_val}, zeroinitializer"));
            } else {
                let instr = lcast(&DType::Float32, &DType::Scalar(other));
                kernel.push(format!("  {dst} = {instr} {f32_ty} {f32_val} to {dst_llvm}"));
            }
        }
        (other, ScalarDType::BFloat16) => {
            let f32_ty = llvm_vec_ty("float", vcount);
            let f32_val = format!("{dst}_f32");
            let instr = lcast(&DType::Scalar(other), &DType::Float32);
            kernel.push(format!("  {f32_val} = {instr} {src_llvm} {s} to {f32_ty}"));
            emit_f32_to_bf16(&f32_val, vcount, &dst, kernel);
        }
        _ => return cpu::render_uop(uop, ctx, kernel),
    }
    Some(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::isa::simd_dot::CpuDotKind;
    use svod_ir::ConstValue;
    use test_case::test_case;

    fn render_sink(sink: Arc<UOp>, name: &str) -> String {
        let linear = UOp::linear(svod_schedule::linearize_with_cfg(sink).into());
        render_cpu_llvm(&linear, Some(name)).expect("render CPU LLVM IR").code
    }

    fn load_vec(slot: usize, dt: DType, lanes: usize) -> Arc<UOp> {
        let buf = UOp::param(slot, 1, dt, None);
        let idx = UOp::index().buffer(buf).indices(vec![UOp::const_(DType::Int32, ConstValue::Int(0))]).call().unwrap();
        let val = UOp::load().index(idx).call();
        if lanes > 1 { val.broadcast(lanes) } else { val }
    }

    fn store_at(slot: usize, scalar_dt: DType, val: Arc<UOp>) -> Arc<UOp> {
        let buf = UOp::param(slot, 1, scalar_dt, None);
        let idx = UOp::index().buffer(buf).indices(vec![UOp::const_(DType::Int32, ConstValue::Int(0))]).call().unwrap();
        idx.store(val)
    }

    #[test_case(
        CpuDotKind::Avx512Bf16, 2, 32, 16,
        &[
            "+avx512f,+avx512bf16",
            "declare <16 x float> @llvm.x86.avx512bf16.dpbf16ps.512(<16 x float>, <32 x bfloat>, <32 x bfloat>)",
            "call <16 x float> @llvm.x86.avx512bf16.dpbf16ps.512(<16 x float>",
            "bitcast <2 x bfloat>",
            "shufflevector <1 x i32>",
        ];
        "avx512 vdpbf16ps with k-group broadcast"
    )]
    #[test_case(
        CpuDotKind::Avx512Vnni, 4, 64, 16,
        &[
            "+avx512f,+avx512vnni",
            "declare <16 x i32> @llvm.x86.avx512.vpdpbusd.512(<16 x i32>, <16 x i32>, <16 x i32>)",
            "call <16 x i32> @llvm.x86.avx512.vpdpbusd.512(<16 x i32>",
            "xor i32",
            "-2139062144",
            "bitcast <64 x i8>",
        ];
        "avx512 vpdpbusd with vnni sign-flip and i8 vector bitcast"
    )]
    #[test_case(
        CpuDotKind::NeonBfdot, 8, 8, 4,
        &[
            "+bf16",
            "declare <4 x float> @llvm.aarch64.neon.bfdot.v4f32.v8bf16(<4 x float>, <8 x bfloat>, <8 x bfloat>)",
            "call <4 x float> @llvm.aarch64.neon.bfdot.v4f32.v8bf16(<4 x float>",
        ];
        "neon bfdot"
    )]
    #[test_case(
        CpuDotKind::NeonSdot, 16, 16, 4,
        &[
            "+dotprod",
            "declare <4 x i32> @llvm.aarch64.neon.sdot.v4i32.v16i8(<4 x i32>, <16 x i8>, <16 x i8>)",
            "call <4 x i32> @llvm.aarch64.neon.sdot.v4i32.v16i8(<4 x i32>",
        ];
        "neon sdot"
    )]
    fn cpu_target_hooks_lowers_cpu_wmma_dot_intrinsics(
        kind: CpuDotKind,
        a_lanes: usize,
        b_lanes: usize,
        c_lanes: usize,
        needles: &[&str],
    ) {
        let in_dt = DType::Scalar(kind.in_dtype());
        let out_dt = DType::Scalar(kind.out_dtype());
        let a = load_vec(0, in_dt.clone(), a_lanes);
        let b = load_vec(1, in_dt, b_lanes);
        let c = load_vec(2, out_dt.clone(), c_lanes);
        let res = kind.wmma(a, b, c);
        let ir = render_sink(UOp::sink(vec![store_at(3, out_dt, res)]), kind.wmma_name());
        for needle in needles {
            assert!(ir.contains(needle), "{kind:?}: missing `{needle}` in IR:\n{ir}");
        }
    }

    #[test_case(1; "scalar")]
    #[test_case(4; "vector v4")]
    fn cpu_target_hooks_lowers_nan_preserving_bf16_casts(lanes: usize) {
        let vec_dt = |dt: DType| if lanes > 1 { dt.vec(lanes).unwrap() } else { dt };
        let f32_dt = vec_dt(DType::Float32);
        let bf16_dt = vec_dt(DType::BFloat16);

        let src_f32 = load_vec(0, DType::Float32, lanes);
        let back_f32 = src_f32.cast(bf16_dt).cast(f32_dt);
        let ir = render_sink(UOp::sink(vec![store_at(1, DType::Float32, back_f32)]), "bf16_roundtrip");

        assert!(!ir.contains("fptrunc") && !ir.contains("fpext"), "CPU bf16 casts must avoid fptrunc/fpext:\n{ir}");
        let (f32_ty, i32_ty, i16_ty, i1_ty, bf16_ty) = (
            llvm_vec_ty("float", lanes),
            llvm_vec_ty("i32", lanes),
            llvm_vec_ty("i16", lanes),
            llvm_vec_ty("i1", lanes),
            llvm_vec_ty("bfloat", lanes),
        );
        for needle in [
            format!("bitcast {f32_ty}"),
            format!("to {i32_ty}"),
            "32767".to_string(),
            format!("icmp ugt {i32_ty}"),
            "2139095040".to_string(),
            format!("select {i1_ty}"),
            format!("trunc {i32_ty}"),
            format!("to {i16_ty}"),
            format!("to {bf16_ty}"),
            format!("zext {i16_ty}"),
            format!("shl {i32_ty}"),
        ] {
            assert!(ir.contains(&needle), "lanes={lanes}: missing `{needle}` in bf16 cast IR:\n{ir}");
        }
    }
}
