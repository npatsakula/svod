use std::sync::Arc;

use svod_codegen::{RenderedKernel, Renderer};
use svod_dtype::{AddrSpace, AmdArch, DType, ScalarDType};
use svod_ir::{
    AxisId, AxisType, BarrierFence, BinaryOp, ConstValue, Op, RendererDevice, TensorMap, TensorMapSwizzle, UOp,
    WmmaMetadata, WmmaUpcastAxes, ops,
};

use crate::codegen::{amd_extra_matcher, amd_renderer};

pub(crate) fn render_amd_linearized(root: &Arc<UOp>, arch: AmdArch, name: &str) -> RenderedKernel {
    let code_renderer = amd_renderer(arch);
    let optimizer_renderer = svod_schedule::OptimizerRenderer::for_amd_arch(arch).with_rewrite_capabilities(
        svod_ir::RendererOps::all(),
        code_renderer.decompositor(),
        Some(amd_extra_matcher()),
    );
    let lowered = svod_schedule::apply_post_optimization_with_renderer(root.clone(), &optimizer_renderer)
        .expect("post optimization");
    let linear = UOp::linear(svod_schedule::linearize_with_cfg(lowered).into());
    code_renderer.render(&linear, Some(name)).expect("AMD render")
}

fn slotted_var(name: &str, slot: usize) -> Arc<UOp> {
    let var = UOp::variable(name.to_string(), 0, 16, DType::Int32);
    let Op::Param(ops::Param { shape, arg }) = var.op() else { unreachable!() };
    let mut arg = arg.clone();
    arg.slot = slot;
    UOp::new(Op::Param(ops::Param { shape: shape.clone(), arg }), DType::Int32)
}

fn nested_loops_linear() -> Arc<UOp> {
    let bound = UOp::const_(DType::Int32, ConstValue::Int(24));
    let outer = UOp::range_axis_dtype(bound.clone(), AxisId::Renumbered(0), AxisType::Loop, DType::Int32);
    let inner = UOp::range_axis_dtype(bound, AxisId::Renumbered(1), AxisType::Loop, DType::Int32);
    let out = UOp::index().buffer(UOp::param(0, 24, DType::Float32, None)).indices(vec![inner.clone()]).call().unwrap();
    let store = out.store(UOp::const_(DType::Float32, ConstValue::Float(1.0)));
    let sink = UOp::sink(vec![store.end(smallvec::smallvec![inner]).end(smallvec::smallvec![outer])]);
    UOp::linear(svod_schedule::linearize_with_cfg(sink).into())
}

#[test]
fn amd_renderer_exposes_target_arch_and_optimizer_spec() {
    let amd = amd_renderer(AmdArch::Gfx1201);
    assert_eq!(amd.target_arch().as_deref(), Some("gfx1201"));
    assert!(amd.optimizer_spec().unwrap().parallel_beam_compile);
}

#[test]
fn amd_aliasing_and_float_comparisons_match_contract() {
    let buffer = |slot| UOp::param(slot, 1, DType::Float32, None);
    let at = |slot| UOp::index().buffer(buffer(slot)).indices(vec![slotted_var("row", 3)]).call().unwrap();
    let add = UOp::new(
        Op::Binary(BinaryOp::Add, UOp::load().index(at(0)).call(), UOp::load().index(at(2)).call()),
        DType::Float32,
    );
    let sink = UOp::sink(vec![at(1).store(add)]);
    let linear = UOp::linear(svod_schedule::linearize_with_cfg(sink).into());
    let rendered = amd_renderer(AmdArch::Gfx1201).render(&linear, Some("amd_alias")).expect("AMD render");
    let define = rendered.code.lines().find(|l| l.starts_with("define ")).expect("define");
    let params = define.split('(').nth(1).and_then(|p| p.split(')').next()).expect("parameters");
    let mut buffers = 0;
    for param in params.split(", ") {
        if param.starts_with("ptr noalias align 32 %data") {
            buffers += 1;
        } else {
            assert_eq!(param, "i32 %data3", "{define}");
        }
    }
    assert_eq!(buffers, 3, "{define}");

    let lhs = UOp::param(0, 1, DType::Float32, None);
    let rhs = UOp::param(1, 1, DType::Float32, None);
    let index = UOp::const_(DType::Int32, ConstValue::Int(0));
    let lhs = UOp::load().index(UOp::index().buffer(lhs).indices(vec![index.clone()]).call().unwrap()).call();
    let rhs = UOp::load().index(UOp::index().buffer(rhs).indices(vec![index]).call().unwrap()).call();
    let cmp_sink = UOp::sink(vec![
        lhs.try_cmplt(&rhs).unwrap(),
        lhs.try_cmple(&rhs).unwrap(),
        lhs.try_cmpgt(&rhs).unwrap(),
        lhs.try_cmpge(&rhs).unwrap(),
        lhs.try_cmpeq(&rhs).unwrap(),
        lhs.try_cmpne(&rhs).unwrap(),
    ]);
    let cmp_linear = UOp::linear(svod_schedule::linearize_with_cfg(cmp_sink).into());
    let cmp_rendered = amd_renderer(AmdArch::Gfx1151).render(&cmp_linear, Some("amd_float_cmp")).expect("AMD render");
    let predicate = |name: &str| cmp_rendered.code.lines().any(|l| l.contains("fcmp ") && l.contains(name));
    for name in ["olt", "ole", "ogt", "oge", "oeq", "une"] {
        assert!(predicate(name), "{name}:\n{}", cmp_rendered.code);
    }
}

/// Every loop the AMD renderer closes carries a loop ID of its own pointing at
/// the unroll hint, on the back edge and nowhere else.
#[test]
fn amd_loop_back_edges_carry_the_unroll_hint() {
    let linear = nested_loops_linear();
    let amd = amd_renderer(AmdArch::Gfx1201).render(&linear, Some("amd_loops")).expect("AMD render").code;
    let lines: Vec<&str> = amd.lines().collect();
    let back_edges: Vec<&str> =
        lines.windows(2).filter(|pair| pair[0].starts_with("loop_footer_")).map(|pair| pair[1]).collect();
    assert_eq!(back_edges.len(), 2, "{amd}");
    let mut ids: Vec<&str> =
        back_edges.iter().map(|edge| edge.split_once(", !llvm.loop ").unwrap_or_else(|| panic!("{amd}")).1).collect();
    ids.sort_unstable();
    assert_eq!(ids, ["!1", "!2"], "{amd}");
    assert_eq!(amd.matches("!llvm.loop").count(), 2, "only back edges carry a loop ID:\n{amd}");
    for line in
        ["!0 = !{!\"amdgpu.loop.unroll.threshold\", i32 300}", "!1 = distinct !{!1, !0}", "!2 = distinct !{!2, !0}"]
    {
        assert!(lines.contains(&line), "missing `{line}`:\n{amd}");
    }
}

/// A loop issuing a matrix-core product, and every loop around it, stays
/// rolled (`llvm.loop.unroll.disable`, the second hint node); a loop beside
/// them without a product keeps the unroll hint.
#[test]
fn amd_loops_over_products_stay_rolled() {
    let bound = UOp::const_(DType::Int32, ConstValue::Int(24));
    let range = |n| UOp::range_axis_dtype(bound.clone(), AxisId::Renumbered(n), AxisType::Loop, DType::Int32);
    let (outer, inner, beside) = (range(0), range(1), range(2));
    let load = |slot, dt: DType, lanes, at: &Arc<UOp>| {
        let idx = UOp::index().buffer(UOp::param(slot, 48, dt, None)).indices(vec![at.clone()]).call().unwrap();
        UOp::load().index(idx).call().broadcast(lanes)
    };
    let zero = UOp::const_(DType::Int32, ConstValue::Int(0));
    let (a, b) = (load(0, DType::Float16, 8, &zero), load(1, DType::Float16, 8, &zero));
    let c = load(2, DType::Float32, 8, &inner.try_add(&outer).unwrap());
    let product = UOp::wmma(a, b, c, amd_wmma_meta(16, DType::Float16, DType::Float32, 8));
    let products = product.end(smallvec::smallvec![inner]).end(smallvec::smallvec![outer]);
    let out =
        UOp::index().buffer(UOp::param(3, 24, DType::Float32, None)).indices(vec![beside.clone()]).call().unwrap();
    let plain = out.store(UOp::const_(DType::Float32, ConstValue::Float(1.0))).end(smallvec::smallvec![beside]);
    let linear = UOp::linear(svod_schedule::linearize_with_cfg(UOp::sink(vec![products, plain])).into());

    let amd = amd_renderer(AmdArch::Gfx1201).render(&linear, Some("amd_products")).expect("AMD render").code;
    let lines: Vec<&str> = amd.lines().collect();
    let back_edge = |id: &str| {
        let footer = lines.iter().position(|line| *line == format!("loop_footer_{id}:")).expect("footer");
        lines[footer + 1]
    };
    let loop_of = |id: &str| back_edge(id).split_once(", !llvm.loop ").unwrap_or_else(|| panic!("{amd}")).1;
    let node = |name: &str| *lines.iter().find(|line| line.starts_with(&format!("{name} = "))).expect("node");
    assert_eq!(node("!0"), "!0 = !{!\"amdgpu.loop.unroll.threshold\", i32 300}", "{amd}");
    assert_eq!(node("!1"), "!1 = !{!\"llvm.loop.unroll.disable\"}", "{amd}");
    for id in ["0", "1"] {
        let n = loop_of(id);
        assert_eq!(node(n), format!("{n} = distinct !{{{n}, !1}}"), "loop {id} rolled:\n{amd}");
    }
    let n = loop_of("2");
    assert_eq!(node(n), format!("{n} = distinct !{{{n}, !0}}"), "loop 2 hinted:\n{amd}");
}

/// A loop whose counter indexes a register array keeps LLVM's private-memory
/// boost — the unroll is what promotes the array — while the loop around it
/// does not index registers and carries the hint.
#[test]
fn amd_loops_indexing_registers_stay_unhinted() {
    let bound = UOp::const_(DType::Int32, ConstValue::Int(8));
    let outer = UOp::range_axis_dtype(bound.clone(), AxisId::Renumbered(0), AxisType::Loop, DType::Int32);
    let inner = UOp::range_axis_dtype(bound, AxisId::Renumbered(1), AxisType::Loop, DType::Int32);
    let reg = UOp::buffer(0, 8, DType::Float32, AddrSpace::Reg, None);
    let slot = UOp::index().buffer(reg).indices(vec![inner.clone()]).call().unwrap();
    let store = slot.store(UOp::const_(DType::Float32, ConstValue::Float(1.0)));
    let sink = UOp::sink(vec![store.end(smallvec::smallvec![inner]).end(smallvec::smallvec![outer])]);
    let linear = UOp::linear(svod_schedule::linearize_with_cfg(sink).into());

    let amd = amd_renderer(AmdArch::Gfx1201).render(&linear, Some("amd_reg_loop")).expect("AMD render").code;
    let lines: Vec<&str> = amd.lines().collect();
    let back_edge = |id: &str| {
        let footer = lines.iter().position(|line| *line == format!("loop_footer_{id}:")).expect("footer");
        lines[footer + 1]
    };
    assert_eq!(back_edge("1"), "  br label %loop_latch_1", "{amd}");
    assert_eq!(back_edge("0"), "  br label %loop_latch_0, !llvm.loop !1", "{amd}");
}

#[test]
fn amd_emits_kernel_abi_and_target_triple() {
    let p = UOp::param(0, 1, DType::Float32, None);
    let idx = UOp::const_(DType::Int32, ConstValue::Int(0));
    let p_idx = UOp::index().buffer(p).indices(vec![idx]).call().unwrap();
    let store = p_idx.store(UOp::const_(DType::Float32, ConstValue::Float(1.0)));

    let result = render_amd_linearized(&UOp::sink(vec![store]), AmdArch::Gfx1100, "amd_smoke");

    for needle in [
        "target triple = \"amdgcn-amd-amdhsa\"",
        "define amdgpu_kernel void @amd_smoke(",
        "\"amdgpu-flat-work-group-size\"=\"1,1\"",
        "alwaysinline",
    ] {
        assert!(result.code.contains(needle), "missing {needle}:\n{}", result.code);
    }
}

/// The AMDGPU backend selects `@llvm.exp2` for f16/f32 but has no f64 lowering
/// ("no libcall available for fexp2"), so only f64 stays on ROCm's `__ocml_*`.
#[test_case::test_case(DType::Float16, "@llvm.exp2.f16", "half")]
#[test_case::test_case(DType::Float32, "@llvm.exp2.f32", "float")]
#[test_case::test_case(DType::Float64, "@__ocml_exp2_f64", "double")]
fn amd_uses_llvm_intrinsics_and_contract_only_float_flags(dtype: DType, callee: &str, llvm_type: &str) {
    let input = UOp::param(0, 1, dtype.clone(), None);
    let output = UOp::param(1, 1, dtype, None);
    let idx = UOp::const_(DType::Int32, ConstValue::Int(0));
    let input_idx = UOp::index().buffer(input).indices(vec![idx.clone()]).call().unwrap();
    let output_idx = UOp::index().buffer(output).indices(vec![idx]).call().unwrap();
    let value = UOp::load().index(input_idx).call();
    let result = value.try_exp2().unwrap().try_div(&value).unwrap();
    let sink = UOp::sink(vec![output_idx.store(result)]);

    let rendered = render_amd_linearized(&sink, AmdArch::Gfx1151, "amd_float_flags");

    assert!(
        rendered.code.contains(&format!("declare {llvm_type} {callee}({llvm_type})")),
        "missing declaration for {callee}:\n{}",
        rendered.code
    );
    assert!(rendered.code.contains(&format!("call {llvm_type} {callee}")), "missing {callee} call:\n{}", rendered.code);
    assert!(
        rendered.code.contains(&format!("fdiv contract {llvm_type}")),
        "missing contract-only fdiv:\n{}",
        rendered.code
    );
    assert!(!rendered.code.contains(" arcp "), "AMD must not permit approximate reciprocal:\n{}", rendered.code);
}

#[test_case::test_case(AmdArch::Gfx942, DType::FP8E4M3)]
#[test_case::test_case(AmdArch::Gfx942, DType::FP8E5M2)]
#[test_case::test_case(AmdArch::Gfx950, DType::FP8E4M3)]
#[test_case::test_case(AmdArch::Gfx950, DType::FP8E5M2)]
fn amd_cdna_ordinary_fp8_alu_widens_without_changing_storage(arch: AmdArch, dtype: DType) {
    let input = UOp::param(0, 2, dtype.clone(), None);
    let output = UOp::param(1, 1, dtype, None);
    let lane = |lane: i32| {
        UOp::load()
            .index(UOp::index().buffer(input.clone()).indices(vec![UOp::native_const(lane)]).call().unwrap())
            .call()
    };
    let output = UOp::index().buffer(output).indices(vec![UOp::native_const(0i32)]).call().unwrap();
    let (first, second) = (lane(0), lane(1));
    let value = first.try_add(&second).unwrap().try_mul(&second).unwrap();
    let rendered = render_amd_linearized(&UOp::sink(vec![output.store(value)]), arch, "amd_fp8_alu");

    assert!(rendered.code.contains("fadd contract float"), "{}", rendered.code);
    assert!(rendered.code.contains("fmul contract float"), "{}", rendered.code);
    assert!(!rendered.code.contains("contract i8"), "fp8 ALU must widen, not compute on i8:\n{}", rendered.code);
    assert!(rendered.code.contains("load <2 x i8>") && rendered.code.contains("store i8"), "{}", rendered.code);
}

#[test]
fn amd_special_emits_workgroup_workitem_intrinsics() {
    let x = UOp::param(0, 1, DType::Float32, None);
    let y = UOp::param(1, 1, DType::Float32, None);
    let g = UOp::special(UOp::const_(DType::Int32, ConstValue::Int(8)), "gidx0".to_string());
    let l = UOp::special(UOp::const_(DType::Int32, ConstValue::Int(4)), "lidx0".to_string());
    let load = UOp::load().index(UOp::index().buffer(x).indices(vec![l]).call().unwrap()).call();
    let store = UOp::index().buffer(y).indices(vec![g]).call().unwrap().store(load);

    let result = render_amd_linearized(&UOp::sink(vec![store]), AmdArch::Gfx1100, "amd_special");

    for needle in [
        "call i32 @llvm.amdgcn.workgroup.id.x()",
        "call i32 @llvm.amdgcn.workitem.id.x()",
        "declare i32 @llvm.amdgcn.workgroup.id.x()",
        "\"amdgpu-flat-work-group-size\"=\"1,4\"",
    ] {
        assert!(result.code.contains(needle), "missing {needle}:\n{}", result.code);
    }
}

#[test_case::test_case(BarrierFence::All, ""; "graph")]
#[test_case::test_case(BarrierFence::Local, ", !mmra !{!\"amdgpu-synchronize-as\", !\"local\"}"; "lds only")]
fn amd_barrier_emits_fence_and_s_barrier(fence: BarrierFence, mmra: &str) {
    let barrier = UOp::noop().fenced_barrier(smallvec::SmallVec::new(), fence);
    let result = render_amd_linearized(&UOp::sink(vec![barrier]), AmdArch::Gfx1100, "amd_barrier");

    let lines: Vec<&str> = result.code.lines().map(str::trim).collect();
    let release = format!("fence syncscope(\"workgroup\") release{mmra}");
    let at = lines.iter().position(|l| *l == release).unwrap_or_else(|| panic!("missing {release}:\n{}", result.code));
    assert_eq!(
        lines[at..at + 3],
        [
            release.as_str(),
            "tail call void @llvm.amdgcn.s.barrier()",
            &format!("fence syncscope(\"workgroup\") acquire{mmra}")
        ],
        "{}",
        result.code
    );
    assert!(result.code.contains("declare void @llvm.amdgcn.s.barrier()"), "{}", result.code);
    assert_eq!(result.code.contains("!mmra"), !mmra.is_empty(), "{}", result.code);
}

#[test]
fn amd_define_local_emits_addrspace3_module_global() {
    let local = UOp::buffer(42, 16, DType::Float32, AddrSpace::Local, None);
    let result = render_amd_linearized(&UOp::sink(vec![local]), AmdArch::Gfx1100, "amd_lds");
    assert!(
        result.code.contains("@local42 = internal unnamed_addr addrspace(3) global [16 x float] undef"),
        "missing addrspace(3) LDS global:\n{}",
        result.code
    );
}

fn amd_wmma_meta(k: usize, in_dt: DType, out_dt: DType, c_count: usize) -> WmmaMetadata {
    let axes = |count| vec![(AxisId::Renumbered(2), count)];
    WmmaMetadata {
        name: "WMMA_test".to_string(),
        dims: (16, 16, k),
        dtype_in: in_dt,
        dtype_out: out_dt,
        device: RendererDevice::AmdRdna3,
        threads: 32,
        upcast_axes: Some(WmmaUpcastAxes { a: axes(16), b: axes(16), c: axes(c_count) }),
        reduce_axes: vec![],
    }
}

fn wmma_ssa_sink(in_dt: DType, ab_lanes: usize, out_dt: DType, c_lanes: usize, meta: WmmaMetadata) -> Arc<UOp> {
    let load = |slot, dt: DType| {
        let p = UOp::param(slot, 1, dt, None);
        let idx = UOp::index().buffer(p).indices(vec![UOp::const_(DType::Int32, ConstValue::Int(0))]).call().unwrap();
        UOp::load().index(idx).call()
    };
    let a = load(0, in_dt.clone()).broadcast(ab_lanes);
    let b = load(1, in_dt).broadcast(ab_lanes);
    let c = load(2, out_dt).broadcast(c_lanes);
    UOp::sink(vec![UOp::wmma(a, b, c, meta)])
}

#[rustfmt::skip]
#[test_case::test_case(AmdArch::Gfx1151, 16, DType::Float16, 16, DType::Float32, 8, 8,
    &["<16 x half> %", "declare <8 x float> @llvm.amdgcn.wmma.f32.16x16x16.f16(<16 x half>, <16 x half>, <8 x float>)"],
    &[]; "rdna3 f16 to f32")]
#[test_case::test_case(AmdArch::Gfx1151, 16, DType::BFloat16, 16, DType::Float32, 8, 8,
    &["bitcast <16 x bfloat>", "@llvm.amdgcn.wmma.f32.16x16x16.bf16(<16 x i16>, <16 x i16>, <8 x float>)"],
    &[]; "rdna3 bf16 goes on the wire as i16")]
#[test_case::test_case(AmdArch::Gfx1100, 16, DType::BFloat16, 16, DType::BFloat16, 16, 16,
    &["@llvm.amdgcn.wmma.bf16.16x16x16.bf16(<16 x i16>, <16 x i16>, <16 x i16>, i1)", "bitcast <16 x i16>", "to <16 x bfloat>"],
    &[]; "rdna3 bf16 accumulator bitcasts the result back")]
#[test_case::test_case(AmdArch::Gfx1151, 16, DType::Int8, 16, DType::Int32, 8, 8,
    &["bitcast <16 x i8>", "to <4 x i32>", "@llvm.amdgcn.wmma.i32.16x16x16.iu8(i1 true, <4 x i32>", ", i1 true, <4 x i32>", ", <8 x i32>", ", i1 false)"],
    &[]; "rdna3 int8 packs into i32 words with signedness flags")]
#[test_case::test_case(AmdArch::Gfx1200, 16, DType::Float16, 8, DType::Float32, 8, 8,
    &["@llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v8f16(<8 x half>, <8 x half>, <8 x float>)"],
    &[]; "gfx1200 uses llvm overloaded vector suffixes")]
#[test_case::test_case(AmdArch::Gfx1201, 16, DType::Float16, 8, DType::Float32, 8, 8,
    &["@llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v8f16(<8 x half>, <8 x half>, <8 x float>)"],
    &[]; "gfx1201 uses llvm overloaded vector suffixes")]
#[test_case::test_case(AmdArch::Gfx1201, 16, DType::Int8, 8, DType::Int32, 8, 8,
    &["bitcast <8 x i8>", "to <2 x i32>", "@llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v2i32(i1 true, <2 x i32>", ", i1 true, <2 x i32>", ", <8 x i32>", ", i1 false)"],
    &[]; "gfx1201 int8 packs eight lanes into two i32 words")]
#[test_case::test_case(AmdArch::Gfx942, 32, DType::FP8E4M3, 8, DType::Float32, 4, 4,
    &["bitcast <8 x i8>", " to i64", "(i64, i64, <4 x float>, i32, i32, i32)"],
    &[]; "cdna3 fp8 packs eight lanes into one i64")]
#[test_case::test_case(AmdArch::Gfx950, 32, DType::FP8E4M3, 8, DType::Float32, 4, 4,
    &["bitcast <8 x i8>", " to i64", "(i64, i64, <4 x float>, i32, i32, i32)"],
    &[]; "cdna4 fp8 packs eight lanes into one i64")]
#[test_case::test_case(AmdArch::Gfx942, 32, DType::Int8, 8, DType::Int32, 4, 4,
    &["bitcast <8 x i8>", " to i64", "@llvm.amdgcn.mfma.i32.16x16x32.i8(i64", "(i64, i64, <4 x i32>, i32, i32, i32)"],
    &["i1 true"]; "cdna3 int8 packs eight lanes into one i64")]
#[test_case::test_case(AmdArch::Gfx950, 32, DType::BFloat16, 8, DType::Float32, 4, 4,
    &["@llvm.amdgcn.mfma.f32.16x16x32.bf16(<8 x bfloat>, <8 x bfloat>, <4 x float>"],
    &["to <8 x i16>", "(<8 x i16>"]; "cdna4 bf16 k32 takes native bfloat operands")]
#[test_case::test_case(AmdArch::Gfx950, 128, DType::FP8E5M2, 32, DType::Float32, 4, 4,
    &["bitcast <32 x i8>", "to <8 x i32>", "@llvm.amdgcn.mfma.scale.f32.16x16x128.f8f6f4(", "i32 1, i32 1, i32 0, i32 127, i32 0, i32 127)"],
    &[]; "cdna4 scaled fp8 uses i32 vectors and scale immediates")]
#[allow(clippy::too_many_arguments)]
fn amd_wmma_operand_packing(
    arch: AmdArch,
    k: usize,
    in_dt: DType,
    ab_lanes: usize,
    out_dt: DType,
    c_lanes: usize,
    c_count: usize,
    present: &[&str],
    absent: &[&str],
) {
    let meta = amd_wmma_meta(k, in_dt.clone(), out_dt.clone(), c_count);
    let sink = wmma_ssa_sink(in_dt, ab_lanes, out_dt, c_lanes, meta);
    let result = render_amd_linearized(&sink, arch, "amd_wmma");

    for needle in present {
        assert!(result.code.contains(needle), "missing {needle}:\n{}", result.code);
    }
    for needle in absent {
        assert!(!result.code.contains(needle), "unexpected {needle}:\n{}", result.code);
    }
}

#[test]
fn amd_gfx1201_direct_fp8_wmma_is_rejected() {
    let meta = amd_wmma_meta(16, DType::FP8E4M3, DType::Float32, 8);
    let sink = wmma_ssa_sink(DType::FP8E4M3, 8, DType::Float32, 8, meta);
    let linear = UOp::linear(svod_schedule::linearize_with_cfg(sink).into());
    let err = amd_renderer(AmdArch::Gfx1201)
        .render(&linear, Some("amd_direct_fp8"))
        .expect_err("the pinned Tinygrad RDNA4 table has no native FP8 WMMA");
    assert!(err.to_string().contains("no WMMA/MFMA intrinsic for arch=gfx1201"), "unexpected error: {err}");
}

#[test]
fn amd_rejects_undecomposed_sin() {
    let input = UOp::param(0, 1, DType::Float32, None);
    let output = UOp::param(1, 1, DType::Float32, None);
    let idx = UOp::const_(DType::Int32, ConstValue::Int(0));
    let input_idx = UOp::index().buffer(input).indices(vec![idx.clone()]).call().unwrap();
    let output_idx = UOp::index().buffer(output).indices(vec![idx]).call().unwrap();
    let value = UOp::load().index(input_idx).call();
    let sink = UOp::sink(vec![output_idx.store(value.try_sin().unwrap())]);

    let arch = AmdArch::Gfx1151;
    let code_renderer = amd_renderer(arch);
    let optimizer_renderer = svod_schedule::OptimizerRenderer::for_amd_arch(arch).with_rewrite_capabilities(
        svod_ir::RendererOps::all(),
        code_renderer.decompositor(),
        Some(amd_extra_matcher()),
    );
    let lowered =
        svod_schedule::apply_post_optimization_with_renderer(sink, &optimizer_renderer).expect("post optimization");
    let linear = UOp::linear(svod_schedule::linearize_with_cfg(lowered).into());
    let err = code_renderer.render(&linear, Some("amd_sin")).expect_err("un-decomposed Sin must fail the render");
    assert!(err.to_string().contains("un-decomposed Sin"), "{err}");
}

#[test]
fn amd_rejects_tensor_map_and_nvvm_intrinsics() {
    let map = TensorMap::new(0, ScalarDType::Float32, [64, 32], [16, 8], TensorMapSwizzle::None).unwrap();
    let read = UOp::custom(
        smallvec::smallvec![UOp::tensor_map_param(1, map), UOp::param(0, 64 * 32, DType::Float32, None)],
        "; {0} {1}".to_string(),
        DType::Void,
    );
    let linear = UOp::linear(svod_schedule::linearize_with_cfg(UOp::sink(vec![read])).into());
    let err = amd_renderer(AmdArch::Gfx1100).render(&linear, Some("k")).unwrap_err();
    assert!(matches!(err, svod_codegen::Error::UnsupportedTensorMapParam { slot: 1, .. }), "{err:?}");

    let foreign = UOp::custom(
        smallvec::smallvec![],
        "declare i32 @llvm.nvvm.shfl.sync.idx.i32(i32, i32, i32, i32)\n\
         call i32 @llvm.nvvm.shfl.sync.idx.i32(i32 -1, i32 0, i32 0, i32 31)"
            .to_string(),
        DType::Int32,
    );
    let out = UOp::index()
        .buffer(UOp::param(0, 1, DType::Int32, None))
        .indices(vec![UOp::native_const(0i32)])
        .call()
        .unwrap()
        .store(foreign);
    let linear = UOp::linear(svod_schedule::linearize_with_cfg(UOp::sink(vec![out])).into());
    let err = amd_renderer(AmdArch::Gfx942).render(&linear, Some("foreign")).unwrap_err();
    match err {
        svod_codegen::Error::ForeignIntrinsic { intrinsic, target } => {
            assert_eq!(intrinsic, "llvm.nvvm.shfl.sync.idx.i32");
            assert_eq!(target, "gfx942");
        }
        other => panic!("expected ForeignIntrinsic, got {other}"),
    }
}
