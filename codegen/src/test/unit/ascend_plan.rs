//! Ascend physical-plan tests: eligibility, tiling, the lowered block-tile
//! loop and the generated vector dataflow.

use std::sync::Arc;

use svod_device::device::{ProgramSpec, Renderer as DeviceRenderer};
use svod_dtype::DType;
use svod_ir::ops;
use svod_ir::{AxisId, AxisType, ConstValue, Op, UOp};

use crate::ascend::AscendRenderer;
use crate::ascend::plan::{self, AscendTarget, TileBase, TileLoop, VectorOperation};

const TARGET: AscendTarget = AscendTarget { aiv_cores: 40, ub_normal_bytes: 184 * 1024 };
const ELEMENTS: usize = 1 << 20;

fn element(buffer: Arc<UOp>, index: Arc<UOp>) -> Arc<UOp> {
    UOp::index().buffer(buffer).indices(vec![index]).call().unwrap()
}

fn buffer(slot: usize, dtype: DType) -> Arc<UOp> {
    UOp::param(slot, ELEMENTS, dtype, None)
}

fn constant(value: i64) -> Arc<UOp> {
    UOp::const_(DType::Int32, ConstValue::Int(value))
}

fn length(n: i64) -> Arc<UOp> {
    constant(n)
}

/// `for i in [0, n): out[i] = a[i] + b[i]`, the kernel shape rangeify hands
/// the optimizer for a contiguous addition.
fn add_sink(n: Arc<UOp>, dtype: DType) -> Arc<UOp> {
    let range = UOp::range_axis_dtype(n, AxisId::Renumbered(0), AxisType::Weak, DType::Int32);
    let load = |slot| UOp::load().index(element(buffer(slot, dtype.clone()), range.clone())).call();
    let store = element(buffer(0, dtype.clone()), range.clone()).store(load(1).try_add(&load(2)).unwrap());
    let info = svod_ir::KernelInfo {
        opts_to_apply: None,
        applied_opts: Vec::new(),
        dont_use_locals: false,
        name: Some("add".into()),
    };
    UOp::sink_with_info(vec![store.end([range].into_iter().collect())], Box::new(info))
}

fn f32_add(n: Arc<UOp>) -> Arc<UOp> {
    add_sink(n, DType::Float32)
}

fn f32_chain(n: Arc<UOp>) -> Arc<UOp> {
    let range = UOp::range_axis_dtype(n, AxisId::Renumbered(0), AxisType::Weak, DType::Int32);
    let load = |slot| UOp::load().index(element(buffer(slot, DType::Float32), range.clone())).call();
    let value = load(1).try_add(&load(2)).unwrap().try_mul(&load(3)).unwrap();
    let store = element(buffer(0, DType::Float32), range.clone()).store(value);
    let info = svod_ir::KernelInfo {
        opts_to_apply: None,
        applied_opts: Vec::new(),
        dont_use_locals: false,
        name: Some("chain".into()),
    };
    UOp::sink_with_info(vec![store.end([range].into_iter().collect())], Box::new(info))
}

fn f32_silu(n: Arc<UOp>) -> Arc<UOp> {
    let range = UOp::range_axis_dtype(n, AxisId::Renumbered(0), AxisType::Weak, DType::Int32);
    let x = UOp::load().index(element(buffer(1, DType::Float32), range.clone())).call();
    let scale = UOp::const_(DType::Float32, ConstValue::Float(-1.0 / std::f64::consts::LN_2));
    let exp2 = x.try_mul(&scale).unwrap().try_exp2().unwrap();
    let one = UOp::const_(DType::Float32, ConstValue::Float(1.0));
    let sigmoid = UOp::try_reciprocal(&one.try_add(&exp2).unwrap()).unwrap();
    let store = element(buffer(0, DType::Float32), range.clone()).store(x.try_mul(&sigmoid).unwrap());
    let info = svod_ir::KernelInfo {
        opts_to_apply: None,
        applied_opts: Vec::new(),
        dont_use_locals: false,
        name: Some("silu".into()),
    };
    UOp::sink_with_info(vec![store.end([range].into_iter().collect())], Box::new(info))
}

fn vector_plan(length: Option<u64>, target: &AscendTarget) -> crate::Result<plan::VectorPlan> {
    plan::VectorPlan::for_region(length, 2, vec![VectorOperation::Add], target)
}

fn vector_renderer() -> AscendRenderer {
    AscendRenderer::new().with_vector(true)
}

fn optimize(sink: Arc<UOp>, renderer: &AscendRenderer) -> Arc<UOp> {
    let optimizer = svod_schedule::OptimizerRenderer::ascend_910b().with_codegen_renderer(renderer);
    svod_schedule::apply_post_optimization_with_renderer(sink, &optimizer).expect("Ascend post-optimization")
}

/// The staged SINK -> PROGRAM -> LINEAR boundary the renderer consumes.
fn linearized(sink: &Arc<UOp>) -> Arc<UOp> {
    let renderer = vector_renderer();
    let program =
        crate::program_pipeline::program_from_sink_with_renderer(optimize(sink.clone(), &renderer), &renderer)
            .expect("PROGRAM");
    crate::program_pipeline::do_linearize(&program).expect("LINEAR")
}

fn linear_nodes(sink: &Arc<UOp>) -> Vec<Arc<UOp>> {
    let program = linearized(sink);
    let Op::Program(ops::Program { linear: Some(linear), .. }) = program.op() else { unreachable!() };
    let Op::Linear(ops::Linear { ops }) = linear.op() else { unreachable!() };
    ops.to_vec()
}

fn lower(sink: &Arc<UOp>) -> plan::TiledRegion {
    plan::recognize_tiled_region(&linear_nodes(sink), &TARGET)
        .expect("the lowered kernel must be a recognized tile loop")
}

fn program_spec(sink: &Arc<UOp>) -> ProgramSpec {
    let renderer = vector_renderer();
    let (_program, spec) = crate::program_pipeline::do_render(&linearized(sink), &renderer).expect("SOURCE");
    spec
}

fn source(sink: &Arc<UOp>) -> String {
    program_spec(sink).src
}

/// The scalar renderer's view of an already lowered kernel.
fn scalar_source(lowered: Arc<UOp>) -> String {
    let renderer = AscendRenderer::new().with_vector(false);
    let program = crate::program_pipeline::program_from_sink_with_renderer(lowered, &renderer).expect("PROGRAM");
    crate::program_pipeline::do_render(&program, &renderer).expect("SOURCE").1.src
}

fn gidx_blocks(sink: &Arc<UOp>) -> Option<i64> {
    sink.toposort().iter().find_map(|node| match node.op() {
        Op::Special(ops::Special { end, name }) if name == "gidx0" => match end.op() {
            Op::Const(value) => value.0.try_int(),
            _ => None,
        },
        _ => None,
    })
}

fn ordered(code: &str, needles: &[&str]) {
    let mut rest = code;
    for needle in needles {
        let Some(at) = rest.find(needle) else { panic!("missing/out of order {needle:?}:\n{code}") };
        rest = &rest[at + needle.len()..];
    }
}

#[test_case::test_case(0, 128, 1; "empty")]
#[test_case::test_case(1, 128, 1; "one element")]
#[test_case::test_case(127, 128, 1; "below one tile")]
#[test_case::test_case(128, 128, 1; "one tile")]
#[test_case::test_case(129, 128, 2; "one tile and one element")]
#[test_case::test_case(1000, 128, 8; "small")]
#[test_case::test_case(4096, 128, 32; "under a wave")]
#[test_case::test_case(100_000, 2504, 40; "wave sized")]
#[test_case::test_case(163_840, 4096, 40; "exactly one persistent wave")]
fn tiling_spreads_a_constant_length_over_at_most_one_wave(n: u64, tile: u32, blocks: u32) {
    let plan = vector_plan(Some(n), &TARGET).expect("plan");
    assert_eq!(plan.tile_elements, tile);
    assert_eq!(plan.blocks, blocks);
    assert_eq!(plan.tile_loop, if n <= blocks as u64 * tile as u64 { TileLoop::Single } else { TileLoop::Persistent });
    assert!(!plan.dynamic_length);
    assert_eq!(plan.ub_bytes, 3 * tile as usize * 4);
    assert!(plan.ub_bytes <= TARGET.ub_normal_bytes);
    assert_eq!(
        plan.identity(),
        format!(
            "vector-region-v{};engine=vector;loop={:?};blocks={blocks};tile={tile};length=const;inputs=2;ops=Add;ub={};sync=tque-single;tail=scalar-mte3s",
            plan::PHYSICAL_PLAN_VERSION,
            plan.tile_loop,
            plan.ub_bytes
        )
    );
}

#[test]
fn a_dynamic_length_keeps_the_default_tile_and_a_full_wave() {
    let plan = vector_plan(None, &TARGET).expect("plan");
    assert_eq!(plan.tile_elements, 4096);
    assert_eq!(plan.blocks, 40);
    assert_eq!(plan.tile_loop, TileLoop::Persistent);
    assert!(plan.dynamic_length);
    assert_eq!(plan.ub_bytes, 49_152);
    assert_ne!(plan.identity(), vector_plan(Some(1 << 20), &TARGET).unwrap().identity());
}

#[test]
fn a_tile_beyond_the_ub_capacity_is_rejected() {
    let tiny = AscendTarget { aiv_cores: 40, ub_normal_bytes: 4096 };
    let error = vector_plan(Some(1 << 20), &tiny).expect_err("oversized tile");
    assert!(error.to_string().contains("UB bytes"), "{error}");
}

#[test]
fn constant_lengths_lower_into_single_tile_blocks() {
    for (n, tile, blocks) in [(3, 128, 1), (1000, 128, 8), (4096, 128, 32), (100_000, 2504, 40)] {
        let sink = f32_add(length(n));
        let lowered = optimize(sink.clone(), &vector_renderer());
        assert_eq!(gidx_blocks(&lowered), Some(blocks), "n={n}");
        let region = lower(&sink);
        assert_eq!(region.plan.tile_elements, tile, "n={n}");
        assert_eq!(region.plan.tile_loop, TileLoop::Single, "n={n}");
        assert!(region.outer.is_none(), "n={n}");
        assert!(matches!(region.base, Some(TileBase::Product(_, _)) | Some(TileBase::Expr(_))), "n={n}");
        assert_eq!(spec_blocks(&sink), blocks, "n={n}");
        assert!(source(&sink).contains("AscendC::Add("), "n={n}");
    }
}

#[test]
fn add_mul_regions_use_one_ub_expression_and_include_it_in_identity() {
    let sink = f32_chain(length(1003));
    let region = lower(&sink);
    assert_eq!(region.inputs.len(), 3);
    assert_eq!(region.plan.operations, vec![VectorOperation::Add, VectorOperation::Mul]);
    assert_eq!(region.plan.ub_bytes, 5 * 512);
    assert!(region.plan.identity().contains("inputs=3;ops=Add,Mul"));
    assert_ne!(region.plan.identity(), lower(&f32_add(length(1003))).plan.identity());
    let code = source(&sink);
    ordered(
        &code,
        &[
            "AscendC::TBuf<AscendC::TPosition::VECCALC> temp_buffer_0;",
            "pipe.InitBuffer(temp_buffer_0, 512);",
            "AscendC::DataCopy(input_0_local, gm_input_0[tile_offset], tile_aligned);",
            "AscendC::DataCopy(input_1_local, gm_input_1[tile_offset], tile_aligned);",
            "AscendC::DataCopy(input_2_local, gm_input_2[tile_offset], tile_aligned);",
            "AscendC::Add(temp_0, input_0, input_1, tile_aligned);",
            "AscendC::Mul(out_local, temp_0, input_2, tile_aligned);",
            "out_queue.EnQue(out_local);",
            "temp_buffer_0.FreeTensor(temp_0);",
            "AscendC::DataCopy(gm_out[tile_offset], out_in, tile_aligned);",
            "(*(data1_ptr + (tile_base + tail_i)) + *(data2_ptr + (tile_base + tail_i))) * *(data3_ptr + (tile_base + tail_i))",
        ],
    );
    assert_eq!(code.matches("AscendC::DataCopy(gm_out").count(), 1, "{code}");
}

#[test]
fn silu_uses_the_direct_vector_primitive_and_numerical_tail() {
    let sink = f32_silu(length(1003));
    assert!(plan::recognize_contiguous_region(&sink).is_some());
    let region = lower(&sink);
    assert_eq!(region.inputs.len(), 1);
    assert_eq!(region.plan.operations, vec![VectorOperation::Silu]);
    assert_eq!(region.plan.ub_bytes, 2 * 512);
    assert!(region.plan.identity().contains("inputs=1;ops=Silu"));
    let code = source(&sink);
    ordered(
        &code,
        &[
            "AscendC::Silu(out_local, input_0, tile_aligned);",
            "out_queue.EnQue(out_local);",
            "if (tile_tail > 0) {",
            "const float tail_scaled = tail_x * -1.4426950216293335f;",
            "const bool tail_nan = (tail_scaled != tail_scaled);",
            "const float tail_exp2 = (tail_scaled >= 128.0f) ? __builtin_inff()",
            "const float tail_limited = (tail_scaled < -150.0f) ? 0.0f : tail_exp2;",
            "tail_x * (1.0f / (1.0f + tail_exp2_special));",
        ],
    );
    assert!(!code.contains("temp_buffer_0"), "{code}");
}

#[test]
fn regions_that_exceed_ub_stay_on_the_scalar_path() {
    let target = AscendTarget { aiv_cores: 40, ub_normal_bytes: 4 * 512 };
    let renderer = vector_renderer().with_target(target);
    let lowered = optimize(f32_chain(length(1000)), &renderer);
    assert!(gidx_blocks(&lowered).is_none(), "five UB tiles exceed the target");
    assert!(!scalar_source(lowered).contains("TPipe"));
}

#[test]
fn long_lengths_keep_a_persistent_tile_loop_over_a_full_wave() {
    let sink = f32_add(length(1_000_000));
    let lowered = optimize(sink.clone(), &vector_renderer());
    assert_eq!(gidx_blocks(&lowered), Some(40));
    let region = lower(&sink);
    assert_eq!(region.plan.tile_loop, TileLoop::Persistent);
    assert_eq!(region.plan.blocks, 40);
    assert_eq!(region.plan.tile_elements, 4096);
    assert!(region.outer.is_some());
    let code = source(&sink);
    assert!(code.contains("for (int32_t ridx0_0 = 0; ridx0_0 < (1 + (999999 / 163840)); ridx0_0++) {"), "{code}");
    assert!(code.contains("int32_t alu0 = ((ridx0_0 * 40) + gidx0);"), "{code}");
    assert_eq!(spec_blocks(&sink), 40);
}

#[test]
fn a_dynamic_length_binds_the_tile_count_to_the_kernel_scalar() {
    let n = UOp::variable("n".into(), 1, 1 << 20, DType::Int32);
    let sink = f32_add(n.clone());
    let region = lower(&sink);
    assert_eq!(region.plan.tile_loop, TileLoop::Persistent);
    assert!(region.plan.dynamic_length);
    assert_eq!(region.plan.blocks, 40);
    let spec = program_spec(&sink);
    assert_eq!(spec.abi.len(), 4, "three buffers and the length scalar");
    assert_eq!(spec.var_names, vec!["n"]);
    assert_eq!(spec.global_size[0].vmax(), &ConstValue::Int(40));
    let code = source(&sink);
    // The final simplifier drops the `n > 0` guard once the variable's
    // declared minimum is non-negative; a zero length then runs one tile
    // iteration whose clamped count is zero (see the host mock below).
    assert!(code.contains("for (int32_t ridx0_0 = 0; ridx0_0 < (1 + ((data3 + -1) / 163840)); ridx0_0++) {"), "{code}");

    let chain = f32_chain(n);
    let region = lower(&chain);
    assert_eq!(region.plan.tile_loop, TileLoop::Persistent);
    assert_eq!(region.plan.operations, vec![VectorOperation::Add, VectorOperation::Mul]);
    assert!(source(&chain).contains("AscendC::Mul(out_local"));
}

const STRIDE: i64 = 40 * 4096;

#[test]
fn lengths_whose_index_arithmetic_could_overflow_stay_scalar() {
    // `base + T - n` must stay within int32: the largest length a wave may
    // stride past is `i32::MAX - stride`.
    let hot = f32_add(length(i32::MAX as i64 - STRIDE));
    let region = lower(&hot);
    assert_eq!(region.plan.tile_loop, TileLoop::Persistent);
    assert!(source(&hot).contains("AscendC::Add("));
    // One past the limit the persistent form could overflow, so the matcher
    // declines; the renderer may still run the untouched loop as a single
    // block whose 4096-element emitter tiles leave room up to `i32::MAX - T`.
    let single = f32_add(length(i32::MAX as i64 - STRIDE + 1));
    assert!(gidx_blocks(&optimize(single.clone(), &vector_renderer())).is_none(), "not lowered");
    let region = lower(&single);
    assert_eq!((region.plan.blocks, region.plan.tile_elements, region.plan.tile_loop), (1, 4096, TileLoop::Single));
    assert!(source(&single).contains("AscendC::Add("));
    for n in [i32::MAX as i64 - 4095, i32::MAX as i64] {
        let sink = f32_add(length(n));
        assert!(gidx_blocks(&optimize(sink.clone(), &vector_renderer())).is_none(), "n={n} lowered");
        assert!(plan::recognize_tiled_region(&linear_nodes(&sink), &TARGET).is_none(), "n={n} re-recognized");
        assert!(!source(&sink).contains("TPipe"), "n={n} rendered as vector");
    }
    // Runtime lengths carry their declared range; every value in it must fit
    // and the minimum must be non-negative so `n - 1` cannot wrap.
    for (min, max, vector) in [
        (1, i32::MAX as i64 - STRIDE, true),
        (0, i32::MAX as i64, false),
        (1, i32::MAX as i64, false),
        (-1, 1 << 20, false),
    ] {
        let sink = f32_add(UOp::variable("n".into(), min, max, DType::Int32));
        assert_eq!(
            gidx_blocks(&optimize(sink.clone(), &vector_renderer())).is_some(),
            vector,
            "min={min} max={max} lowered"
        );
        assert_eq!(
            plan::recognize_tiled_region(&linear_nodes(&sink), &TARGET).is_some(),
            vector,
            "min={min} max={max} re-recognized"
        );
        assert_eq!(source(&sink).contains("TPipe"), vector, "min={min} max={max} rendered");
    }
}

/// A hand-authored block/tile loop of the shape the matcher lowers to, in
/// `dtype`, with the element index built from the block index, the element
/// loop variable and the block base by `index_of`.
fn authored_sink(dtype: DType, tile: i64, index_of: impl Fn(&Arc<UOp>, &Arc<UOp>, &Arc<UOp>) -> Arc<UOp>) -> Arc<UOp> {
    let constant = |value: i64| UOp::const_(dtype.clone(), ConstValue::Int(value));
    let gidx = UOp::special_dtype(constant(8), "gidx0".into(), dtype.clone());
    let range = UOp::range_axis_dtype(constant(128), AxisId::Renumbered(0).child(1), AxisType::Loop, dtype.clone());
    let base = gidx.mul(&constant(tile));
    let index = index_of(&gidx, &range, &base);
    let load = |slot| UOp::load().index(element(buffer(slot, DType::Float32), index.clone())).call();
    let value = load(1).try_add(&load(2)).unwrap();
    let store = element(buffer(0, DType::Float32), index).store(value);
    UOp::sink(vec![store.end([range].into_iter().collect())])
}

/// The matcher declines a kernel that already carries a hardware index; the
/// renderer's re-recognition must decline it too, so it renders scalar.
fn assert_not_rerecognized(sink: Arc<UOp>) {
    let lowered = optimize(sink.clone(), &vector_renderer());
    assert_eq!(gidx_blocks(&lowered), Some(8), "the authored index is left alone");
    assert!(
        plan::recognize_tiled_region(&linear_nodes(&sink), &TARGET).is_none(),
        "re-recognized:\n{}",
        lowered.tree()
    );
    let code = scalar_source(lowered);
    assert!(code.contains("*(data0_ptr + "), "scalar stores expected:\n{code}");
}

#[test]
fn only_a_unit_stride_element_loop_is_rerecognized() {
    let twice = |r: &Arc<UOp>| r.mul(&constant(2));
    // `base + 2r`, `base + (r + 4)`, `base + (r << 1)`.
    assert_not_rerecognized(authored_sink(DType::Int32, 128, |_, r, b| b.add(&twice(r))));
    assert_not_rerecognized(authored_sink(DType::Int32, 128, |_, r, b| b.add(&r.add(&constant(4)))));
    assert_not_rerecognized(authored_sink(DType::Int32, 128, |_, r, b| {
        b.add(&UOp::new(Op::Binary(svod_ir::BinaryOp::Shl, r.clone(), constant(1)), DType::Int32))
    }));
    // `gidx0 * T + 2r`, `2r * T + gidx0`-style and accumulator forms whose
    // accumulator is not the loop variable.
    assert_not_rerecognized(authored_sink(DType::Int32, 128, |g, r, _| {
        UOp::try_mulacc(g.clone(), constant(128), twice(r)).unwrap()
    }));
    assert_not_rerecognized(authored_sink(DType::Int32, 128, |_, r, b| {
        UOp::try_mulacc(twice(r), constant(128), b.clone()).unwrap()
    }));
    // The exact forms are recognized.
    let plain = authored_sink(DType::Int32, 128, |_, r, b| b.add(r));
    assert!(source(&plain).contains("AscendC::Add("));
    let fused =
        authored_sink(DType::Int32, 128, |g, r, _| UOp::try_mulacc(g.clone(), constant(128), r.clone()).unwrap());
    assert!(source(&fused).contains("AscendC::Add("));
}

/// A LINEAR list shaped like the lowered tile loop, in `dtype`, for the
/// renderer's re-recognition directly (the PROGRAM boundary already refuses
/// int64 hardware indices, so this is the only way such a list can reach it).
fn authored_linear(dtype: DType, tile: i64) -> Vec<Arc<UOp>> {
    let constant = |value: i64| UOp::const_(dtype.clone(), ConstValue::Int(value));
    let gidx = UOp::special_dtype(constant(8), "gidx0".into(), dtype.clone());
    let base = gidx.mul(&constant(tile));
    let inner = UOp::range_axis_dtype(constant(128), AxisId::Renumbered(0).child(1), AxisType::Loop, dtype.clone());
    let index = base.add(&inner);
    let element_at = |slot: usize| element(buffer(slot, DType::Float32), index.clone());
    let load = |slot| UOp::load().index(element_at(slot)).call();
    let (lhs, rhs) = (load(1), load(2));
    let sum = lhs.try_add(&rhs).unwrap();
    let store = element_at(0).store(sum.clone());
    vec![
        gidx,
        base,
        inner.clone(),
        index.clone(),
        element_at(1),
        lhs,
        element_at(2),
        rhs,
        element_at(0),
        sum,
        store.clone(),
        store.end([inner].into_iter().collect()),
    ]
}

#[test]
fn int64_tile_loops_stay_scalar() {
    // The emitter computes int32 tile bases; an int64 loop is not narrowed.
    let int64 = authored_linear(DType::Int64, 128);
    assert!(plan::recognize_tiled_region(&int64, &TARGET).is_none(), "int64 loop");
    let int64_count = authored_linear(DType::Int64, 4096);
    assert!(plan::recognize_tiled_region(&int64_count, &TARGET).is_none(), "int64 count");
    // The same list in int32 is recognized.
    assert!(plan::recognize_tiled_region(&authored_linear(DType::Int32, 128), &TARGET).is_some());
}

#[test]
fn re_recognition_keeps_to_the_planner_tile_contract() {
    for tile in [8i64, 64, 8192, 32_768, 4104] {
        assert_not_rerecognized(authored_sink(DType::Int32, tile, |_, r, b| b.add(r)));
    }
    for tile in [128i64, 2504, 4096] {
        assert!(
            source(&authored_sink(DType::Int32, tile, |_, r, b| b.add(r))).contains("AscendC::Add("),
            "tile={tile}"
        );
    }
    assert!(
        plan::recognize_tiled_region(
            &linear_nodes(&authored_sink(DType::Int32, 128, |_, r, b| b.add(r))),
            &AscendTarget { aiv_cores: 4, ub_normal_bytes: 184 * 1024 }
        )
        .is_none(),
        "8 blocks exceed a 4-core wave"
    );
}

#[test]
fn targets_without_cores_or_ub_are_rejected() {
    let error =
        vector_plan(Some(1000), &AscendTarget { aiv_cores: 0, ub_normal_bytes: 184 * 1024 }).expect_err("no cores");
    assert!(error.to_string().contains("no vector cores"), "{error}");
    let error = vector_plan(Some(1000), &AscendTarget { aiv_cores: 40, ub_normal_bytes: 0 }).expect_err("no UB");
    assert!(error.to_string().contains("normal UB bytes"), "{error}");
    let tiny = AscendTarget { aiv_cores: 40, ub_normal_bytes: 3 * 512 };
    assert!(vector_plan(Some(1000), &tiny).is_ok());
    let renderer =
        AscendRenderer::new().with_vector(true).with_target(AscendTarget { aiv_cores: 0, ub_normal_bytes: 0 });
    assert!(gidx_blocks(&optimize(f32_add(length(1000)), &renderer)).is_none(), "the matcher declines");
    assert!(
        plan::recognize_tiled_region(
            &linear_nodes(&authored_sink(DType::Int32, 128, |_, r, b| b.add(r))),
            renderer.target()
        )
        .is_none()
    );
}

fn spec_blocks(sink: &Arc<UOp>) -> i64 {
    match program_spec(sink).global_size[0].vmax() {
        ConstValue::Int(blocks) => *blocks,
        other => panic!("constant launch geometry, got {other:?}"),
    }
}

#[test]
fn vector_source_orders_copy_compute_copy_out_and_the_scalar_tail() {
    let code = source(&f32_add(length(1003)));
    let identity = format!(
        "// svod-ascend-plan: vector-region-v{};engine=vector;loop=Single;blocks=8;tile=128;length=const;inputs=2;ops=Add;ub=1536;sync=tque-single;tail=scalar-mte3s",
        plan::PHYSICAL_PLAN_VERSION
    );
    ordered(
        &code,
        &[
            "AscendC::GetBlockIdx()",
            identity.as_str(),
            "pipe.InitBuffer(in_queue_0, 1, 512)",
            "pipe.InitBuffer(out_queue, 1, 512)",
            "int32_t gidx0 = (int32_t)block_idx",
            "const int32_t tile_count = ",
            "if (tile_count > 0) {",
            "gm_input_0.SetGlobalBuffer(data1_ptr + tile_base, tile_count)",
            "for (int32_t tile_offset = 0; tile_offset < tile_count; tile_offset += 128) {",
            "const int32_t tile_aligned = tile_valid & ~7",
            "in_queue_0.AllocTensor<float>()",
            "AscendC::DataCopy(input_0_local, gm_input_0[tile_offset], tile_aligned)",
            "AscendC::DataCopy(input_1_local, gm_input_1[tile_offset], tile_aligned)",
            "in_queue_1.EnQue(input_1_local)",
            "in_queue_0.DeQue<float>()",
            "in_queue_1.DeQue<float>()",
            "out_queue.AllocTensor<float>()",
            "AscendC::Add(out_local, input_0, input_1, tile_aligned)",
            "out_queue.EnQue(out_local)",
            "in_queue_0.FreeTensor(input_0)",
            "out_queue.DeQue<float>()",
            "AscendC::DataCopy(gm_out[tile_offset], out_in, tile_aligned)",
            "out_queue.FreeTensor(out_in)",
            "if (tile_tail > 0) {",
            "pipe.FetchEventID(AscendC::HardEvent::MTE3_S)",
            "AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(drain_event)",
            "AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(drain_event)",
            "pipe.ReleaseEventID<AscendC::HardEvent::MTE3_S>(drain_event);",
            "for (int32_t tail_i = tile_offset + tile_aligned; tail_i < tile_offset + tile_valid; ++tail_i) {",
            "*(data0_ptr + (tile_base + tail_i)) = (*(data1_ptr + (tile_base + tail_i)) + *(data2_ptr + (tile_base + tail_i)))",
        ],
    );
    assert_eq!(code.matches('{').count(), code.matches('}').count(), "balanced blocks:\n{code}");
    assert_eq!(code.matches("AscendC::Add(").count(), 1, "{code}");
    assert_eq!(code.matches("*(data0_ptr").count(), 1, "one scalar tail store:\n{code}");
    for forbidden in ["__shared__", "DataCopyPad", "AscendC::SyncAll", "VECIN, 2>"] {
        assert!(!code.contains(forbidden), "unexpected {forbidden}:\n{code}");
    }
}

#[test_case::test_case(DType::Float16; "f16")]
#[test_case::test_case(DType::Int32; "i32")]
fn other_dtypes_stay_scalar(dtype: DType) {
    assert_scalar(add_sink(length(1000), dtype));
}

#[test]
fn views_broadcasts_gates_aliasing_and_other_kernels_stay_scalar() {
    // A view offset on an input: the index is no longer the identity.
    let range = UOp::range_axis_dtype(length(1000), AxisId::Renumbered(0), AxisType::Weak, DType::Int32);
    let offset = range.try_add(&constant(4)).unwrap();
    let lhs = UOp::load().index(element(buffer(1, DType::Float32), offset)).call();
    let rhs = UOp::load().index(element(buffer(2, DType::Float32), range.clone())).call();
    assert_scalar(UOp::sink(vec![
        element(buffer(0, DType::Float32), range.clone())
            .store(lhs.try_add(&rhs).unwrap())
            .end([range.clone()].into_iter().collect()),
    ]));

    // A broadcast operand read at a constant index.
    let rhs = UOp::load().index(element(buffer(2, DType::Float32), constant(0))).call();
    let lhs = UOp::load().index(element(buffer(1, DType::Float32), range.clone())).call();
    let range = UOp::range_axis_dtype(length(1000), AxisId::Renumbered(0), AxisType::Weak, DType::Int32);
    assert_scalar(UOp::sink(vec![
        element(buffer(0, DType::Float32), range.clone())
            .store(lhs.try_add(&rhs).unwrap())
            .end([range].into_iter().collect()),
    ]));

    // A gated load (a bounded view of the length).
    let range = UOp::range_axis_dtype(length(1000), AxisId::Renumbered(0), AxisType::Weak, DType::Int32);
    let valid = range.try_cmplt(&constant(997)).unwrap();
    let zero = UOp::const_(DType::Float32, ConstValue::Float(0.0));
    let lhs = UOp::load()
        .index(element(buffer(1, DType::Float32), range.clone()))
        .alt(zero.clone())
        .gate(valid.clone())
        .call();
    let rhs = UOp::load().index(element(buffer(2, DType::Float32), range.clone())).call();
    assert_scalar(UOp::sink(vec![
        element(buffer(0, DType::Float32), range.clone())
            .store(lhs.try_add(&rhs).unwrap())
            .end([range].into_iter().collect()),
    ]));

    // The output aliases an input slot.
    let range = UOp::range_axis_dtype(length(1000), AxisId::Renumbered(0), AxisType::Weak, DType::Int32);
    let lhs = UOp::load().index(element(buffer(1, DType::Float32), range.clone())).call();
    let rhs = UOp::load().index(element(buffer(2, DType::Float32), range.clone())).call();
    assert_scalar(UOp::sink(vec![
        element(buffer(1, DType::Float32), range.clone())
            .store(lhs.try_add(&rhs).unwrap())
            .end([range].into_iter().collect()),
    ]));

    // Two loops in one kernel, each a provable addition on its own.
    let loop_for = |axis: usize, out: usize| {
        let range = UOp::range_axis_dtype(length(1000), AxisId::Renumbered(axis), AxisType::Weak, DType::Int32);
        let lhs = UOp::load().index(element(buffer(1, DType::Float32), range.clone())).call();
        let rhs = UOp::load().index(element(buffer(2, DType::Float32), range.clone())).call();
        element(buffer(out, DType::Float32), range.clone())
            .store(lhs.try_add(&rhs).unwrap())
            .end([range].into_iter().collect())
    };
    assert_scalar(UOp::sink(vec![loop_for(0, 0), loop_for(1, 3)]));

    // Subtraction remains outside the Add/Mul region contract.
    let range = UOp::range_axis_dtype(length(1000), AxisId::Renumbered(0), AxisType::Weak, DType::Int32);
    let lhs = UOp::load().index(element(buffer(1, DType::Float32), range.clone())).call();
    let rhs = UOp::load().index(element(buffer(2, DType::Float32), range.clone())).call();
    let product = lhs.try_mul(&rhs).unwrap();
    assert_scalar(UOp::sink(vec![
        element(buffer(0, DType::Float32), range.clone())
            .store(product.try_sub(&lhs).unwrap())
            .end([range].into_iter().collect()),
    ]));

    // A kernel that already carries a hardware index.
    let index = UOp::special_dtype(constant(8), "gidx0".into(), DType::Int32);
    let lhs = UOp::load().index(element(buffer(1, DType::Float32), index.clone())).call();
    let rhs = UOp::load().index(element(buffer(2, DType::Float32), index.clone())).call();
    let store = element(buffer(0, DType::Float32), index).store(lhs.try_add(&rhs).unwrap());
    let sink = UOp::sink(vec![store]);
    let lowered = optimize(sink.clone(), &vector_renderer());
    assert_eq!(gidx_blocks(&lowered), Some(8), "the authored index is left alone");
    assert!(plan::recognize_tiled_region(&linear_nodes(&sink), &TARGET).is_none());
}

fn assert_scalar(sink: Arc<UOp>) {
    let lowered = optimize(sink.clone(), &vector_renderer());
    assert!(gidx_blocks(&lowered).is_none(), "no block axis must be injected:\n{}", lowered.tree());
    assert!(plan::recognize_contiguous_region(&lowered).is_none(), "re-recognized after lowering:\n{}", lowered.tree());
    let code = scalar_source(lowered.clone());
    assert!(!code.contains("TPipe"), "scalar fallback expected:\n{code}");
    assert!(code.contains(" = "), "scalar arithmetic expected:\n{code}");
}

#[test]
fn the_matcher_is_idempotent() {
    let input = optimize(f32_add(length(1000)), &AscendRenderer::new().with_vector(false));
    let lowered = plan::lower_contiguous_region(&input, &TARGET).expect("first lowering");
    assert!(plan::recognize_contiguous_region(&input).is_some());
    assert!(plan::lower_contiguous_region(&lowered, &TARGET).is_none(), "a lowered kernel is not lowered twice");
    assert!(plan::recognize_contiguous_region(&lowered).is_none());
}

#[test]
fn the_scalar_override_removes_the_matcher_and_moves_the_profile_identity() {
    assert!(crate::ascend::vector_enabled_in(|_| None));
    assert!(crate::ascend::vector_enabled_in(|key| (key == "SVOD_ASCEND_VECTOR").then(|| "1".into())));
    assert!(!crate::ascend::vector_enabled_in(|key| (key == "SVOD_ASCEND_VECTOR").then(|| "0".into())));
    assert!(!crate::ascend::vector_enabled_in(|key| (key == "SVOD_ASCEND_VECTOR").then(|| " false ".into())));

    let vector = vector_renderer();
    let scalar = AscendRenderer::new().with_vector(false);
    assert!(DeviceRenderer::pre_decomposition_matcher(&vector).is_some());
    assert!(DeviceRenderer::pre_decomposition_matcher(&scalar).is_none());
    assert!(DeviceRenderer::extra_matcher(&vector).is_some());
    assert!(DeviceRenderer::extra_matcher(&scalar).is_none());
    let bind =
        |renderer: &AscendRenderer| svod_schedule::OptimizerRenderer::ascend_910b().with_codegen_renderer(renderer);
    assert_ne!(bind(&vector).cache_fingerprint(), bind(&scalar).cache_fingerprint());
    assert!(gidx_blocks(&optimize(f32_add(length(1000)), &scalar)).is_none());
}

#[test]
fn the_lowered_scalar_rendering_is_a_correct_block_parallel_kernel() {
    // The same IR through the scalar renderer: each block loops over its own
    // clamped tile, so the fallback of a vector kernel needs no second plan.
    let code = scalar_source(optimize(f32_add(length(1003)), &vector_renderer()));
    assert!(code.contains("int32_t gidx0 = (int32_t)block_idx;"), "{code}");
    assert!(
        code.contains("for (int32_t ridx0_1 = 0; ridx0_1 < (0 > (128 - (0 > (((gidx0 * 128) + 128) + -1003)"),
        "{code}"
    );
    assert!(code.contains("*(data0_ptr + alu0) = (val1 + val2);"), "{code}");
}

/// The AscendC surface the vector kernels use, as a host mock that checks the
/// contract the installed headers document: 32-byte aligned `DataCopy` of
/// whole 32-byte blocks inside the bound `GlobalTensor`, UB within one AIV's
/// normal capacity, and one live slot per queue.
const ASCENDC_MOCK: &str = r#"
#include <cstdint>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#define GM_ADDR void*
namespace AscendC {
inline uint32_t g_block_idx = 0;
inline uint32_t GetBlockIdx() { return g_block_idx; }
inline uint32_t GetBlockNum() { return 0; }
enum class QuePosition { VECIN, VECOUT };
enum class TPosition { VECCALC };
enum class HardEvent { MTE3_S };
using TEventID = int8_t;
struct Slot { std::vector<float> data; bool live = false; };
template <typename T> struct LocalTensor;
template <QuePosition P, int N> struct TQue {
  Slot* slot = nullptr;
  template <typename T> LocalTensor<T> AllocTensor();
  template <typename T> LocalTensor<T> DeQue();
  template <typename T> void EnQue(LocalTensor<T>);
  template <typename T> void FreeTensor(LocalTensor<T>);
};
template <TPosition P> struct TBuf {
  Slot* slot = nullptr;
  template <typename T> LocalTensor<T> AllocTensor() {
    if (slot->live) { std::fprintf(stderr, "AllocTensor on a live TBuf slot\n"); std::abort(); }
    slot->live = true; return LocalTensor<T>{slot->data.data(), slot->data.size(), slot};
  }
  template <typename T> void FreeTensor(LocalTensor<T> t) { t.slot->live = false; }
};
template <typename T> struct GlobalTensor {
  T* base = nullptr; uint32_t len = 0;
  void SetGlobalBuffer(T* p, uint32_t l) {
    if ((reinterpret_cast<uintptr_t>(p) & 31) != 0) { std::fprintf(stderr, "misaligned GM %p\n", p); std::abort(); }
    base = p; len = l;
  }
  GlobalTensor operator[](uint32_t off) const {
    if (off > len) { std::fprintf(stderr, "GM offset %u past %u\n", off, len); std::abort(); }
    return GlobalTensor{base + off, len - off};
  }
};
template <typename T> struct LocalTensor { T* ptr = nullptr; size_t len = 0; Slot* slot = nullptr; };
template <QuePosition P, int N> template <typename T> LocalTensor<T> TQue<P, N>::AllocTensor() {
  if (slot->live) { std::fprintf(stderr, "AllocTensor on a live slot\n"); std::abort(); }
  slot->live = true; return LocalTensor<T>{slot->data.data(), slot->data.size(), slot};
}
template <QuePosition P, int N> template <typename T> LocalTensor<T> TQue<P, N>::DeQue() {
  if (!slot->live) { std::fprintf(stderr, "DeQue on an empty slot\n"); std::abort(); }
  return LocalTensor<T>{slot->data.data(), slot->data.size(), slot};
}
template <QuePosition P, int N> template <typename T> void TQue<P, N>::EnQue(LocalTensor<T>) {}
template <QuePosition P, int N> template <typename T> void TQue<P, N>::FreeTensor(LocalTensor<T> t) { t.slot->live = false; }
struct TPipe {
  size_t ub = 0;
  template <QuePosition P, int N> void InitBuffer(TQue<P, N>& q, int num, int bytes) {
    if (num != 1 || bytes % 32 != 0 || bytes % 4 != 0) { std::fprintf(stderr, "bad InitBuffer\n"); std::abort(); }
    ub += bytes;
    if (ub > 184 * 1024) { std::fprintf(stderr, "UB overcommitted %zu\n", ub); std::abort(); }
    q.slot = new Slot{std::vector<float>(bytes / 4)};
  }
  template <TPosition P> void InitBuffer(TBuf<P>& q, int bytes) {
    if (bytes % 32 != 0 || bytes % 4 != 0) { std::fprintf(stderr, "bad TBuf InitBuffer\n"); std::abort(); }
    ub += bytes;
    if (ub > 184 * 1024) { std::fprintf(stderr, "UB overcommitted %zu\n", ub); std::abort(); }
    q.slot = new Slot{std::vector<float>(bytes / 4)};
  }
  TEventID FetchEventID(HardEvent) { return 0; }
  template <HardEvent E> void ReleaseEventID(TEventID) {}
};
template <HardEvent E> void SetFlag(TEventID) {}
template <HardEvent E> void WaitFlag(TEventID) {}
inline void check_copy(uint32_t count, size_t dst_len, uint32_t src_len, const void* src) {
  if (count % 8 != 0 || (reinterpret_cast<uintptr_t>(src) & 31) != 0 || count > dst_len || count > src_len) {
    std::fprintf(stderr, "bad DataCopy count=%u dst=%zu src=%u addr=%p\n", count, dst_len, src_len, src);
    std::abort();
  }
}
template <typename T> void DataCopy(LocalTensor<T> dst, GlobalTensor<T> src, int count) {
  check_copy(count, dst.len, src.len, src.base);
  std::memcpy(dst.ptr, src.base, count * sizeof(T));
}
template <typename T> void DataCopy(GlobalTensor<T> dst, LocalTensor<T> src, int count) {
  check_copy(count, src.len, dst.len, dst.base);
  std::memcpy(dst.base, src.ptr, count * sizeof(T));
}
template <typename T> void Add(LocalTensor<T> dst, LocalTensor<T> a, LocalTensor<T> b, int count) {
  for (int i = 0; i < count; ++i) dst.ptr[i] = a.ptr[i] + b.ptr[i];
}
template <typename T> void Mul(LocalTensor<T> dst, LocalTensor<T> a, LocalTensor<T> b, int count) {
  for (int i = 0; i < count; ++i) dst.ptr[i] = a.ptr[i] * b.ptr[i];
}
template <typename T> void Silu(LocalTensor<T> dst, LocalTensor<T> src, int count) {
  for (int i = 0; i < count; ++i) dst.ptr[i] = src.ptr[i] / (1.0f + std::exp(-src.ptr[i]));
}
}  // namespace AscendC
"#;

fn run_host_kernel(code: &str, harness: String, label: &str) {
    use std::io::Write;
    use std::process::{Command, Stdio};

    let kernel = code
        .replace("#include \"kernel_operator.h\"", ASCENDC_MOCK)
        .replace("__global__ __vector__ ", "")
        .replace("__gm__ ", "");
    let source = format!("{kernel}\n{harness}\n");
    let executable = std::env::temp_dir().join(format!("svod-ascend-vector-{}-{label}", std::process::id()));
    let Ok(mut child) = Command::new("clang++")
        .args(["-std=c++17", "-O0", "-x", "c++", "-", "-o"])
        .arg(&executable)
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
    else {
        eprintln!("skipped: clang++ is unavailable");
        return;
    };
    child.stdin.take().unwrap().write_all(source.as_bytes()).expect("write host Ascend harness");
    let output = child.wait_with_output().expect("wait for host Ascend compilation");
    if !output.status.success() {
        panic!("host rejected Ascend source:\n{}\n{}", String::from_utf8_lossy(&output.stderr), source);
    }
    let result = Command::new(&executable).output().expect("run host Ascend harness");
    let _ = std::fs::remove_file(&executable);
    if !result.status.success() {
        panic!("host Ascend harness failed for {label}:\n{}", String::from_utf8_lossy(&result.stderr));
    }
}

fn host_kernel(code: &str, call: &str, n: usize, capacity: usize, blocks: u32) {
    let harness = format!(
        "alignas(64) static float a[{capacity}];\nalignas(64) static float b[{capacity}];\nalignas(64) static float c[{capacity}];\nint main() {{\n  int32_t n = {n};\n  for (size_t i = 0; i < {capacity}; ++i) {{ a[i] = 0.5f * i - 3.0f; b[i] = 2.0f - 0.25f * i; c[i] = -1.0f; }}\n  for (uint32_t blk = 0; blk < {blocks}; ++blk) {{ AscendC::g_block_idx = blk; {call}; }}\n  int bad = 0;\n  for (size_t i = 0; i < {capacity}; ++i) {{ float want = i < static_cast<size_t>(n) ? a[i] + b[i] : -1.0f; if (c[i] != want && bad++ < 5) std::fprintf(stderr, \"c[%zu]=%g want %g\\n\", i, c[i], want); }}\n  return bad != 0;\n}}\n"
    );
    run_host_kernel(code, harness, &format!("add-{n}"));
}

fn host_chain_kernel(code: &str, n: usize, capacity: usize, blocks: u32) {
    let harness = format!(
        "alignas(64) static float a[{capacity}];\nalignas(64) static float b[{capacity}];\nalignas(64) static float d[{capacity}];\nalignas(64) static float c[{capacity}];\nint main() {{\n  for (size_t i = 0; i < {capacity}; ++i) {{ a[i] = 0.5f * i - 3.0f; b[i] = 2.0f - 0.25f * i; d[i] = 0.01f * i + 0.5f; c[i] = -1.0f; }}\n  for (uint32_t blk = 0; blk < {blocks}; ++blk) {{ AscendC::g_block_idx = blk; chain(c, a, b, d); }}\n  int bad = 0;\n  for (size_t i = 0; i < {capacity}; ++i) {{ float want = i < static_cast<size_t>({n}) ? (a[i] + b[i]) * d[i] : -1.0f; if (c[i] != want && bad++ < 5) std::fprintf(stderr, \"c[%zu]=%g want %g\\n\", i, c[i], want); }}\n  return bad != 0;\n}}\n"
    );
    run_host_kernel(code, harness, &format!("chain-{n}"));
}

#[test]
fn generated_kernels_execute_correctly_on_the_host_mock() {
    let cases: [(usize, u32); 9] =
        [(1, 1), (3, 1), (8, 1), (127, 1), (128, 1), (129, 2), (1003, 8), (4096, 32), (1_000_003, 40)];
    for (n, blocks) in cases {
        let sink = f32_add(length(n as i64));
        assert_eq!(spec_blocks(&sink), i64::from(blocks), "n={n}");
        let capacity = (n.div_ceil(64) + 1) * 64;
        host_kernel(&source(&sink), "add(c, a, b)", n, capacity, blocks);
    }
    for n in [1usize, 3, 8, 127, 128, 129, 1003, 4096, 163_841] {
        let sink = f32_chain(length(n as i64));
        let blocks = u32::try_from(spec_blocks(&sink)).unwrap();
        let capacity = (n.div_ceil(64) + 1) * 64;
        host_chain_kernel(&source(&sink), n, capacity, blocks);
    }
    let n = UOp::variable("n".into(), 1, 1 << 20, DType::Int32);
    let sink = f32_add(n);
    assert_eq!(spec_blocks(&sink), 40);
    let code = source(&sink);
    // A zero length keeps the scalar loop's semantics: nothing is written.
    for n in [0usize, 1, 7, 4095, 4096, 4097, 163_839, 163_840, 163_841, 300_003] {
        let capacity = n.div_ceil(64) * 64 + 64;
        host_kernel(&code, "add(c, a, b, n)", n, capacity, 40);
    }
}
