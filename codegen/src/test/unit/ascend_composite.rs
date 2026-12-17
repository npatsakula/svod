use std::sync::Arc;

use svod_device::device::Renderer as DeviceRenderer;
use svod_dtype::{DType, DeviceSpec};
use svod_ir::ops;
use svod_ir::{
    AxisId, AxisType, ConstValue, Op, PhysicalBufferBinding, PhysicalExecution, PhysicalTemporaryAccess, ReduceOp, UOp,
};

use crate::ascend::{AscendRenderer, cube::CubeTile};

fn param(slot: usize, elements: usize) -> Arc<UOp> {
    UOp::param(slot, elements, DType::Float32, Some(DeviceSpec::Ascend { device_id: 0 }))
}

fn range(end: i64, axis: usize, kind: AxisType) -> Arc<UOp> {
    UOp::range_axis_dtype(UOp::const_(DType::Int32, ConstValue::Int(end)), AxisId::Renumbered(axis), kind, DType::Int32)
}

fn element(buffer: Arc<UOp>, index: Arc<UOp>) -> Arc<UOp> {
    UOp::index().buffer(buffer).indices(vec![index]).call().unwrap()
}

fn fused_gemm_silu(m: i64, n: i64, k: i64) -> Arc<UOp> {
    let (m_range, n_range, k_range) =
        (range(m, 0, AxisType::Global), range(n, 1, AxisType::Global), range(k, 2, AxisType::Reduce));
    let a_index = m_range.cast(DType::Int32).try_mul(&UOp::index_const(k)).unwrap().try_add(&k_range).unwrap();
    let b_index = k_range.cast(DType::Int32).try_mul(&UOp::index_const(n)).unwrap().try_add(&n_range).unwrap();
    let a = UOp::load().index(element(param(1, (m * k) as usize), a_index)).call();
    let b = UOp::load().index(element(param(2, (k * n) as usize), b_index)).call();
    let reduce = a.try_mul(&b).unwrap().reduce(vec![k_range].into(), ReduceOp::Add);
    let scale = UOp::const_(DType::Float32, ConstValue::Float(-1.0 / std::f64::consts::LN_2));
    let exp2 = reduce.try_mul(&scale).unwrap().try_exp2().unwrap();
    let one = UOp::const_(DType::Float32, ConstValue::Float(1.0));
    let sigmoid = UOp::try_reciprocal(&one.try_add(&exp2).unwrap()).unwrap();
    let silu = reduce.try_mul(&sigmoid).unwrap();
    let output = m_range.cast(DType::Int32).try_mul(&UOp::index_const(n)).unwrap().try_add(&n_range).unwrap();
    let store = element(param(0, (m * n) as usize), output).store(silu);
    UOp::sink(vec![store.end(vec![m_range, n_range].into())])
}

fn renderer() -> AscendRenderer {
    renderer_with_tile(CubeTile::BASELINE)
}

fn renderer_with_tile(tile: CubeTile) -> AscendRenderer {
    AscendRenderer::new().with_vector(true).with_cube(true).with_cube_tile(tile)
}

fn claim(sink: &Arc<UOp>) -> svod_device::device::PhysicalKernelClaim {
    renderer().plan_kernel(sink).expect("planning").expect("composite claim")
}

fn post(sink: Arc<UOp>) -> Arc<UOp> {
    let renderer = renderer();
    let optimizer = svod_schedule::OptimizerRenderer::ascend_910b().with_codegen_renderer(&renderer);
    svod_schedule::apply_post_optimization_with_renderer(sink, &optimizer).expect("composite post passes")
}

#[test]
fn matmul_silu_claims_two_strict_physical_children() {
    let sink = fused_gemm_silu(32, 48, 16);
    let original = sink.content_hash;
    let claimed = claim(&sink);
    assert_eq!(sink.content_hash, original, "planning mutated the logical kernel");
    let finalized = renderer().finalize_execution(post(claimed.sink), claimed.pending).expect("finalize sequence");
    let PhysicalExecution::Sequence(sequence) = finalized else { panic!("expected a physical sequence") };
    assert_eq!(sequence.steps.len(), 2);
    assert_eq!(sequence.globals, [0, 1, 2]);
    assert_eq!(sequence.outs, [0]);
    assert_eq!(sequence.ins, [1, 2]);
    assert_eq!(sequence.temporaries.len(), 1);
    assert_eq!(sequence.temporaries[0].elements, 32 * 48);
    assert_eq!(sequence.temporaries[0].dtype, DType::Float32);
    assert_eq!(
        sequence.steps[0].buffers,
        [
            PhysicalBufferBinding::Temporary { index: 0, access: PhysicalTemporaryAccess::Write },
            PhysicalBufferBinding::External(1),
            PhysicalBufferBinding::External(2),
        ]
    );
    assert_eq!(
        sequence.steps[1].buffers,
        [
            PhysicalBufferBinding::External(0),
            PhysicalBufferBinding::Temporary { index: 0, access: PhysicalTemporaryAccess::Read },
        ]
    );

    let renderer = renderer();
    let cube_program =
        crate::program_pipeline::program_from_plan(&sequence.steps[0].program, &renderer).expect("Cube PROGRAM");
    let cube = crate::program_pipeline::do_render_planned(&cube_program, &renderer, &sequence.steps[0].program)
        .expect("strict Cube source")
        .1;
    let vector_program =
        crate::program_pipeline::program_from_plan(&sequence.steps[1].program, &renderer).expect("Vector PROGRAM");
    let vector = crate::program_pipeline::do_render_planned(&vector_program, &renderer, &sequence.steps[1].program)
        .expect("strict Vector source")
        .1;
    assert!(cube.src.contains("__cube__") && cube.src.contains("AscendC::Mmad"));
    assert!(vector.src.contains("__vector__") && vector.src.contains("AscendC::Silu"));
    assert_eq!(cube.globals, [0, 1, 2]);
    assert_eq!(vector.globals, [0, 1]);
}

#[test_case::test_case(17, 16, 8, 2; "full and partial cube tiles")]
#[test_case::test_case(32, 47, 16, 6; "partial n fractal")]
#[test_case::test_case(32, 48, 7, 6; "partial k tile")]
#[test_case::test_case(17, 47, 7, 6; "combined logical tails")]
#[test_case::test_case(2750, 32, 16, 344; "default ffn row count")]
fn tail_composition_keeps_a_logical_sized_temporary(m: i64, n: i64, k: i64, blocks: i64) {
    let claimed = claim(&fused_gemm_silu(m, n, k));
    let finalized = renderer().finalize_execution(post(claimed.sink), claimed.pending).expect("finalize tail sequence");
    let PhysicalExecution::Sequence(sequence) = finalized else { panic!("expected a physical sequence") };
    assert_eq!(sequence.steps.len(), 2);
    assert_eq!(sequence.temporaries[0].elements, (m * n) as usize);
    assert_eq!(sequence.steps[0].program.launch.global_size[0].vmax(), &ConstValue::Int(blocks));
}

#[test_case::test_case(16, 16, 20; "baseline")]
#[test_case::test_case(32, 32, 6; "32 square")]
#[test_case::test_case(64, 32, 4; "64 rows")]
#[test_case::test_case(32, 64, 3; "64 columns")]
#[test_case::test_case(64, 64, 2; "64 square")]
fn selected_tiles_compose_with_logical_sized_temporaries(m: u32, n: u32, blocks: i64) {
    let tile = CubeTile { m, n, k: 8 };
    let renderer = renderer_with_tile(tile);
    let sink = fused_gemm_silu(65, 64, 64);
    let claimed = renderer.plan_kernel(&sink).expect("planning").expect("selected-tile composite claim");
    let post = {
        let optimizer = svod_schedule::OptimizerRenderer::ascend_910b().with_codegen_renderer(&renderer);
        svod_schedule::apply_post_optimization_with_renderer(claimed.sink, &optimizer).expect("composite post passes")
    };
    let finalized = renderer.finalize_execution(post, claimed.pending).expect("finalize selected-tile sequence");
    let PhysicalExecution::Sequence(sequence) = finalized else { panic!("expected a physical sequence") };
    assert_eq!(sequence.steps.len(), 2);
    assert_eq!(sequence.temporaries[0].elements, 65 * 64);
    assert_eq!(sequence.steps[0].program.launch.global_size[0].vmax(), &ConstValue::Int(blocks));
}

#[test]
fn non_eligible_regions_do_not_partially_claim() {
    assert!(renderer().plan_kernel(&fused_gemm_silu(32, 48, 0)).expect("planning").is_none());
    let sink = fused_gemm_silu(32, 48, 16);
    let no_vector = AscendRenderer::new().with_vector(false).with_cube(true);
    assert!(no_vector.plan_kernel(&sink).expect("planning").is_none());
    let no_cube = AscendRenderer::new().with_vector(true).with_cube(false);
    assert!(no_cube.plan_kernel(&sink).expect("planning").is_none());
}

#[test]
fn accepted_child_post_mutation_is_an_error() {
    let sink = fused_gemm_silu(32, 48, 16);
    let claimed = claim(&sink);
    let mut posted = post(claimed.sink);
    let cube_launch = posted
        .toposort()
        .into_iter()
        .find_map(|node| match node.op() {
            Op::Custom(ops::Custom { deps, code }) if code == "svod.ascend.cube.v1:gm-l1" => Some(deps[0].clone()),
            _ => None,
        })
        .expect("Cube launch");
    let bad_launch = UOp::index_const(99);
    let mut replacements = std::collections::HashMap::new();
    replacements.insert(svod_ir::UOpKey(cube_launch), bad_launch);
    posted = posted.substitute(&replacements);
    assert!(renderer().finalize_execution(posted, claimed.pending).is_err());
}
