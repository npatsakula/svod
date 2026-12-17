//! Restricted Ascend Cube planner, physical IR, launch, identity, and source tests.

use std::collections::HashMap;
use std::sync::Arc;

use svod_dtype::{DType, DeviceSpec};
use svod_ir::ops;
use svod_ir::{AxisId, AxisType, ConstValue, Op, ReduceOp, UOp, UOpKey};

use crate::ascend::cube::{
    CUBE_16BIT_C0, CUBE_F32_C0, CubeBlockMapping, CubeDecline, CubeLayout, CubePlanDecision, CubeSyncStep,
    CubeTailPolicy, CubeTarget, CubeTile, plan_kernel, plan_kernel_detailed,
};

fn target() -> CubeTarget {
    CubeTarget::ascend_910b3().with_tile(CubeTile::BASELINE)
}

fn param(slot: usize, elements: usize, dtype: DType) -> Arc<UOp> {
    UOp::param(slot, elements, dtype, Some(DeviceSpec::Ascend { device_id: 0 }))
}

fn element(buffer: Arc<UOp>, index: Arc<UOp>) -> Arc<UOp> {
    UOp::index().buffer(buffer).indices(vec![index]).call().unwrap()
}

fn load(buffer: Arc<UOp>, index: Arc<UOp>) -> Arc<UOp> {
    UOp::load().index(element(buffer, index)).call()
}

fn range(end: i64, axis: usize, kind: AxisType) -> Arc<UOp> {
    let dtype = if end > i32::MAX as i64 || end < i32::MIN as i64 { DType::Int64 } else { DType::Int32 };
    UOp::range_axis_dtype(UOp::const_(dtype.clone(), ConstValue::Int(end)), AxisId::Renumbered(axis), kind, dtype)
}

fn cast_index(value: Arc<UOp>) -> Arc<UOp> {
    value.cast(DType::Int32)
}

fn plus(lhs: Arc<UOp>, rhs: Arc<UOp>) -> Arc<UOp> {
    lhs.try_add(&rhs).unwrap()
}

fn times(lhs: Arc<UOp>, rhs: i64) -> Arc<UOp> {
    lhs.try_mul(&UOp::const_(DType::Int32, ConstValue::Int(rhs))).unwrap()
}

fn row_major(m: &Arc<UOp>, n: &Arc<UOp>, n_size: i64) -> Arc<UOp> {
    plus(times(cast_index(m.clone()), n_size), cast_index(n.clone()))
}

fn gemm_with(m: i64, n: i64, k: i64, dtype: DType, base: usize) -> Arc<UOp> {
    let (m_range, n_range, k_range) =
        (range(m, base, AxisType::Global), range(n, base + 1, AxisType::Global), range(k, base + 2, AxisType::Reduce));
    let a_index = plus(times(cast_index(m_range.clone()), k), cast_index(k_range.clone()));
    let b_index = plus(times(cast_index(k_range.clone()), n), cast_index(n_range.clone()));
    let a = load(param(1, (m * k) as usize, dtype.clone()), a_index);
    let b = load(param(2, (k * n) as usize, dtype.clone()), b_index);
    let product = a.try_mul(&b).unwrap();
    let reduce = product.reduce(vec![k_range].into(), ReduceOp::Add);
    let output_index = row_major(&m_range, &n_range, n);
    let store = element(param(0, (m * n) as usize, dtype), output_index).store(reduce);
    UOp::sink(vec![store.end(vec![m_range, n_range].into())])
}

fn gemm(m: i64, n: i64, k: i64) -> Arc<UOp> {
    gemm_with(m, n, k, DType::Float32, 0)
}

fn gemm_16bit(m: i64, n: i64, k: i64, dtype: DType, output: DType) -> Arc<UOp> {
    let (m_range, n_range, k_range) =
        (range(m, 0, AxisType::Global), range(n, 1, AxisType::Global), range(k, 2, AxisType::Reduce));
    let a_index = plus(times(cast_index(m_range.clone()), k), cast_index(k_range.clone()));
    let b_index = plus(times(cast_index(k_range.clone()), n), cast_index(n_range.clone()));
    let a = load(param(1, (m * k) as usize, dtype.clone()), a_index);
    let b = load(param(2, (k * n) as usize, dtype), b_index);
    let reduce = a.try_mul(&b).unwrap().cast(DType::Float32).reduce(vec![k_range].into(), ReduceOp::Add);
    let store = element(param(0, (m * n) as usize, output), row_major(&m_range, &n_range, n)).store(reduce);
    UOp::sink(vec![store.end(vec![m_range, n_range].into())])
}

fn gemm_split_k(m: i64, n: i64, k_reduce: i64, k_unroll: i64) -> Arc<UOp> {
    let (m_range, n_range, k_reduce_range, k_unroll_range) = (
        range(m, 0, AxisType::Global),
        range(n, 1, AxisType::Global),
        range(k_reduce, 2, AxisType::Reduce),
        range(k_unroll, 3, AxisType::Unroll),
    );
    let k = k_reduce * k_unroll;
    let k_index = plus(cast_index(k_reduce_range.clone()), cast_index(k_unroll_range.clone()));
    let a =
        load(param(1, (m * k) as usize, DType::Float32), plus(times(cast_index(m_range.clone()), k), k_index.clone()));
    let b = load(param(2, (k * n) as usize, DType::Float32), plus(times(k_index, n), cast_index(n_range.clone())));
    let product = a.try_mul(&b).unwrap();
    let reduce = product.reduce(vec![k_reduce_range, k_unroll_range].into(), ReduceOp::Add);
    let store = element(param(0, (m * n) as usize, DType::Float32), row_major(&m_range, &n_range, n)).store(reduce);
    UOp::sink(vec![store.end(vec![m_range, n_range].into())])
}

fn batched_gemm(batch: &[i64], m: i64, n: i64, k: i64, a_broadcast: &[bool], b_broadcast: &[bool]) -> Arc<UOp> {
    let rank = batch.len();
    assert_eq!(a_broadcast.len(), rank);
    assert_eq!(b_broadcast.len(), rank);
    let batch_ranges =
        batch.iter().enumerate().map(|(axis, end)| range(*end, axis, AxisType::Global)).collect::<Vec<_>>();
    let m_range = range(m, rank, AxisType::Global);
    let n_range = range(n, rank + 1, AxisType::Global);
    let k_range = range(k, rank + 2, AxisType::Reduce);
    let strides = |broadcast: &[bool], matrix: i64| {
        let mut result = vec![0; rank];
        let mut stride = matrix;
        for axis in (0..rank).rev() {
            if !broadcast[axis] {
                result[axis] = stride;
                stride *= batch[axis];
            }
        }
        (result, stride)
    };
    let (a_strides, a_elements) = strides(a_broadcast, m * k);
    let (b_strides, b_elements) = strides(b_broadcast, k * n);
    let (c_strides, _) = strides(&vec![false; rank], m * n);
    let address = |ranges: &[Arc<UOp>], strides: &[i64], tail: Arc<UOp>| {
        let mut address = tail;
        for (range, stride) in ranges.iter().zip(strides) {
            if *stride != 0 {
                address = plus(address, times(cast_index(range.clone()), *stride));
            }
        }
        address
    };
    let a_tail = plus(times(cast_index(m_range.clone()), k), cast_index(k_range.clone()));
    let b_tail = plus(times(cast_index(k_range.clone()), n), cast_index(n_range.clone()));
    let c_tail = row_major(&m_range, &n_range, n);
    let a = load(param(1, a_elements as usize, DType::Float32), address(&batch_ranges, &a_strides, a_tail));
    let b = load(param(2, b_elements as usize, DType::Float32), address(&batch_ranges, &b_strides, b_tail));
    let reduce = a.try_mul(&b).unwrap().reduce(vec![k_range].into(), ReduceOp::Add);
    let store = element(
        param(0, (batch.iter().product::<i64>() * m * n) as usize, DType::Float32),
        address(&batch_ranges, &c_strides, c_tail),
    )
    .store(reduce);
    let mut ranges = batch_ranges;
    ranges.extend([m_range, n_range]);
    UOp::sink(vec![store.end(ranges.into())])
}

fn sliced_gemm(parent_m: i64, parent_n: i64, k: i64, owned_m: i64, owned_n: i64, m0: i64, n0: i64) -> Arc<UOp> {
    let m = range(owned_m, 0, AxisType::Global);
    let n = range(owned_n, 1, AxisType::Global);
    let reduction = range(k, 2, AxisType::Reduce);
    let logical_m = plus(cast_index(m.clone()), UOp::index_const(m0));
    let logical_n = plus(cast_index(n.clone()), UOp::index_const(n0));
    let a_index = plus(times(logical_m.clone(), k), cast_index(reduction.clone()));
    let b_index = plus(times(cast_index(reduction.clone()), parent_n), cast_index(logical_n.clone()));
    let a = load(param(1, (parent_m * k) as usize, DType::Float32), a_index);
    let b = load(param(2, (k * parent_n) as usize, DType::Float32), b_index);
    let reduce = a.try_mul(&b).unwrap().reduce(vec![reduction].into(), ReduceOp::Add);
    let c_index = plus(times(logical_m, parent_n), cast_index(logical_n));
    let store = element(param(0, (parent_m * parent_n) as usize, DType::Float32), c_index).store(reduce);
    UOp::sink(vec![store.end(vec![m, n].into())])
}

fn claim(sink: &Arc<UOp>) -> crate::ascend::cube::CubeClaim {
    let decision = plan_kernel_detailed(sink, &target());
    let CubePlanDecision::Claimed(claim) = decision else {
        panic!("expected Cube claim, got {decision:?} for {}", sink.tree())
    };
    claim
}

fn claim_with_tile(sink: &Arc<UOp>, tile: CubeTile) -> crate::ascend::cube::CubeClaim {
    let decision = plan_kernel_detailed(sink, &target().with_tile(tile));
    let CubePlanDecision::Claimed(claim) = decision else {
        panic!("expected {tile:?} Cube claim, got {decision:?} for {}", sink.tree())
    };
    claim
}

fn declined(sink: &Arc<UOp>, expected: CubeDecline) {
    assert_eq!(plan_kernel_detailed(sink, &target()), CubePlanDecision::Declined(expected), "{}", sink.tree());
    assert!(plan_kernel(sink, &target()).unwrap().is_none());
}

fn optimize_claimed(sink: &Arc<UOp>) -> Arc<UOp> {
    let renderer = crate::ascend::AscendRenderer::new().with_vector(false);
    let optimizer = svod_schedule::OptimizerRenderer::ascend_910b().with_codegen_renderer(&renderer);
    svod_schedule::apply_post_optimization_with_renderer(sink.clone(), &optimizer).expect("Cube claimed post passes")
}

fn replace_node(root: &Arc<UOp>, old: &Arc<UOp>, new: Arc<UOp>) -> Arc<UOp> {
    let map = HashMap::from([(UOpKey(old.clone()), new)]);
    root.substitute(&map)
}

#[test_case::test_case(1, 1, 1, 1; "single logical element")]
#[test_case::test_case(1, 16, 8, 1; "one valid row")]
#[test_case::test_case(15, 16, 8, 1; "one partial tile")]
#[test_case::test_case(15, 16, 1, 1; "partial tile k1")]
#[test_case::test_case(16, 16, 1, 1; "single tile k1")]
#[test_case::test_case(16, 16, 8, 1; "single tile k8")]
#[test_case::test_case(16, 16, 16, 1; "single tile k16")]
#[test_case::test_case(17, 16, 8, 2; "full and partial tiles")]
#[test_case::test_case(31, 32, 16, 4; "partial rectangular tiles")]
#[test_case::test_case(32, 32, 16, 4; "aligned rectangular regression")]
#[test_case::test_case(32, 48, 32, 6; "rectangular multiple k tiles")]
#[test_case::test_case(33, 48, 16, 9; "multiple blocks and rectangular output")]
#[test_case::test_case(32, 47, 16, 6; "partial n fractal")]
#[test_case::test_case(32, 48, 7, 6; "partial k tile")]
#[test_case::test_case(17, 47, 7, 6; "combined m n k tails")]
#[test_case::test_case(33, 65, 33, 15; "multiple tiles in every dimension")]
#[test_case::test_case(48, 32, 1, 6; "rectangular k1")]
#[test_case::test_case(2750, 32, 16, 344; "default ffn row tail")]
#[test_case::test_case(2750, 3072, 768, 33_024; "default ffn expansion")]
#[test_case::test_case(2750, 768, 3072, 8_256; "default ffn contraction")]
fn accepts_supported_row_major_f32_gemm(m: i64, n: i64, k: i64, blocks: u32) {
    let sink = gemm(m, n, k);
    let original_hash = sink.content_hash;
    let claim = claim(&sink);
    assert_eq!(sink.content_hash, original_hash, "planning mutated the input");
    let plan = claim.pending;
    assert_eq!(plan.shape(), crate::ascend::cube::CubeShape { m: m as u32, n: n as u32, k: k as u32 });
    assert_eq!(plan.tile(), crate::ascend::cube::CubeTile { m: 16, n: 16, k: 8 });
    assert_eq!(plan.blocks(), blocks);
    assert_eq!(plan.tail_policy(), CubeTailPolicy::ValidMnExtentsZeroL1Padding);
    assert_eq!(plan.block_mapping, CubeBlockMapping::BatchThenOutputTileNFastest);
    assert_eq!(plan.layouts().l0a, CubeLayout::Zz { c0: CUBE_F32_C0 });
    assert_eq!(plan.layouts().l0b, CubeLayout::Zn { c0: CUBE_F32_C0 });
    assert_eq!(plan.layouts().fixpipe, CubeLayout::Nz2Nd);
    assert_eq!(plan.memory().pipeline_depth, 1);
    assert!(!plan.memory().double_buffering);
    assert_eq!(plan.memory().l1_a_offset, 0);
    assert_eq!(plan.memory().l1_b_offset, 512);
    assert!(!claim.sink.toposort().iter().any(|node| matches!(node.op(), Op::Reduce(..))));
    assert_eq!(plan.physical().len(), 5);
    plan.validate_post(&claim.sink).expect("claimed physical invariants");
    let launch = plan.launch_for_post(&claim.sink).unwrap();
    assert_eq!(launch.blocks(), blocks);
    assert_eq!(launch.local_size, None);
    for value in &launch.global_size {
        assert!(claim.sink.toposort().iter().any(|node| Arc::ptr_eq(node, value)));
    }
    assert!(!claim.sink.toposort().iter().any(|node| matches!(node.op(), Op::Special(..))));
}

#[test_case::test_case(16, 16, 17, 32, 4, 33_024, 8_256; "baseline")]
#[test_case::test_case(32, 32, 17, 32, 1, 8_256, 2_064; "32 square")]
#[test_case::test_case(64, 32, 65, 64, 4, 4_128, 1_032; "64 rows")]
#[test_case::test_case(32, 64, 65, 64, 3, 4_128, 1_032; "64 columns")]
#[test_case::test_case(64, 64, 65, 64, 2, 2_064, 516; "64 square")]
fn selected_tiles_validate_resources_tails_and_real_ffn_launches(
    tile_m: u32,
    tile_n: u32,
    small_m: i64,
    small_n: i64,
    small_blocks: u32,
    expansion_blocks: u32,
    contraction_blocks: u32,
) {
    let tile = CubeTile { m: tile_m, n: tile_n, k: 8 };
    for (m, n, k, blocks) in [
        (small_m, small_n, 16, small_blocks),
        (small_m, small_n, 1, small_blocks),
        (2750, 3072, 768, expansion_blocks),
        (2750, 768, 3072, contraction_blocks),
    ] {
        let claim = claim_with_tile(&gemm(m, n, k), tile);
        let plan = claim.pending;
        assert_eq!(plan.tile(), tile);
        assert_eq!(plan.blocks(), blocks);
        assert_eq!(plan.launch_for_post(&claim.sink).unwrap().blocks(), blocks);
        assert_eq!(plan.memory().l1_a_bytes, tile_m as usize * 8 * 4);
        assert_eq!(plan.memory().l1_b_bytes, tile_n as usize * 8 * 4);
        assert_eq!(plan.memory().l0a_bytes, tile_m as usize * 8 * 4);
        assert_eq!(plan.memory().l0b_bytes, 16 * 8 * 4);
        assert_eq!(plan.memory().l0c_bytes, tile_m as usize * tile_n as usize * 4);
        let code = plan.emit_source(&claim.sink, "selected_tile").unwrap();
        assert!(
            code.contains(&format!(
                "#define CUBE_TILE_M {tile_m}\n#define CUBE_TILE_N {tile_n}\n#define CUBE_TILE_K 8"
            ))
        );
        assert!(code.contains(&format!("tile={tile_m}x{tile_n}x8")));

        if k == 16 {
            let renderer = crate::ascend::AscendRenderer::new().with_vector(false).with_cube_tile(tile);
            let optimizer = svod_schedule::OptimizerRenderer::ascend_910b().with_codegen_renderer(&renderer);
            let post = svod_schedule::apply_post_optimization_with_renderer(claim.sink.clone(), &optimizer).unwrap();
            plan.validate_post(&post).expect("selected tile survives real post passes");
        }
    }
    let tail_n = tile_n as i64 + 17;
    let tail = claim_with_tile(&gemm(65, tail_n, 65), tile);
    assert_eq!(tail.pending.blocks(), 65u32.div_ceil(tile_m) * (tail_n as u32).div_ceil(tile_n));
    tail.pending.validate_post(&tail.sink).expect("selected K8 tile supports independent M/N/K tails");
}

#[test]
fn selected_tiles_reject_unvalidated_geometry_and_unproven_n_k_tails() {
    for tile in CubeTile::SUPPORTED.into_iter().filter(|tile| tile.k > 8 && tile.m == 64) {
        let target = target().with_tile(tile);
        assert_eq!(
            plan_kernel_detailed(&gemm(32, tile.n as i64, 1), &target),
            CubePlanDecision::Declined(CubeDecline::Tail)
        );
        assert_eq!(
            plan_kernel_detailed(&gemm(32, tile.n as i64 / 2, 16), &target),
            CubePlanDecision::Declined(CubeDecline::Tail)
        );
        assert_eq!(
            plan_kernel_detailed(&gemm(32, tile.n as i64, 17), &target),
            CubePlanDecision::Declined(CubeDecline::Tail)
        );
    }
    for text in ["48x48x8", "32x32x16", "32x32", "32x32x8x1", "invalid"] {
        assert!(text.parse::<CubeTile>().is_err(), "accepted unvalidated tile {text}");
    }
    assert_eq!("64x32x8".parse::<CubeTile>().unwrap(), CubeTile { m: 64, n: 32, k: 8 });
}

#[test_case::test_case(1, 1, 1, 16, 16, 8, 1; "scalar unit baseline")]
#[test_case::test_case(1, 64, 32, 16, 16, 8, 4; "unit m avoids larger k")]
#[test_case::test_case(65, 1, 32, 16, 16, 8, 5; "unit n with m tail")]
#[test_case::test_case(16, 16, 1, 16, 16, 8, 1; "tiny baseline")]
#[test_case::test_case(32, 48, 16, 16, 16, 8, 6; "rectangular baseline")]
#[test_case::test_case(32, 47, 16, 16, 16, 8, 6; "n tail baseline")]
#[test_case::test_case(32, 48, 7, 16, 16, 8, 6; "k tail baseline")]
#[test_case::test_case(17, 47, 7, 16, 16, 8, 6; "combined tails baseline")]
#[test_case::test_case(64, 32, 16, 32, 32, 8, 2; "small n32")]
#[test_case::test_case(64, 64, 1, 16, 16, 8, 16; "tiny k uses the conservative baseline")]
#[test_case::test_case(64, 64, 8, 32, 64, 8, 2; "short k wide")]
#[test_case::test_case(64, 64, 64, 64, 64, 32, 1; "small square k32")]
#[test_case::test_case(128, 128, 128, 64, 64, 32, 4; "small medium square k32")]
#[test_case::test_case(192, 192, 192, 64, 64, 32, 9; "medium square k32")]
#[test_case::test_case(256, 128, 128, 64, 64, 32, 8; "medium rectangle k32")]
#[test_case::test_case(256, 256, 256, 64, 64, 32, 16; "large medium square k32")]
#[test_case::test_case(2750, 64, 16, 64, 64, 8, 43; "many wide tiles k16")]
#[test_case::test_case(2750, 32, 16, 64, 32, 8, 43; "many n32 tiles")]
#[test_case::test_case(65, 64, 64, 32, 32, 8, 6; "m tail avoids k32")]
#[test_case::test_case(64, 256, 64, 64, 64, 32, 4; "short wide rectangle k32")]
#[test_case::test_case(2750, 3072, 768, 64, 64, 32, 2_064; "ffn expansion k32")]
#[test_case::test_case(2750, 768, 3072, 64, 64, 32, 516; "ffn contraction k32")]
fn automatic_policy_selects_the_measured_geometry(
    m: i64,
    n: i64,
    k: i64,
    tile_m: u32,
    tile_n: u32,
    tile_k: u32,
    blocks: u32,
) {
    let sink = gemm(m, n, k);
    let CubePlanDecision::Claimed(claim) =
        plan_kernel_detailed(&sink, &CubeTarget::ascend_910b3().with_automatic_tile())
    else {
        panic!("automatic policy declined {m}x{n}x{k}");
    };
    assert!(claim.pending.target.automatic);
    assert_eq!(claim.pending.tile(), CubeTile { m: tile_m, n: tile_n, k: tile_k });
    assert_eq!(claim.pending.blocks(), blocks);
    claim.pending.validate_post(&claim.sink).expect("automatic selected geometry");
    let code = claim.pending.emit_source(&claim.sink, "automatic_tile").unwrap();
    assert!(code.contains(&format!("tile={tile_m}x{tile_n}x{tile_k}")));
    assert!(code.contains("selection=auto-v5"));
}

#[test_case::test_case(DType::Float16, "half", "F322F16"; "fp16")]
#[test_case::test_case(DType::BFloat16, "bfloat16_t", "F322BF16"; "bf16")]
fn accepts_16bit_f32_accumulation_with_conservative_typed_plan(dtype: DType, cpp_type: &str, conversion: &str) {
    for (m, n, k, blocks) in [
        (1, 1, 1, 1),
        (1, 16, 8, 1),
        (16, 1, 8, 1),
        (16, 16, 16, 1),
        (32, 32, 32, 4),
        (17, 47, 7, 6),
        (32, 47, 16, 6),
        (32, 48, 7, 6),
        (33, 65, 33, 15),
    ] {
        let sink = gemm_16bit(m, n, k, dtype.clone(), dtype.clone());
        let CubePlanDecision::Claimed(claim) =
            plan_kernel_detailed(&sink, &CubeTarget::ascend_910b3().with_automatic_tile())
        else {
            panic!("automatic {dtype:?} plan declined {m}x{n}x{k}");
        };
        let plan = claim.pending;
        assert_eq!(plan.tile(), CubeTile { m: 16, n: 16, k: 16 });
        assert_eq!(plan.blocks(), blocks);
        assert_eq!(plan.dtypes().input, dtype);
        assert_eq!(plan.dtypes().accumulator, DType::Float32);
        assert_eq!(plan.dtypes().output, dtype);
        assert_eq!(plan.layouts().l0a, CubeLayout::Zz { c0: CUBE_16BIT_C0 });
        assert_eq!(plan.memory().l1_a_bytes, 16 * 16 * 2);
        assert_eq!(plan.memory().l1_b_offset, 16 * 16 * 2);
        assert_eq!(plan.memory().l0c_bytes, 16 * 16 * 4);
        assert_eq!(
            plan.numeric().output_conversion,
            if dtype == DType::Float16 { "fixpipe-f32-to-f16-rne" } else { "fixpipe-f32-to-bf16-rne" }
        );
        let code = plan.emit_source(&claim.sink, "gemm_16bit").unwrap();
        assert!(code.contains("#define CUBE_INPUT_KIND"));
        assert!(code.contains(&format!("CubeMatmul<{cpp_type}, {cpp_type}> op(M, N, K, K, N);")));
        assert!(code.contains(&format!("QuantMode_t::{conversion}")));
        assert!(code.contains("loadA.mExtension = CUBE_INPUT_KIND == 0 ? mm : CeilDiv(mm, kFractalMn) * kFractalMn;"));
        let post = optimize_claimed(&claim.sink);
        if let Err(error) = plan.validate_post(&post) {
            panic!("16-bit physical post invariants failed for {m}x{n}x{k}: {error}");
        }
        assert_eq!(plan.emit_source(&post, "gemm_16bit").unwrap(), code);

        let explicit = claim_with_tile(&sink, CubeTile { m: 16, n: 16, k: 16 }).pending;
        assert_eq!(explicit.tile(), plan.tile());
        assert_ne!(explicit.choices_encoding(), plan.choices_encoding());
    }
}

#[test]
fn unsupported_16bit_output_accumulation_and_f32_k16_decline() {
    for dtype in [DType::Float16, DType::BFloat16] {
        assert_eq!(
            plan_kernel_detailed(
                &gemm_16bit(16, 16, 16, dtype.clone(), DType::Float32),
                &CubeTarget::ascend_910b3().with_automatic_tile()
            ),
            CubePlanDecision::Declined(CubeDecline::UnsupportedDtype(DType::Float32))
        );
        declined(&gemm_with(16, 16, 16, dtype.clone(), 0), CubeDecline::UnsupportedDtype(dtype));
    }
    assert!(matches!(
        plan_kernel_detailed(&gemm(16, 16, 16), &target().with_tile(CubeTile { m: 16, n: 16, k: 16 })),
        CubePlanDecision::Declined(_)
    ));
}

#[test]
fn automatic_and_explicit_identities_remain_distinct() {
    let sink = gemm(256, 256, 256);
    let CubePlanDecision::Claimed(automatic) =
        plan_kernel_detailed(&sink, &CubeTarget::ascend_910b3().with_automatic_tile())
    else {
        panic!("automatic claim")
    };
    let explicit = claim_with_tile(&sink, automatic.pending.tile());
    assert_eq!(automatic.pending.tile(), explicit.pending.tile());
    assert_ne!(automatic.pending.choices_encoding(), explicit.pending.choices_encoding());
}

#[test]
fn larger_k_tiles_validate_resources_and_one_row_legality() {
    for tile_k in [16, 32] {
        let tile = CubeTile { m: 64, n: 64, k: tile_k };
        for (m, n, k, blocks) in
            [(64, 64, 1, 1), (32, 64, 32, 1), (66, 64, 64, 2), (2750, 3072, 768, 2_064), (2750, 768, 3072, 516)]
        {
            if k == 1 {
                assert_eq!(
                    plan_kernel_detailed(&gemm(m, n, k), &target().with_tile(tile)),
                    CubePlanDecision::Declined(CubeDecline::Tail)
                );
                continue;
            }
            let claim = claim_with_tile(&gemm(m, n, k), tile);
            assert_eq!(claim.pending.tile(), tile);
            assert_eq!(claim.pending.blocks(), blocks);
            assert_eq!(claim.pending.memory().l1_a_bytes, 64 * tile_k as usize * 4);
            assert_eq!(claim.pending.memory().l1_b_bytes, 64 * tile_k as usize * 4);
            assert_eq!(claim.pending.memory().l0a_bytes, 64 * tile_k as usize * 4);
            assert_eq!(claim.pending.memory().l0b_bytes, 16 * tile_k as usize * 4);
            assert_eq!(claim.pending.memory().l0c_bytes, 64 * 64 * 4);
            let code = claim.pending.emit_source(&claim.sink, "larger_k").unwrap();
            assert!(code.contains(&format!("#define CUBE_TILE_K {tile_k}")));
            claim.pending.validate_post(&claim.sink).expect("larger-K post invariants");
        }
        let target = target().with_tile(tile);
        for sink in [gemm(1, 64, 64), gemm(65, 64, 64), gemm(64, 64, 8), gemm(64, 64, 24)] {
            assert_eq!(plan_kernel_detailed(&sink, &target), CubePlanDecision::Declined(CubeDecline::Tail));
        }
        assert_eq!(format!("64x64x{tile_k}").parse::<CubeTile>().unwrap(), tile);
    }
}

#[test_case::test_case(16, 1, 16; "reduce and unit unroll")]
#[test_case::test_case(16, 2, 32; "reduce and non-unit unroll")]
fn accepts_multiple_static_k_ranges(k_reduce: i64, k_unroll: i64, k: u32) {
    let claim = claim(&gemm_split_k(32, 48, k_reduce, k_unroll));
    assert_eq!(claim.pending.shape().k, k);
    claim.pending.validate_post(&claim.sink).expect("multi-K physical invariants");
}

#[test_case::test_case(&[2], &[false], &[false]; "batch two")]
#[test_case::test_case(&[3], &[false], &[false]; "non power of two batch")]
#[test_case::test_case(&[2, 3], &[false, false], &[false, false]; "two batch axes")]
#[test_case::test_case(&[2], &[true], &[false]; "broadcast a")]
#[test_case::test_case(&[2], &[false], &[true]; "broadcast b")]
#[test_case::test_case(&[2, 3], &[true, true], &[false, false]; "multi batch broadcast a")]
#[test_case::test_case(&[2, 3], &[false, false], &[true, true]; "multi batch broadcast b")]
#[test_case::test_case(&[2, 3], &[false, true], &[true, false]; "different broadcast coordinates")]
fn accepts_batched_and_broadcast_affine_plans(batch: &[i64], a_broadcast: &[bool], b_broadcast: &[bool]) {
    let sink = batched_gemm(batch, 16, 16, 8, a_broadcast, b_broadcast);
    let claim = claim(&sink);
    let expected_blocks = batch.iter().product::<i64>() as u32;
    assert_eq!(claim.pending.blocks(), expected_blocks);
    assert_eq!(claim.pending.addressing().batch_extents, batch.iter().map(|extent| *extent as u32).collect::<Vec<_>>());
    for (axis, broadcast) in a_broadcast.iter().enumerate() {
        assert_eq!(claim.pending.addressing().a_batch_strides[axis] == 0, *broadcast);
    }
    for (axis, broadcast) in b_broadcast.iter().enumerate() {
        assert_eq!(claim.pending.addressing().b_batch_strides[axis] == 0, *broadcast);
    }
    claim.pending.validate_post(&claim.sink).expect("batched physical invariants");
    let post = optimize_claimed(&claim.sink);
    claim.pending.validate_post(&post).expect("batched real post invariants");
    let code = claim.pending.emit_source(&post, "batched_gemm").unwrap();
    assert!(code.contains(&format!("#define CUBE_BATCH_RANK {}", batch.len())), "{code}");
    assert!(code.contains("const uint32_t batch = block / tilesPerBatch;"), "{code}");
    assert!(code.contains("aBase += coordinate * kABatchStrides[axis];"), "{code}");
}

#[test_case::test_case(32, 64, 16, 8, 16, 5, 7; "m and n slice")]
#[test_case::test_case(32, 64, 16, 8, 64, 5, 0; "m slice")]
#[test_case::test_case(32, 64, 16, 32, 16, 0, 24; "n slice with parent ldc")]
fn accepts_owned_output_slices_with_parent_strides(
    parent_m: i64,
    parent_n: i64,
    k: i64,
    m: i64,
    n: i64,
    m0: i64,
    n0: i64,
) {
    let claim = claim(&sliced_gemm(parent_m, parent_n, k, m, n, m0, n0));
    assert_eq!(claim.pending.shape(), crate::ascend::cube::CubeShape { m: m as u32, n: n as u32, k: k as u32 });
    assert_eq!(claim.pending.addressing().m_origin, m0 as u32);
    assert_eq!(claim.pending.addressing().n_origin, n0 as u32);
    assert_eq!(claim.pending.addressing().parent_m, parent_m as u32);
    assert_eq!(claim.pending.addressing().parent_n, parent_n as u32);
    assert_eq!(claim.pending.addressing().ldc, parent_n as u32);
    claim.pending.validate_post(&claim.sink).expect("owned output post invariants");
    let code = claim.pending.emit_source(&claim.sink, "sliced_gemm").unwrap();
    assert!(code.contains(&format!("op(M, N, K, {k}, {parent_n}, {parent_n}, {m0}, {n0}, 1);")), "{code}");
}

#[test]
fn invalid_broadcast_and_output_ownership_decline() {
    let mut broadcast = batched_gemm(&[2], 16, 16, 8, &[true], &[false]);
    let old = broadcast
        .toposort()
        .into_iter()
        .find(|node| matches!(node.op(), Op::Param(ops::Param { arg, .. }) if arg.slot == 1))
        .unwrap();
    let replacement = param(1, 512, DType::Float32);
    broadcast = replace_node(&broadcast, &old, replacement);
    declined(&broadcast, CubeDecline::UnalignedBaseView);

    let m = range(16, 0, AxisType::Global);
    let n = range(16, 1, AxisType::Global);
    let k = range(8, 2, AxisType::Reduce);
    let a = load(param(1, 128, DType::Float32), plus(times(cast_index(m.clone()), 8), cast_index(k.clone())));
    let b = load(param(2, 128, DType::Float32), plus(times(cast_index(k.clone()), 16), cast_index(n.clone())));
    let reduce = a.try_mul(&b).unwrap().reduce(vec![k].into(), ReduceOp::Add);
    let overlapping = element(param(0, 16, DType::Float32), times(cast_index(m.clone()), 0)).store(reduce);
    let decision = plan_kernel_detailed(&UOp::sink(vec![overlapping.end(vec![m, n.clone()].into())]), &target());
    assert!(matches!(
        decision,
        CubePlanDecision::Declined(CubeDecline::CandidateHazard(
            svod_schedule::optimizer::matmul::MatmulDeclineReason::CandidateHazard(
                svod_schedule::optimizer::matmul::MatmulHazard::MissingOutputRange { range }
            )
        )) if Arc::ptr_eq(&range, &n)
    ));
}

#[test]
fn contract_entry_claims_and_deterministically_replans() {
    let first = gemm(32, 48, 32);
    let second = gemm(32, 48, 32);
    let a = plan_kernel(&first, &target()).unwrap().unwrap();
    let b = plan_kernel(&second, &target()).unwrap().unwrap();
    assert_eq!(a.pending.choices_encoding(), b.pending.choices_encoding());
    assert_eq!(a.pending.identity_encoding(&a.sink).unwrap(), b.pending.identity_encoding(&b.sink).unwrap());
    assert_eq!(a.pending.emit_source(&a.sink, "gemm").unwrap(), b.pending.emit_source(&b.sink, "gemm").unwrap());
    assert_eq!(
        svod_ir::PhysicalPlan::identity(&*a.pending).choices,
        svod_ir::StageDigest::sha256(&a.pending.choices_encoding())
    );
    let artifact_a = a.pending.finalize_execution(a.sink.clone()).unwrap();
    let artifact_b = b.pending.finalize_execution(b.sink.clone()).unwrap();
    assert_eq!(artifact_a.identity, artifact_b.identity);
}

#[test]
fn source_emits_exact_synchronous_aic_dataflow() {
    let claim = claim(&gemm(32, 48, 32));
    let code = claim.pending.emit_source(&claim.sink, "cube_gemm").unwrap();
    for needle in [
        "class CubeMatmul",
        "#define CUBE_ALIGNED_NK 1",
        "extern \"C\" __global__ __cube__ void cube_gemm(GM_ADDR data0, GM_ADDR data1, GM_ADDR data2)",
        "KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);",
        "AscendC::InitSocState();",
        "constexpr uint32_t M = 32, N = 48, K = 32;",
        "CubeMatmul<float, float> op(M, N, K, K, N);",
        "op.Init(data1, data2, data0);",
        "op.Process();",
        "AscendC::GetBlockIdx()",
        "AscendC::TQue<AscendC::QuePosition::A1, 1> queueA1_;",
        "AscendC::TQue<AscendC::QuePosition::A2, 1> queueA2_;",
        "AscendC::TQue<AscendC::QuePosition::CO1, 1> queueCO1_;",
        "pipe_.InitBuffer(queueCO1_, 1, kTileM * kTileN * sizeof(float));",
        "for (uint32_t k0 = 0; k0 < k_; k0 += kTileK)",
        "const uint32_t k1 = Min(kTileK, k_ - k0);",
        "const bool zeroA = !CUBE_ALIGNED_NK && k1 != kTileK || CUBE_INPUT_KIND != 0 && mm != kTileM;",
        "ZeroL1(a1, kTileM * kTileK);",
        "ZeroL1(b1, kTileN * kTileK);",
        "AscendC::InitConstValue(dst,",
        "for (uint32_t nb = 0; nb < CeilDiv(nn, kFractalMn); ++nb)",
        "AscendC::LoadData3DParamsV2<InputT> loadA;",
        "AscendC::LoadData3DParamsV2<InputT> loadB;",
        "loadA.enTranspose = false;",
        "loadB.enTranspose = true;",
        "AscendC::Mmad(c1[nb * kTileM * kFractalMn], a2, b2, mmad);",
        "AscendC::Fixpipe(cGM_[cBase_ + static_cast<uint64_t>(mOrigin_ + m0) * ldc_ + nOrigin_ + n0], c1, fixpipe);",
        "AscendC::PipeBarrier<PIPE_ALL>();",
    ] {
        assert!(code.contains(needle), "missing {needle:?}:\n{code}");
    }
    let mut rest = code.as_str();
    for ordered in [
        "DataCopy(a1",
        "DataCopy(b1",
        "queueA1_.EnQue",
        "LoadData(a2",
        "queueA2_.EnQue",
        "LoadData(b2",
        "queueB2_.EnQue",
        "Mmad(c1",
        "queueCO1_.EnQue",
        "Fixpipe(",
        "PipeBarrier<PIPE_ALL>()",
    ] {
        let at = rest.find(ordered).unwrap_or_else(|| panic!("missing ordered {ordered}:\n{code}"));
        rest = &rest[at + ordered.len()..];
    }
    assert_eq!(code.matches("TQue<").count(), 5);
    assert_eq!(code.matches("InitBuffer(").count(), 5);
    assert_eq!(code.matches("AscendC::Mmad(").count(), 1);
    assert_eq!(code.matches("AscendC::Fixpipe(").count(), 2);
    assert_eq!(code.matches("Alloc<").count(), 0);
    assert_eq!(code.matches('{').count(), code.matches('}').count(), "{code}");
    for forbidden in [
        "__vector__",
        "GetBlockNum",
        "gidx0",
        "VECIN",
        "DataCopyPad",
        "SyncAll",
        "AtomicAdd",
        "aclnn",
        "aclrtLaunch",
        "WMMA",
        "Op::Matmul",
        "half",
    ] {
        assert!(!code.contains(forbidden), "unexpected {forbidden}:\n{code}");
    }
    assert!(claim.pending.emit_source(&claim.sink, "bad-name").is_err());
}

#[test]
fn k1_source_keeps_valid_region_short_and_initializes_once() {
    let claim = claim(&gemm(16, 16, 1));
    let code = claim.pending.emit_source(&claim.sink, "gemm_k1").unwrap();
    assert!(code.contains("constexpr uint32_t M = 16, N = 16, K = 1;"), "{code}");
    assert!(code.contains("const uint32_t k1 = Min(kTileK, k_ - k0);"), "{code}");
    assert!(code.contains("static_cast<uint16_t>(k1), 0, static_cast<uint16_t>(lda_)"), "{code}");
    assert!(code.contains("0, false, first};"), "{code}");
}

#[test]
fn n_k_tail_source_zeroes_local_padding_and_preserves_logical_addresses() {
    let tail = claim(&gemm(17, 47, 7));
    let code = tail.pending.emit_source(&tail.sink, "gemm_tails").unwrap();
    for needle in [
        "constexpr uint32_t M = 17, N = 47, K = 7;",
        "#define CUBE_ALIGNED_NK 0",
        "const uint16_t nn = static_cast<uint16_t>(Min(kTileN, n_ - n0));",
        "const bool zeroA = !CUBE_ALIGNED_NK && k1 != kTileK || CUBE_INPUT_KIND != 0 && mm != kTileM;",
        "ZeroL1(a1, kTileM * kTileK);",
        "ZeroL1(b1, kTileN * kTileK);",
        "const bool zeroB = !CUBE_ALIGNED_NK && (k1 != kTileK || nn != kTileN);",
        "AscendC::PipeBarrier<PIPE_MTE2>();",
        "for (uint32_t nb = 0; nb < CeilDiv(nn, kFractalMn); ++nb)",
        "fixpipe.nSize = nn;",
        "fixpipe.dstStride = ldc_;",
        "CubeMatmul<float, float> op(M, N, K, K, N);",
    ] {
        assert!(code.contains(needle), "missing {needle:?}:\n{code}");
    }
    let zero = code.find("ZeroL1(a1").unwrap();
    let copy = code.find("DataCopy(a1").unwrap();
    assert!(zero < copy, "zero initialization must precede valid GM copies");
    assert_eq!(tail.pending.blocks(), 6);
    let post = optimize_claimed(&tail.sink);
    tail.pending.validate_post(&post).expect("N/K-tail post passes");
    assert_eq!(tail.pending.emit_source(&post, "gemm_tails").unwrap(), code);
}

#[test]
fn m_tail_source_uses_valid_rows_and_logical_output_extents() {
    let tail = claim(&gemm(17, 16, 8));
    let aligned = claim(&gemm(16, 16, 8));
    assert_ne!(tail.pending.choices_encoding(), aligned.pending.choices_encoding());
    let code = tail.pending.emit_source(&tail.sink, "gemm_m17").unwrap();
    for needle in [
        "constexpr uint32_t M = 17, N = 16, K = 8;",
        "const uint16_t mm = static_cast<uint16_t>(Min(kTileM, m_ - m0));",
        "AscendC::Nd2NzParams{1, mm,",
        "loadA.l1W = mm;",
        "loadA.mExtension = CUBE_INPUT_KIND == 0 ? mm : CeilDiv(mm, kFractalMn) * kFractalMn;",
        "AscendC::MmadParams mmad{mm,",
        "fixpipe.mSize = mm;",
        "fixpipe.srcStride = kTileM;",
        "AscendC::Fixpipe(cGM_[cBase_ + static_cast<uint64_t>(mOrigin_ + m0) * ldc_ + nOrigin_ + n0], c1, fixpipe);",
        "tail=valid-mn-zero-l1-padding",
    ] {
        assert!(code.contains(needle), "missing {needle:?}:\n{code}");
    }
    assert_eq!(tail.pending.blocks(), 2);
    tail.pending.validate_post(&tail.sink).expect("logical 17x16 output and two-tile launch");
    let post = optimize_claimed(&tail.sink);
    tail.pending.validate_post(&post).expect("M-tail post passes");
    assert_eq!(tail.pending.emit_source(&post, "gemm_m17").unwrap(), code);

    let first = tail.pending.physical()[0].clone();
    let Op::Custom(ops::Custom { deps, code }) = first.op() else { unreachable!() };
    let bad_first = UOp::custom(
        vec![UOp::index_const(1), deps[1].clone(), deps[2].clone(), deps[3].clone(), deps[4].clone()].into(),
        code.clone(),
        DType::Void,
    );
    assert!(tail.pending.validate_post(&replace_node(&tail.sink, &first, bad_first)).is_err());

    let fixpipe = tail.pending.physical()[4].clone();
    let Op::Custom(ops::Custom { deps, code }) = fixpipe.op() else { unreachable!() };
    let padded_output = element(param(0, 18 * 16, DType::Float32), UOp::index_const(0));
    let bad_fixpipe = UOp::custom(vec![deps[0].clone(), padded_output].into(), code.clone(), DType::Void);
    assert!(tail.pending.validate_post(&replace_node(&tail.sink, &fixpipe, bad_fixpipe)).is_err());
}

#[test]
fn all_preclaim_decline_classes_preserve_the_input() {
    let no_reduce = UOp::sink(vec![param(0, 1, DType::Float32)]);
    declined(&no_reduce, CubeDecline::NoCandidate);

    let (m, n, k) = (range(16, 0, AxisType::Global), range(16, 1, AxisType::Global), range(16, 2, AxisType::Reduce));
    let a = load(param(1, 256, DType::Float32), plus(times(cast_index(m.clone()), 16), cast_index(k.clone())));
    let b = load(param(2, 256, DType::Float32), plus(times(cast_index(k.clone()), 16), cast_index(n.clone())));
    let reduce = a.try_mul(&b).unwrap().reduce(vec![k].into(), ReduceOp::Add);
    declined(&UOp::sink(vec![reduce, m, n]), CubeDecline::NotSingleStoredGemm);

    declined(&gemm_with(16, 16, 16, DType::Float16, 0), CubeDecline::UnsupportedDtype(DType::Float16));
    declined(&gemm(16, 16, 0), CubeDecline::EmptyDimension);

    let mut bad_target = target();
    bad_target.cann = "9.1.1".into();
    assert_eq!(
        plan_kernel_detailed(&gemm(16, 16, 16), &bad_target),
        CubePlanDecision::Declined(CubeDecline::TargetUnsupported)
    );

    let first = gemm_with(16, 16, 16, DType::Float32, 0);
    let second = gemm_with(16, 16, 16, DType::Float32, 10);
    let Op::Sink(ops::Sink { sources: first_sources, .. }) = first.op() else { unreachable!() };
    let Op::Sink(ops::Sink { sources: second_sources, .. }) = second.op() else { unreachable!() };
    let mut sources = first_sources.to_vec();
    sources.extend(second_sources.to_vec());
    declined(&UOp::sink(sources), CubeDecline::MultipleCandidates);

    let mut with_special = gemm(16, 16, 16);
    let special = UOp::special_dtype(UOp::const_(DType::Int32, ConstValue::Int(1)), "gidx0".into(), DType::Int32);
    let Op::Sink(ops::Sink { sources, .. }) = with_special.op() else { unreachable!() };
    let mut sources = sources.to_vec();
    sources.push(special);
    with_special = UOp::sink(sources);
    declined(&with_special, CubeDecline::UnexpectedGraph);
}

#[test]
fn post_add_dynamic_batch_layout_view_and_alias_decline() {
    let (m, n, k) = (range(16, 0, AxisType::Global), range(16, 1, AxisType::Global), range(16, 2, AxisType::Reduce));
    let a = load(param(1, 256, DType::Float32), plus(times(cast_index(m.clone()), 16), cast_index(k.clone())));
    let b = load(param(2, 256, DType::Float32), plus(times(cast_index(k.clone()), 16), cast_index(n.clone())));
    let reduce = a.try_mul(&b).unwrap().reduce(vec![k].into(), ReduceOp::Add);
    let c = load(param(3, 256, DType::Float32), row_major(&m, &n, 16));
    let post_add = reduce.try_add(&c).unwrap();
    let store = element(param(0, 256, DType::Float32), row_major(&m, &n, 16)).store(post_add);
    let post_add_sink = UOp::sink(vec![store.end(vec![m, n].into())]);
    declined(&post_add_sink, CubeDecline::PostAdd);

    let dynamic = UOp::variable("k".into(), 1, 64, DType::Int32);
    let (m, n) = (range(16, 0, AxisType::Global), range(16, 1, AxisType::Global));
    let k_range = UOp::range_axis_dtype(dynamic, AxisId::Renumbered(2), AxisType::Reduce, DType::Int32);
    let a = load(param(1, 256, DType::Float32), plus(times(cast_index(m.clone()), 16), cast_index(k_range.clone())));
    let b = load(param(2, 256, DType::Float32), plus(times(cast_index(k_range.clone()), 16), cast_index(n.clone())));
    let reduce = a.try_mul(&b).unwrap().reduce(vec![k_range].into(), ReduceOp::Add);
    let store = element(param(0, 256, DType::Float32), row_major(&m, &n, 16)).store(reduce);
    let dynamic_sink = UOp::sink(vec![store.end(vec![m, n].into())]);
    declined(&dynamic_sink, CubeDecline::DynamicDimension);

    let (batch, m, n, k) = (
        range(2, 0, AxisType::Global),
        range(16, 1, AxisType::Global),
        range(16, 2, AxisType::Global),
        range(16, 3, AxisType::Reduce),
    );
    let a_index =
        plus(times(cast_index(batch.clone()), 256), plus(times(cast_index(m.clone()), 16), cast_index(k.clone())));
    let b_index =
        plus(times(cast_index(batch.clone()), 256), plus(times(cast_index(k.clone()), 16), cast_index(n.clone())));
    let c_index = plus(times(cast_index(batch.clone()), 256), row_major(&m, &n, 16));
    let a = load(param(1, 512, DType::Float32), a_index);
    let b = load(param(2, 512, DType::Float32), b_index);
    let reduce = a.try_mul(&b).unwrap().reduce(vec![k].into(), ReduceOp::Add);
    let store = element(param(0, 512, DType::Float32), c_index).store(reduce);
    let batch_sink = UOp::sink(vec![store.end(vec![batch, m, n].into())]);
    let batch_claim = claim(&batch_sink);
    assert_eq!(batch_claim.pending.blocks(), 2);
    assert_eq!(batch_claim.pending.addressing().batch_extents, [2]);
    assert_eq!(batch_claim.pending.addressing().a_batch_strides, [256]);
    assert_eq!(batch_claim.pending.addressing().b_batch_strides, [256]);
    assert_eq!(batch_claim.pending.addressing().c_batch_strides, [256]);
    batch_claim.pending.validate_post(&batch_claim.sink).expect("batched Cube post validation");

    let (m, n, k) = (range(16, 0, AxisType::Global), range(16, 1, AxisType::Global), range(16, 2, AxisType::Reduce));
    let transposed_a = plus(times(cast_index(k.clone()), 16), cast_index(m.clone()));
    let a = load(param(1, 256, DType::Float32), transposed_a);
    let b = load(param(2, 256, DType::Float32), plus(times(cast_index(k.clone()), 16), cast_index(n.clone())));
    let reduce = a.try_mul(&b).unwrap().reduce(vec![k.clone()].into(), ReduceOp::Add);
    let store = element(param(0, 256, DType::Float32), row_major(&m, &n, 16)).store(reduce);
    let layout_sink = UOp::sink(vec![store.end(vec![m.clone(), n.clone()].into())]);
    declined(&layout_sink, CubeDecline::UnsupportedLayout("batched-a-affine-address"));

    let a_buffer = param(1, 260, DType::Float32).contiguous_slice(256, 4, DType::Float32);
    let a = load(a_buffer, plus(times(cast_index(m.clone()), 16), cast_index(k.clone())));
    let b = load(param(2, 256, DType::Float32), plus(times(cast_index(k.clone()), 16), cast_index(n.clone())));
    let reduce = a.try_mul(&b).unwrap().reduce(vec![k].into(), ReduceOp::Add);
    let store = element(param(0, 256, DType::Float32), row_major(&m, &n, 16)).store(reduce);
    let view_sink = UOp::sink(vec![store.end(vec![m, n].into())]);
    declined(&view_sink, CubeDecline::UnalignedBaseView);

    let alias_sink = gemm_with_output(param(1, 256, DType::Float32));
    let CubePlanDecision::Declined(reason) = plan_kernel_detailed(&alias_sink, &target()) else {
        panic!("expected alias decline")
    };
    assert!(matches!(
        reason,
        CubeDecline::CandidateHazard(svod_schedule::optimizer::matmul::MatmulDeclineReason::CandidateHazard(_))
    ));
}

fn gemm_with_output(output: Arc<UOp>) -> Arc<UOp> {
    let (m, n, k) = (range(16, 0, AxisType::Global), range(16, 1, AxisType::Global), range(16, 2, AxisType::Reduce));
    let a = load(param(1, 256, DType::Float32), plus(times(cast_index(m.clone()), 16), cast_index(k.clone())));
    let b = load(param(2, 256, DType::Float32), plus(times(cast_index(k.clone()), 16), cast_index(n.clone())));
    let reduce = a.try_mul(&b).unwrap().reduce(vec![k].into(), ReduceOp::Add);
    let store = element(output, row_major(&m, &n, 16)).store(reduce);
    UOp::sink(vec![store.end(vec![m, n].into())])
}

#[test]
fn resource_limit_and_overflow_decline() {
    declined(&gemm(2_147_483_648, 16, 16), CubeDecline::IndexOverflow);
    declined(&gemm(4_294_967_296, 16, 16), CubeDecline::IndexOverflow);
    declined(&gemm(65_536, 1024, 16), CubeDecline::TooManyBlocks);
    declined(&gemm(1_048_561, 16, 16), CubeDecline::TooManyBlocks);
    assert_eq!(claim(&gemm(1_048_559, 16, 16)).pending.blocks(), 65_535);
    declined(&batched_gemm(&[65_536], 16, 16, 8, &[false], &[false]), CubeDecline::TooManyBlocks);
    declined(&batched_gemm(&[256, 256], 16, 16, 8, &[false, false], &[false, false]), CubeDecline::TooManyBlocks);
}

#[test]
fn material_choices_changes_identity_bytes() {
    let sink = gemm(32, 48, 32);
    let plan = claim(&sink).pending.as_ref().clone();
    let baseline = plan.choices_encoding();
    let other = claim(&gemm(48, 48, 32)).pending;
    assert_ne!(baseline, other.choices_encoding());
    let larger = claim_with_tile(&gemm(64, 64, 32), CubeTile { m: 64, n: 64, k: 8 }).pending;
    assert_ne!(baseline, larger.choices_encoding());

    let changed = |change: &dyn Fn(&mut crate::ascend::cube::CubePlan)| {
        let mut changed = plan.clone();
        change(&mut changed);
        let bytes = changed.choices_encoding();
        assert_ne!(baseline, bytes);
        assert!(changed.validate_post(&plan.claimed().clone()).is_err(), "invalid edited plan passed post validation");
    };
    changed(&|plan| plan.target.cann = "9.1.1".into());
    changed(&|plan| plan.tile.k = 16);
    changed(&|plan| plan.blocks += 1);
    changed(&|plan| plan.memory.l0a_offset = 128);
    changed(&|plan| plan.sync.final_drain[0] = CubeSyncStep::PipeAll);
    changed(&|plan| plan.numeric.hf32 = true);
    changed(&|plan| plan.layouts.l0a = CubeLayout::Nz { c0: 16 });
    changed(&|plan| plan.addressing.m_origin = 1);
}

#[test]
fn claimed_sink_survives_real_post_and_emits_same_source() {
    let claim = claim(&gemm(32, 48, 32));
    let post = optimize_claimed(&claim.sink);
    claim.pending.validate_post(&post).expect("real post changed Cube invariants");
    let launch = claim.pending.launch_for_post(&post).unwrap();
    assert_eq!(launch.blocks(), 6);
    let before = claim.pending.emit_source(&claim.sink, "gemm").unwrap();
    let after = claim.pending.emit_source(&post, "gemm").unwrap();
    assert_eq!(before, after);
    assert!(!post.toposort().iter().any(|node| matches!(node.op(), Op::Reduce(..))));
    let artifact = claim.pending.finalize_execution(post.clone()).expect("finalize Cube artifact");
    assert!(Arc::ptr_eq(&artifact.program, &post));
    assert_eq!(artifact.launch.global_size[0].vmax(), &ConstValue::Int(6));
    let recovered =
        artifact.physical.as_any().downcast_ref::<crate::ascend::cube::CubePlan>().expect("Cube physical downcast");
    assert_eq!(svod_ir::PhysicalPlan::identity(recovered), &artifact.identity);
    assert_eq!(recovered.emit_source(&post, "gemm").unwrap(), after);
}

#[test]
fn post_mutations_are_rejected_before_launch_or_source() {
    let claim = claim(&gemm(32, 48, 32));
    let first = claim.pending.physical()[0].clone();
    let Op::Custom(ops::Custom { deps, code }) = first.op() else { unreachable!() };
    let bad_launch = UOp::const_(DType::Int32, ConstValue::Int(99));
    let bad_first = UOp::custom(
        vec![bad_launch, deps[1].clone(), deps[2].clone(), deps[3].clone(), deps[4].clone()].into(),
        code.clone(),
        DType::Void,
    );
    let changed_launch = replace_node(&claim.sink, &first, bad_first);
    assert!(claim.pending.launch_for_post(&changed_launch).is_err());
    assert!(claim.pending.emit_source(&changed_launch, "gemm").is_err());

    let fixpipe = claim.pending.physical()[4].clone();
    let Op::Custom(ops::Custom { deps, code }) = fixpipe.op() else { unreachable!() };
    let other_output = element(param(0, 32 * 48, DType::Float32), UOp::index_const(0));
    let bad_fixpipe = UOp::custom(vec![deps[0].clone(), other_output].into(), code.clone(), DType::Void);
    let changed_output = replace_node(&claim.sink, &fixpipe, bad_fixpipe);
    assert!(claim.pending.validate_post(&changed_output).is_err());

    let duplicate = UOp::custom(vec![fixpipe.clone()].into(), "svod.ascend.cube.v1:fixpipe".into(), DType::Void);
    let Op::Sink(ops::Sink { sources, .. }) = claim.sink.op() else { unreachable!() };
    let mut sources = sources.to_vec();
    sources.push(duplicate);
    let duplicated = UOp::sink(sources);
    assert!(claim.pending.validate_post(&duplicated).is_err());

    let one = UOp::index_const(1);
    let value = UOp::const_(DType::Float32, ConstValue::Float(1.0));
    let reduce = value.reduce(
        vec![UOp::range_axis_dtype(one, AxisId::Renumbered(100), AxisType::Reduce, DType::Int32)].into(),
        ReduceOp::Add,
    );
    let Op::Sink(ops::Sink { sources, .. }) = claim.sink.op() else { unreachable!() };
    let mut sources = sources.to_vec();
    sources.push(reduce);
    let reintroduced = UOp::sink(sources);
    assert!(claim.pending.validate_post(&reintroduced).is_err());
}

#[test]
fn renderer_finalizes_and_renders_the_real_execution_artifact() {
    use svod_device::device::Renderer as _;

    let claimed = claim(&gemm(32, 48, 16));
    let post = optimize_claimed(&claimed.sink);
    let renderer = crate::ascend::AscendRenderer::new();
    let svod_ir::PhysicalExecution::Program(plan) =
        renderer.finalize_execution(post, claimed.pending).expect("finalize Cube execution")
    else {
        panic!("single Cube claim finalized as a sequence");
    };
    let program = crate::program_pipeline::program_from_plan(&plan, &renderer).expect("planned PROGRAM");
    let (_program, spec) = crate::program_pipeline::do_render_planned(&program, &renderer, &plan).expect("render Cube");

    assert!(spec.src.contains("extern \"C\" __global__ __cube__"));
    assert!(spec.src.contains("AscendC::Mmad"));
    assert!(spec.src.contains("AscendC::Fixpipe"));
    assert!(Arc::ptr_eq(spec.plan.as_ref().unwrap(), &plan));
    assert_eq!(spec.globals, [0, 1, 2]);
    assert_eq!(spec.var_names, Vec::<String>::new());
    let launch = spec.launch_dims(&std::collections::HashMap::new()).expect("static launch");
    assert_eq!(launch.global_size, [6, 1, 1]);
    assert_eq!(launch.local_size, None);
}

#[test]
fn scheduler_planner_identity_tracks_the_tile_selection_contract() {
    use svod_device::device::Renderer as _;

    let cube = crate::ascend::AscendRenderer::new().with_vector(false).with_cube(true).with_automatic_cube_tile();
    assert_eq!(cube.physical_planner_identity().as_deref(), Some("ascend-cube-v8;tile-selection=automatic-v5"));
    let composite = crate::ascend::AscendRenderer::new().with_vector(true).with_cube(true).with_automatic_cube_tile();
    assert_eq!(
        composite.physical_planner_identity().as_deref(),
        Some("ascend-cube-vector-sequence-v8;tile-selection=automatic-v5")
    );
    let larger = crate::ascend::AscendRenderer::new().with_vector(false).with_cube(true).with_cube_tile(CubeTile {
        m: 64,
        n: 32,
        k: 8,
    });
    assert_eq!(larger.physical_planner_identity().as_deref(), Some("ascend-cube-v8;tile-selection=explicit-64x32x8"));
}

#[test]
fn disabled_tensor_core_usage_declines_before_cube_planning() {
    let renderer = crate::ascend::AscendRenderer::new().with_cube(true);
    let renderer = svod_schedule::OptimizerRenderer::ascend_910b().with_shared_codegen_renderer(Arc::new(renderer));
    let config = svod_schedule::HeuristicsConfig::builder().tc_enabled(svod_schedule::TcUsage::Disabled).build();
    assert!(svod_schedule::optimizer::plan_kernel(&gemm(16, 16, 8), &renderer, &config).unwrap().is_none());
}

#[test]
fn pre_load_index_operands_are_accepted() {
    let sink = gemm(16, 16, 8);
    let analysis = svod_schedule::optimizer::matmul::analyze_matmul(&sink);
    let spec = &analysis.candidates[0].spec;
    let sink = replace_node(&sink, &spec.operands.a.value, index_of_value(&spec.operands.a.value));
    let analysis = svod_schedule::optimizer::matmul::analyze_matmul(&sink);
    let spec = &analysis.candidates[0].spec;
    let sink = replace_node(&sink, &spec.operands.b.value, index_of_value(&spec.operands.b.value));
    assert!(matches!(
        crate::ascend::cube::plan_kernel_detailed(&sink, &target()),
        crate::ascend::cube::CubePlanDecision::Claimed(_)
    ));
}

fn index_of_value(load: &Arc<UOp>) -> Arc<UOp> {
    let svod_ir::Op::Load(svod_ir::ops::Load { index, .. }) = load.op() else { panic!("expected LOAD") };
    index.clone()
}
