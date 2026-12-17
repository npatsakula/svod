use std::sync::Arc;

use svod_dtype::DType;
use svod_ir::{AxisId, AxisType, BinaryOp, Op, ReduceOp, UOp, ops};

use crate::optimizer::matmul::{
    AccumulatorInitialization, MatmulDeclineReason, MatmulHazard, MatmulReduceOp, NotMatmulReason, OperandAxis,
    OutputAxis, Reassociation, analyze_matmul,
};
use crate::test::support::prelude::*;
use crate::test::unit::optimizer::kernels::{Ranged, matmul_accum, matmul_with, plus, times};

fn reductions(sink: &Arc<UOp>) -> Vec<Arc<UOp>> {
    sink.toposort().into_iter().filter(|node| matches!(node.op(), Op::Reduce(..))).collect()
}

fn only_reduction(sink: &Arc<UOp>) -> Arc<UOp> {
    let mut nodes = reductions(sink);
    assert_eq!(nodes.len(), 1);
    nodes.pop().unwrap()
}

fn sink_ranges(sink: &Arc<UOp>) -> Vec<Arc<UOp>> {
    expect_sink(sink).into_iter().filter(|node| matches!(node.op(), Op::Range(..))).collect()
}

fn range_with_id(sink: &Arc<UOp>, id: usize) -> Arc<UOp> {
    sink.toposort()
        .into_iter()
        .find(|node| matches!(node.op(), Op::Range(ops::Range { axis_id: AxisId::Renumbered(actual), .. }) if *actual == id))
        .expect("range with the requested axis ID")
}

fn gemm_with_base(m: i64, n: i64, k: i64, base: usize) -> Arc<UOp> {
    let m_range = UOp::range_axis(UOp::index_const(m), AxisId::Renumbered(base), AxisType::Global);
    let n_range = UOp::range_axis(UOp::index_const(n), AxisId::Renumbered(base + 1), AxisType::Global);
    let k_range = reduce_range(k, base + 2);
    let a = index_of(buffer_of((m * k) as usize, DType::Float32.base()), plus(times(&m_range, k), k_range.clone()));
    let b = index_of(buffer_of((k * n) as usize, DType::Float32.base()), plus(times(&k_range, n), n_range.clone()));
    let product = a.try_mul(&b).expect("mul");
    UOp::sink(vec![product.reduce(vec![k_range].into(), ReduceOp::Add), m_range, n_range])
}

#[test]
fn ordinary_matmul_produces_one_explicit_zero_candidate() {
    let sink = matmul_accum(16, 16, 16, DType::Float16, DType::Float32);
    let report = analyze_matmul(&sink);

    assert_eq!(report.candidates.len(), 1);
    assert!(report.declines.is_empty());
    let candidate = &report.candidates[0];
    assert_eq!(candidate.spec.axis_choices.len(), 2);
    assert_eq!(candidate.spec.initialization, AccumulatorInitialization::Zero);
    assert!(candidate.spec.operands.c.is_none());
    assert_eq!(candidate.spec.reduction.op, MatmulReduceOp::Sum);
    assert_eq!(candidate.spec.reduction.reassociation, Reassociation::SourceOrdered);
    assert_eq!(candidate.spec.output.dims.len(), 2);
}

#[test]
fn gemm_is_found_when_it_is_the_second_reduce_in_one_stored_sink() {
    let gemm = matmul_accum(16, 16, 16, DType::Float16, DType::Float32);
    let gemm_reduce = only_reduction(&gemm);
    let ranges = sink_ranges(&gemm);
    let (m, n) = (ranges[0].clone(), ranges[1].clone());
    let unrelated_range = reduce_range(8, 20);
    let unrelated = UOp::native_const(3.0f32).reduce(vec![unrelated_range].into(), ReduceOp::Add);
    let fused = unrelated.try_add(&gemm_reduce).expect("independent reductions fuse");
    let output = index_of(buffer_of(256, DType::Float32.base()), plus(times(&m, 16), n.clone()));
    let sink = UOp::sink(vec![output.store(fused), m, n]);

    let ordered = reductions(&sink);
    assert_eq!(ordered.len(), 2);
    assert!(Arc::ptr_eq(&ordered[0], &unrelated));
    assert!(Arc::ptr_eq(&ordered[1], &gemm_reduce));

    let report = analyze_matmul(&sink);
    assert_eq!(report.candidates.len(), 1, "only the GEMM is a matmul");
    assert!(Arc::ptr_eq(&report.candidates[0].reduce, &gemm_reduce));
    assert_eq!(report.declines.len(), 1);
    assert!(Arc::ptr_eq(&report.declines[0].op, &unrelated));
    assert_eq!(report.declines[0].reason, MatmulDeclineReason::NotMatmul(NotMatmulReason::MissingMul));
}

#[test]
fn candidates_follow_sink_toposort_order() {
    let first = gemm_with_base(16, 16, 16, 0);
    let second = gemm_with_base(16, 16, 16, 10);
    let first_reduce = only_reduction(&first);
    let second_reduce = only_reduction(&second);
    let first_ranges = sink_ranges(&first);
    let second_ranges = sink_ranges(&second);
    let store = |reduce: &Arc<UOp>, ranges: &[Arc<UOp>]| {
        let address = plus(times(&ranges[0], 16), ranges[1].clone());
        index_of(buffer_of(256, DType::Float32.base()), address).store(reduce.clone())
    };
    let mut sources = vec![store(&first_reduce, &first_ranges), store(&second_reduce, &second_ranges)];
    sources.extend(first_ranges);
    sources.extend(second_ranges);
    let sink = UOp::sink(sources);

    let report = analyze_matmul(&sink);
    assert_eq!(report.candidates.len(), 2);
    assert!(report.declines.is_empty());
    assert!(Arc::ptr_eq(&report.candidates[0].root, &first_reduce));
    assert!(Arc::ptr_eq(&report.candidates[0].reduce, &first_reduce));
    assert!(Arc::ptr_eq(&report.candidates[1].root, &second_reduce));
    assert!(Arc::ptr_eq(&report.candidates[1].reduce, &second_reduce));
}

#[test]
fn candidate_retains_exact_root_operands_and_range_identity() {
    let sink = matmul_accum(16, 16, 16, DType::Float16, DType::Float32);
    let reduce = only_reduction(&sink);
    let Op::Reduce(ops::Reduce { src, ranges, .. }) = reduce.op() else { unreachable!() };
    let mul = src.unwrap_cast();
    let Op::Binary(BinaryOp::Mul, a, b) = mul.op() else { unreachable!() };
    let (m, n, k) = (range_with_id(&sink, 0), range_with_id(&sink, 1), range_with_id(&sink, 2));

    let report = analyze_matmul(&sink);
    let candidate = &report.candidates[0];
    let spec = &candidate.spec;
    assert!(Arc::ptr_eq(&candidate.root, &reduce));
    assert!(Arc::ptr_eq(&candidate.reduce, &reduce));
    assert!(Arc::ptr_eq(&spec.mul, &mul));
    assert!(Arc::ptr_eq(&spec.operands.a.value, a));
    assert!(Arc::ptr_eq(&spec.operands.b.value, b));
    assert_eq!(spec.axes.m.len(), 1);
    assert_eq!(spec.axes.n.len(), 1);
    assert_eq!(spec.axes.k.len(), 1);
    assert!(Arc::ptr_eq(&spec.axes.m[0].range, &m));
    assert!(Arc::ptr_eq(&spec.axes.n[0].range, &n));
    assert!(Arc::ptr_eq(&spec.axes.k[0].range, &ranges[0]));
    assert!(Arc::ptr_eq(&spec.axes.k[0].range, &k));
    assert!(Arc::ptr_eq(&spec.axes.k[0].end, &expect_range(&k).0));
    assert_eq!(spec.product_dtype, DType::Float16);
    assert_eq!(spec.accumulator_dtype, DType::Float32);

    let direct = &spec.axis_choices[0];
    assert!(Arc::ptr_eq(&direct.n, &n));
    assert!(Arc::ptr_eq(&direct.m, &m));
    assert!(Arc::ptr_eq(&direct.k, &k));
    let exchanged = &spec.axis_choices[1];
    assert!(Arc::ptr_eq(&exchanged.n, &m));
    assert!(Arc::ptr_eq(&exchanged.m, &n));
    assert!(Arc::ptr_eq(&exchanged.k, &k));
}

#[test]
fn batch_and_multiple_n_axes_preserve_sink_output_order() {
    let kernel = Ranged::new(&[
        (4, AxisType::Global),
        (16, AxisType::Global),
        (8, AxisType::Global),
        (32, AxisType::Global),
        (64, AxisType::Reduce),
    ]);
    let (batch, n1, n2, m, k) = (kernel.range(0), kernel.range(1), kernel.range(2), kernel.range(3), kernel.range(4));
    let a_index = plus(times(&batch, 256), plus(times(&m, 64), k.clone()));
    let b_index = plus(times(&batch, 1024), plus(times(&n1, 32), plus(times(&n2, 64), k.clone())));
    let a = kernel.index(&DType::Float32, 4 * 8 * 64, a_index);
    let b = kernel.index(&DType::Float32, 4 * 16 * 8 * 64, b_index);
    let product = a.try_mul(&b).expect("mul");
    let reduce = product.reduce(vec![k].into(), ReduceOp::Add);
    let sink = UOp::sink(vec![reduce, n1.clone(), n2.clone(), m.clone(), batch.clone()]);

    let spec = &analyze_matmul(&sink).candidates[0].spec;
    assert!(Arc::ptr_eq(&spec.axes.batch[0].range, &batch));
    assert!(Arc::ptr_eq(&spec.axes.m[0].range, &m));
    assert!(Arc::ptr_eq(&spec.axes.n[0].range, &n1));
    assert!(Arc::ptr_eq(&spec.axes.n[1].range, &n2));
    assert!(matches!(&spec.output.dims[0], OutputAxis::N(binding) if Arc::ptr_eq(&binding.range, &n1)));
    assert!(matches!(&spec.output.dims[1], OutputAxis::N(binding) if Arc::ptr_eq(&binding.range, &n2)));
    assert!(matches!(&spec.output.dims[2], OutputAxis::M(binding) if Arc::ptr_eq(&binding.range, &m)));
    assert!(matches!(&spec.output.dims[3], OutputAxis::Batch(binding) if Arc::ptr_eq(&binding.range, &batch)));
    assert_eq!(spec.operands.a.dims.len(), 3);
    assert_eq!(spec.operands.b.dims.len(), 4);
    assert!(spec.operands.c.is_none());
    let direct = &spec.axis_choices[0];
    assert!(Arc::ptr_eq(&direct.n, &n2), "NVIDIA trials retain descending-axis-ID order");
    assert!(Arc::ptr_eq(&direct.m, &m));
}

#[test]
fn canonical_batch_axes_distinguish_exclusive_broadcast_from_m_n() {
    for (a_has_batch, b_has_batch) in [(true, false), (false, true), (true, true)] {
        let kernel = Ranged::new(&[
            (2, AxisType::Global),
            (16, AxisType::Global),
            (16, AxisType::Global),
            (8, AxisType::Reduce),
        ]);
        let (batch, m, n, k) = (kernel.range(0), kernel.range(1), kernel.range(2), kernel.range(3));
        let a_tail = plus(times(&m, 8), k.clone());
        let b_tail = plus(times(&k, 16), n.clone());
        let a_index = if a_has_batch { plus(times(&batch, 128), a_tail) } else { a_tail };
        let b_index = if b_has_batch { plus(times(&batch, 128), b_tail) } else { b_tail };
        let a = kernel.index(&DType::Float32, if a_has_batch { 256 } else { 128 }, a_index);
        let b = kernel.index(&DType::Float32, if b_has_batch { 256 } else { 128 }, b_index);
        let reduce = a.try_mul(&b).unwrap().reduce(vec![k].into(), ReduceOp::Add);
        let sink = UOp::sink(vec![reduce, batch.clone(), m.clone(), n.clone()]);

        let report = analyze_matmul(&sink);
        assert_eq!(report.candidates.len(), 1, "{:?}", report.declines);
        let spec = &report.candidates[0].spec;
        assert_eq!(spec.axes.batch.len(), 1);
        assert!(Arc::ptr_eq(&spec.axes.batch[0].range, &batch));
        assert_eq!(spec.axes.m.len(), 1);
        assert_eq!(spec.axes.n.len(), 1);
        assert!(Arc::ptr_eq(&spec.axes.m[0].range, &m));
        assert!(Arc::ptr_eq(&spec.axes.n[0].range, &n));
        assert_eq!(spec.operands.a.dims.len(), 3);
        assert_eq!(spec.operands.b.dims.len(), 3);
        assert!(matches!(spec.operands.a.dims[0], OperandAxis::Broadcast { .. }) != a_has_batch);
        assert!(matches!(spec.operands.b.dims[0], OperandAxis::Broadcast { .. }) != b_has_batch);
        assert!(matches!(spec.output.dims[0], OutputAxis::Batch(_)));
        assert!(matches!(spec.output.dims[1], OutputAxis::M(_)));
        assert!(matches!(spec.output.dims[2], OutputAxis::N(_)));
    }
}

#[test]
fn broadcast_product_reduction_without_m_n_is_not_matmul() {
    let kernel = Ranged::new(&[(2, AxisType::Global), (8, AxisType::Reduce)]);
    let (batch, k) = (kernel.range(0), kernel.range(1));
    let a = kernel.index(&DType::Float32, 16, plus(times(&batch, 8), k.clone()));
    let b = kernel.index(&DType::Float32, 8, k.clone());
    let reduce = a.try_mul(&b).unwrap().reduce(vec![k].into(), ReduceOp::Add);
    let report = analyze_matmul(&UOp::sink(vec![reduce, batch]));
    assert!(report.candidates.is_empty());
    assert!(matches!(report.declines[0].reason, MatmulDeclineReason::CandidateHazard(MatmulHazard::MissingNRange)));
}

#[test]
fn integer_matmul_leaves_the_numeric_policy_to_the_target() {
    let sink = matmul_with(16, 16, 16, DType::Int8, |value| value.cast(DType::Int32));
    let report = analyze_matmul(&sink);

    assert_eq!(report.candidates.len(), 1);
    assert!(report.declines.is_empty());
    assert_eq!(report.candidates[0].spec.product_dtype, DType::Int32);
    assert_eq!(report.candidates[0].spec.accumulator_dtype, DType::Int32);
}

#[test]
fn non_matmul_reductions_decline_without_becoming_candidates() {
    let range = reduce_range(16, 0);
    let product = UOp::native_const(2.0f32).try_mul(&UOp::native_const(3.0f32)).expect("mul");
    let maximum = UOp::sink(vec![product.reduce(vec![range.clone()].into(), ReduceOp::Max)]);
    let report = analyze_matmul(&maximum);
    assert!(report.candidates.is_empty());
    assert_eq!(report.declines.len(), 1);
    assert_eq!(report.declines[0].reason, MatmulDeclineReason::NotMatmul(NotMatmulReason::NotAdd));

    let constant = UOp::sink(vec![UOp::native_const(2.0f32).reduce(vec![range.clone()].into(), ReduceOp::Add)]);
    let report = analyze_matmul(&constant);
    assert!(report.candidates.is_empty());
    assert_eq!(report.declines.len(), 1);
    assert_eq!(report.declines[0].reason, MatmulDeclineReason::NotMatmul(NotMatmulReason::MissingMul));

    let value = range.clone().cast(DType::Float32);
    let shared_product = value.try_mul(&value).expect("mul");
    let shared = UOp::sink(vec![shared_product.reduce(vec![range].into(), ReduceOp::Add)]);
    let report = analyze_matmul(&shared);
    assert!(report.candidates.is_empty());
    assert_eq!(report.declines.len(), 1);
    assert_eq!(report.declines[0].reason, MatmulDeclineReason::CandidateHazard(MatmulHazard::MissingMRange));
}

#[test]
fn decline_leaves_the_input_pointer_identical_and_unchanged() {
    let sink = UOp::sink(vec![UOp::native_const(2.0f32).reduce(vec![reduce_range(16, 0)].into(), ReduceOp::Add)]);
    let before = sink.clone();
    let tree_before = sink.tree();

    let report = analyze_matmul(&sink);

    assert!(report.candidates.is_empty());
    assert!(Arc::ptr_eq(&sink, &before));
    assert_eq!(sink.tree(), tree_before);
}

#[test]
fn multiple_k_ranges_keep_reduce_source_order() {
    let kernel =
        Ranged::new(&[(16, AxisType::Global), (16, AxisType::Global), (8, AxisType::Reduce), (4, AxisType::Reduce)]);
    let (m, n, first_k, second_k) = (kernel.range(0), kernel.range(1), kernel.range(2), kernel.range(3));
    let a_index = plus(times(&m, 32), plus(times(&first_k, 4), second_k.clone()));
    let b_index = plus(plus(times(&first_k, 4), second_k.clone()), times(&n, 16));
    let a = kernel.index(&DType::Float32, 16 * 8 * 4, a_index);
    let b = kernel.index(&DType::Float32, 16 * 8 * 4, b_index);
    let product = a.try_mul(&b).expect("mul");
    let sink = kernel.sink(product.reduce(vec![first_k.clone(), second_k.clone()].into(), ReduceOp::Add), &[0, 1]);

    let spec = &analyze_matmul(&sink).candidates[0].spec;
    assert_eq!(spec.axes.k.len(), 2);
    assert!(Arc::ptr_eq(&spec.axes.k[0].range, &first_k));
    assert!(Arc::ptr_eq(&spec.axes.k[1].range, &second_k));
    for role_choice in spec.axis_choices.chunks(2) {
        assert!(Arc::ptr_eq(&role_choice[0].k, &second_k));
        assert!(Arc::ptr_eq(&role_choice[1].k, &first_k));
    }
    assert_eq!(spec.axis_choices.len(), 4);
}

fn post_add_sink(reduce_first: bool) -> Arc<UOp> {
    let gemm = matmul_accum(16, 16, 16, DType::Float16, DType::Float32);
    let reduce = only_reduction(&gemm);
    let ranges = sink_ranges(&gemm);
    let (m, n) = (&ranges[0], &ranges[1]);
    let c = index_of(buffer_of(256, DType::Float32.base()), plus(times(m, 16), n.clone()));
    let root = if reduce_first { reduce.try_add(&c) } else { c.try_add(&reduce) }.expect("post add");
    UOp::sink(vec![root, m.clone(), n.clone()])
}

#[test]
fn post_add_links_c_and_the_whole_outer_add_in_either_source_order() {
    for reduce_first in [true, false] {
        let sink = post_add_sink(reduce_first);
        let report = analyze_matmul(&sink);
        let candidate = &report.candidates[0];
        let Op::Binary(BinaryOp::Add, lhs, rhs) = candidate.root.op() else { unreachable!() };
        let c = if reduce_first { rhs } else { lhs };

        assert!(Arc::ptr_eq(&candidate.root, &expect_sink(&sink)[0]));
        assert_eq!(candidate.spec.initialization, AccumulatorInitialization::PostAdd);
        let c_map = candidate.spec.operands.c.as_ref().expect("PostAdd has C");
        assert!(Arc::ptr_eq(&c_map.value, c));
        assert_eq!(candidate.spec.reduction.reassociation, Reassociation::SourceOrdered);
        assert_eq!(candidate.spec.output.dims.len(), 2);
    }
}

#[test]
fn post_add_declines_when_c_depends_on_k() {
    let gemm = matmul_accum(16, 16, 16, DType::Float16, DType::Float32);
    let reduce = only_reduction(&gemm);
    let ranges = sink_ranges(&gemm);
    let k = range_with_id(&gemm, 2);
    let c = index_of(buffer_of(64, DType::Float32.base()), k.clone());
    let root = reduce.try_add(&c).expect("post add");
    let sink = UOp::sink(vec![root.clone(), ranges[0].clone(), ranges[1].clone()]);

    let report = analyze_matmul(&sink);
    assert!(report.candidates.is_empty());
    assert_eq!(report.declines.len(), 1);
    assert!(Arc::ptr_eq(&report.declines[0].op, &root));
    assert_eq!(
        report.declines[0].reason,
        MatmulDeclineReason::CandidateHazard(MatmulHazard::PostAddCDependsOnK { range: k })
    );
}

#[test]
fn post_add_broadcast_is_an_explicit_milestone_restriction() {
    let gemm = matmul_accum(16, 16, 16, DType::Float16, DType::Float32);
    let reduce = only_reduction(&gemm);
    let ranges = sink_ranges(&gemm);
    let root = reduce.try_add(&UOp::native_const(1.0f32)).expect("post add");
    let sink = UOp::sink(vec![root.clone(), ranges[0].clone(), ranges[1].clone()]);

    let report = analyze_matmul(&sink);
    assert!(report.candidates.is_empty());
    assert_eq!(report.declines.len(), 1);
    assert!(Arc::ptr_eq(&report.declines[0].op, &root));
    assert_eq!(
        report.declines[0].reason,
        MatmulDeclineReason::CandidateHazard(MatmulHazard::PostAddBroadcastUnsupported)
    );
}

#[test]
fn repeated_axis_id_with_a_different_bound_declines() {
    let gemm = matmul_accum(16, 16, 16, DType::Float16, DType::Float32);
    let reduce = only_reduction(&gemm);
    let ranges = sink_ranges(&gemm);
    let conflicting = UOp::range_axis(UOp::index_const(32), AxisId::Renumbered(0), AxisType::Global);
    let sink = UOp::sink(vec![reduce, conflicting, ranges[1].clone()]);

    let report = analyze_matmul(&sink);
    assert!(report.candidates.is_empty());
    assert_eq!(
        report.declines[0].reason,
        MatmulDeclineReason::CandidateHazard(MatmulHazard::ConflictingAxisBounds { axis: AxisId::Renumbered(0) })
    );
}

#[test]
fn missing_direct_output_order_declines_instead_of_inferring_one() {
    let gemm = matmul_accum(16, 16, 16, DType::Float16, DType::Float32);
    let reduce = only_reduction(&gemm);
    let ranges = sink_ranges(&gemm);
    let sink = UOp::sink(vec![reduce, ranges[1].clone()]);

    let report = analyze_matmul(&sink);
    assert!(report.candidates.is_empty());
    assert!(matches!(
        &report.declines[0].reason,
        MatmulDeclineReason::CandidateHazard(MatmulHazard::MissingOutputRange { range })
            if Arc::ptr_eq(range, &ranges[0])
    ));
}

#[test]
fn an_extra_store_axis_is_an_unassigned_output_role() {
    let gemm = matmul_accum(16, 16, 16, DType::Float16, DType::Float32);
    let reduce = only_reduction(&gemm);
    let ranges = sink_ranges(&gemm);
    let (m, n) = (&ranges[0], &ranges[1]);
    let extra = UOp::range_axis(UOp::index_const(4), AxisId::Renumbered(30), AxisType::Global);
    let address = plus(plus(times(m, 16), n.clone()), times(&extra, 64));
    let output = index_of(buffer_of(1024, DType::Float32.base()), address);
    let sink = UOp::sink(vec![output.store(reduce), m.clone(), n.clone(), extra.clone()]);

    let report = analyze_matmul(&sink);
    assert!(report.candidates.is_empty());
    assert!(matches!(
        &report.declines[0].reason,
        MatmulDeclineReason::CandidateHazard(MatmulHazard::UnassignedOutputRange { range })
            if Arc::ptr_eq(range, &extra)
    ));
}

#[test]
fn an_incidental_range_dependency_does_not_prove_an_operand_axis() {
    let kernel = Ranged::new(&[(16, AxisType::Global), (16, AxisType::Global), (16, AxisType::Reduce)]);
    let (m, n, k) = (kernel.range(0), kernel.range(1), kernel.range(2));
    let a = kernel.index(&DType::Float32, 256, plus(times(&m, 16), k.clone()));
    let b = kernel.index(&DType::Float32, 256, plus(times(&k, 16), n.clone()));
    let extra = UOp::range_axis(UOp::index_const(4), AxisId::Renumbered(30), AxisType::Reduce);
    let a = a.after(vec![extra].into());
    let product = a.try_mul(&b).expect("mul");
    let sink = kernel.sink(product.reduce(vec![k].into(), ReduceOp::Add), &[0, 1]);

    let report = analyze_matmul(&sink);
    assert!(report.candidates.is_empty());
    assert!(matches!(
        &report.declines[0].reason,
        MatmulDeclineReason::CandidateHazard(MatmulHazard::UnsupportedOperand { operand })
            if matches!(operand.op(), Op::After(..))
    ));
}

#[test]
fn a_k_range_used_twice_in_one_operand_declines() {
    let kernel = Ranged::new(&[(16, AxisType::Global), (16, AxisType::Global), (16, AxisType::Reduce)]);
    let (m, n, k) = (kernel.range(0), kernel.range(1), kernel.range(2));
    let a = kernel.index(&DType::Float32, 256, plus(times(&m, 16), plus(k.clone(), k.clone())));
    let b = kernel.index(&DType::Float32, 256, plus(times(&k, 16), n.clone()));
    let product = a.try_mul(&b).expect("mul");
    let sink = kernel.sink(product.reduce(vec![k.clone()].into(), ReduceOp::Add), &[0, 1]);

    let report = analyze_matmul(&sink);
    assert!(report.candidates.is_empty());
    assert!(matches!(
        &report.declines[0].reason,
        MatmulDeclineReason::CandidateHazard(MatmulHazard::RepeatedOperandRange { range })
            if Arc::ptr_eq(range, &k)
    ));
}

#[test]
fn end_ranges_supply_the_real_kernel_output_order() {
    let gemm = matmul_accum(16, 16, 16, DType::Float16, DType::Float32);
    let reduce = only_reduction(&gemm);
    let ranges = sink_ranges(&gemm);
    let (m, n) = (&ranges[0], &ranges[1]);
    let output = index_of(buffer_of(256, DType::Float32.base()), plus(times(m, 16), n.clone()));
    let end = output.store(reduce).end(vec![m.clone(), n.clone()].into());
    let sink = UOp::sink(vec![end]);

    let report = analyze_matmul(&sink);
    assert_eq!(report.candidates.len(), 1, "{:?}", report.declines);
    assert_eq!(report.candidates[0].spec.output.dims.len(), 2);
}

#[test]
fn ordinary_where_producers_remain_linked_matmul_operands() {
    let sink = matmul_with(16, 16, 16, DType::Float16, |value| {
        let zero = value.const_like(0.0f64);
        UOp::try_where(value.clone().gt(&zero), value.clone(), zero).expect("WHERE")
    });

    let report = analyze_matmul(&sink);
    assert_eq!(report.candidates.len(), 1, "{:?}", report.declines);
}

#[test]
fn an_unassigned_direct_output_range_declines() {
    let gemm = matmul_accum(16, 16, 16, DType::Float16, DType::Float32);
    let reduce = only_reduction(&gemm);
    let ranges = sink_ranges(&gemm);
    let (m, n) = (&ranges[0], &ranges[1]);
    let extra = UOp::range_axis(UOp::index_const(4), AxisId::Renumbered(30), AxisType::Global);
    let output = index_of(buffer_of(256, DType::Float32.base()), plus(times(m, 16), n.clone()));
    let sink = UOp::sink(vec![output.store(reduce), m.clone(), n.clone(), extra.clone()]);

    let report = analyze_matmul(&sink);
    assert!(report.candidates.is_empty());
    assert!(matches!(
        &report.declines[0].reason,
        MatmulDeclineReason::CandidateHazard(MatmulHazard::UnassignedOutputRange { range })
            if Arc::ptr_eq(range, &extra)
    ));
}

#[test]
fn an_output_may_not_alias_an_input_buffer() {
    let kernel = Ranged::new(&[(16, AxisType::Global), (16, AxisType::Global), (16, AxisType::Reduce)]);
    let (m, n, k) = (kernel.range(0), kernel.range(1), kernel.range(2));
    let a_buffer = buffer_of(256, DType::Float32.base());
    let a = index_of(a_buffer.clone(), plus(times(&m, 16), k.clone()));
    let b = index_of(buffer_of(256, DType::Float32.base()), plus(times(&k, 16), n.clone()));
    let reduce = a.try_mul(&b).expect("mul").reduce(vec![k].into(), ReduceOp::Add);
    let output = index_of(a_buffer, plus(times(&m, 16), n.clone()));
    let sink = UOp::sink(vec![output.store(reduce), m, n]);

    let report = analyze_matmul(&sink);
    assert!(report.candidates.is_empty());
    assert!(matches!(
        &report.declines[0].reason,
        MatmulDeclineReason::CandidateHazard(MatmulHazard::AliasedOutput { .. })
    ));
}

#[test]
fn empty_k_is_a_semantic_candidate_with_no_target_axis_choice() {
    let kernel = Ranged::new(&[(16, AxisType::Global), (16, AxisType::Global)]);
    let (m, n) = (kernel.range(0), kernel.range(1));
    let a = kernel.index(&DType::Float32, 16, m.clone());
    let b = kernel.index(&DType::Float32, 16, n.clone());
    let reduce = a.try_mul(&b).expect("mul").reduce(vec![].into(), ReduceOp::Add);
    let sink = kernel.sink(reduce, &[0, 1]);

    let report = analyze_matmul(&sink);
    assert_eq!(report.candidates.len(), 1, "{:?}", report.declines);
    assert!(report.candidates[0].spec.axes.k.is_empty());
    assert!(report.candidates[0].spec.axis_choices.is_empty());
}

#[test]
fn no_reduce_is_a_structured_decline() {
    let sink = UOp::sink(vec![UOp::native_const(1.0f32)]);
    let report = analyze_matmul(&sink);

    assert!(report.candidates.is_empty());
    assert_eq!(report.declines.len(), 1);
    assert!(Arc::ptr_eq(&report.declines[0].op, &sink));
    assert_eq!(report.declines[0].reason, MatmulDeclineReason::NoReduce);
}
