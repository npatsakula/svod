//! Cross-platform (Linux + macOS) unit tests for `svod-ane` MIL lowering,
//! BlobFile v2 weight serialization, `f32 <-> f16` conversion, and pre-rangeify
//! `AneGraphPlanner` partitioning.

use std::sync::Arc;
use std::sync::atomic::Ordering;

use proptest::prelude::*;
use smallvec::SmallVec;
use svod_device::{Buffer, GraphCompileRequest, GraphPlanContext, GraphPlanner, registry};
use svod_dtype::{AddrSpace, DType, DeviceSpec};
use svod_ir::{Op, ReduceOp, SInt, UOp, ops};
use test_case::test_case;

use crate::mil::{WeightBlobBuilder, clamp_to_fp16_f32, emit_mil, f16_bits_to_f32, f32_to_f16_bits};
use crate::planner::{AneGraphPlanner, AnePlannerConfig};
use crate::storage::AneMetrics;

fn sints(dims: &[usize]) -> SmallVec<[SInt; 4]> {
    dims.iter().map(|&d| SInt::from(d)).collect()
}

fn alloc_buf(dtype: DType, shape: &[usize]) -> Buffer {
    let cpu = registry::cpu().unwrap();
    let mut b = Buffer::new(cpu, dtype.clone(), shape.to_vec(), Default::default());
    let numel: usize = shape.iter().product();
    b.copyin(&vec![0u8; numel * dtype.bytes()]).unwrap();
    b
}

fn ph(slot: usize, dtype: DType, shape: &[usize]) -> Arc<UOp> {
    let numel: usize = shape.iter().product();
    let base = UOp::new_buffer(DeviceSpec::cpu(), numel, dtype).try_reshape(&sints(shape)).unwrap();
    UOp::placeholder_like(&base, slot, AddrSpace::Global).unwrap()
}

fn make_matmul_uop(a: &Arc<UOp>, w: &Arc<UOp>, m: usize, k: usize, n: usize) -> Arc<UOp> {
    let a_exp = a.try_reshape(&sints(&[m, 1, k])).unwrap().try_expand(&sints(&[m, n, k])).unwrap();
    let w_exp = w
        .try_reshape(&sints(&[1, k, n]))
        .unwrap()
        .try_permute(vec![0, 2, 1])
        .unwrap()
        .try_expand(&sints(&[m, n, k]))
        .unwrap();
    let prod = a_exp.try_mul(&w_exp).unwrap();
    prod.try_reduce_axis(ReduceOp::Add, vec![2]).unwrap().try_reshape(&sints(&[m, n])).unwrap()
}

#[test]
fn f16_exhaustive_all_65536_bit_patterns_roundtrip() {
    for bits in 0u16..=u16::MAX {
        let f = f16_bits_to_f32(bits);
        let back = f32_to_f16_bits(f);
        let exp = (bits >> 10) & 0x1f;
        let frac = bits & 0x03ff;
        if exp == 31 && frac != 0 {
            assert!(f.is_nan(), "expected NaN for f16 bits {bits:#06x}");
            assert!(f16_bits_to_f32(back).is_nan(), "NaN did not round-trip for {bits:#06x}");
        } else {
            assert_eq!(back, bits, "bit-exact f16 -> f32 -> f16 mismatch for {bits:#06x} (f32={f})");
        }
    }
}

#[test_case(1.0, 0x3C00 ; "one")]
#[test_case(2.0, 0x4000 ; "two")]
#[test_case(-1.0, 0xBC00 ; "neg_one")]
#[test_case(0.0, 0x0000 ; "pos_zero")]
#[test_case(-0.0, 0x8000 ; "neg_zero")]
#[test_case(65504.0, 0x7BFF ; "max_finite")]
#[test_case(-65504.0, 0xFBFF ; "min_finite")]
#[test_case(6.1035156e-5, 0x0400 ; "min_normal")]
#[test_case(f32::INFINITY, 0x7C00 ; "pos_inf")]
#[test_case(f32::NEG_INFINITY, 0xFC00 ; "neg_inf")]
fn f32_to_f16_known_encodings(val: f32, expected_bits: u16) {
    assert_eq!(f32_to_f16_bits(val), expected_bits);
    assert_eq!(f16_bits_to_f32(expected_bits).to_bits(), val.to_bits());
}

#[test]
fn clamp_to_fp16_preserves_nan_and_clamps_extremes() {
    assert!(clamp_to_fp16_f32(f32::NAN).is_nan(), "NaN must not be clamped to +/-65504");
    assert_eq!(clamp_to_fp16_f32(f32::MIN), -65504.0);
    assert_eq!(clamp_to_fp16_f32(f32::MAX), 65504.0);
    assert_eq!(clamp_to_fp16_f32(f32::INFINITY), 65504.0);
    assert_eq!(clamp_to_fp16_f32(f32::NEG_INFINITY), -65504.0);
}

proptest! {
    #[test]
    fn weight_blob_builder_always_64_byte_aligned(chunk_lens in prop::collection::vec(1usize..=256, 1..=16)) {
        let mut builder = WeightBlobBuilder::new();
        let mut offsets = Vec::with_capacity(chunk_lens.len());
        let mut payloads = Vec::with_capacity(chunk_lens.len());
        for (i, &len) in chunk_lens.iter().enumerate() {
            let byte_len = len * 2;
            let data: Vec<u8> = (0..byte_len).map(|j| ((i * 31 + j * 17) & 0xff) as u8).collect();
            let off = builder.push_fp16(&data);
            prop_assert_eq!(off % 64, 0);
            offsets.push(off as usize);
            payloads.push(data);
        }
        let blob = builder.finish();
        prop_assert_eq!(u32::from_le_bytes(blob[0..4].try_into().unwrap()), chunk_lens.len() as u32);
        prop_assert_eq!(u32::from_le_bytes(blob[4..8].try_into().unwrap()), 2);

        for (off, data) in offsets.iter().zip(payloads.iter()) {
            prop_assert_eq!(u32::from_le_bytes(blob[*off..*off + 4].try_into().unwrap()), 0xDEAD_BEEF);
            prop_assert_eq!(u32::from_le_bytes(blob[*off + 4..*off + 8].try_into().unwrap()), 1);
            prop_assert_eq!(u32::from_le_bytes(blob[*off + 8..*off + 12].try_into().unwrap()), data.len() as u32);
            let data_off = u64::from_le_bytes(blob[*off + 16..*off + 24].try_into().unwrap()) as usize;
            prop_assert_eq!(data_off, *off + 64);
            prop_assert_eq!(&blob[data_off..data_off + data.len()], data.as_slice());
        }
    }
}

#[test]
fn emit_mil_lowers_svod_matmul_add_relu_to_native_mil_matmul() {
    let b_in = alloc_buf(DType::Float32, &[4, 8]);
    let b_w = alloc_buf(DType::Float32, &[8, 6]);
    let b_bias = alloc_buf(DType::Float32, &[6]);
    let b_out = alloc_buf(DType::Float32, &[4, 6]);

    let a = UOp::param(1, 4 * 8, DType::Float32, None).try_reshape(&sints(&[4, 8])).unwrap();
    let w = UOp::param(2, 8 * 6, DType::Float32, None).try_reshape(&sints(&[8, 6])).unwrap();
    let bias = UOp::param(3, 6, DType::Float32, None).try_reshape(&sints(&[6])).unwrap();

    let mm = make_matmul_uop(&a, &w, 4, 8, 6);
    let bias_exp = bias.try_reshape(&sints(&[1, 6])).unwrap().try_expand(&sints(&[4, 6])).unwrap();
    let added = mm.try_add(&bias_exp).unwrap();
    let zero = UOp::const_(DType::Float32, 0.0f32.into())
        .try_reshape(&sints(&[1, 1]))
        .unwrap()
        .try_expand(&sints(&[4, 6]))
        .unwrap();
    let relu = added.try_max(&zero).unwrap();

    let buffers = [&b_out, &b_in, &b_w, &b_bias];
    let req = GraphCompileRequest {
        target: crate::ane_device(0),
        planner_id: "test",
        subgraph: &relu,
        buffers: &buffers,
        input_slots: &[1],
        weight_slots: &[2, 3],
        output_slots: &[0],
        metadata: b"test_mlp",
        fixedvars: &Default::default(),
    };

    let emitted = emit_mil(&req).expect("MIL emission must succeed");
    assert!(emitted.mil_text.contains("program(1.3)"));
    assert!(emitted.mil_text.contains("func main<ios18>(tensor<fp16, [32]> in_1)"));
    assert!(emitted.mil_text.contains("matmul(transpose_x ="));
    assert!(emitted.mil_text.contains("BLOBFILE(path = string(\"@model_path/weights/weight.bin\")"));
    assert!(emitted.mil_text.contains("add("));
    assert!(emitted.mil_text.contains("maximum("));
    assert_eq!(emitted.inputs.len(), 1);
    assert_eq!(emitted.inputs[0].slot, 1);
    assert_eq!(emitted.output.slot, 0);
    assert_eq!(emitted.output.shape, vec![4, 6]);
    assert_eq!(emitted.est_flops, 432);
    assert!(!emitted.weights_blob.is_empty());
}

#[test]
fn emit_mil_preserves_shape_when_expand_const_combines_with_peeled_expand() {
    // `ReduceSum(Expand(Const(1.0), [4, 4]) + Expand(x[1, 4], [4, 4]), axis=0)`
    // must materialize `[4, 4]` before `reduce_sum(axis=0)` so 4 rows are summed, not 1.
    let b_out = alloc_buf(DType::Float16, &[4]);
    let b_x = alloc_buf(DType::Float16, &[1, 4]);

    let p_x = ph(1, DType::Float16, &[1, 4]);
    let c_exp = UOp::const_(DType::Float16, 1.0f32.into())
        .try_reshape(&sints(&[1, 1]))
        .unwrap()
        .try_expand(&sints(&[4, 4]))
        .unwrap();
    let x_exp = p_x.try_expand(&sints(&[4, 4])).unwrap();
    let added = c_exp.try_add(&x_exp).unwrap();
    let summed = added.try_reduce_axis(ReduceOp::Add, vec![0]).unwrap();

    let buffers = [&b_out, &b_x];
    let req = GraphCompileRequest {
        target: crate::ane_device(0),
        planner_id: "svod-ane-e5rt-v2",
        subgraph: &summed,
        buffers: &buffers,
        input_slots: &[1],
        weight_slots: &[],
        output_slots: &[0],
        fixedvars: &Default::default(),
        metadata: b"expand_const",
    };

    let emitted = emit_mil(&req).expect("MIL emission must succeed");
    assert!(
        emitted.mil_text.contains("tensor<fp16, [4, 4]>"),
        "Expand(Const) + Expand([1,4]) must materialize [4, 4] before reduce_sum:\n{}",
        emitted.mil_text
    );
    assert_eq!(emitted.output.shape, vec![4]);
}

#[test]
fn emit_mil_rms_norm_rejects_mismatched_divisor() {
    // `x * rsqrt(sum(x^2, axis=1) / 3.0 + 1e-5)` where `shape[1] == 4`
    // must NOT be lowered as `reduce_mean` (which divides by 4.0).
    let b_out = alloc_buf(DType::Float16, &[2, 4]);
    let b_x = alloc_buf(DType::Float16, &[2, 4]);
    let p_x = ph(1, DType::Float16, &[2, 4]);

    let sq = p_x.square();
    // `try_reduce_axis` produces Permute([1, 0]) -> Reduce(Add, num_axes=1) -> Reshape([2, 1]).
    let perm = sq.try_permute(vec![1, 0]).unwrap();
    let red = UOp::new(
        Op::Reduce(ops::Reduce { src: perm, ranges: Default::default(), reduce_op: ReduceOp::Add, num_axes: 1 }),
        DType::Float16,
    )
    .try_reshape(&sints(&[2, 1]))
    .unwrap();
    let wrong_div = UOp::const_(DType::Float16, 3.0f32.into())
        .try_reshape(&sints(&[1, 1]))
        .unwrap()
        .try_expand(&sints(&[2, 1]))
        .unwrap();
    let eps = UOp::const_(DType::Float16, 1e-5f32.into())
        .try_reshape(&sints(&[1, 1]))
        .unwrap()
        .try_expand(&sints(&[2, 1]))
        .unwrap();
    let inv = red.try_div(&wrong_div).unwrap().try_add(&eps).unwrap().try_rsqrt().unwrap();
    let out = p_x.try_mul(&inv.try_expand(&sints(&[2, 4])).unwrap()).unwrap();

    let buffers = [&b_out, &b_x];
    let req = GraphCompileRequest {
        target: crate::ane_device(0),
        planner_id: "svod-ane-e5rt-v2",
        subgraph: &out,
        buffers: &buffers,
        input_slots: &[1],
        weight_slots: &[],
        output_slots: &[0],
        fixedvars: &Default::default(),
        metadata: b"rms_div",
    };

    let emitted = emit_mil(&req).expect("MIL emission must succeed");
    assert!(
        !emitted.mil_text.contains("reduce_mean("),
        "wrong divisor D=3 for axis dim 4 must not match RMSNorm reduce_mean:\n{}",
        emitted.mil_text
    );
}

#[test]
fn ane_planner_does_not_auto_bake_raw_matmul_rhs_or_dynamic_narrow_inputs() {
    let ane = crate::ane_device(0);
    let metrics = AneMetrics::new();
    let planner = AneGraphPlanner::new(AnePlannerConfig::default(), Arc::clone(&metrics));

    // (a) Raw 2-input `a.matmul(b)` must NOT auto-bake `b` (it could be a dynamic activation like Q @ K^T).
    let a_buf = UOp::new_buffer(ane, 4 * 8, DType::Float32);
    let b_buf = UOp::new_buffer(ane, 8 * 6, DType::Float32);
    let a = a_buf.try_reshape(&sints(&[4, 8])).unwrap();
    let b = b_buf.try_reshape(&sints(&[8, 6])).unwrap();
    let mm = make_matmul_uop(&a, &b, 4, 8, 6);
    let ctx = GraphPlanContext::new(ane, DeviceSpec::cpu(), vec![ane]);
    let rewritten = planner.plan(UOp::sink(vec![mm.contiguous()]), &ctx).expect("planner must succeed");

    let calls: Vec<_> = rewritten
        .toposort_call_aware(false)
        .into_iter()
        .filter_map(|n| match n.op() {
            Op::Call(ops::Call { body, args, .. }) => match body.op() {
                Op::OpaqueGraph(ops::OpaqueGraph { info, .. }) => Some((args.clone(), info.clone())),
                _ => None,
            },
            _ => None,
        })
        .collect();
    assert_eq!(calls.len(), 1, "expected 1 OpaqueGraph call");
    let (args, info) = &calls[0];
    assert!(info.weight_slots.is_empty(), "raw 2-input a.matmul(b) must NOT bake b: {info:?}");
    let input_ids: Vec<u64> = info.input_slots.iter().map(|&s| args[s].id).collect();
    assert!(input_ids.contains(&a_buf.id), "`a` must remain a runtime input");
    assert!(input_ids.contains(&b_buf.id), "`b` must remain a runtime input");

    // (b) Multi-dim dynamic input `x` consumed via both `Op::Shrink` (narrow) and `x + y` must NOT be baked.
    let x_buf = UOp::new_buffer(ane, 4 * 4, DType::Float32);
    let y_buf = UOp::new_buffer(ane, 4 * 4, DType::Float32);
    let x = x_buf.try_reshape(&sints(&[4, 4])).unwrap();
    let y = y_buf.try_reshape(&sints(&[4, 4])).unwrap();
    let sliced = x.try_shrink(&[(0.into(), 2.into()), (0.into(), 4.into())]).unwrap();
    let added = x.try_add(&y).unwrap();
    let added_sliced = added.try_shrink(&[(0.into(), 2.into()), (0.into(), 4.into())]).unwrap();
    let out = sliced.try_add(&added_sliced).unwrap();
    let rewritten2 = planner.plan(UOp::sink(vec![out.contiguous()]), &ctx).expect("planner must succeed");

    let calls2: Vec<_> = rewritten2
        .toposort_call_aware(false)
        .into_iter()
        .filter_map(|n| match n.op() {
            Op::Call(ops::Call { body, args, .. }) => match body.op() {
                Op::OpaqueGraph(ops::OpaqueGraph { info, .. }) => Some((args.clone(), info.clone())),
                _ => None,
            },
            _ => None,
        })
        .collect();
    assert_eq!(calls2.len(), 1, "expected 1 OpaqueGraph call for narrow+add");
    let (args2, info2) = &calls2[0];
    assert!(info2.weight_slots.is_empty(), "dynamic narrowed input x must NOT be baked: {info2:?}");
    let input_ids2: Vec<u64> = info2.input_slots.iter().map(|&s| args2[s].id).collect();
    assert!(input_ids2.contains(&x_buf.id), "`x` must remain a runtime input");
    assert!(input_ids2.contains(&y_buf.id), "`y` must remain a runtime input");
}

#[test]
fn ane_planner_claims_supported_and_routes_unclaimed_ops_to_companion() {
    let ane = crate::ane_device(0);
    let metrics = AneMetrics::new();
    let planner = AneGraphPlanner::new(AnePlannerConfig::default(), Arc::clone(&metrics));

    let x = UOp::new_buffer(ane, 16, DType::Float32).try_reshape(&sints(&[4, 4])).unwrap();
    let w = UOp::new_buffer(ane, 16, DType::Float32).try_reshape(&sints(&[4, 4])).unwrap();
    let added = x.try_add(&w).unwrap();
    let sinned = added.try_sin().unwrap();
    let sink = UOp::sink(vec![sinned.contiguous()]);

    let ctx = GraphPlanContext::new(ane, DeviceSpec::cpu(), vec![ane]);
    let rewritten = planner.plan(sink, &ctx).expect("planner must succeed");

    assert_eq!(metrics.planner_claims.load(Ordering::Relaxed), 1);
    assert_eq!(metrics.companion_fallbacks.load(Ordering::Relaxed), 1);

    let nodes = rewritten.toposort_call_aware(false);
    let has_opaque = nodes
        .iter()
        .any(|n| matches!(n.op(), Op::Call(ops::Call { body, .. }) if matches!(body.op(), Op::OpaqueGraph(..))));
    let has_sin = nodes.iter().any(|n| matches!(n.op(), Op::Unary(svod_ir::UnaryOp::Sin, ..)));
    assert!(has_opaque, "supported Add must be claimed into Op::OpaqueGraph");
    assert!(has_sin, "unclaimed Sin must remain in the graph for core companion routing");
}

#[test]
fn ane_planner_declines_non_ane_graphs_transactionally() {
    let ane = crate::ane_device(0);
    let metrics = AneMetrics::new();
    let planner = AneGraphPlanner::new(AnePlannerConfig::default(), Arc::clone(&metrics));

    let x = UOp::new_buffer(DeviceSpec::cpu(), 4, DType::Float32);
    let y = UOp::new_buffer(DeviceSpec::cpu(), 4, DType::Float32);
    let sink = UOp::sink(vec![x.try_add(&y).unwrap().contiguous()]);

    let ctx = GraphPlanContext::new(ane, DeviceSpec::cpu(), vec![DeviceSpec::cpu()]);
    let out = planner.plan(sink.clone(), &ctx).unwrap();
    assert!(Arc::ptr_eq(&out, &sink), "non-ANE graph must decline transactionally (same Arc)");
    assert_eq!(metrics.planner_declines.load(Ordering::Relaxed), 1);
    assert_eq!(metrics.planner_claims.load(Ordering::Relaxed), 0);
}

#[test]
fn emit_mil_lowers_pad_fusion_strided_slice_stack_rsqrt_bool_and_f32_min_clamp() {
    let out_buf = alloc_buf(DType::Float16, &[1, 2, 2, 4]);
    let in_buf = alloc_buf(DType::Float16, &[1, 4, 4, 4]);
    let mask_buf = alloc_buf(DType::Bool, &[1, 2, 2, 4]);

    let p_in = ph(1, DType::Float16, &[1, 4, 4, 4]);
    let p_mask = ph(2, DType::Bool, &[1, 2, 2, 4]);

    let pad1 = p_in
        .try_pad(&[(0.into(), 0.into()), (1.into(), 1.into()), (0.into(), 0.into()), (0.into(), 0.into())])
        .unwrap();
    let pad2 = pad1
        .try_pad(&[(0.into(), 0.into()), (0.into(), 0.into()), (0.into(), 0.into()), (0.into(), 0.into())])
        .unwrap();
    let cropped = pad2
        .try_shrink(&[(0.into(), 1.into()), (1.into(), 5.into()), (0.into(), 4.into()), (0.into(), 4.into())])
        .unwrap();
    let r6 = cropped.try_reshape(&sints(&[1, 2, 2, 2, 2, 4])).unwrap();
    let s6 = r6
        .try_shrink(&[
            (0.into(), 1.into()),
            (0.into(), 2.into()),
            (0.into(), 1.into()),
            (0.into(), 2.into()),
            (0.into(), 1.into()),
            (0.into(), 4.into()),
        ])
        .unwrap();
    let strided = s6.try_reshape(&sints(&[1, 2, 2, 4])).unwrap();

    let inv = strided.try_rsqrt().unwrap();
    let not_mask = p_mask.try_cmpne(&UOp::const_(DType::Bool, svod_ir::ConstValue::Bool(true))).unwrap();
    let fmin = UOp::const_(DType::Float32, svod_ir::ConstValue::Float(f32::MIN as f64));
    let masked = UOp::try_where(not_mask, inv, fmin).unwrap();

    let buffers = [&out_buf, &in_buf, &mask_buf];
    let req = GraphCompileRequest {
        target: crate::ane_device(0),
        planner_id: "svod-ane-e5rt-v2",
        subgraph: &masked,
        buffers: &buffers,
        input_slots: &[1, 2],
        weight_slots: &[],
        output_slots: &[0],
        fixedvars: &std::collections::HashMap::new(),
        metadata: b"unit_ops",
    };

    let emitted = emit_mil(&req).expect("MIL emission must succeed");
    assert!(
        emitted.mil_text.contains("stride ="),
        "6D strided reshape must lower to 4D stride slice:\n{}",
        emitted.mil_text
    );
    assert!(!emitted.mil_text.contains("[1, 2, 2, 2, 2, 4]"), "rank-6 tensor must not appear in MIL");
    assert!(emitted.mil_text.contains("rsqrt(epsilon ="), "rsqrt must include required epsilon param");
    assert!(emitted.mil_text.contains("greater(x = in_2"), "bool port must convert via greater(x, 0.5)");
    assert!(!emitted.mil_text.contains("logical_xor"), "ANE-unsupported logical_xor must not be emitted");
    assert!(emitted.mil_text.contains("-65504.0"), "f32::MIN must clamp to finite fp16 min:\n{}", emitted.mil_text);
    assert!(!emitted.mil_text.contains("-inf"), "MIL must never emit -inf literals");
}

#[test]
fn emit_mil_peels_broadcast_expand_and_emits_log_epsilon_and_square() {
    let out_buf = alloc_buf(DType::Float16, &[1, 4, 8]);
    let x_buf = alloc_buf(DType::Float16, &[1, 4, 8]);
    let scale_buf = alloc_buf(DType::Float16, &[1, 1, 1]);

    let p_x = ph(1, DType::Float16, &[1, 4, 8]);
    let p_s = ph(2, DType::Float16, &[1, 1, 1]);

    let expanded_s = p_s.try_expand(&sints(&[1, 4, 8])).unwrap();
    let sq = p_x.square();
    let div = sq.try_div(&expanded_s).unwrap();
    let lg = div.try_log2().unwrap();

    let buffers = [&out_buf, &x_buf, &scale_buf];
    let req = GraphCompileRequest {
        target: crate::ane_device(0),
        planner_id: "svod-ane-e5rt-v2",
        subgraph: &lg,
        buffers: &buffers,
        input_slots: &[1, 2],
        weight_slots: &[],
        output_slots: &[0],
        fixedvars: &std::collections::HashMap::new(),
        metadata: b"unit_bcast",
    };

    let emitted = emit_mil(&req).expect("MIL emission must succeed");
    assert!(
        !emitted.mil_text.contains("= tile("),
        "broadcast Op::Expand into binary op must peel into native MIL broadcast (no tile):\n{}",
        emitted.mil_text
    );
    assert!(emitted.mil_text.contains("log(epsilon ="), "log/log2 must include required epsilon param");
}
