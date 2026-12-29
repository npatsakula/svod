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

use crate::mil::{
    WeightBlobBuilder, clamp_to_fp16_f32, convert_f16_bytes_to_f32_slice, convert_f32_slice_to_f16_bytes, emit_mil,
    f16_bits_to_f32, f32_to_f16_bits,
};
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

fn assert_neon_f32_to_f16_parity(vals: &[f32]) -> Result<(), String> {
    let mut batch = vec![0u8; vals.len() * 2];
    convert_f32_slice_to_f16_bytes(vals, &mut batch);
    for (i, &v) in vals.iter().enumerate() {
        let got = u16::from_le_bytes([batch[i * 2], batch[i * 2 + 1]]);
        let expected = f32_to_f16_bits(v);
        if v.is_nan() {
            if !f16_bits_to_f32(got).is_nan() {
                return Err(format!("NaN not preserved at idx {i}"));
            }
        } else if got != expected {
            return Err(format!(
                "f32->f16 mismatch at idx {i} for bits {:#010x}: got {got:#06x} != {expected:#06x}",
                v.to_bits()
            ));
        }
    }
    Ok(())
}

fn assert_neon_f16_to_f32_parity(bits_vec: &[u16]) -> Result<(), String> {
    let raw: Vec<u8> = bits_vec.iter().flat_map(|b| b.to_le_bytes()).collect();
    let mut out = vec![0.0f32; bits_vec.len()];
    convert_f16_bytes_to_f32_slice(&raw, &mut out);
    for (i, &b) in bits_vec.iter().enumerate() {
        let expected = f16_bits_to_f32(b);
        if expected.is_nan() {
            if !out[i].is_nan() {
                return Err(format!("NaN not preserved at idx {i} for f16 bits {b:#06x}"));
            }
        } else if out[i].to_bits() != expected.to_bits() {
            return Err(format!("f16->f32 mismatch at idx {i} for {b:#06x}"));
        }
    }
    Ok(())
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
            prop_assert_eq!(u64::from_le_bytes(blob[*off + 8..*off + 16].try_into().unwrap()), data.len() as u64);
            let data_off = u64::from_le_bytes(blob[*off + 16..*off + 24].try_into().unwrap()) as usize;
            prop_assert_eq!(data_off, *off + 64);
            prop_assert_eq!(&blob[data_off..data_off + data.len()], data.as_slice());
        }
    }

    #[test]
    fn neon_and_scalar_f32_to_f16_bit_exact_parity(bits_vec in prop::collection::vec(any::<u32>(), 0..=128)) {
        let vals: Vec<f32> = bits_vec.iter().map(|&b| f32::from_bits(b)).collect();
        prop_assert_eq!(assert_neon_f32_to_f16_parity(&vals), Ok(()));
    }

    #[test]
    fn neon_and_scalar_f16_to_f32_bit_exact_parity(bits_vec in prop::collection::vec(any::<u16>(), 0..=128)) {
        prop_assert_eq!(assert_neon_f16_to_f32_parity(&bits_vec), Ok(()));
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
    // `Add` is supported on ANE; `Tan` is unclaimed and must route to companion CPU via `Op::Copy`.
    let added = x.try_add(&w).unwrap();
    let tanned = added.try_tan().unwrap();
    let sink = UOp::sink(vec![tanned.contiguous()]);

    let ctx = GraphPlanContext::new(ane, DeviceSpec::cpu(), vec![ane]);
    let rewritten = planner.plan(sink, &ctx).expect("planner must succeed");

    assert_eq!(metrics.planner_claims.load(Ordering::Relaxed), 1);
    assert_eq!(metrics.companion_fallbacks.load(Ordering::Relaxed), 1);

    let nodes = rewritten.toposort_call_aware(false);
    let has_opaque = nodes
        .iter()
        .any(|n| matches!(n.op(), Op::Call(ops::Call { body, .. }) if matches!(body.op(), Op::OpaqueGraph(..))));
    let has_tan = nodes.iter().any(|n| matches!(n.op(), Op::Unary(svod_ir::UnaryOp::Tan, ..)));
    assert!(has_opaque, "supported Add must be claimed into Op::OpaqueGraph");
    assert!(has_tan, "unclaimed Tan must remain in the graph for core companion routing");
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

#[test]
fn neon_vs_scalar_f32_f16_bit_exact_parity() {
    let base_vals: Vec<f32> = vec![
        0.0,
        -0.0,
        1.0,
        -1.0,
        0.5,
        -0.5,
        2.0,
        3.5,
        -123.75,
        65504.0,
        -65504.0,
        65519.0,
        65520.0,
        -65520.0,
        1e5,
        -1e5,
        f32::INFINITY,
        f32::NEG_INFINITY,
        6.103_515_6e-5,  // min positive normal f16
        -6.103_515_6e-5, // min negative normal f16
        5.960_464_5e-8,  // min positive subnormal f16
        -5.960_464_5e-8,
        3.0e-5,  // subnormal
        -3.0e-5, // negative subnormal
        1e-5,    // subnormal
        1e-9,    // underflow to +0.0
        -1e-9,   // underflow to -0.0
        1.000_488_3,
        1.000_488_4,
        1.001_464_8,
        0.333_333_34,
        std::f32::consts::PI,
    ];

    for len in [0usize, 1, 7, 8, 9, 15, 16, 23, base_vals.len(), 64] {
        let input: Vec<f32> = (0..len).map(|i| base_vals[i % base_vals.len()]).collect();
        assert_neon_f32_to_f16_parity(&input).unwrap();
        let f16_bits: Vec<u16> = input.iter().map(|&v| f32_to_f16_bits(v)).collect();
        assert_neon_f16_to_f32_parity(&f16_bits).unwrap();
    }
}

#[test]
fn emit_mil_lowers_sealed_ops_and_uop_matcher_algebraic_ops_with_const_dedup() {
    use smallvec::smallvec;
    use svod_tensor::Tensor;

    // 1. Chain: conv2d (sealed) -> silu -> gelu(tanh) -> gelu(exact) -> tanh -> sigmoid
    //           -> softmax -> layernorm -> rmsnorm (all matched structurally via UOpMatcher!)
    //           -> linear (sealed) -> sdpa (sealed, bool mask + causal)
    let b_out = alloc_buf(DType::Float16, &[1, 2, 4, 4]);
    let b_x = alloc_buf(DType::Float16, &[1, 4, 4, 4]);
    let b_cw = alloc_buf(DType::Float16, &[8, 4, 3, 3]);
    let b_cb = alloc_buf(DType::Float16, &[8]);
    let b_lw = alloc_buf(DType::Float16, &[8, 8]);
    let b_lb = alloc_buf(DType::Float16, &[8]);
    let b_ln_w = alloc_buf(DType::Float16, &[8]);
    let b_ln_b = alloc_buf(DType::Float16, &[8]);
    let b_rn_w = alloc_buf(DType::Float16, &[8]);
    let b_mask = alloc_buf(DType::Bool, &[1, 1, 4, 4]);

    let p_x = ph(1, DType::Float16, &[1, 4, 4, 4]);
    let p_cw = ph(2, DType::Float16, &[8, 4, 3, 3]);
    let p_cb = ph(3, DType::Float16, &[8]);
    let p_lw = ph(4, DType::Float16, &[8, 8]);
    let p_lb = ph(5, DType::Float16, &[8]);
    let p_ln_w = ph(6, DType::Float16, &[8]);
    let p_ln_b = ph(7, DType::Float16, &[8]);
    let p_rn_w = ph(8, DType::Float16, &[8]);
    let p_mask = ph(9, DType::Bool, &[1, 1, 4, 4]);

    let conv = svod_ops::conv(&p_x, &p_cw, Some(&p_cb), &[1, 1], &[1, 1], &[(1, 1), (1, 1)], 1).unwrap();
    // Reshape [1, 8, 4, 4] -> [1, 16, 8] for norms/activations/linear.
    let h = Tensor::from_lazy(conv.try_reshape(&smallvec![1.into(), 16.into(), 8.into()]).unwrap());
    let ln_w = Tensor::from_lazy(p_ln_w);
    let ln_b = Tensor::from_lazy(p_ln_b);
    let rn_w = Tensor::from_lazy(p_rn_w);

    let h = h.silu().unwrap();
    let h = h.gelu().unwrap();
    let h = h.gelu_exact().unwrap();
    let h = h.tanh().unwrap();
    let h = h.sigmoid().unwrap();
    let h = h.softmax(-1).unwrap();
    let h = h.layernorm_with().axis(-1).eps(1e-5).weight(&ln_w).bias(&ln_b).call().unwrap();
    let h = h.rms_norm_with().axis(-1).eps(1e-5).weight(&rn_w).call().unwrap();

    let h = svod_ops::linear(&h.uop(), &p_lw, Some(&p_lb)).unwrap();
    // Reshape [1, 16, 8] -> [1, 2, 4, 16] and shrink to [1, 2, 4, 4] for SDPA (B=1, H=2, Q=4, D=4).
    let qkv = h.try_reshape(&smallvec![1.into(), 2.into(), 4.into(), 16.into()]).unwrap();
    let qkv = qkv
        .try_shrink(&[(0.into(), 1.into()), (0.into(), 2.into()), (0.into(), 4.into()), (0.into(), 4.into())])
        .unwrap();
    let sdpa_rt = svod_ops::sdpa(&qkv, &qkv, &qkv, Some(&p_mask), None, false).unwrap();
    let out = svod_ops::sdpa(&sdpa_rt, &qkv, &qkv, None, None, true).unwrap();

    let buffers = [&b_out, &b_x, &b_cw, &b_cb, &b_lw, &b_lb, &b_ln_w, &b_ln_b, &b_rn_w, &b_mask];
    let req = GraphCompileRequest {
        target: crate::ane_device(0),
        planner_id: "test",
        subgraph: &out,
        buffers: &buffers,
        input_slots: &[1, 9],
        weight_slots: &[2, 3, 4, 5, 6, 7, 8],
        output_slots: &[0],
        metadata: b"semantic_all",
        fixedvars: &Default::default(),
    };

    let emitted = emit_mil(&req).expect("MIL emission for all 10 ops must succeed");
    let mil = &emitted.mil_text;
    assert!(mil.contains("= conv(bias ="), "expected native MIL conv:\n{mil}");
    assert!(mil.contains("= silu(x ="), "expected native MIL silu:\n{mil}");
    assert!(mil.contains("TANH_APPROXIMATION"), "expected TANH_APPROXIMATION gelu:\n{mil}");
    assert!(mil.contains("EXACT"), "expected EXACT gelu:\n{mil}");
    assert!(mil.contains("= gelu(mode ="), "expected native MIL gelu:\n{mil}");
    assert!(mil.contains("= tanh(x ="), "expected native MIL tanh:\n{mil}");
    assert!(mil.contains("= sigmoid(x ="), "expected native MIL sigmoid:\n{mil}");
    assert!(mil.contains("= softmax(axis ="), "expected native MIL softmax:\n{mil}");
    assert!(mil.contains("= layer_norm(axes ="), "expected native MIL layer_norm:\n{mil}");
    assert!(
        mil.contains("rn_invm_") && mil.matches("= real_div(").count() == 1,
        "expected single-inv_m rmsnorm (exactly 1 real_div):\n{mil}"
    );
    assert!(mil.contains("= linear(bias ="), "expected native MIL linear:\n{mil}");
    assert!(mil.contains("= scaled_dot_product_attention(attn_mask ="), "expected native MIL sdpa:\n{mil}");
    assert!(mil.contains("causal_") && mil.contains("sdpa_qk_"), "expected ANE-safe causal SDPA path:\n{mil}");

    // Verify constant deduplication: `val = fp16(0.0)`, `val = fp16(-65504.0)`, and
    // `val = tensor<int32, [1]>([2])` are referenced multiple times but emitted once each!
    assert_eq!(mil.matches("val = fp16(0.0)").count(), 1, "fp16(0.0) must be deduplicated:\n{mil}");
    assert_eq!(mil.matches("val = fp16(-65504.0)").count(), 1, "fp16(-65504.0) must be deduplicated:\n{mil}");
    assert_eq!(mil.matches("val = tensor<int32, [1]>([2])").count(), 1, "i32 tensor [2] must be deduplicated:\n{mil}");
}

#[test]
fn spoofed_function_names_cannot_hijack_ane_planner_or_mil() {
    use smallvec::smallvec;
    use svod_ir::{CallInfo, SInt};

    let ane = crate::ane_device(0);
    let x = UOp::new_buffer(ane, 16, DType::Float32).try_reshape(&smallvec![2.into(), 8.into()]).unwrap();
    let w = UOp::new_buffer(ane, 32, DType::Float32).try_reshape(&smallvec![4.into(), 8.into()]).unwrap();

    // A user builds an `Op::Function` named `"svod.silu"` or `"svod.linear"` whose
    // body computes `x + 1.0` instead of `silu` / `linear`. Because ANE matches
    // strictly on sealed `svod-ops` TypeIds and structural `UOpMatcher`s (never
    // `CallInfo::name`), the planner MUST NOT claim the spoofed function.
    let formal_x = UOp::function_param(0, &smallvec![SInt::Const(2), SInt::Const(8)], DType::Float32);
    let one = UOp::const_(DType::Float32, 1.0f32.into())
        .try_reshape(&smallvec![1.into(), 1.into()])
        .unwrap()
        .try_expand(&smallvec![2.into(), 8.into()])
        .unwrap();
    let bogus_body = formal_x.try_add(&one).unwrap();

    for spoof_name in ["svod.silu", "svod.gelu", "svod.layernorm", "svod.linear", "svod.conv", "svod.sdpa"] {
        let spoofed = bogus_body
            .try_function(smallvec![Arc::clone(&x)], CallInfo { name: Some(spoof_name.into()), ..CallInfo::default() })
            .unwrap()
            .try_gettuple(0)
            .unwrap();
        assert!(
            crate::planner::as_supported_semantic_function(&spoofed).is_none(),
            "spoofed CallInfo::name={spoof_name:?} must NEVER match as a semantic function"
        );
    }

    // Even with a 2-arg `"svod.linear"` shape match, no sealed `LinearOp` marker is present.
    let formal_w = UOp::function_param(1, &smallvec![SInt::Const(4), SInt::Const(8)], DType::Float32);
    let bogus_lin = formal_x
        .try_add(&one)
        .unwrap()
        .try_function(smallvec![x, w], CallInfo { name: Some("svod.linear".into()), ..CallInfo::default() });
    let _ = formal_w;
    let spoofed_lin = bogus_lin.unwrap().try_gettuple(0).unwrap();
    assert!(crate::planner::as_supported_semantic_function(&spoofed_lin).is_none());
}

#[test]
fn emit_mil_matches_raw_decomposed_onnx_style_algebraic_ops() {
    use smallvec::smallvec;
    use svod_ir::{ConstValue, ReduceOp};

    let b_out = alloc_buf(DType::Float16, &[1, 4, 8]);
    let b_x = alloc_buf(DType::Float16, &[1, 4, 8]);
    let b_w = alloc_buf(DType::Float16, &[8]);
    let b_b = alloc_buf(DType::Float16, &[8]);

    let p_x = ph(1, DType::Float16, &[1, 4, 8]);
    let p_w = ph(2, DType::Float16, &[8]);
    let p_b = ph(3, DType::Float16, &[8]);

    let shape = smallvec![1.into(), 4.into(), 8.into()];
    let kd = smallvec![1.into(), 4.into(), 1.into()];
    let bcast_c = |v: f64| {
        UOp::const_(DType::Float32, ConstValue::Float(v))
            .try_reshape(&smallvec![1.into(), 1.into(), 1.into()])
            .unwrap()
            .try_expand(&shape)
            .unwrap()
    };

    // 1. Decomposed ONNX-style exact GELU: `(0.5 * (1 + erf(x * (1/sqrt(2))))) * x`
    let x32 = p_x.cast(DType::Float32);
    let erf = x32.try_mul(&bcast_c(std::f64::consts::FRAC_1_SQRT_2)).unwrap().erf().unwrap();
    let gelu = bcast_c(0.5).try_mul(&bcast_c(1.0).try_add(&erf).unwrap()).unwrap().try_mul(&x32).unwrap();

    // 2. Decomposed pre-opset-17 ONNX LayerNorm: `(x - mean) / sqrt(mean((x-mean)*(x-mean)) + 1e-5) * w + b`
    let mean = gelu
        .try_reduce_axis(ReduceOp::Add, vec![2])
        .unwrap()
        .try_reshape(&kd)
        .unwrap()
        .try_div(
            &UOp::const_(DType::Float32, ConstValue::Float(8.0))
                .try_reshape(&smallvec![1.into(), 1.into(), 1.into()])
                .unwrap()
                .try_expand(&kd)
                .unwrap(),
        )
        .unwrap()
        .try_expand(&shape)
        .unwrap();
    let centered = gelu.try_sub(&mean).unwrap();
    let var = centered
        .try_mul(&centered)
        .unwrap()
        .try_reduce_axis(ReduceOp::Add, vec![2])
        .unwrap()
        .try_reshape(&kd)
        .unwrap()
        .try_mul(
            &UOp::const_(DType::Float32, ConstValue::Float(1.0 / 8.0))
                .try_reshape(&smallvec![1.into(), 1.into(), 1.into()])
                .unwrap()
                .try_expand(&kd)
                .unwrap(),
        )
        .unwrap();
    let std = var
        .try_add(
            &UOp::const_(DType::Float32, ConstValue::Float(1e-5))
                .try_reshape(&smallvec![1.into(), 1.into(), 1.into()])
                .unwrap()
                .try_expand(&kd)
                .unwrap(),
        )
        .unwrap()
        .try_sqrt()
        .unwrap()
        .try_expand(&shape)
        .unwrap();
    let normed = centered.try_div(&std).unwrap();
    let w32 = p_w
        .cast(DType::Float32)
        .try_reshape(&smallvec![1.into(), 1.into(), 8.into()])
        .unwrap()
        .try_expand(&shape)
        .unwrap();
    let b32 = p_b
        .cast(DType::Float32)
        .try_reshape(&smallvec![1.into(), 1.into(), 8.into()])
        .unwrap()
        .try_expand(&shape)
        .unwrap();
    let out = normed.try_mul(&w32).unwrap().try_add(&b32).unwrap().cast(DType::Float16);

    let buffers = [&b_out, &b_x, &b_w, &b_b];
    let req = GraphCompileRequest {
        target: crate::ane_device(0),
        planner_id: "test",
        subgraph: &out,
        buffers: &buffers,
        input_slots: &[1],
        weight_slots: &[2, 3],
        output_slots: &[0],
        metadata: b"onnx_decomposed",
        fixedvars: &Default::default(),
    };
    let emitted = emit_mil(&req).expect("decomposed ONNX GELU + LayerNorm must emit cleanly");
    assert!(emitted.mil_text.contains("= gelu(mode ="), "expected native MIL gelu:\n{}", emitted.mil_text);
    assert!(emitted.mil_text.contains("= layer_norm(axes ="), "expected native MIL layer_norm:\n{}", emitted.mil_text);
}

#[test]
fn ane_planner_weight_classification_structural_and_immutable() {
    use std::collections::HashSet;

    use smallvec::smallvec;

    let ane = crate::ane_device(0);
    let extract_opaque_info = |rewritten: &Arc<UOp>| -> svod_ir::OpaqueGraphInfo {
        rewritten
            .toposort_call_aware(false)
            .into_iter()
            .find_map(|n| match n.op() {
                Op::Call(ops::Call { body, .. }) => match body.op() {
                    Op::OpaqueGraph(ops::OpaqueGraph { info, .. }) => Some((**info).clone()),
                    _ => None,
                },
                _ => None,
            })
            .expect("expected claimed Op::OpaqueGraph")
    };

    // 1. Plain 2-input dynamic elementwise `a + b` must NOT bake `b`.
    {
        let metrics = AneMetrics::new();
        let planner = AneGraphPlanner::new(AnePlannerConfig::default(), metrics);
        let a = UOp::new_buffer(ane, 16, DType::Float32).try_reshape(&smallvec![4.into(), 4.into()]).unwrap();
        let b = UOp::new_buffer(ane, 16, DType::Float32).try_reshape(&smallvec![4.into(), 4.into()]).unwrap();
        let sink = UOp::sink(vec![a.try_add(&b).unwrap().contiguous()]);
        let ctx = GraphPlanContext::new(ane, DeviceSpec::cpu(), vec![ane]);
        let info = extract_opaque_info(&planner.plan(sink, &ctx).unwrap());
        assert_eq!(info.input_slots.len(), 2, "dynamic a + b must keep both inputs dynamic");
        assert!(info.weight_slots.is_empty(), "dynamic a + b must NOT bake b");
    }

    // 2. Marking `b` immutable via `GraphPlanContext::with_immutable_uop_ids` MUST bake `b`.
    {
        let metrics = AneMetrics::new();
        let planner = AneGraphPlanner::new(AnePlannerConfig::default(), metrics);
        let a_buf = UOp::new_buffer(ane, 16, DType::Float32);
        let b_buf = UOp::new_buffer(ane, 16, DType::Float32);
        let a = a_buf.try_reshape(&smallvec![4.into(), 4.into()]).unwrap();
        let b = b_buf.try_reshape(&smallvec![4.into(), 4.into()]).unwrap();
        let sink = UOp::sink(vec![a.try_add(&b).unwrap().contiguous()]);
        let ctx =
            GraphPlanContext::new(ane, DeviceSpec::cpu(), vec![ane]).with_immutable_uop_ids(HashSet::from([b_buf.id]));
        let info = extract_opaque_info(&planner.plan(sink, &ctx).unwrap());
        assert_eq!(info.input_slots.len(), 1, "only mutable a should stay a runtime input");
        assert_eq!(info.weight_slots.len(), 1, "immutable b must be baked as weight");
    }

    // 3. Sealed `svod_ops::linear(x, w, bias)` must structurally bake `w` and `bias`.
    {
        let metrics = AneMetrics::new();
        let planner = AneGraphPlanner::new(AnePlannerConfig::default(), metrics);
        let x = UOp::new_buffer(ane, 16, DType::Float32).try_reshape(&smallvec![2.into(), 8.into()]).unwrap();
        let w = UOp::new_buffer(ane, 32, DType::Float32).try_reshape(&smallvec![4.into(), 8.into()]).unwrap();
        let bias = UOp::new_buffer(ane, 4, DType::Float32).try_reshape(&smallvec![4.into()]).unwrap();
        let lin = svod_ops::linear(&x, &w, Some(&bias)).unwrap();
        let sink = UOp::sink(vec![lin.contiguous()]);
        let ctx = GraphPlanContext::new(ane, DeviceSpec::cpu(), vec![ane]);
        let info = extract_opaque_info(&planner.plan(sink, &ctx).unwrap());
        assert_eq!(info.input_slots.len(), 1, "svod_ops::linear input x must stay dynamic");
        assert_eq!(info.weight_slots.len(), 2, "svod_ops::linear weight & bias must be baked");
    }

    // 4. Sealed `svod_ops::conv(x, w, bias)` with its real rank-8 im2col fallback body
    //    must claim directly without entering the fallback body and bake `w` and `bias`.
    {
        let metrics = AneMetrics::new();
        let planner = AneGraphPlanner::new(AnePlannerConfig::default(), metrics);
        let x = UOp::new_buffer(ane, 3 * 8 * 8, DType::Float32)
            .try_reshape(&smallvec![1.into(), 3.into(), 8.into(), 8.into()])
            .unwrap();
        let w = UOp::new_buffer(ane, 4 * 3 * 3 * 3, DType::Float32)
            .try_reshape(&smallvec![4.into(), 3.into(), 3.into(), 3.into()])
            .unwrap();
        let bias = UOp::new_buffer(ane, 4, DType::Float32).try_reshape(&smallvec![4.into()]).unwrap();
        let conv = svod_ops::conv(&x, &w, Some(&bias), &[1, 1], &[1, 1], &[(1, 1), (1, 1)], 1).unwrap();
        let sink = UOp::sink(vec![conv.contiguous()]);
        let ctx = GraphPlanContext::new(ane, DeviceSpec::cpu(), vec![ane]);
        let info = extract_opaque_info(&planner.plan(sink, &ctx).unwrap());
        assert_eq!(info.input_slots.len(), 1, "svod_ops::conv input x must stay dynamic");
        assert_eq!(info.weight_slots.len(), 2, "svod_ops::conv weight & bias must be baked");
    }

    // 5. Large flat 1D buffers (`numel > 65_536`, e.g. a `[512, 256]` weight = 131_072 elems)
    //    reshaped to valid ND dims (`<= 65_536`) must still be claimed by `AneGraphPlanner`.
    {
        let metrics = AneMetrics::new();
        let planner = AneGraphPlanner::new(AnePlannerConfig::default(), metrics);
        let x = UOp::new_buffer(ane, 4 * 256 * 256, DType::Float16)
            .try_reshape(&smallvec![4.into(), 256.into(), 256.into()])
            .unwrap();
        let w =
            UOp::new_buffer(ane, 512 * 256, DType::Float16).try_reshape(&smallvec![512.into(), 256.into()]).unwrap();
        let lin = svod_ops::linear(&x, &w, None).unwrap();
        let sink = UOp::sink(vec![lin.contiguous()]);
        let ctx = GraphPlanContext::new(ane, DeviceSpec::cpu(), vec![ane]);
        let info = extract_opaque_info(&planner.plan(sink, &ctx).unwrap());
        assert_eq!(info.input_slots.len(), 1, "large activation (>65536 elems) must stay dynamic");
        assert_eq!(info.weight_slots.len(), 1, "large weight (>65536 elems) must be baked");
    }

    // 6. A slot used as a `svod_ops::linear` weight AND ALSO consumed as a dynamic
    //    activation (`w + z`) in the same subgraph must NOT be baked unless
    //    explicitly marked immutable.
    {
        let metrics = AneMetrics::new();
        let planner = AneGraphPlanner::new(AnePlannerConfig::default(), metrics);
        let x = UOp::new_buffer(ane, 16, DType::Float32).try_reshape(&smallvec![4.into(), 4.into()]).unwrap();
        let w = UOp::new_buffer(ane, 16, DType::Float32).try_reshape(&smallvec![4.into(), 4.into()]).unwrap();
        let lin = svod_ops::linear(&x, &w, None).unwrap();
        let out = lin.try_add(&w).unwrap();
        let sink = UOp::sink(vec![out.contiguous()]);
        let ctx = GraphPlanContext::new(ane, DeviceSpec::cpu(), vec![ane]);
        let info = extract_opaque_info(&planner.plan(sink, &ctx).unwrap());
        assert_eq!(info.input_slots.len(), 2, "dual-use weight/activation w must stay dynamic");
        assert!(info.weight_slots.is_empty(), "dual-use weight/activation w must NOT be baked");
    }

    // 7. Raw primitive `layernorm_with(weight, bias)` (no `Op::Function` wrapper)
    //    must still structurally bake `weight` and `bias` via `UOpMatcher`.
    {
        use svod_tensor::Tensor;
        let metrics = AneMetrics::new();
        let planner = AneGraphPlanner::new(AnePlannerConfig::default(), metrics);
        let x = UOp::new_buffer(ane, 32, DType::Float16).try_reshape(&smallvec![1.into(), 4.into(), 8.into()]).unwrap();
        let w = UOp::new_buffer(ane, 8, DType::Float16).try_reshape(&smallvec![8.into()]).unwrap();
        let b = UOp::new_buffer(ane, 8, DType::Float16).try_reshape(&smallvec![8.into()]).unwrap();
        let ln = Tensor::from_lazy(x)
            .layernorm_with()
            .axis(-1)
            .eps(1e-5)
            .weight(&Tensor::from_lazy(w))
            .bias(&Tensor::from_lazy(b))
            .call()
            .unwrap();
        let sink = UOp::sink(vec![ln.uop().contiguous()]);
        let ctx = GraphPlanContext::new(ane, DeviceSpec::cpu(), vec![ane]);
        let info = extract_opaque_info(&planner.plan(sink, &ctx).unwrap());
        assert_eq!(info.input_slots.len(), 1, "raw layernorm input x must stay dynamic");
        assert_eq!(info.weight_slots.len(), 2, "raw layernorm weight & bias must be baked");
    }
}

#[test]
fn emit_mil_folds_sliced_baked_weights_and_falls_back_for_dynamic_linear_weight() {
    use smallvec::smallvec;

    let b_out = alloc_buf(DType::Float16, &[2, 4, 8]);
    let b_x = alloc_buf(DType::Float16, &[2, 4, 8]);
    let b_w4d = alloc_buf(DType::Float16, &[8, 8, 1, 3]);
    let b_wdyn = alloc_buf(DType::Float16, &[8, 8]);

    let p_x = ph(1, DType::Float16, &[2, 4, 8]);
    let p_w4d = ph(2, DType::Float16, &[8, 8, 1, 3]);
    let p_wdyn = ph(3, DType::Float16, &[8, 8]);

    // 1. Nested `Shrink` -> `Reshape([8, 8])` of a baked 4D conv kernel fed into `svod_ops::linear`
    //    must fold at compile time into a `BLOBFILE` `const` so native MIL `linear` is valid.
    let w_slice = p_w4d
        .try_shrink(&[(0.into(), 8.into()), (0.into(), 8.into()), (0.into(), 1.into()), (1.into(), 2.into())])
        .unwrap()
        .try_reshape(&smallvec![8.into(), 8.into()])
        .unwrap();
    let lin_const = svod_ops::linear(&p_x, &w_slice, None).unwrap();

    // 2. Runtime (non-baked) weight in `svod_ops::linear` must fall back to `matmul(transpose_y = true)`
    //    instead of emitting invalid non-const `linear(weight = ...)`.
    let lin_dyn = svod_ops::linear(&lin_const, &p_wdyn, None).unwrap();

    let buffers = [&b_out, &b_x, &b_w4d, &b_wdyn];
    let req = GraphCompileRequest {
        target: crate::ane_device(0),
        planner_id: "test",
        subgraph: &lin_dyn,
        buffers: &buffers,
        input_slots: &[1, 3],
        weight_slots: &[2],
        output_slots: &[0],
        metadata: b"sliced_and_dyn_linear",
        fixedvars: &Default::default(),
    };

    let emitted = emit_mil(&req).expect("MIL emission must succeed");
    let mil = &emitted.mil_text;
    assert!(mil.contains("= linear(weight = wf_"), "sliced baked weight must fold to BLOBFILE const:\n{mil}");
    assert!(!mil.contains("slice_by_index"), "baked weight slice must be folded at compile time:\n{mil}");
    assert!(
        mil.contains("= matmul(transpose_x = ") && mil.contains("transpose_y = "),
        "dynamic linear weight must fall back to matmul:\n{mil}"
    );
}

#[test]
fn emit_mil_decomposes_round_trunc_and_bool_or_without_unsupported_ops() {
    use smallvec::smallvec;
    use svod_ir::{BinaryOp, TernaryOp, UnaryOp};

    let b_out = alloc_buf(DType::Float32, &[4]);
    let b_x = alloc_buf(DType::Float32, &[4]);
    let b_y = alloc_buf(DType::Float32, &[4]);
    let p_x = ph(1, DType::Float32, &[4]);
    let p_y = ph(2, DType::Float32, &[4]);

    let r = UOp::new(Op::Unary(UnaryOp::Round, p_x), DType::Float32);
    let t = UOp::new(Op::Unary(UnaryOp::Trunc, p_y), DType::Float32);
    let z = UOp::const_(DType::Float32, 0.0f32.into()).try_reshape(&smallvec![1.into()]).unwrap();
    let c1 = UOp::new(Op::Binary(BinaryOp::Gt, r.clone(), z.clone()), DType::Bool);
    let c2 = UOp::new(Op::Binary(BinaryOp::Lt, t.clone(), z), DType::Bool);
    let cond = UOp::new(Op::Binary(BinaryOp::Or, c1, c2), DType::Bool);
    let out = UOp::new(Op::Ternary(TernaryOp::Where, cond, r, t), DType::Float32);

    let buffers = [&b_out, &b_x, &b_y];
    let req = GraphCompileRequest {
        target: crate::ane_device(0),
        planner_id: "test",
        subgraph: &out,
        buffers: &buffers,
        input_slots: &[1, 2],
        weight_slots: &[],
        output_slots: &[0],
        metadata: b"round_trunc_or",
        fixedvars: &Default::default(),
    };
    let emitted = emit_mil(&req).expect("MIL emission must succeed");
    let mil = &emitted.mil_text;
    assert!(!mil.contains("logical_or("), "ANE does not support ios18.logical_or:\n{mil}");
    assert!(!mil.contains("= trunc("), "CoreML MIL has no trunc op:\n{mil}");
    assert!(!mil.contains("= round("), "round must decompose to half-to-even:\n{mil}");
    assert!(mil.contains("= floor(") && mil.contains("= ceil(") && mil.contains("= select("), "{mil}");
}
