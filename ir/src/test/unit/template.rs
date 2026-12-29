//! Unit tests for structural `UOp` template matching (`TemplateBuilder` / `UOpMatcher`).

use std::sync::Arc;

use smallvec::smallvec;
use svod_dtype::DType;

use crate::{ConstValue, ReduceOp, SInt, TemplateBuilder, UOp, UOpMatcher};

fn silu_matcher() -> UOpMatcher {
    let mut b = TemplateBuilder::new();
    let x = b.input("x");
    let neg_log2_e = b.const_f64(-std::f64::consts::LOG2_E, 1e-3);
    let one = UOp::const_(DType::Float32, ConstValue::Float(1.0));
    let sig = UOp::try_reciprocal(&one.try_add(&x.try_mul(&neg_log2_e).unwrap().try_exp2().unwrap()).unwrap()).unwrap();
    let root = x.try_mul(&sig).unwrap();
    b.compile(root)
}

fn make_silu(x: &Arc<UOp>, y_in_sig: &Arc<UOp>, reverse_mul: bool) -> Arc<UOp> {
    let x32 = if x.dtype() != DType::Float32 { x.cast(DType::Float32) } else { Arc::clone(x) };
    let y32 = if y_in_sig.dtype() != DType::Float32 { y_in_sig.cast(DType::Float32) } else { Arc::clone(y_in_sig) };
    let scale = UOp::const_(DType::Float32, ConstValue::Float(-1.0 / std::f64::consts::LN_2));
    let one = UOp::const_(DType::Float32, ConstValue::Float(1.0));
    let exp2 = y32.try_mul(&scale).unwrap().try_exp2().unwrap();
    let sig = UOp::try_reciprocal(&one.try_add(&exp2).unwrap()).unwrap();
    let mul = if reverse_mul { sig.try_mul(&x32).unwrap() } else { x32.try_mul(&sig).unwrap() };
    if x.dtype() != DType::Float32 { mul.cast(x.dtype()) } else { mul }
}

#[test]
fn silu_template_matches_commuted_and_fp16_cast_graphs() {
    let m = silu_matcher();
    let x_f32 = UOp::param(0, 8, DType::Float32, None).try_reshape(&smallvec![SInt::Const(2), SInt::Const(4)]).unwrap();
    let x_f16 = UOp::param(1, 8, DType::Float16, None).try_reshape(&smallvec![SInt::Const(2), SInt::Const(4)]).unwrap();

    for (x, reverse) in [(&x_f32, false), (&x_f32, true), (&x_f16, false), (&x_f16, true)] {
        let g = make_silu(x, x, reverse);
        let hit = m.match_uop(&g).expect("silu graph must match");
        assert!(Arc::ptr_eq(hit.input("x").unwrap(), x));
    }
}

#[test]
fn silu_template_rejects_unshared_inputs_and_wrong_ops() {
    let m = silu_matcher();
    let a = UOp::param(0, 8, DType::Float32, None);
    let b = UOp::param(1, 8, DType::Float32, None);

    // `a * sigmoid(b)` must NOT match `silu(x)` because `a != b`.
    let mismatch = make_silu(&a, &b, false);
    assert!(m.match_uop(&mismatch).is_none());

    // `a + 1.0` must fail fast.
    let spoof = a.try_add(&UOp::const_(DType::Float32, ConstValue::Float(1.0))).unwrap();
    assert!(m.match_uop(&spoof).is_none());
}

#[test]
fn template_captures_constants_and_shared_reduce_axes() {
    let mut b = TemplateBuilder::new();
    let x = b.input("x");
    let log2_e = b.const_f64(std::f64::consts::LOG2_E, 1e-3);
    let max_x = b.reduce_axis(&x, ReduceOp::Max, "axis");
    let shifted = x.try_sub(&max_x).unwrap();
    let exp_nat = shifted.try_exp().unwrap();
    let exp_2 = shifted.try_mul(&log2_e).unwrap().try_exp2().unwrap();
    let exp_shifted = b.any_of(&[exp_nat, exp_2]);
    let sum_exp = b.reduce_axis(&exp_shifted, ReduceOp::Add, "axis");
    let root = exp_shifted.try_div(&sum_exp).unwrap();
    let matcher = b.compile(root);

    let shape = smallvec![SInt::Const(2), SInt::Const(4)];
    let x_uop = UOp::param(0, 8, DType::Float32, None).try_reshape(&shape).unwrap();
    let keepdim = smallvec![SInt::Const(2), SInt::Const(1)];

    // Matching axes (both reduce axis 1):
    let max_1 = x_uop
        .try_permute(vec![1, 0])
        .unwrap()
        .reduce_with_num_axes(smallvec![], ReduceOp::Max, 1)
        .try_reshape(&keepdim)
        .unwrap()
        .try_expand(&shape)
        .unwrap();
    let shifted_1 = x_uop.try_sub(&max_1).unwrap();
    let exp_1 = shifted_1.try_exp().unwrap();
    let sum_1 = exp_1
        .try_permute(vec![1, 0])
        .unwrap()
        .reduce_with_num_axes(smallvec![], ReduceOp::Add, 1)
        .try_reshape(&keepdim)
        .unwrap()
        .try_expand(&shape)
        .unwrap();
    let sm = exp_1.try_div(&sum_1).unwrap();

    let hit = matcher.match_uop(&sm).expect("softmax must match");
    assert!(Arc::ptr_eq(hit.input("x").unwrap(), &x_uop));
    assert_eq!(hit.axes("axis"), Some(&[1usize][..]));

    // Mismatched axes (max over axis 1, sum over axis 0) must NOT match!
    let sum_0 = exp_1
        .reduce_with_num_axes(smallvec![], ReduceOp::Add, 1)
        .try_reshape(&smallvec![SInt::Const(1), SInt::Const(4)])
        .unwrap()
        .try_expand(&shape)
        .unwrap();
    let bad_sm = exp_1.try_div(&sum_0).unwrap();
    assert!(matcher.match_uop(&bad_sm).is_none());
}
