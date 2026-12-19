use svod_dtype::DType;
use test_case::test_case;

use crate::{SInt, UOp, sint_max, sint_min, sint_prod};

fn var(name: &str) -> SInt {
    SInt::from(UOp::define_var(name.to_string(), 0, 1000))
}

#[test]
fn test_sint_const() {
    let s = SInt::from(42);
    assert!(s.is_const());
    assert!(!s.is_symbolic());
    assert_eq!(s.as_const(), Some(42));
}

#[test]
fn test_sint_vmax_returns_concrete_for_positive_symbolic() {
    let var = UOp::define_var("n".to_string(), 1, 8);
    let s = SInt::from(var);
    assert!(s.is_symbolic());
    assert_eq!(s.vmax(), Some(8));
}

#[test]
fn test_sint_vmax_returns_zero_for_zero_bound() {
    // A symbolic var bound at exactly 0 must return Some(0), not the previous
    // Some(1) fallback that masked degenerate ranges as positive bounds.
    let var = UOp::define_var("z".to_string(), 0, 0);
    let s = SInt::from(var);
    if s.is_symbolic() {
        assert_eq!(s.vmax(), Some(0));
    } else {
        // If SInt::from collapsed it to Const(0), that path also yields Some(0).
        assert_eq!(s.vmax(), Some(0));
    }
}

#[test]
fn test_sint_symbolic() {
    let uop = UOp::index_const(10);
    let s = SInt::from(uop);
    assert!(s.is_const()); // Should simplify to const
    assert_eq!(s.as_const(), Some(10));
}

#[test]
fn test_sint_prod_concrete() {
    let dims = vec![SInt::from(2), SInt::from(3), SInt::from(4)];
    let result = sint_prod(&dims);
    assert_eq!(result.as_const(), Some(24));
}

#[test]
fn test_sint_max_concrete() {
    let vals = vec![SInt::from(10), SInt::from(20), SInt::from(15)];
    let result = sint_max(&vals);
    assert_eq!(result.as_const(), Some(20));
}

#[test]
fn test_sint_min_concrete() {
    let vals = vec![SInt::from(10), SInt::from(20), SInt::from(15)];
    let result = sint_min(&vals);
    assert_eq!(result.as_const(), Some(10));
}

#[test]
fn test_sint_to_uop() {
    let s = SInt::from(42);
    let uop = s.arithmetic_uop();
    assert_eq!(uop.dtype(), DType::WeakInt);
}

#[test]
fn test_sint_simplify() {
    let uop = UOp::index_const(100);
    let s = SInt::from(uop);
    let simplified = s.simplify();
    assert_eq!(simplified.as_const(), Some(100));
}

// =========================================================================
// std::ops arithmetic tests
// =========================================================================

#[test]
fn test_sint_add_concrete() {
    assert_eq!((SInt::from(3) + SInt::from(5)).as_const(), Some(8));
    assert_eq!((SInt::from(10) + 5usize).as_const(), Some(15));
    assert_eq!((5usize + SInt::from(10)).as_const(), Some(15));
}

#[test]
fn test_sint_sub_concrete() {
    assert_eq!((SInt::from(10) - SInt::from(3)).as_const(), Some(7));
    assert_eq!((SInt::from(10) - 3usize).as_const(), Some(7));
}

#[test]
fn test_sint_mul_concrete() {
    assert_eq!((SInt::from(4) * SInt::from(5)).as_const(), Some(20));
    assert_eq!((SInt::from(4) * 5usize).as_const(), Some(20));
    assert_eq!((5usize * SInt::from(4)).as_const(), Some(20));
}

#[test]
fn test_sint_div_concrete() {
    assert_eq!((SInt::from(20) / SInt::from(5)).as_const(), Some(4));
    assert_eq!((SInt::from(20) / 5usize).as_const(), Some(4));
}

#[test]
fn test_sint_ceildiv_concrete() {
    assert_eq!(SInt::from(10).ceildiv(&SInt::from(3)).as_const(), Some(4));
    assert_eq!(SInt::from(9).ceildiv(&SInt::from(3)).as_const(), Some(3));
    assert_eq!(SInt::from(1).ceildiv(&SInt::from(3)).as_const(), Some(1));
}

#[test]
fn test_sint_smax_concrete() {
    assert_eq!(SInt::from(3).smax(&SInt::from(7)).as_const(), Some(7));
    assert_eq!(SInt::from(7).smax(&SInt::from(3)).as_const(), Some(7));
}

#[test]
fn test_sint_smax_absorbs_nested_max() {
    let n_uop = UOp::define_var("N".to_string(), 1, 100);
    let n = SInt::from(n_uop);
    let n_plus_1 = &n + 1usize;

    let max_ab = n.smax(&n_plus_1);
    let absorbed_left = max_ab.smax(&n);
    let absorbed_right = n.smax(&max_ab);

    assert_eq!(absorbed_left, max_ab);
    assert_eq!(absorbed_right, max_ab);
}

#[test]
fn test_sint_smin_concrete() {
    assert_eq!(SInt::from(3).smin(&SInt::from(7)).as_const(), Some(3));
    assert_eq!(SInt::from(7).smin(&SInt::from(3)).as_const(), Some(3));
}

#[test]
fn test_sint_arithmetic_symbolic() {
    let var = UOp::define_var("N".to_string(), 1, 100);
    let sym = SInt::from(var);

    // Symbolic + Const → Symbolic
    let result = &sym + 5usize;
    assert!(result.is_symbolic());

    // Const + Symbolic → Symbolic
    let result = 5usize + &sym;
    assert!(result.is_symbolic());

    // Symbolic * Const → Symbolic
    let result = &sym * 3usize;
    assert!(result.is_symbolic());

    // Symbolic ceildiv Const → Symbolic
    let result = sym.ceildiv(&SInt::from(4usize));
    assert!(result.is_symbolic());
}

/// `a - b` folds to a constant when both sides carry the same varying terms.
#[test_case(|t, _| &(t + 1usize) - t, 1; "t_plus_1_minus_t")]
#[test_case(|t, _| &(1usize + t) - t, 1; "const_on_the_left")]
#[test_case(|t, _| &(t + 3usize) - &(t + 1usize), 2; "shared_var_both_sides")]
#[test_case(|t, _| &(t + 1usize) - &(t - 1usize), 2; "negated_const_in_rhs")]
#[test_case(|t, _| &(&(t * 2usize) + 1usize) - &(t * 2usize), 1; "scaled_term")]
#[test_case(|t, s| &(&(t + s) + 4usize) - &(s + t), 4; "terms_in_either_order")]
fn test_sint_sub_cancels_shared_affine_terms(build: fn(&SInt, &SInt) -> SInt, expected: usize) {
    assert_eq!(build(&var("t"), &var("s")), SInt::Const(expected));
}

#[test_case(|t, _| &(t + 4usize) - 1usize; "const_only_rhs")]
#[test_case(|t, s| &(t + 1usize) - s; "different_variables")]
#[test_case(|t, s| &(&(t + s) + 1usize) - t; "partial_overlap")]
#[test_case(|t, _| &(&(t + t) + 1usize) - t; "multiplicity_differs")]
fn test_sint_sub_keeps_unmatched_terms_symbolic(build: fn(&SInt, &SInt) -> SInt) {
    assert!(build(&var("t"), &var("s")).is_symbolic());
}

#[test]
#[should_panic(expected = "SInt subtraction underflow")]
fn test_sint_sub_symbolic_underflow_panics() {
    let t = var("t");
    let _ = &t - &(&t + 1usize);
}

#[test]
fn test_sint_ref_arithmetic() {
    // Verify ref + ref works (important for pool formulas where values are reused)
    let a = SInt::from(10);
    let b = SInt::from(3);
    assert_eq!((&a + &b).as_const(), Some(13));
    assert_eq!((&a - &b).as_const(), Some(7));
    assert_eq!((&a * &b).as_const(), Some(30));
    assert_eq!((&a / &b).as_const(), Some(3));
}

#[test]
#[should_panic(expected = "arithmetic on SInt::Infer")]
fn test_sint_add_infer_panics() {
    let _ = SInt::Infer + SInt::from(5);
}

#[test]
#[should_panic(expected = "arithmetic on SInt::Infer")]
fn test_sint_mul_infer_panics() {
    let _ = SInt::from(5) * SInt::Infer;
}

#[test]
#[should_panic(expected = "smax on SInt::Infer")]
fn test_sint_smax_infer_panics() {
    let _ = SInt::Infer.smax(&SInt::from(5));
}

#[test]
#[should_panic(expected = "smin on SInt::Infer")]
fn test_sint_smin_infer_panics() {
    let _ = SInt::Infer.smin(&SInt::from(5));
}

#[test]
fn test_sint_display() {
    assert_eq!(format!("{}", SInt::from(42)), "42");
    assert_eq!(format!("{}", SInt::Infer), "-1");
    let var = UOp::define_var("N".to_string(), 1, 100);
    assert_eq!(format!("{}", SInt::from(var)), "<symbolic>");
}

#[test]
fn test_sint_pool_formula_concrete() {
    // Verify the pool formula works with concrete values:
    // i=8, k=2, s=2, d=1
    // o = ceildiv(i - d*(k-1), s) = ceildiv(8 - 1*1, 2) = ceildiv(7, 2) = 4
    // f = max(1, ceildiv(o*s - d, i)) = max(1, ceildiv(4*2 - 1, 8)) = max(1, ceildiv(7, 8)) = 1
    let i = SInt::from(8usize);
    let k = 2usize;
    let s = 2usize;
    let d = 1usize;

    let o = (&i - d * (k - 1)).ceildiv(&SInt::from(s));
    assert_eq!(o.as_const(), Some(4));

    let f = SInt::from(1usize).smax(&(&o * s - d).ceildiv(&i));
    assert_eq!(f.as_const(), Some(1));

    // repeat_count = ceildiv(k * (i*f + d), i) = ceildiv(2 * (8*1 + 1), 8) = ceildiv(18, 8) = 3
    let rep = (k * (&i * &f + d)).ceildiv(&i);
    assert_eq!(rep.as_const(), Some(3));
}

#[test]
fn test_sint_add_cancels_complement_to_const() {
    let dim = SInt::from(UOp::define_var("l".to_string(), 1, 64));
    let max_n = 64usize;
    let pad = SInt::Const(max_n) - &dim;
    assert_eq!(&dim + &pad, SInt::Const(max_n));
    assert_eq!(&pad + &dim, SInt::Const(max_n));
}

#[test]
fn test_sint_add_does_not_cancel_narrowing_or_sign_changing_cast() {
    let v_i64 = UOp::variable("x".to_string(), 0, 1000, DType::Int64);
    let narrowed = v_i64.cast(DType::Int32);
    let neg_narrowed = narrowed.neg();
    let sum_narrow = SInt::from(v_i64.clone()) + SInt::from(neg_narrowed.cast(DType::Int64));
    assert!(sum_narrow.is_symbolic(), "i64 -> i32 narrowing cast must not cancel");

    let v_u32 = UOp::variable("u".to_string(), 0, 1000, DType::UInt32);
    let sign_changed = v_u32.cast(DType::Int32);
    let neg_sign_changed = sign_changed.neg();
    let sum_sign = SInt::from(v_u32) + SInt::from(neg_sign_changed.cast(DType::UInt32));
    assert!(sum_sign.is_symbolic(), "u32 -> i32 sign-changing cast must not cancel");
}

#[test]
fn test_sint_add_overflow_and_exceeding_usize_max_stay_symbolic() {
    let x = UOp::variable("x".to_string(), 0, 10, DType::Int64);
    let big = UOp::const_(DType::Int64, crate::ConstValue::Int(i64::MAX));
    let big_u = UOp::const_(DType::UInt64, crate::ConstValue::UInt(u64::MAX));

    // (x + u64::MAX) + (u64::MAX - x) = 2 * u64::MAX > usize::MAX on 64-bit platforms.
    let lhs = SInt::from(x.clone().try_add(&big_u).unwrap());
    let rhs = SInt::from(big_u.clone().try_sub(&x).unwrap());
    let sum = lhs + rhs;
    assert!(sum.is_symbolic(), "sum exceeding usize::MAX must stay symbolic rather than truncate");

    // Deeply nested additions of i64::MAX must not panic in checked i128 arithmetic.
    let mut huge = big.clone();
    for _ in 0..8 {
        huge = huge.try_mul(&big).unwrap();
    }
    let lhs_ovf = SInt::from(huge.try_add(&x).unwrap());
    let rhs_ovf = SInt::from(x.neg());
    let res = lhs_ovf + rhs_ovf;
    assert!(res.is_symbolic(), "overflowing constant leaf must fall back to symbolic");
}

#[test]
fn test_sint_sub_const_from_add_preserves_identity_and_folds() {
    let t_q = SInt::from(UOp::define_var("t_q".to_string(), 1, 200));
    let scaled = 4usize * &t_q;
    let shifted_left = 12usize + &scaled;
    let shifted_right = &scaled + 12usize;

    assert_eq!(&shifted_left - 12usize, scaled);
    assert_eq!(&shifted_right - 12usize, scaled);
    assert_eq!(&shifted_left - 5usize, &scaled + 7usize);
    assert_eq!(&shifted_right - 5usize, &scaled + 7usize);
    assert_eq!((&shifted_left - 12usize).vmax(), Some(800));
}

#[test]
fn test_sint_mul_folds_nested_const_factors() {
    let t_q = SInt::from(UOp::define_var("t_q".to_string(), 1, 200));
    let a = 2usize * &(4usize * &t_q);
    let b = (&t_q * 4usize) * 2usize;
    let c = 8usize * &t_q;

    assert_eq!(a.vmax(), Some(1600));
    assert_eq!(b.vmax(), Some(1600));
    assert_eq!(c.vmax(), Some(1600));

    for expr in [&a, &b] {
        let u = expr.as_symbolic().expect("expected symbolic");
        let crate::Op::Binary(crate::BinaryOp::Mul, lhs, rhs) = u.op() else {
            panic!("expected single Mul node, got {:?}", u.op());
        };
        let one_const = matches!(lhs.op(), crate::Op::Const(..)) || matches!(rhs.op(), crate::Op::Const(..));
        let one_var = matches!(lhs.op(), crate::Op::DefineVar(..) | crate::Op::Param(..))
            || matches!(rhs.op(), crate::Op::DefineVar(..) | crate::Op::Param(..));
        assert!(one_const && one_var, "expected flat Mul(const, var), got ({:?}, {:?})", lhs.op(), rhs.op());
    }
}
