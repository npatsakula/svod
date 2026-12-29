//! Property tests for `SInt` arithmetic folding, capacity-stride reshapes, and origin stripping.

use std::collections::HashMap;
use std::sync::Arc;

use proptest::prelude::*;
use smallvec::smallvec;
use svod_dtype::{DType, DeviceSpec, ScalarDType};

use crate::origin::OriginId;
use crate::types::{BinaryOp, ConstValue, UnaryOp};
use crate::uop::eval::eval_binary_op_typed;
use crate::{Op, ProgramInfo, SInt, UOp, ops};

// ============================================================================
// Evaluation oracle helpers
// ============================================================================

fn int_dtypes() -> impl Strategy<Value = DType> {
    prop_oneof![
        Just(DType::Int8),
        Just(DType::Int16),
        Just(DType::Int32),
        Just(DType::Int64),
        Just(DType::UInt8),
        Just(DType::UInt16),
        Just(DType::UInt32),
    ]
}

fn widening_target(src: &DType) -> Option<DType> {
    match src.scalar()? {
        ScalarDType::Int8 => Some(DType::Int16),
        ScalarDType::Int16 => Some(DType::Int32),
        ScalarDType::Int32 => Some(DType::Int64),
        ScalarDType::UInt8 => Some(DType::Int16),
        ScalarDType::UInt16 => Some(DType::Int32),
        ScalarDType::UInt32 => Some(DType::Int64),
        _ => None,
    }
}

fn dtype_bounds(dtype: &DType) -> (i64, i64) {
    match dtype.scalar().expect("scalar int dtype") {
        ScalarDType::Int8 => (i8::MIN as i64, i8::MAX as i64),
        ScalarDType::Int16 => (i16::MIN as i64, i16::MAX as i64),
        ScalarDType::Int32 => (i32::MIN as i64, i32::MAX as i64),
        ScalarDType::Int64 => (-10_000, 10_000),
        ScalarDType::UInt8 => (0, u8::MAX as i64),
        ScalarDType::UInt16 => (0, u16::MAX as i64),
        ScalarDType::UInt32 => (0, 10_000),
        other => panic!("unexpected dtype: {other:?}"),
    }
}

fn const_to_i128(cv: ConstValue) -> i128 {
    match cv {
        ConstValue::Int(v) => v as i128,
        ConstValue::UInt(v) => v as i128,
        other => panic!("expected integer ConstValue, got {other:?}"),
    }
}

fn const_for_dtype(dtype: &DType, val: i64) -> ConstValue {
    ConstValue::Int(val).cast(dtype).expect("valid int cast")
}

fn eval_uop(u: &Arc<UOp>, env: &HashMap<u64, ConstValue>) -> Option<ConstValue> {
    match u.op() {
        Op::Const(c) => Some(c.0),
        Op::DefineVar(..) => env.get(&u.id).copied(),
        Op::Cast(ops::Cast { src, .. }) => eval_uop(src, env)?.cast(&u.dtype()),
        Op::Unary(UnaryOp::Neg, src) => {
            let v = eval_uop(src, env)?;
            let scalar = u.dtype().scalar().expect("scalar dtype");
            let zero = ConstValue::Int(0).cast(&u.dtype()).expect("zero");
            eval_binary_op_typed(BinaryOp::Sub, zero, v, scalar)
        }
        Op::Binary(op, lhs, rhs) => {
            let l = eval_uop(lhs, env)?;
            let r = eval_uop(rhs, env)?;
            let scalar = u.dtype().scalar().expect("scalar dtype");
            eval_binary_op_typed(*op, l, r, scalar)
        }
        other => panic!("unsupported op in oracle evaluator: {other:?}"),
    }
}

#[derive(Debug, Clone)]
enum ExprSpec {
    Var { idx: usize },
    Const(usize),
    Add(Box<ExprSpec>, Box<ExprSpec>),
    SubConst(Box<ExprSpec>, usize),
    Mul(Box<ExprSpec>, Box<ExprSpec>),
    Widen(Box<ExprSpec>),
}

fn arb_expr(depth: u32, num_vars: usize) -> impl Strategy<Value = ExprSpec> {
    let leaf = prop_oneof![
        (0..num_vars).prop_map(|idx| ExprSpec::Var { idx }),
        prop_oneof![Just(1usize), Just(2), Just(3), Just(4), Just(5), Just(7), Just(16), Just(100), Just(200)]
            .prop_map(ExprSpec::Const),
    ];
    leaf.prop_recursive(depth, 16, 2, |inner| {
        prop_oneof![
            (inner.clone(), inner.clone()).prop_map(|(a, b)| ExprSpec::Add(Box::new(a), Box::new(b))),
            (inner.clone(), prop_oneof![Just(0usize), Just(1), Just(2), Just(5), Just(10), Just(50), Just(200)])
                .prop_map(|(a, c)| ExprSpec::SubConst(Box::new(a), c)),
            (inner.clone(), inner.clone()).prop_map(|(a, b)| ExprSpec::Mul(Box::new(a), Box::new(b))),
            inner.prop_map(|a| ExprSpec::Widen(Box::new(a))),
        ]
    })
}

fn build_pair(spec: &ExprSpec, vars: &[Arc<UOp>]) -> (SInt, Arc<UOp>) {
    match spec {
        ExprSpec::Var { idx } => {
            let v = vars[*idx].clone();
            (SInt::from(v.clone()), v)
        }
        ExprSpec::Const(c) => (SInt::Const(*c), UOp::index_const(*c as i64)),
        ExprSpec::Add(a, b) => {
            let (sa, ua) = build_pair(a, vars);
            let (sb, ub) = build_pair(b, vars);
            let sint = &sa + &sb;
            let (pa, pb) = match (sa.as_const(), sb.as_const()) {
                (Some(ca), None) => (UOp::const_(ub.dtype(), const_for_dtype(&ub.dtype(), ca as i64)), ub),
                (None, Some(cb)) => {
                    let dt = ua.dtype();
                    (ua, UOp::const_(dt.clone(), const_for_dtype(&dt, cb as i64)))
                }
                _ => (ua, ub),
            };
            let exact = if pa.dtype() == pb.dtype() {
                pa.try_add(&pb).expect("exact add")
            } else {
                pa.try_add(&pb).expect("exact mixed add")
            };
            (sint, exact)
        }
        ExprSpec::SubConst(a, c2) => {
            let (sa, ua) = build_pair(a, vars);
            if let Some(c1) = sa.as_const() {
                if c1 < *c2 {
                    return (sa, ua);
                }
                return (SInt::Const(c1 - *c2), UOp::index_const((c1 - *c2) as i64));
            }
            let sint = &sa - *c2;
            let c_uop = UOp::const_(ua.dtype(), const_for_dtype(&ua.dtype(), *c2 as i64));
            let exact = ua.try_sub(&c_uop).expect("exact sub");
            (sint, exact)
        }
        ExprSpec::Mul(a, b) => {
            let (sa, ua) = build_pair(a, vars);
            let (sb, ub) = build_pair(b, vars);
            let sint = &sa * &sb;
            let (pa, pb) = match (sa.as_const(), sb.as_const()) {
                (Some(ca), None) => (UOp::const_(ub.dtype(), const_for_dtype(&ub.dtype(), ca as i64)), ub),
                (None, Some(cb)) => {
                    let dt = ua.dtype();
                    (ua, UOp::const_(dt.clone(), const_for_dtype(&dt, cb as i64)))
                }
                _ => (ua, ub),
            };
            let exact = pa.try_mul(&pb).expect("exact mul");
            (sint, exact)
        }
        ExprSpec::Widen(a) => {
            let (sa, ua) = build_pair(a, vars);
            if let Some(dst) = widening_target(&ua.dtype()) {
                let widened = ua.cast(dst);
                let sint = match sa {
                    SInt::Const(c) => SInt::Const(c),
                    SInt::Symbolic(u) => SInt::from(u.cast(widened.dtype())),
                    SInt::Infer => unreachable!(),
                };
                (sint, widened)
            } else {
                (sa, ua)
            }
        }
    }
}

fn dtype_bit_width(dtype: &DType) -> usize {
    dtype.scalar().map_or(0, |s| s.bytes() * 8)
}

fn capacity_offset(dims: &[usize], caps: &[usize], idx: &[usize]) -> usize {
    let mut off = 0usize;
    let mut stride = 1usize;
    for d in (0..dims.len()).rev() {
        off += idx[d] * stride;
        stride *= caps[d];
    }
    off
}

fn linear_index(dims: &[usize], idx: &[usize]) -> usize {
    let mut lin = 0usize;
    let mut stride = 1usize;
    for d in (0..dims.len()).rev() {
        lin += idx[d] * stride;
        stride *= dims[d];
    }
    lin
}

fn delinearize(dims: &[usize], mut lin: usize) -> Vec<usize> {
    let mut idx = vec![0usize; dims.len()];
    for d in (0..dims.len()).rev() {
        idx[d] = lin % dims[d];
        lin /= dims[d];
    }
    idx
}

// ============================================================================
// Property tests
// ============================================================================

proptest! {
    #![proptest_config(ProptestConfig::with_cases(500))]

    /// Eager folding in `SInt` arithmetic must preserve exact integer evaluation
    /// (including fixed-width wrapping and widening casts), must never narrow
    /// the symbolic dtype, and must stay bounded by `SInt::vmax()`.
    #[test]
    fn sint_arithmetic_matches_exact_eval_and_vmax(
        dtype in int_dtypes(),
        v0_bounds in any::<(i64, i64)>(),
        v1_bounds in any::<(i64, i64)>(),
        spec in arb_expr(3, 2),
        sample_sel in any::<[u64; 2]>(),
    ) {
        let (lo_lim, hi_lim) = dtype_bounds(&dtype);
        let span = (hi_lim - lo_lim) as u64 + 1;
        let mk_bounds = |(a, b): (i64, i64)| {
            let x = lo_lim + ((a as u64) % span) as i64;
            let y = lo_lim + ((b as u64) % span) as i64;
            if x <= y { (x, y) } else { (y, x) }
        };
        let b0 = mk_bounds(v0_bounds);
        let b1 = mk_bounds(v1_bounds);

        let v0 = UOp::var("sint_prop_v0", dtype.clone(), b0.0, b0.1);
        let v1 = UOp::var("sint_prop_v1", dtype.clone(), b1.0, b1.1);
        let vars = [v0.clone(), v1.clone()];

        let (sint, exact) = build_pair(&spec, &vars);

        if let SInt::Symbolic(ref u) = sint {
            prop_assert!(
                dtype_bit_width(&u.dtype()) >= dtype_bit_width(&exact.dtype()),
                "SInt narrowed dtype: {:?} -> {:?}", exact.dtype(), u.dtype()
            );
        }

        let pick = |bounds: (i64, i64), sel: u64| {
            let w = (bounds.1 - bounds.0) as u64 + 1;
            bounds.0 + (sel % w) as i64
        };
        let env = HashMap::from([
            (v0.id, const_for_dtype(&dtype, pick(b0, sample_sel[0]))),
            (v1.id, const_for_dtype(&dtype, pick(b1, sample_sel[1]))),
        ]);

        // Fixed-width arithmetic can be undefined at a sample (an unsigned
        // subtraction below zero, or an overflowing cast): that sample is
        // outside the oracle's domain, not a failed property.
        let Some(exact_const) = eval_uop(&exact, &env) else { return Ok(()) };
        let exact_val = const_to_i128(exact_const);
        let sint_val = match &sint {
            SInt::Const(c) => *c as i128,
            SInt::Symbolic(u) => match eval_uop(u, &env) {
                Some(v) => const_to_i128(v),
                None => return Ok(()),
            },
            SInt::Infer => unreachable!(),
        };

        prop_assert_eq!(
            sint_val,
            exact_val,
            "spec={:?}, sint={:?}, exact={:?}",
            spec,
            sint,
            exact
        );

        if let Some(vm) = sint.vmax()
            && sint_val >= 0
        {
            prop_assert!(
                sint_val <= vm as i128,
                "eval {sint_val} > vmax {vm} for sint={sint:?}"
            );
        }
    }

    /// Whenever `reshape_preserves_capacity_strides` accepts `(src, dst)`, every
    /// logical multi-index maps to the exact same capacity-strided flat offset
    /// under all in-bounds assignments of the symbolic dimensions.
    #[test]
    fn reshape_preserves_capacity_strides_offset_equivalence(
        lead in 1usize..=4,
        k0 in 1usize..=4,
        c0 in 1usize..=6,
        k1 in 1usize..=4,
        c1 in 1usize..=6,
        factor0_idx in 0usize..=2,
        factor1_idx in 0usize..=2,
        vmax0 in 1usize..=8,
        vmax1 in 1usize..=8,
        v0_raw in 1usize..=8,
        v1_raw in 1usize..=8,
        lin_seed in any::<usize>(),
    ) {
        let v0_uop = UOp::define_var("cap_v0".to_string(), 1, vmax0 as i64);
        let v1_uop = UOp::define_var("cap_v1".to_string(), 1, vmax1 as i64);
        let v0 = SInt::from(v0_uop);
        let v1 = SInt::from(v1_uop);

        let p0 = k0 * c0;
        let p1 = k1 * c1;
        let dk0 = [1usize, k0, p0][factor0_idx];
        let dc0 = p0 / dk0;
        let dk1 = [1usize, k1, p1][factor1_idx];
        let dc1 = p1 / dk1;

        let src = vec![SInt::Const(lead), k0 * &v0, SInt::Const(c0), k1 * &v1, SInt::Const(c1)];
        let dst = vec![SInt::Const(lead), dk0 * &v0, SInt::Const(dc0), dk1 * &v1, SInt::Const(dc1)];

        if !UOp::reshape_preserves_capacity_strides(&src, &dst) {
            return Ok(());
        }

        let src_caps: Vec<usize> = src.iter().map(|d| d.vmax().unwrap()).collect();
        let dst_caps: Vec<usize> = dst.iter().map(|d| d.vmax().unwrap()).collect();
        let src_cap_total: usize = src_caps.iter().product();
        let dst_cap_total: usize = dst_caps.iter().product();
        prop_assert_eq!(src_cap_total, dst_cap_total);

        let a0 = 1 + ((v0_raw - 1) % vmax0);
        let a1 = 1 + ((v1_raw - 1) % vmax1);
        let src_dims = [lead, k0 * a0, c0, k1 * a1, c1];
        let dst_dims = [lead, dk0 * a0, dc0, dk1 * a1, dc1];
        let total: usize = src_dims.iter().product();
        prop_assert_eq!(total, dst_dims.iter().product::<usize>());

        let lin = lin_seed % total;
        let src_idx = delinearize(&src_dims, lin);
        let dst_idx = delinearize(&dst_dims, lin);
        prop_assert_eq!(linear_index(&src_dims, &src_idx), linear_index(&dst_dims, &dst_idx));

        let src_off = capacity_offset(&src_dims, &src_caps, &src_idx);
        let dst_off = capacity_offset(&dst_dims, &dst_caps, &dst_idx);
        prop_assert_eq!(
            src_off,
            dst_off,
            "src_dims={:?}, dst_dims={:?}, src_caps={:?}, dst_caps={:?}, src_idx={:?}, dst_idx={:?}",
            src_dims,
            dst_dims,
            src_caps,
            dst_caps,
            src_idx,
            dst_idx
        );
    }

    /// `UOp::without_origins` is idempotent, clears origins from `ProgramInfo`
    /// (`global_size`, `local_size`, `vars`) as well as the tree, and preserves `tag`.
    #[test]
    fn without_origins_program_idempotent_and_preserves_tag(
        o_sink in 1u32..10,
        o_g in 1u32..10,
        o_l in 1u32..10,
        o_v in 1u32..10,
        o_p in 1u32..10,
        tag_val in any::<Option<usize>>(),
    ) {
        let sink = UOp::sink(vec![]).rorigin(OriginId::from_raw(o_sink));
        let g = UOp::index_const(16).rorigin(OriginId::from_raw(o_g));
        let l = UOp::index_const(4).rorigin(OriginId::from_raw(o_l));
        let v = UOp::define_var("prog_v".to_string(), 1, 8).rorigin(OriginId::from_raw(o_v));

        let info = ProgramInfo {
            global_size: [g.clone(), g.clone(), g],
            local_size: Some([l.clone(), l.clone(), l]),
            vars: vec![v],
            ..ProgramInfo::default()
        };
        let mut prog = UOp::program(sink, info, None, None, None).rorigin(OriginId::from_raw(o_p));
        if let Some(t) = tag_val {
            prog = prog.with_tag(smallvec![t]);
        }

        let stripped = prog.without_origins();
        prop_assert_eq!(&stripped.tag, &prog.tag);
        prop_assert!(stripped.toposort().iter().all(|n| n.origin().is_none()));

        let Op::Program(ops::Program { info: clean_info, .. }) = stripped.op() else {
            panic!("expected Op::Program");
        };
        prop_assert!(clean_info.global_size.iter().all(|u| u.origin().is_none()));
        if let Some(ls) = &clean_info.local_size {
            prop_assert!(ls.iter().all(|u| u.origin().is_none()));
        }
        prop_assert!(clean_info.vars.iter().all(|u| u.origin().is_none()));

        // Already-clean Program must short-circuit to the exact same Arc.
        let stripped_twice = stripped.without_origins();
        prop_assert!(Arc::ptr_eq(&stripped, &stripped_twice));
    }
}

// ============================================================================
// Targeted regression tests for soundness fixes
// ============================================================================

#[test]
fn mul_fold_does_not_narrow_across_widening_cast() {
    let x = UOp::var("mul_i8", DType::Int8, 0, 50);
    let inner = x.try_mul(&UOp::const_(DType::Int8, ConstValue::Int(4))).unwrap();
    let widened = inner.cast(DType::Int64);
    let result = 2usize * &SInt::from(widened.clone());
    let SInt::Symbolic(u) = &result else { panic!("expected symbolic") };
    assert_eq!(u.dtype(), DType::Int64);
    let env = HashMap::from([(x.id, ConstValue::Int(40))]);
    assert_eq!(const_to_i128(eval_uop(u, &env).expect("defined sample")), -192);
}

#[test]
fn mul_fold_preserves_cast_before_scale() {
    let t_q = UOp::var("t_q_cast", DType::Int32, 1, 200);
    let widened = t_q.cast(DType::Int64);
    let scaled = 4usize * &SInt::from(widened);
    assert_eq!(scaled.factor_positive_scale().map(|(k, b)| (k, b.id)), Some((4, t_q.id)));
}

#[test]
fn sub_fold_preserves_outer_cast_and_wraps_safely() {
    let x = UOp::var("sub_i8", DType::Int8, 0, 100);
    let added = x.try_add(&UOp::const_(DType::Int8, ConstValue::Int(50))).unwrap();
    let widened = added.cast(DType::Int64);
    let result = SInt::from(widened) - 50usize;
    let SInt::Symbolic(u) = &result else { panic!("expected symbolic") };
    assert_eq!(u.dtype(), DType::Int64);
    let env = HashMap::from([(x.id, ConstValue::Int(100))]);
    // In Int8, 100 + 50 wraps to -106; cast to Int64 is -106; -106 - 50 = -156.
    assert_eq!(const_to_i128(eval_uop(u, &env).expect("defined sample")), -156);

    // Safe inner range preserves outer cast dtype.
    let y = UOp::var("sub_i8_safe", DType::Int8, 0, 10);
    let y_added = y.try_add(&UOp::const_(DType::Int8, ConstValue::Int(5))).unwrap();
    let y_widened = y_added.cast(DType::Int64);
    let y_res = SInt::from(y_widened) - 5usize;
    let SInt::Symbolic(yu) = &y_res else { panic!("expected symbolic") };
    assert_eq!(yu.dtype(), DType::Int64);
}

#[test]
fn affine_sum_rejects_small_int_wrap() {
    let l = UOp::var("aff_u8", DType::UInt8, 0, 255);
    let a = l.try_add(&UOp::const_(DType::UInt8, ConstValue::UInt(200))).unwrap();
    let b = UOp::const_(DType::UInt8, ConstValue::UInt(100)).try_sub(&l).unwrap();
    let sum = SInt::from(a) + SInt::from(b);
    let env = HashMap::from([(l.id, ConstValue::UInt(10))]);
    let val = match &sum {
        SInt::Const(c) => *c as i128,
        SInt::Symbolic(u) => const_to_i128(eval_uop(u, &env).expect("defined sample")),
        SInt::Infer => unreachable!(),
    };
    assert_eq!(val, 44);
}

#[test]
fn is_lossless_int_cast_rejects_vectors() {
    let v_i8 = DType::Vector { scalar: ScalarDType::Int8, count: 4 };
    let v_i32 = DType::Vector { scalar: ScalarDType::Int32, count: 4 };
    assert!(!crate::sint::is_lossless_int_cast(&v_i8, &v_i32));
    assert!(!crate::sint::is_lossless_int_cast(&v_i8, &DType::Int32));
    assert!(!crate::sint::is_lossless_int_cast(&DType::Int8, &v_i32));
    assert!(crate::sint::is_lossless_int_cast(&DType::Int8, &DType::Int32));
}

#[test]
fn factor_positive_scale_rejects_const_leaf() {
    let c = UOp::const_(DType::Int32, ConstValue::Int(8));
    let m = UOp::const_(DType::Int32, ConstValue::Int(2)).try_mul(&c).unwrap();
    assert!(SInt::Symbolic(m).factor_positive_scale().is_none());
}

#[test]
fn reshape_preserves_capacity_strides_handles_zero_concrete_runs() {
    let b = SInt::from(UOp::define_var("z_b".to_string(), 1, 4));
    assert!(UOp::reshape_preserves_capacity_strides(&[b.clone(), SInt::Const(0)], &[b.clone(), SInt::Const(0)],));
    assert!(!UOp::reshape_preserves_capacity_strides(&[2usize * &b, SInt::Const(0)], &[b.clone(), SInt::Const(0)],));
    assert!(!UOp::reshape_preserves_capacity_strides(&[b.clone(), SInt::Const(0)], &[b, SInt::Const(4)],));
}

#[test]
fn realized_capacity_base_rejects_direct_invalid_reshape_on_after() {
    let b = UOp::define_var("rcb_b".to_string(), 1, 4);
    let l = UOp::define_var("rcb_l".to_string(), 1, 16);
    let buf = UOp::new_buffer(DeviceSpec::cpu(), 4 * 16 * 96, DType::Float32)
        .try_reshape(&smallvec![SInt::Const(4), SInt::Const(16), SInt::Const(96)])
        .unwrap();
    let shrunk = buf
        .try_shrink(&[
            (SInt::Const(0), SInt::from(b.clone())),
            (SInt::Const(0), SInt::from(l.clone())),
            (SInt::Const(0), SInt::Const(96)),
        ])
        .unwrap();
    let outs =
        UOp::custom_kernel(vec![shrunk], |ph| UOp::sink(vec![ph[0].clone()]), crate::CallInfo::default()).unwrap();
    let after = UOp::realized_capacity_base(&outs[0]).expect("after node");

    // Direct concrete reshape over Op::After is valid.
    let valid_direct =
        after.try_reshape(&smallvec![SInt::Const(4), SInt::Const(16), SInt::Const(12), SInt::Const(8)]).unwrap();
    assert!(UOp::realized_capacity_base(&valid_direct).is_some());

    // Direct symbolic-merging reshape over Op::After must be rejected.
    let bl = b.try_mul(&l).unwrap();
    let invalid_direct = after.try_reshape(&smallvec![SInt::from(bl), SInt::Const(96)]).unwrap();
    assert!(UOp::realized_capacity_base(&invalid_direct).is_none());
}
