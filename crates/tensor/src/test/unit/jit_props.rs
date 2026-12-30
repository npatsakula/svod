//! Property-based tests for JIT layout invariants, symbolic dimension
//! evaluation, symbolic cumulative ops, and symbolic RoPE + SDPA.

use std::sync::Arc;

use proptest::prelude::*;
use svod_dtype::DType;
use svod_ir::{BinaryOp, ConstValue, Op, UOp, UnaryOp};

use crate::jit::{Dim, JitError, OutputLayout, OutputShape, shrink_axis, shrink_batch, to_vec_layout, view_layout};
use crate::{CumReduceOp, Tensor, Variable};

fn assert_close_f32(got: &[f32], want: &[f32], tol: f32) {
    assert_eq!(got.len(), want.len(), "length mismatch: got {} want {}", got.len(), want.len());
    for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
        let diff = (g - w).abs();
        assert!(diff <= tol || (g.is_nan() && w.is_nan()), "element {i}: got {g}, want {w} (diff {diff} > {tol})");
    }
}

fn live_flat_offsets(live: &[usize], strides: &[usize]) -> Vec<usize> {
    let total: usize = live.iter().product();
    if total == 0 {
        return Vec::new();
    }
    let mut offsets = Vec::with_capacity(total);
    let mut coords = vec![0usize; live.len()];
    for _ in 0..total {
        let off: usize = coords.iter().zip(strides).map(|(&c, &s)| c * s).sum();
        offsets.push(off);
        for axis in (0..live.len()).rev() {
            coords[axis] += 1;
            if coords[axis] < live[axis] {
                break;
            }
            coords[axis] = 0;
        }
    }
    offsets
}

fn arb_layout() -> impl Strategy<Value = (Vec<usize>, Vec<usize>)> {
    (0usize..=4).prop_flat_map(|rank| {
        proptest::collection::vec(0usize..=6, rank).prop_flat_map(|cap| {
            let live_strat = cap.iter().map(|&c| 0..=c).collect::<Vec<_>>();
            (live_strat, Just(cap))
        })
    })
}

#[derive(Clone, Debug)]
enum DimExpr {
    Const(i64),
    Var(usize),
    Neg(Box<DimExpr>),
    Bin(BinaryOp, Box<DimExpr>, Box<DimExpr>),
}

impl DimExpr {
    fn to_uop(&self, vars: &[Arc<UOp>]) -> Arc<UOp> {
        match self {
            DimExpr::Const(v) => UOp::const_(DType::Int64, ConstValue::Int(*v)),
            DimExpr::Var(idx) => vars[*idx].clone(),
            DimExpr::Neg(inner) => UOp::new(Op::Unary(UnaryOp::Neg, inner.to_uop(vars)), DType::Int64),
            DimExpr::Bin(op, lhs, rhs) => UOp::new(Op::Binary(*op, lhs.to_uop(vars), rhs.to_uop(vars)), DType::Int64),
        }
    }

    fn eval(&self, values: &[i64]) -> Option<i64> {
        match self {
            DimExpr::Const(v) => Some(*v),
            DimExpr::Var(idx) => values.get(*idx).copied(),
            DimExpr::Neg(inner) => inner.eval(values)?.checked_neg(),
            DimExpr::Bin(op, lhs, rhs) => {
                let a = lhs.eval(values)?;
                let b = rhs.eval(values)?;
                match op {
                    BinaryOp::Add => a.checked_add(b),
                    BinaryOp::Sub => a.checked_sub(b),
                    BinaryOp::Mul => a.checked_mul(b),
                    BinaryOp::FloorDiv if b != 0 => {
                        let q = a.checked_div(b)?;
                        let r = a.checked_rem(b)?;
                        Some(if r != 0 && (a < 0) != (b < 0) { q - 1 } else { q })
                    }
                    BinaryOp::CDiv if b != 0 => a.checked_div(b),
                    BinaryOp::FloorMod if b != 0 => {
                        let r = a.checked_rem(b)?;
                        Some(if r != 0 && (r < 0) != (b < 0) { r + b } else { r })
                    }
                    BinaryOp::CMod if b != 0 => a.checked_rem(b),
                    BinaryOp::Max => Some(a.max(b)),
                    _ => None,
                }
            }
        }
    }
}

fn arb_dim_expr(num_vars: usize) -> impl Strategy<Value = DimExpr> {
    let leaf = prop_oneof![(-8i64..=16).prop_map(DimExpr::Const), (0..num_vars).prop_map(DimExpr::Var)];
    let bin_op = prop_oneof![
        Just(BinaryOp::Add),
        Just(BinaryOp::Sub),
        Just(BinaryOp::Mul),
        Just(BinaryOp::FloorDiv),
        Just(BinaryOp::CDiv),
        Just(BinaryOp::FloorMod),
        Just(BinaryOp::CMod),
        Just(BinaryOp::Max),
    ];
    leaf.prop_recursive(3, 16, 2, move |inner| {
        prop_oneof![
            inner.clone().prop_map(|e| DimExpr::Neg(Box::new(e))),
            (bin_op.clone(), inner.clone(), inner).prop_map(|(op, l, r)| DimExpr::Bin(op, Box::new(l), Box::new(r))),
        ]
    })
}

proptest! {
    #[test]
    fn output_layout_matches_row_major_oracle((live, cap) in arb_layout()) {
        let layout = OutputLayout::try_new(live.clone(), cap.clone()).unwrap();
        let strides = layout.capacity_strides();
        let offsets = live_flat_offsets(&live, &strides);

        let expected_prefix = offsets.iter().copied().eq(0..layout.live_numel());
        prop_assert_eq!(layout.is_contiguous_prefix(), expected_prefix);

        let expected_needed = offsets.iter().copied().max().map_or(0, |m| m + 1);
        prop_assert_eq!(layout.needed_capacity_elems(), expected_needed);

        let cap_numel = layout.capacity_numel();
        let data: Vec<f32> = (0..cap_numel).map(|i| i as f32).collect();
        let expected_vals: Vec<f32> = offsets.iter().map(|&off| data[off]).collect();

        if cap_numel > 0 {
            let tensor = Tensor::from_slice(&data).try_reshape(cap.as_slice()).unwrap();
            let buf = tensor.buffer().unwrap();

            let view = view_layout::<f32>(&buf, &layout).unwrap();
            prop_assert_eq!(view.shape(), live.as_slice());
            let view_vals: Vec<f32> = view.iter().copied().collect();
            prop_assert_eq!(&view_vals, &expected_vals);

            let vec_vals = to_vec_layout::<f32>(&buf, &layout).unwrap();
            prop_assert_eq!(&vec_vals, &expected_vals);
        }
    }

    #[test]
    fn dim_expr_resolve_matches_rust_oracle(
        num_vars in 1usize..=2,
        expr in arb_dim_expr(2),
        v0 in -6i64..=12,
        v1 in -6i64..=12,
    ) {
        let vars: Vec<Arc<UOp>> = (0..num_vars)
            .map(|i| UOp::define_var(format!("v{i}"), -6, 12))
            .collect();
        let values = [v0, v1];
        let bindings = &values[..num_vars];

        // Remap var indices to stay inside 0..num_vars.
        fn clamp_vars(e: &DimExpr, n: usize) -> DimExpr {
            match e {
                DimExpr::Const(v) => DimExpr::Const(*v),
                DimExpr::Var(i) => DimExpr::Var(i % n),
                DimExpr::Neg(a) => DimExpr::Neg(Box::new(clamp_vars(a, n))),
                DimExpr::Bin(op, a, b) => {
                    DimExpr::Bin(*op, Box::new(clamp_vars(a, n)), Box::new(clamp_vars(b, n)))
                }
            }
        }
        let expr = clamp_vars(&expr, num_vars);
        let uop = expr.to_uop(&vars);
        let var_map: Vec<(Arc<UOp>, usize)> = vars.iter().cloned().enumerate().map(|(i, v)| (v, i)).collect();
        let shape = OutputShape::from_dims(vec![Dim::Expr { expr: uop, vars: var_map, max: 1024 }]);

        let expected = expr.eval(bindings).and_then(|v| usize::try_from(v).ok());
        match expected {
            Some(v) => prop_assert_eq!(shape.resolve(bindings).unwrap(), vec![v]),
            None => prop_assert!(shape.resolve(bindings).is_err()),
        }
    }
}

#[test]
fn output_layout_rejects_rank_mismatch_axis_oob_and_overflow() {
    let err = OutputLayout::try_new(vec![1, 2], vec![1, 2, 3]).unwrap_err();
    assert!(matches!(err, JitError::RankMismatch { live_rank: 2, capacity_rank: 3 }), "{err}");

    let err = OutputLayout::try_new(vec![2, 5], vec![3, 4]).unwrap_err();
    assert!(matches!(err, JitError::AxisOutOfBounds { axis: 1, live: 5, capacity: 4 }), "{err}");

    let err = OutputLayout::try_new(vec![1, 1], vec![usize::MAX / 2, 4]).unwrap_err();
    assert!(matches!(err, JitError::LayoutOverflow { .. }), "{err}");

    assert!(matches!(OutputLayout::try_contiguous(&[usize::MAX / 2, 4]), Err(JitError::LayoutOverflow { .. })));
}

#[test]
fn output_shape_resolve_rejects_div_zero_overflow_missing_var_and_negative() {
    let x = UOp::define_var("x".to_string(), i64::MIN, i64::MAX);
    let mk_shape =
        |expr: Arc<UOp>, vars: Vec<(Arc<UOp>, usize)>| OutputShape::from_dims(vec![Dim::Expr { expr, vars, max: 16 }]);

    // Division by zero.
    let zero = UOp::const_(DType::Int64, ConstValue::Int(0));
    let div0 = UOp::new(Op::Binary(BinaryOp::FloorDiv, x.clone(), zero.clone()), DType::Int64);
    assert!(matches!(mk_shape(div0, vec![(x.clone(), 0)]).resolve(&[5]), Err(JitError::DimEvalFailed)));

    let cdiv0 = UOp::new(Op::Binary(BinaryOp::CDiv, x.clone(), zero.clone()), DType::Int64);
    assert!(matches!(mk_shape(cdiv0, vec![(x.clone(), 0)]).resolve(&[5]), Err(JitError::DimEvalFailed)));

    // Overflow.
    let one = UOp::const_(DType::Int64, ConstValue::Int(1));
    let add_ovf = UOp::new(Op::Binary(BinaryOp::Add, x.clone(), one), DType::Int64);
    assert!(matches!(mk_shape(add_ovf, vec![(x.clone(), 0)]).resolve(&[i64::MAX]), Err(JitError::DimEvalFailed)));

    let neg = UOp::new(Op::Unary(UnaryOp::Neg, x.clone()), DType::Int64);
    assert!(matches!(mk_shape(neg, vec![(x.clone(), 0)]).resolve(&[i64::MIN]), Err(JitError::DimEvalFailed)));

    // Missing var binding.
    let shape = mk_shape(x.clone(), vec![(x.clone(), 0)]);
    assert!(matches!(shape.resolve(&[]), Err(JitError::DimEvalFailed)));

    // Negative result.
    assert!(matches!(shape.resolve(&[-3]), Err(JitError::InvalidDimValue { value: -3 })));
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(16))]

    #[test]
    fn symbolic_cumulative_ops_match_eager_slice(
        (max_b, cur_b, max_l, cur_l, axis, reduce_idx, seed) in (1usize..=2)
            .prop_flat_map(|max_b| {
                (
                    Just(max_b),
                    1usize..=max_b,
                    (2usize..=10).prop_flat_map(|max_l| (Just(max_l), 1usize..=max_l)),
                    0usize..=1,
                    0usize..=2,
                    0u32..1000,
                )
            })
            .prop_map(|(max_b, cur_b, (max_l, cur_l), axis, reduce_idx, seed)| {
                (max_b, cur_b, max_l, cur_l, axis, reduce_idx, seed)
            })
    ) {
        let reduce = match reduce_idx {
            0 => CumReduceOp::Add,
            1 => CumReduceOp::Mul,
            _ => CumReduceOp::Max,
        };
        // Include negative f32 values so -inf pad identity matters for cummax.
        let data: Vec<f32> = (0..max_b * max_l)
            .map(|i| match reduce {
                CumReduceOp::Add => (((i as u32 + seed) % 7) as f32) - 3.0,
                CumReduceOp::Mul => {
                    let k = (i as u32 + seed) % 5;
                    if k == 0 { -1.0 } else if k == 1 { 0.5 } else { 1.0 }
                }
                CumReduceOp::Max => -(((i as u32 * 13 + seed) % 50) as f32) - 1.0,
            })
            .collect();

        let full = Tensor::from_slice(&data).try_reshape([max_b, max_l]).unwrap();
        let b_var = Variable::new("b", 1, max_b as i64).bind(cur_b as i64).unwrap();
        let l_var = Variable::new("l", 1, max_l as i64).bind(cur_l as i64).unwrap();
        let sym = shrink_axis(&shrink_batch(&full, &b_var).unwrap(), 1, &l_var).unwrap();

        let got = match reduce {
            CumReduceOp::Add => sym.cumsum(axis as isize).unwrap(),
            CumReduceOp::Mul => sym.cumprod(axis as isize).unwrap(),
            CumReduceOp::Max => sym._split_cumalu(axis as isize, CumReduceOp::Max).unwrap(),
        };
        let got_contig = got.contiguous();
        let out_shape = OutputShape::capture(&got_contig, &[&b_var, &l_var]).unwrap();
        got_contig.realize().unwrap();
        let layout = out_shape.layout(&[cur_b as i64, cur_l as i64]).unwrap();
        let got_vals = to_vec_layout::<f32>(&got_contig.buffer().unwrap(), &layout).unwrap();

        let mut want = vec![0.0f32; cur_b * cur_l];
        if axis == 1 {
            for r in 0..cur_b {
                let mut acc = match reduce {
                    CumReduceOp::Add => 0.0f32,
                    CumReduceOp::Mul => 1.0f32,
                    CumReduceOp::Max => f32::NEG_INFINITY,
                };
                for c in 0..cur_l {
                    let v = data[r * max_l + c];
                    acc = match reduce {
                        CumReduceOp::Add => acc + v,
                        CumReduceOp::Mul => acc * v,
                        CumReduceOp::Max => acc.max(v),
                    };
                    want[r * cur_l + c] = acc;
                }
            }
        } else {
            for c in 0..cur_l {
                let mut acc = match reduce {
                    CumReduceOp::Add => 0.0f32,
                    CumReduceOp::Mul => 1.0f32,
                    CumReduceOp::Max => f32::NEG_INFINITY,
                };
                for r in 0..cur_b {
                    let v = data[r * max_l + c];
                    acc = match reduce {
                        CumReduceOp::Add => acc + v,
                        CumReduceOp::Mul => acc * v,
                        CumReduceOp::Max => acc.max(v),
                    };
                    want[r * cur_l + c] = acc;
                }
            }
        }
        assert_close_f32(&got_vals, &want, 1e-5);
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(12))]

    #[test]
    fn symbolic_rope_and_sdpa_match_eager_slice(
        (b_cap, b_live, l_cap, l_live, heads, head_dim, interleaved, is_causal, seed) in (1usize..=2)
            .prop_flat_map(|b_cap| {
                (
                    Just(b_cap),
                    1usize..=b_cap,
                    (2usize..=8).prop_flat_map(|l_cap| (Just(l_cap), 1usize..=l_cap)),
                    1usize..=2,
                    prop_oneof![Just(2usize), Just(4usize)],
                    any::<bool>(),
                    any::<bool>(),
                    0u32..1000,
                )
            })
            .prop_map(|(b_cap, b_live, (l_cap, l_live), heads, head_dim, interleaved, is_causal, seed)| {
                (b_cap, b_live, l_cap, l_live, heads, head_dim, interleaved, is_causal, seed)
            })
    ) {
        let make = |offset: u32, len: usize| -> Vec<f32> {
            (0..len)
                .map(|i| (((i as u32 * 17 + seed + offset) % 23) as f32 - 11.0) * 0.1)
                .collect()
        };
        let total = b_cap * heads * l_cap * head_dim;
        let q_data = make(1, total);
        let k_data = make(7, total);
        let v_data = make(13, total);

        let b_var = Variable::new("b", 1, b_cap as i64).bind(b_live as i64).unwrap();
        let l_var = Variable::new("l", 1, l_cap as i64).bind(l_live as i64).unwrap();

        let mk_sym = |data: &[f32]| -> Tensor {
            let t = Tensor::from_slice(data).try_reshape([b_cap, heads, l_cap, head_dim]).unwrap();
            shrink_axis(&shrink_batch(&t, &b_var).unwrap(), 2, &l_var).unwrap()
        };
        let q_sym = mk_sym(&q_data);
        let k_sym = mk_sym(&k_data);
        let v_sym = mk_sym(&v_data);

        let (cos_sym, sin_sym) =
            Tensor::rope_table_dynamic(10_000.0, &l_var.as_sint(), head_dim, DType::Float32).unwrap();
        let q_rot_sym = q_sym.apply_rotary_emb(&cos_sym, &sin_sym, interleaved).unwrap();
        let k_rot_sym = k_sym.apply_rotary_emb(&cos_sym, &sin_sym, interleaved).unwrap();

        let out_sym = q_rot_sym
            .scaled_dot_product_attention()
            .key(&k_rot_sym)
            .value(&v_sym)
            .is_causal(is_causal)
            .call()
            .unwrap();
        let out_shape = OutputShape::capture(&out_sym, &[&b_var, &l_var]).unwrap();
        let mut plan = out_sym.prepare().unwrap();
        plan.execute_with_vars(&[("b", b_live as i64), ("l", l_live as i64)]).unwrap();
        let layout = out_shape.layout(&[b_live as i64, l_live as i64]).unwrap();
        let got = to_vec_layout::<f32>(plan.output_buffer_at(0).unwrap(), &layout).unwrap();

        let slice_qkv = |data: &[f32]| -> Tensor {
            let mut out = Vec::with_capacity(b_live * heads * l_live * head_dim);
            for b in 0..b_live {
                for h in 0..heads {
                    for l in 0..l_live {
                        let base = ((b * heads + h) * l_cap + l) * head_dim;
                        out.extend_from_slice(&data[base..base + head_dim]);
                    }
                }
            }
            Tensor::from_slice(&out).try_reshape([b_live, heads, l_live, head_dim]).unwrap()
        };
        let (cos_ref, sin_ref) = Tensor::rope_table(10_000.0, l_live, head_dim, DType::Float32).unwrap();
        let q_ref = slice_qkv(&q_data).apply_rotary_emb(&cos_ref, &sin_ref, interleaved).unwrap();
        let k_ref = slice_qkv(&k_data).apply_rotary_emb(&cos_ref, &sin_ref, interleaved).unwrap();
        let v_ref = slice_qkv(&v_data);
        let out_ref = q_ref
            .scaled_dot_product_attention()
            .key(&k_ref)
            .value(&v_ref)
            .is_causal(is_causal)
            .call()
            .unwrap();
        out_ref.realize().unwrap();
        let want = out_ref.as_vec::<f32>().unwrap();
        assert_close_f32(&got, &want, 1e-5);
    }
}
