//! Tests: JIT support types — the input descriptor, the device-local prepare
//! config, the live output-shape descriptor and the buffer helpers the
//! `jit_wrapper!` expansion calls.

use svod_dtype::DType;
use test_case::test_case;

use crate::jit::{
    Dim, InputSpec, JitError, OutputLayout, OutputShape, VarBounds, host_write, shrink_axis, shrink_batch, to_vec,
    to_vec_layout, validate_var_bounds, view, view_layout, zero_fill,
};
use crate::{PrepareConfig, Tensor, Variable};

#[test_case(InputSpec::f32(&[2, 3]), DType::Float32, 6; "f32")]
#[test_case(InputSpec::i32(&[4]), DType::Int32, 4; "i32")]
#[test_case(InputSpec::i64(&[]), DType::Int64, 1; "i64 scalar")]
fn input_spec_carries_shape_dtype_and_element_count(spec: InputSpec, dtype: DType, numel: usize) {
    assert_eq!(spec.dtype, dtype);
    assert_eq!(spec.numel(), numel);
    assert!(!spec.device_local, "host-visible by default");
    assert!(spec.clone().device_local().device_local);
}

#[test]
fn device_local_config_matches_from_env_except_the_output_placement() {
    let env = PrepareConfig::from_env();
    let local = PrepareConfig::device_local();
    assert!(!env.device_local_outputs);
    assert!(local.device_local_outputs);
    assert_eq!(local.planner_mode, env.planner_mode);
    assert_eq!(local.threads, env.threads);
    assert_eq!(local.disable_schedule_cache, env.disable_schedule_cache);
}

fn batched(rank_2: bool) -> (Tensor, crate::BoundVariable) {
    let b = Variable::new("b", 1, 4).bind(4).expect("bind");
    let t = Tensor::from_slice([0.0f32; 12]);
    let t = if rank_2 { t.try_reshape([4, 3]).unwrap() } else { t };
    (t, b)
}

#[test]
fn shrink_batch_narrows_only_the_leading_dimension() {
    let (t, b) = batched(true);
    let shrunk = shrink_batch(&t, &b).unwrap();
    let shape = shrunk.shape().unwrap();
    assert_eq!(shape.len(), 2);
    assert_eq!(shape[0], b.as_sint(), "dim 0 becomes the bound variable");
    assert_eq!(shape[1], svod_ir::SInt::Const(3), "trailing dims are untouched");
}

#[test]
fn output_shape_resolves_symbolic_dims_against_the_live_bindings() {
    let (t, b) = batched(true);
    let shrunk = shrink_batch(&t, &b).unwrap();

    let shape = OutputShape::capture(&shrunk, &[&b]).unwrap();
    assert_eq!(shape.dims(), &[Dim::Var { index: 0, max: 4 }, Dim::Const(3)]);
    assert_eq!(shape.capacity_shape(), vec![4, 3]);
    assert_eq!(shape.dtype(), Some(&DType::Float32));
    assert_eq!(shape.resolve(&[4]).unwrap(), vec![4, 3]);
    assert_eq!(shape.resolve(&[2]).unwrap(), vec![2, 3]);
    assert_eq!(shape.numel(&[2]).unwrap(), 6);

    // A shape with no symbolic dim ignores the bindings entirely.
    let constant = OutputShape::capture(&t, &[&b]).unwrap();
    assert_eq!(constant.dims(), &[Dim::Const(4), Dim::Const(3)]);
    assert_eq!(constant.resolve(&[1]).unwrap(), vec![4, 3]);

    // Missing or negative bindings fail instead of clamping to zero.
    assert!(matches!(shape.resolve(&[]), Err(JitError::MissingVarBinding { index: 0 })));
    assert!(matches!(shape.resolve(&[-1]), Err(JitError::InvalidDimValue { value: -1 })));
}

#[test]
fn shrink_axis_rejects_out_of_range_axis() {
    let (t, b) = batched(true);
    let err = shrink_axis(&t, 2, &b).expect_err("axis past rank");
    assert!(matches!(err, JitError::AxisOutOfRange { axis: 2, rank: 2 }), "{err}");

    let scalar = Tensor::from_slice([1.0f32]).try_reshape([] as [usize; 0]).unwrap();
    assert!(shrink_axis(&scalar, 0, &b).is_err());
    assert!(shrink_batch(&scalar, &b).is_ok());
}

#[test]
fn output_shape_falls_back_to_the_upper_bound_for_an_undeclared_variable() {
    let (t, b) = batched(true);
    let shrunk = shrink_batch(&t, &b).unwrap();
    // Captured without `b` in the variable list: the dim degrades to the
    // extent the buffer was allocated for.
    let shape = OutputShape::capture(&shrunk, &[]).unwrap();
    assert_eq!(shape.dims(), &[Dim::Const(4), Dim::Const(3)]);
}

#[test]
fn views_and_reads_cover_the_live_prefix_only() {
    let t = Tensor::from_slice([1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0]).try_reshape([3, 2]).unwrap();
    let buffer = t.buffer().expect("realized");

    let full = view::<f32>(&buffer, &[3, 2]).unwrap();
    assert_eq!(full.shape(), &[3, 2]);
    assert_eq!(full[[2, 1]], 6.0);

    let prefix = view::<f32>(&buffer, &[2, 2]).unwrap();
    assert_eq!(prefix.shape(), &[2, 2]);
    assert_eq!(prefix.iter().copied().collect::<Vec<_>>(), vec![1.0, 2.0, 3.0, 4.0]);

    assert_eq!(to_vec::<f32>(&buffer, 6).unwrap(), vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    assert_eq!(to_vec::<f32>(&buffer, 3).unwrap(), vec![1.0, 2.0, 3.0]);
}

#[test]
fn views_reject_a_foreign_dtype_and_an_oversized_shape() {
    let t = Tensor::from_slice([1.0f32, 2.0]);
    let buffer = t.buffer().expect("realized");

    let err = view::<i32>(&buffer, &[2]).expect_err("dtype mismatch");
    assert!(matches!(err, JitError::DtypeMismatch { .. }), "{err}");
    let err = to_vec::<i32>(&buffer, 2).expect_err("dtype mismatch");
    assert!(matches!(err, JitError::DtypeMismatch { .. }), "{err}");

    let err = view::<f32>(&buffer, &[4]).expect_err("out of bounds");
    assert!(matches!(err, JitError::ViewOutOfBounds { requested: 4, available: 2 }), "{err}");
    let err = to_vec::<f32>(&buffer, 4).expect_err("out of bounds");
    assert!(matches!(err, JitError::ViewOutOfBounds { requested: 4, available: 2 }), "{err}");
}

#[test]
fn strided_views_and_to_vec_compact_capacity_strided_non_leading_dims() {
    // 4x8 capacity buffer where element (r, c) = r * 10 + c.
    let mut data = Vec::with_capacity(32);
    for r in 0..4 {
        for c in 0..8 {
            data.push((r * 10 + c) as f32);
        }
    }
    let t = Tensor::from_slice(&data).try_reshape([4, 8]).unwrap();
    let buffer = t.buffer().expect("realized");

    let b = Variable::new("b", 1, 4).bind(4).unwrap();
    let l = Variable::new("l", 1, 8).bind(8).unwrap();
    let shrunk = shrink_axis(&shrink_batch(&t, &b).unwrap(), 1, &l).unwrap();
    let shape = OutputShape::capture(&shrunk, &[&b, &l]).unwrap();
    assert_eq!(shape.dims(), &[Dim::Var { index: 0, max: 4 }, Dim::Var { index: 1, max: 8 }]);
    assert_eq!(shape.capacity_shape(), vec![4, 8]);

    // Multi-row strided readback: b=2, l=3 -> rows 0 and 1, cols 0..3.
    let layout = shape.layout(&[2, 3]).unwrap();
    assert!(!layout.is_contiguous_prefix());
    assert_eq!(layout.needed_capacity_elems(), 8 + 3);
    let v = view_layout::<f32>(&buffer, &layout).unwrap();
    assert_eq!(v.shape(), &[2, 3]);
    assert_eq!(v.iter().copied().collect::<Vec<_>>(), vec![0.0, 1.0, 2.0, 10.0, 11.0, 12.0]);
    assert_eq!(to_vec_layout::<f32>(&buffer, &layout).unwrap(), vec![0.0, 1.0, 2.0, 10.0, 11.0, 12.0]);

    // Single-row fast path: b=1, l=3 is a contiguous prefix.
    let single = shape.layout(&[1, 3]).unwrap();
    assert!(single.is_contiguous_prefix());
    assert_eq!(single.needed_capacity_elems(), 3);
    assert_eq!(to_vec_layout::<f32>(&buffer, &single).unwrap(), vec![0.0, 1.0, 2.0]);

    // 3D strided readback: [3, 2, 2] inside [4, 5, 2].
    let mut data3 = Vec::with_capacity(4 * 5 * 2);
    for r in 0..4 {
        for s in 0..5 {
            for d in 0..2 {
                data3.push((r * 100 + s * 10 + d) as f32);
            }
        }
    }
    let t3 = Tensor::from_slice(&data3).try_reshape([4, 5, 2]).unwrap();
    let buf3 = t3.buffer().expect("realized");
    let layout3 = OutputLayout::try_new(vec![3, 2, 2], vec![4, 5, 2]).unwrap();
    let expected3 = vec![0.0, 1.0, 10.0, 11.0, 100.0, 101.0, 110.0, 111.0, 200.0, 201.0, 210.0, 211.0];
    let v3 = view_layout::<f32>(&buf3, &layout3).unwrap();
    assert_eq!(v3.shape(), &[3, 2, 2]);
    assert_eq!(v3.iter().copied().collect::<Vec<_>>(), expected3);
    assert_eq!(to_vec_layout::<f32>(&buf3, &layout3).unwrap(), expected3);

    // Out-of-capacity live extent is rejected.
    let err = shape.layout(&[2, 9]).expect_err("exceeds capacity");
    assert!(matches!(err, JitError::AxisOutOfBounds { axis: 1, live: 9, capacity: 8 }), "{err}");
}

#[test]
fn output_shape_resolves_compound_sub_expr_and_reads_strided() {
    let b_max = 3usize;
    let l_max = 5usize;
    let d = 2usize;
    let cap_l = l_max - 1;

    // Backing capacity buffer shaped [b_max, l_max - 1, d] where element (r, c, k) = r * 100 + c * 10 + k.
    let mut data = Vec::with_capacity(b_max * cap_l * d);
    for r in 0..b_max {
        for c in 0..cap_l {
            for k in 0..d {
                data.push((r * 100 + c * 10 + k) as f32);
            }
        }
    }
    let cap_buf = Tensor::from_slice(&data).try_reshape([b_max, cap_l, d]).unwrap().buffer().expect("realized");

    let b = Variable::new("b", 1, b_max as i64).bind(b_max as i64).unwrap();
    let l = Variable::new("l", 2, l_max as i64).bind(l_max as i64).unwrap();
    let full = Tensor::empty(&[b_max, l_max, d], DType::Float32);
    let shrunk = shrink_axis(&shrink_batch(&full, &b).unwrap(), 1, &l).unwrap();
    let sliced = shrunk.try_shrink(vec![None, Some((svod_ir::SInt::Const(1), l.as_sint())), None]).unwrap();

    let shape = OutputShape::capture(&sliced, &[&b, &l]).unwrap();
    assert_eq!(shape.dims()[0], Dim::Var { index: 0, max: b_max });
    assert!(matches!(shape.dims()[1], Dim::Expr { max, .. } if max == cap_l), "got {:?}", shape.dims()[1]);
    assert_eq!(shape.dims()[2], Dim::Const(d));
    assert_eq!(shape.capacity_shape(), vec![b_max, cap_l, d]);
    assert_eq!(shape.resolve(&[2, 3]).unwrap(), vec![2, 2, d]);

    let layout = shape.layout(&[2, 3]).unwrap();
    assert!(!layout.is_contiguous_prefix());
    let expected = vec![0.0, 1.0, 10.0, 11.0, 100.0, 101.0, 110.0, 111.0];
    let v = view_layout::<f32>(&cap_buf, &layout).unwrap();
    assert_eq!(v.shape(), &[2, 2, d]);
    assert_eq!(v.iter().copied().collect::<Vec<_>>(), expected);
    assert_eq!(to_vec_layout::<f32>(&cap_buf, &layout).unwrap(), expected);
}

#[test]
fn output_shape_resolves_compound_mul_expr_and_reads_prefix() {
    let b_max = 3usize;
    let s_max = 4usize;
    let d = 2usize;

    let data: Vec<f32> = (0..(b_max * s_max * d)).map(|i| i as f32).collect();
    let cap_buf = Tensor::from_slice(&data).try_reshape([b_max * s_max, d]).unwrap().buffer().expect("realized");

    let b = Variable::new("b", 1, b_max as i64).bind(b_max as i64).unwrap();
    let s = Variable::new("s", 1, s_max as i64).bind(s_max as i64).unwrap();
    let full = Tensor::empty(&[b_max, s_max, d], DType::Float32);
    let shrunk = shrink_axis(&shrink_batch(&full, &b).unwrap(), 1, &s).unwrap();
    let prod = b.as_sint() * s.as_sint();
    let flat = shrunk.try_reshape([prod, svod_ir::SInt::Const(d)]).unwrap();

    let shape = OutputShape::capture(&flat, &[&b, &s]).unwrap();
    assert!(matches!(shape.dims()[0], Dim::Expr { max, .. } if max == b_max * s_max), "got {:?}", shape.dims()[0]);
    assert_eq!(shape.dims()[1], Dim::Const(d));
    assert_eq!(shape.capacity_shape(), vec![b_max * s_max, d]);
    assert_eq!(shape.resolve(&[2, 3]).unwrap(), vec![6, d]);

    let layout = shape.layout(&[2, 3]).unwrap();
    assert!(layout.is_contiguous_prefix());
    let expected: Vec<f32> = (0..(6 * d)).map(|i| i as f32).collect();
    assert_eq!(to_vec_layout::<f32>(&cap_buf, &layout).unwrap(), expected);
}

#[test]
fn host_write_and_zero_fill_reach_the_same_storage() {
    let t = Tensor::from_slice([1.0f32, 2.0, 3.0]);
    let mut buffer = t.buffer().expect("realized");

    host_write::<f32>(&mut buffer).unwrap().copy_at(1, &[20.0]).unwrap();
    assert_eq!(to_vec::<f32>(&buffer, 3).unwrap(), vec![1.0, 20.0, 3.0]);

    zero_fill(&mut buffer).unwrap();
    assert_eq!(to_vec::<f32>(&buffer, 3).unwrap(), vec![0.0, 0.0, 0.0]);
}

#[test]
fn a_plan_refuses_to_launch_while_a_host_write_into_its_input_is_live() {
    let x = Tensor::empty(&[2], DType::Float32);
    let double = (&x + &x).unwrap();
    let plan = double.prepare().unwrap();
    let mut input = x.buffer().expect("bound by prepare");
    let guard = host_write::<f32>(&mut input).unwrap();
    let err = plan.execute().expect_err("launch with a live guard");
    assert!(err.to_string().contains("host write"), "{err}");
    drop(guard);
    x.with_host_write::<f32, _>(|w| w.copy_from(&[1.5, -2.0])).unwrap();
    plan.execute().expect("the refusal does not poison the plan");
    assert_eq!(double.as_vec::<f32>().unwrap(), [3.0, -4.0]);
}

#[test]
fn var_bounds_validates_inclusive_range() {
    let bounds = VarBounds::try_new(1, 8).unwrap();
    assert_eq!(bounds.min().get(), 1);
    assert_eq!(bounds.max().get(), 8);
    assert_eq!(bounds.as_i64_pair(), (1, 8));

    let fixed = VarBounds::try_fixed(std::num::NonZeroUsize::new(4).unwrap()).unwrap();
    assert_eq!(fixed.as_i64_pair(), (4, 4));

    assert!(matches!(VarBounds::try_new(0, 4), Err(JitError::InvalidVarBounds { name: None, min: 0, max: 4 })));
    assert!(matches!(VarBounds::try_new(5, 4), Err(JitError::InvalidVarBounds { name: None, min: 5, max: 4 })));
    assert!(matches!(
        VarBounds::try_new(1, (i64::MAX as usize) + 1),
        Err(JitError::InvalidVarBounds { name: None, min: 1, max }) if max == i64::MAX as i128 + 1
    ));
    assert!(matches!(
        VarBounds::try_fixed(std::num::NonZeroUsize::new((i64::MAX as usize) + 1).unwrap()),
        Err(JitError::InvalidVarBounds { name: None, .. })
    ));
}

#[test]
fn validate_var_bounds_checks_i128_domain() {
    assert_eq!(validate_var_bounds("n", 1, 1).unwrap(), (1, 1));
    assert_eq!(validate_var_bounds("n", 1, i64::MAX as i128).unwrap(), (1, i64::MAX));
    assert!(matches!(
        validate_var_bounds("n", -1, 4),
        Err(JitError::InvalidVarBounds { name: Some("n"), min: -1, max: 4 })
    ));
    assert!(matches!(
        validate_var_bounds("n", 0, 4),
        Err(JitError::InvalidVarBounds { name: Some("n"), min: 0, max: 4 })
    ));
    assert!(matches!(
        validate_var_bounds("n", 5, 4),
        Err(JitError::InvalidVarBounds { name: Some("n"), min: 5, max: 4 })
    ));
    assert!(matches!(
        validate_var_bounds("n", 1, i64::MAX as i128 + 1),
        Err(JitError::InvalidVarBounds { name: Some("n"), min: 1, max }) if max == i64::MAX as i128 + 1
    ));
}
