use ndarray::array;

use crate::{CumReduceOp, Tensor};

crate::codegen_tests! {
    fn test_cumsum_1d(config) {
        let x = Tensor::from_slice([1.0f32, 2.0, 3.0, 4.0]);
        let result = x.cumsum(0).unwrap();
        result.realize_with(&config).unwrap();
        assert_eq!(result.as_vec::<f32>().unwrap(), [1.0, 3.0, 6.0, 10.0]);
    }

    fn test_cumsum_2d_axis0(config) {
        let x = Tensor::from_ndarray(&array![[1.0f32, 2.0, 3.0], [4.0, 5.0, 6.0]]);
        let result = x.cumsum(0).unwrap();
        result.realize_with(&config).unwrap();
        // Row 0: [1, 2, 3], Row 1: [1+4, 2+5, 3+6] = [5, 7, 9]
        assert_eq!(result.as_vec::<f32>().unwrap(), [1.0, 2.0, 3.0, 5.0, 7.0, 9.0]);
    }

    fn test_cumsum_2d_axis1(config) {
        let x = Tensor::from_ndarray(&array![[1.0f32, 2.0, 3.0], [4.0, 5.0, 6.0]]);
        let result = x.cumsum(1).unwrap();
        result.realize_with(&config).unwrap();
        // Row 0: [1, 3, 6], Row 1: [4, 9, 15]
        assert_eq!(result.as_vec::<f32>().unwrap(), [1.0, 3.0, 6.0, 4.0, 9.0, 15.0]);
    }

    fn test_cumsum_negative_axis(config) {
        let x = Tensor::from_ndarray(&array![[1.0f32, 2.0, 3.0], [4.0, 5.0, 6.0]]);
        // -1 = last axis = axis 1
        let result = x.cumsum(-1).unwrap();
        result.realize_with(&config).unwrap();
        assert_eq!(result.as_vec::<f32>().unwrap(), [1.0, 3.0, 6.0, 4.0, 9.0, 15.0]);
    }
}

/// Past 512 elements a cumulative reduce runs in two stages
/// ([`Tensor::_split_cumalu`]); its values are a host prefix reduce's at the
/// last one-stage length, the first two-stage one, an uneven chunk tail, each
/// op, and down an axis that is not the last.
#[test_case::test_case(CumReduceOp::Add, 512, false; "one stage at the split")]
#[test_case::test_case(CumReduceOp::Add, 513, false; "the first two-stage length")]
#[test_case::test_case(CumReduceOp::Add, 1000, false; "an uneven chunk tail")]
#[test_case::test_case(CumReduceOp::Mul, 1000, false; "a product")]
#[test_case::test_case(CumReduceOp::Max, 1000, false; "a maximum")]
#[test_case::test_case(CumReduceOp::Add, 600, true; "down a leading axis")]
fn a_long_cumulative_reduce_matches_a_host_prefix(reduce: CumReduceOp, n: usize, leading: bool) {
    let (cols, fold): (usize, fn(f32, f32) -> f32) = match reduce {
        CumReduceOp::Add => (if leading { 3 } else { 1 }, |a, b| a + b),
        CumReduceOp::Mul => (1, |a, b| a * b),
        CumReduceOp::Max => (1, f32::max),
    };
    // Exact in f32: small integers, signs, or a scramble of distinct values.
    let value = |i: usize| match reduce {
        CumReduceOp::Add => (i % 7) as f32 - 3.0,
        CumReduceOp::Mul if i.is_multiple_of(3) => -1.0,
        CumReduceOp::Mul => 1.0,
        CumReduceOp::Max => ((i * 37) % 101) as f32 - 50.0,
    };
    let xs: Vec<f32> = (0..n * cols).map(value).collect();
    let x = Tensor::from_slice(xs.as_slice()).try_reshape([n, cols]).unwrap();
    let got = x._split_cumalu(0, reduce).unwrap();
    got.realize().unwrap();
    let mut want = xs.clone();
    for i in cols..n * cols {
        want[i] = fold(want[i - cols], xs[i]);
    }
    assert_eq!(got.as_vec::<f32>().unwrap(), want);
}

#[test_case::test_case(CumReduceOp::Add, 64, &[5, 17, 64]; "1-stage cumsum")]
#[test_case::test_case(CumReduceOp::Mul, 64, &[5, 17, 64]; "1-stage cumprod")]
#[test_case::test_case(CumReduceOp::Add, 600, &[10, 300, 550]; "2-stage cumsum")]
#[test_case::test_case(CumReduceOp::Mul, 600, &[10, 300, 550]; "2-stage cumprod")]
fn symbolic_2d_cumulative_matches_eager_reference(reduce: CumReduceOp, max_l: usize, lens: &[usize]) {
    use crate::Variable;
    use crate::jit::{shrink_axis, shrink_batch};

    let max_b = 3usize;
    let value = |i: usize| match reduce {
        CumReduceOp::Add => ((i % 7) as f32) - 3.0,
        CumReduceOp::Mul if i.is_multiple_of(5) => -1.0,
        CumReduceOp::Mul => 1.0,
        CumReduceOp::Max => ((i * 37) % 101) as f32 - 50.0,
    };

    for &cur_l in lens {
        let cur_b = 2usize;
        let data: Vec<f32> = (0..max_b * max_l).map(value).collect();
        let full = Tensor::from_slice(data.as_slice()).try_reshape([max_b, max_l]).unwrap();
        let b_var = Variable::new("b", 1, max_b as i64).bind(cur_b as i64).unwrap();
        let l_var = Variable::new("l", 1, max_l as i64).bind(cur_l as i64).unwrap();
        let sym = shrink_axis(&shrink_batch(&full, &b_var).unwrap(), 1, &l_var).unwrap();

        let got = match reduce {
            CumReduceOp::Add => sym.cumsum(1).unwrap(),
            CumReduceOp::Mul => sym.cumprod(1).unwrap(),
            CumReduceOp::Max => sym._split_cumalu(1, CumReduceOp::Max).unwrap(),
        };
        let got_shape = got.shape().unwrap();
        assert_eq!(got_shape.len(), 2);
        assert!(got_shape[0].is_symbolic(), "batch must stay symbolic");
        assert!(got_shape[1].is_symbolic(), "seq must stay symbolic");

        let got_contig = got.contiguous();
        let out_shape = crate::jit::OutputShape::capture(&got_contig, &[&b_var, &l_var]).unwrap();
        got_contig.realize().unwrap();
        let layout = out_shape.layout(&[cur_b as i64, cur_l as i64]).unwrap();
        let got_vals = crate::jit::to_vec_layout::<f32>(&got_contig.buffer().unwrap(), &layout).unwrap();

        let mut want = Vec::with_capacity(cur_b * cur_l);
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
                want.push(acc);
            }
        }
        assert_eq!(got_vals.len(), want.len(), "max_l={max_l}, cur_l={cur_l}");
        assert_eq!(got_vals, want, "max_l={max_l}, cur_l={cur_l}");
    }
}

#[test]
fn symbolic_cumprod_int32_matches_eager_reference() {
    use crate::Variable;
    use crate::jit::{shrink_axis, shrink_batch};

    let max_b = 3usize;
    let max_l = 12usize;
    let data: Vec<i32> = (0..max_b * max_l)
        .map(|i| {
            if i % 4 == 0 {
                2
            } else if i % 3 == 0 {
                -1
            } else {
                1
            }
        })
        .collect();
    let full = Tensor::from_slice(data.as_slice()).try_reshape([max_b, max_l]).unwrap();

    for &cur_l in &[1usize, 5, 12] {
        let cur_b = 2usize;
        let b_var = Variable::new("b", 1, max_b as i64).bind(cur_b as i64).unwrap();
        let l_var = Variable::new("l", 1, max_l as i64).bind(cur_l as i64).unwrap();
        let sym = shrink_axis(&shrink_batch(&full, &b_var).unwrap(), 1, &l_var).unwrap();

        let got = sym.cumprod(1).unwrap();
        let got_contig = got.contiguous();
        let out_shape = crate::jit::OutputShape::capture(&got_contig, &[&b_var, &l_var]).unwrap();
        got_contig.realize().unwrap();
        let layout = out_shape.layout(&[cur_b as i64, cur_l as i64]).unwrap();
        let got_vals = crate::jit::to_vec_layout::<i32>(&got_contig.buffer().unwrap(), &layout).unwrap();

        let mut want = Vec::with_capacity(cur_b * cur_l);
        for r in 0..cur_b {
            let mut acc = 1i32;
            for c in 0..cur_l {
                acc *= data[r * max_l + c];
                want.push(acc);
            }
        }
        assert_eq!(got_vals, want, "i32 cur_l={cur_l}");
    }
}

#[test]
fn symbolic_cumprod_int64_matches_eager_reference() {
    use crate::Variable;
    use crate::jit::{shrink_axis, shrink_batch};

    let max_b = 3usize;
    let max_l = 12usize;
    let data: Vec<i64> = (0..max_b * max_l)
        .map(|i| {
            if i % 4 == 0 {
                3
            } else if i % 3 == 0 {
                -1
            } else {
                1
            }
        })
        .collect();
    let full = Tensor::from_slice(data.as_slice()).try_reshape([max_b, max_l]).unwrap();

    for &cur_l in &[1usize, 5, 12] {
        let cur_b = 2usize;
        let b_var = Variable::new("b", 1, max_b as i64).bind(cur_b as i64).unwrap();
        let l_var = Variable::new("l", 1, max_l as i64).bind(cur_l as i64).unwrap();
        let sym = shrink_axis(&shrink_batch(&full, &b_var).unwrap(), 1, &l_var).unwrap();

        let got = sym.cumprod(1).unwrap();
        let got_contig = got.contiguous();
        let out_shape = crate::jit::OutputShape::capture(&got_contig, &[&b_var, &l_var]).unwrap();
        got_contig.realize().unwrap();
        let layout = out_shape.layout(&[cur_b as i64, cur_l as i64]).unwrap();
        let got_vals = crate::jit::to_vec_layout::<i64>(&got_contig.buffer().unwrap(), &layout).unwrap();

        let mut want = Vec::with_capacity(cur_b * cur_l);
        for r in 0..cur_b {
            let mut acc = 1i64;
            for c in 0..cur_l {
                acc *= data[r * max_l + c];
                want.push(acc);
            }
        }
        assert_eq!(got_vals, want, "i64 cur_l={cur_l}");
    }
}
