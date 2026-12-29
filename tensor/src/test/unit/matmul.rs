use crate::*;
use ndarray::{Array2, Array4, array};
use svod_dtype::DType;
use svod_schedule::{BeamConfig, OptStrategy, OptimizerConfig, testing::setup_test_tracing};
use test_case::test_case;

fn prep_config(optimizer: OptimizerConfig) -> PrepareConfig {
    optimizer.into()
}
fn env_config() -> PrepareConfig {
    PrepareConfig::from_env()
}

/// Helper to compare svod result against ndarray reference with tolerance.
fn assert_matmul_close(actual: &[f32], expected: &Array2<f32>, tol: f32) {
    let expected_flat: Vec<f32> = expected.iter().copied().collect();
    assert_eq!(actual.len(), expected_flat.len(), "Length mismatch: {} != {}", actual.len(), expected_flat.len());

    for (i, (a, e)) in actual.iter().zip(expected_flat.iter()).enumerate() {
        assert!((a - e).abs() < tol, "Mismatch at index {}: svod={} vs ndarray={} (diff: {})", i, a, e, (a - e).abs());
    }
}

/// Helper to run validated square matmul test for a given size.
fn run_validated_square_matmul(size: usize, tol: f32) {
    // Use prime modulos to create varied but reproducible data
    let a_data: Vec<f32> = (0..size * size).map(|x| ((x % 31) as f32) * 0.05 - 0.8).collect();
    let b_data: Vec<f32> = (0..size * size).map(|x| ((x % 37) as f32) * 0.04 - 0.7).collect();

    let a_nd = Array2::from_shape_vec((size, size), a_data).unwrap();
    let b_nd = Array2::from_shape_vec((size, size), b_data).unwrap();
    let a = Tensor::from_ndarray(&a_nd);
    let b = Tensor::from_ndarray(&b_nd);

    let config = env_config();
    let c = a.matmul(&b).unwrap();
    c.realize_with(&config).unwrap();

    let expected = a_nd.dot(&b_nd);

    assert_matmul_close(&c.as_vec::<f32>().unwrap(), &expected, tol);
}

/// Helper to run validated non-square matmul test.
fn run_validated_matmul(m: usize, k: usize, n: usize, tol: f32) {
    let a_data: Vec<f32> = (0..m * k).map(|x| ((x % 41) as f32) * 0.04 - 0.8).collect();
    let b_data: Vec<f32> = (0..k * n).map(|x| ((x % 43) as f32) * 0.035 - 0.7).collect();

    let a_nd = Array2::from_shape_vec((m, k), a_data).unwrap();
    let b_nd = Array2::from_shape_vec((k, n), b_data).unwrap();
    let a = Tensor::from_ndarray(&a_nd);
    let b = Tensor::from_ndarray(&b_nd);

    let config = env_config();
    let c = a.matmul(&b).unwrap();
    c.realize_with(&config).unwrap();

    let c_shape = c.shape().unwrap();
    assert_eq!(c_shape[0].as_const().unwrap(), m, "Output shape mismatch");
    assert_eq!(c_shape[1].as_const().unwrap(), n, "Output shape mismatch");

    let expected = a_nd.dot(&b_nd);

    assert_matmul_close(&c.as_vec::<f32>().unwrap(), &expected, tol);
}

// =========================================================================
// Validated matmul tests (codegen required)
// =========================================================================

crate::codegen_tests! {
    fn test_matmul_validated_2x2(config) {
        // Simple 2x2 matmul with known values
        let a_nd = Array2::from_shape_vec((2, 2), vec![1.0f32, 2.0, 3.0, 4.0]).unwrap();
        let b_nd = Array2::from_shape_vec((2, 2), vec![5.0f32, 6.0, 7.0, 8.0]).unwrap();

        // Compute with svod
        let a = Tensor::from_ndarray(&a_nd);
        let b = Tensor::from_ndarray(&b_nd);
        let c = a.matmul(&b).unwrap();
    c.realize_with(&config).unwrap();

        // Compute reference with ndarray
        let expected = a_nd.dot(&b_nd);

        // Expected: [[1*5+2*7, 1*6+2*8], [3*5+4*7, 3*6+4*8]] = [[19, 22], [43, 50]]
        assert_matmul_close(&c.as_vec::<f32>().unwrap(), &expected, 1e-5);
    }

    fn test_matmul_int8_returns_narrow_dtype(config) {
        // int8·int8 must return int8 (the promoted operand dtype), not the widened
        // int32 sum accumulator. [[1,2],[3,4]]·[[5,6],[7,8]] = [[19,22],[43,50]] (fit i8).
        let a = Tensor::from_ndarray(&Array2::from_shape_vec((2, 2), vec![1.0f32, 2.0, 3.0, 4.0]).unwrap())
            .cast(DType::Int8)
            ;
        let b = Tensor::from_ndarray(&Array2::from_shape_vec((2, 2), vec![5.0f32, 6.0, 7.0, 8.0]).unwrap())
            .cast(DType::Int8)
            ;
        let c = a.matmul(&b).unwrap();
        assert_eq!(c.uop().dtype(), DType::Int8, "int8 matmul must return int8, not the int32 accumulator");
        c.realize_with(&config).unwrap();
        assert_eq!(c.as_vec::<i8>().unwrap(), vec![19i8, 22, 43, 50]);
    }

    fn test_matmul_validated_3x3(config) {
        // 3x3 matmul with sequential values
        let a_data: Vec<f32> = (1..=9).map(|x| x as f32).collect();
        let b_data: Vec<f32> = (10..=18).map(|x| x as f32).collect();

        let a_nd = Array2::from_shape_vec((3, 3), a_data).unwrap();
        let b_nd = Array2::from_shape_vec((3, 3), b_data).unwrap();
        let a = Tensor::from_ndarray(&a_nd);
        let b = Tensor::from_ndarray(&b_nd);
        let c = a.matmul(&b).unwrap();
    c.realize_with(&config).unwrap();

        let expected = a_nd.dot(&b_nd);

        assert_matmul_close(&c.as_vec::<f32>().unwrap(), &expected, 1e-4);
    }

    fn test_matmul_validated_2x3_3x4(config) {
        // [2, 3] @ [3, 4] -> [2, 4]
        let a_data: Vec<f32> = (1..=6).map(|x| x as f32).collect();
        let b_data: Vec<f32> = (1..=12).map(|x| x as f32).collect();

        let a_nd = Array2::from_shape_vec((2, 3), a_data).unwrap();
        let b_nd = Array2::from_shape_vec((3, 4), b_data).unwrap();
        let a = Tensor::from_ndarray(&a_nd);
        let b = Tensor::from_ndarray(&b_nd);
        let c = a.matmul(&b).unwrap();
    c.realize_with(&config).unwrap();

        let expected = a_nd.dot(&b_nd);

        assert_matmul_close(&c.as_vec::<f32>().unwrap(), &expected, 1e-4);
    }

    fn test_matmul_validated_tall_wide(config) {
        // [4, 2] @ [2, 5] -> [4, 5]
        let a_data: Vec<f32> = (1..=8).map(|x| x as f32 * 0.5).collect();
        let b_data: Vec<f32> = (1..=10).map(|x| x as f32 * 0.3).collect();

        let a_nd = Array2::from_shape_vec((4, 2), a_data).unwrap();
        let b_nd = Array2::from_shape_vec((2, 5), b_data).unwrap();
        let a = Tensor::from_ndarray(&a_nd);
        let b = Tensor::from_ndarray(&b_nd);
        let c = a.matmul(&b).unwrap();
    c.realize_with(&config).unwrap();

        let expected = a_nd.dot(&b_nd);

        assert_matmul_close(&c.as_vec::<f32>().unwrap(), &expected, 1e-5);
    }

    fn test_matmul_validated_16x16(config) {
        // Larger matrix to test vectorization paths
        const SIZE: usize = 16;
        let a_data: Vec<f32> = (0..SIZE * SIZE).map(|x| (x as f32) * 0.1).collect();
        let b_data: Vec<f32> = (0..SIZE * SIZE).map(|x| (x as f32) * 0.05 + 1.0).collect();

        let a_nd = Array2::from_shape_vec((SIZE, SIZE), a_data).unwrap();
        let b_nd = Array2::from_shape_vec((SIZE, SIZE), b_data).unwrap();
        let a = Tensor::from_ndarray(&a_nd);
        let b = Tensor::from_ndarray(&b_nd);
        let c = a.matmul(&b).unwrap();
    c.realize_with(&config).unwrap();

        let expected = a_nd.dot(&b_nd);

        assert_matmul_close(&c.as_vec::<f32>().unwrap(), &expected, 1e-3);
    }

    fn test_matmul_validated_32x32(config) {
        // Test with 32x32 to exercise more optimization paths
        const SIZE: usize = 32;
        let a_data: Vec<f32> = (0..SIZE * SIZE).map(|x| ((x % 17) as f32) * 0.1 - 0.8).collect();
        let b_data: Vec<f32> = (0..SIZE * SIZE).map(|x| ((x % 13) as f32) * 0.15 - 0.5).collect();

        let a_nd = Array2::from_shape_vec((SIZE, SIZE), a_data).unwrap();
        let b_nd = Array2::from_shape_vec((SIZE, SIZE), b_data).unwrap();
        let a = Tensor::from_ndarray(&a_nd);
        let b = Tensor::from_ndarray(&b_nd);
        let c = a.matmul(&b).unwrap();
    c.realize_with(&config).unwrap();

        let expected = a_nd.dot(&b_nd);

        assert_matmul_close(&c.as_vec::<f32>().unwrap(), &expected, 1e-2);
    }

    fn test_dot_product_validated(config) {
        // 1D @ 1D dot product
        let a_data = [1.0f32, 2.0, 3.0, 4.0, 5.0];
        let b_data = [2.0f32, 3.0, 4.0, 5.0, 6.0];

        let a = Tensor::from_slice(a_data);
        let b = Tensor::from_slice(b_data);
        let c = a.dot(&b).unwrap();
        c.realize_with(&config).unwrap();

        // Expected: 1*2 + 2*3 + 3*4 + 4*5 + 5*6 = 2 + 6 + 12 + 20 + 30 = 70
        let expected: f32 = a_data.iter().zip(b_data.iter()).map(|(a, b)| a * b).sum();

        assert_eq!(c.shape().unwrap().len(), 0, "Dot product should be scalar");
        let result = c.as_vec::<f32>().unwrap();
        assert!((result[0] - expected).abs() < 1e-5, "Expected {}, got {}", expected, result[0]);
    }

    fn test_vector_matrix_validated(config) {
        // [4] @ [4, 3] -> [3]
        let v_data = [1.0f32, 2.0, 3.0, 4.0];
        let m_data: Vec<f32> = (1..=12).map(|x| x as f32).collect();

        let v = Tensor::from_slice(v_data);
        let m_nd = Array2::from_shape_vec((4, 3), m_data).unwrap();
        let m = Tensor::from_ndarray(&m_nd);
        let c = v.dot(&m).unwrap();
        c.realize_with(&config).unwrap();

        // ndarray: need to treat vector as [1, 4] @ [4, 3] -> [1, 3], then squeeze
        let v_nd = ndarray::Array1::from_vec(v_data.to_vec());
        let expected = v_nd.dot(&m_nd);

        assert_eq!(c.shape().unwrap()[0].as_const().unwrap(), 3);
        let svod_result = c.as_vec::<f32>().unwrap();
        for (i, (a, e)) in svod_result.iter().zip(expected.iter()).enumerate() {
            assert!((a - e).abs() < 1e-5, "Mismatch at index {}: {} != {}", i, a, e);
        }
    }

    fn test_matrix_vector_validated(config) {
        // [3, 4] @ [4] -> [3]
        let m_data: Vec<f32> = (1..=12).map(|x| x as f32).collect();
        let v_data = [1.0f32, 2.0, 3.0, 4.0];

        let m_nd = Array2::from_shape_vec((3, 4), m_data).unwrap();
        let m = Tensor::from_ndarray(&m_nd);
        let v = Tensor::from_slice(v_data);
        let c = m.dot(&v).unwrap();
        c.realize_with(&config).unwrap();

        let v_nd = ndarray::Array1::from_vec(v_data.to_vec());
        let expected = m_nd.dot(&v_nd);

        assert_eq!(c.shape().unwrap()[0].as_const().unwrap(), 3);
        let svod_result = c.as_vec::<f32>().unwrap();
        for (i, (a, e)) in svod_result.iter().zip(expected.iter()).enumerate() {
            assert!((a - e).abs() < 1e-5, "Mismatch at index {}: {} != {}", i, a, e);
        }
    }

    fn test_matmul_identity_validated(config) {
        // A @ I = A
        let a_data: Vec<f32> = (1..=16).map(|x| x as f32).collect();
        let identity_data = vec![1.0f32, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0];

        let a_nd = Array2::from_shape_vec((4, 4), a_data.clone()).unwrap();
        let i_nd = Array2::from_shape_vec((4, 4), identity_data).unwrap();
        let a = Tensor::from_ndarray(&a_nd);
        let i = Tensor::from_ndarray(&i_nd);
        let c = a.matmul(&i).unwrap();
        c.realize_with(&config).unwrap();
        let svod_result = c.as_vec::<f32>().unwrap();

        // Result should equal original A
        for (i, (actual, expected)) in svod_result.iter().zip(a_data.iter()).enumerate() {
            assert!((actual - expected).abs() < 1e-5, "Mismatch at index {}: {} != {}", i, actual, expected);
        }
    }

    fn test_matmul_negative_values_validated(config) {
        // Test with negative values to ensure sign handling
        let a_nd = Array2::from_shape_vec((2, 3), vec![-1.0f32, 2.0, -3.0, 4.0, -5.0, 6.0]).unwrap();
        let b_nd = Array2::from_shape_vec((3, 2), vec![1.0f32, -2.0, 3.0, -4.0, 5.0, -6.0]).unwrap();

        let a = Tensor::from_ndarray(&a_nd);
        let b = Tensor::from_ndarray(&b_nd).try_transpose(0, 1).unwrap();
        let b = b.try_transpose(0, 1).unwrap(); // Back to [3, 2] but contiguous
        let c = a.matmul(&b).unwrap();
    c.realize_with(&config).unwrap();

        let expected = a_nd.dot(&b_nd);

        assert_matmul_close(&c.as_vec::<f32>().unwrap(), &expected, 1e-5);
    }
}

// ========== Shape Tests ==========

/// `dot` output shape per operand-rank combination. Values are validated by the
/// `*_validated` cases above; this table pins the lazy, pre-realize shape.
#[test_case(&[2, 2], &[2, 2], &[2, 2]; "2d square")]
#[test_case(&[2, 3], &[3, 4], &[2, 4]; "2d non-square")]
#[test_case(&[3], &[3], &[]; "1d dot product is scalar")]
#[test_case(&[3], &[3, 4], &[4]; "vector times matrix")]
#[test_case(&[2, 3], &[3], &[2]; "matrix times vector")]
#[test_case(&[2, 3, 4], &[2, 4, 5], &[2, 3, 5]; "batched")]
fn test_dot_output_shape(a: &[usize], b: &[usize], expected: &[usize]) {
    let a = Tensor::zeros(a, DType::Float32);
    let b = Tensor::zeros(b, DType::Float32);
    let shape = a.dot(&b).unwrap().shape().unwrap().iter().map(|d| d.as_const().unwrap()).collect::<Vec<_>>();
    assert_eq!(shape, expected);
}

/// A 1D weight is an elementwise multiply, not a matmul.
#[test_case(&[1, 3], &[2, 3], true, &[1, 2]; "with bias")]
#[test_case(&[1, 3], &[2, 3], false, &[1, 2]; "without bias")]
#[test_case(&[4, 3], &[2, 3], false, &[4, 2]; "batched")]
#[test_case(&[3], &[3], false, &[3]; "1d weight")]
fn test_linear_output_shape(input: &[usize], weight: &[usize], bias: bool, expected: &[usize]) {
    let input = Tensor::zeros(input, DType::Float32);
    let weight = Tensor::zeros(weight, DType::Float32);
    let result = match bias {
        true => {
            let out = weight.shape().unwrap()[0].as_const().unwrap();
            let bias = Tensor::zeros(&[out], DType::Float32);
            input.linear().weight(&weight).bias(&bias).call().unwrap()
        }
        false => input.linear().weight(&weight).call().unwrap(),
    };
    let shape = result.shape().unwrap().iter().map(|d| d.as_const().unwrap()).collect::<Vec<_>>();
    assert_eq!(shape, expected);
}

// ========== Edge Cases ==========

#[test]
fn test_matmul_error_0d() {
    let scalar = Tensor::from_ndarray(&ndarray::Array0::<f32>::from_elem((), 1.0));
    let vector = Tensor::from_slice([1.0f32, 2.0, 3.0]);

    // 0D tensors not supported
    assert!(scalar.dot(&vector).is_err());
    assert!(vector.dot(&scalar).is_err());
}

#[test]
fn test_matmul_error_shape_mismatch() {
    // [2, 3] @ [4, 5] - inner dimensions don't match
    let a = Tensor::from_ndarray(&Array2::<f32>::ones((2, 3)));
    let b = Tensor::from_ndarray(&Array2::<f32>::ones((4, 5)));

    let result = a.dot(&b);
    assert!(result.is_err());
}

// ========== Dtype Tests ==========

#[test]
fn test_matmul_dtype_promotion() {
    let a = Tensor::from_ndarray(&array![[1i32, 2], [3, 4]]);
    let b = Tensor::from_ndarray(&array![[5.0f32, 6.0], [7.0, 8.0]]);

    let c = a.dot(&b).unwrap();
    // Result should be promoted to float32
    assert_eq!(c.uop().dtype(), DType::Float32);
}

#[test]
fn test_matmul_explicit_dtype() {
    let a = Tensor::from_ndarray(&array![[1.0f32, 2.0], [3.0, 4.0]]);
    let b = Tensor::from_ndarray(&array![[5.0f32, 6.0], [7.0, 8.0]]);

    // Use float64 accumulation
    let c = a.matmul_with().other(&b).dtype(DType::Float64).call().unwrap();
    assert_eq!(c.uop().dtype(), DType::Float64);
}

crate::codegen_tests! {
    /// A wider integer accumulator must not wrap the products: `127 * 2` is
    /// 254, not -2, on every backend (LLVM emits `mul i8` unless the operands
    /// are widened first; C hid the wrap behind integer promotion).
    fn test_matmul_int8_products_do_not_wrap(config) {
        let a = Tensor::from_ndarray(&array![[127i8, -64, 32, 0]]);
        let b = Tensor::from_ndarray(&array![[2i8], [-1], [0], [1]]);
        let c = a.matmul_with().other(&b).dtype(DType::Int32).call().unwrap();
        assert_eq!(c.uop().dtype(), DType::Int32);
        c.realize_with(&config).unwrap();
        assert_eq!(c.as_vec::<i32>().unwrap(), vec![318]);
    }

    /// Narrow integer arithmetic wraps at its own width on every backend before
    /// a widening cast sees it: `neg` is a product with a wrapped `-1`, and C
    /// evaluates `signed char` arithmetic at `int` width unless told otherwise.
    fn test_narrow_int_arithmetic_wraps_before_widening(config) {
        let realized = |t: Tensor| {
            let t = t.cast(DType::Int32);
            t.realize_with(&config).unwrap();
            t.as_vec::<i32>().unwrap()
        };
        let u8s = Tensor::from_slice([1u8, 2, 200]);
        assert_eq!(realized(u8s.neg()), vec![255, 254, 56]);
        assert_eq!(realized(u8s.try_sub(Tensor::from_slice([2u8, 1, 100])).unwrap()), vec![255, 1, 100]);
        assert_eq!(realized(u8s.try_shl(Tensor::from_slice([4u8, 4, 4])).unwrap()), vec![16, 32, 128]);
        let i8s = Tensor::from_slice([100i8, -128, 127]);
        assert_eq!(realized(i8s.try_add(&i8s).unwrap()), vec![-56, 0, -2]);
    }

    /// The same widening reaches `conv`: an int8 1x1 convolution with an int32
    /// accumulator forms int32 products.
    fn test_conv_int8_products_do_not_wrap(config) {
        let x = Tensor::from_ndarray(&Array4::from_shape_fn((1, 4, 1, 1), |(_, c, _, _)| [127i8, -64, 32, 0][c]));
        let w = Tensor::from_ndarray(&Array4::from_shape_fn((1, 4, 1, 1), |(_, c, _, _)| [2i8, -1, 0, 1][c]));
        let y = x.conv2d().weight(&w).acc_dtype(DType::Int32).call().unwrap();
        y.realize_with(&config).unwrap();
        assert_eq!(y.as_vec::<i32>().unwrap(), vec![318]);
    }
}

crate::codegen_tests! {
    /// A tensor-core-shaped int8 GEMM (every axis a multiple of 16) with
    /// products that overflow int8 and int16: every backend must match the
    /// int32 reference, and an RDNA3 GPU must get there through the integer WMMA.
    fn test_matmul_int8_tensor_core_shapes_match_reference(config) {
        let a_nd = Array2::from_shape_fn((16, 16), |(m, k)| ((m * 16 + k) * 37 + 11) as i32 % 256 - 128);
        let b_nd = Array2::from_shape_fn((16, 16), |(k, n)| ((k * 16 + n) * 91 + 5) as i32 % 256 - 128);
        let a = Tensor::from_ndarray(&a_nd.mapv(|v| v as i8));
        let b = Tensor::from_ndarray(&b_nd.mapv(|v| v as i8));
        let build = || a.matmul_with().other(&b).dtype(DType::Int32).call().unwrap();

        let c = build();
        c.realize_with(&config).unwrap();
        assert_eq!(c.as_vec::<i32>().unwrap(), a_nd.dot(&b_nd).iter().copied().collect::<Vec<i32>>());
    }
}

#[test]
fn test_beam_search_matmul() {
    // Test beam search optimization for matmul - reproduces float vector index bug
    let size = 512; // Original size that triggered the bug
    let a = Tensor::from_ndarray(
        &Array2::from_shape_vec((size, size), (0..size * size).map(|i| (i as f32) * 0.01).collect()).unwrap(),
    );
    let b = Tensor::from_ndarray(
        &Array2::from_shape_vec((size, size), (0..size * size).map(|i| (i as f32) * 0.01).collect()).unwrap(),
    );
    let c = a.matmul(&b).unwrap();

    // Use width=2 for reasonable test time. Disable disk cache to avoid stale results
    // from previous runs affecting correctness (beam cache is keyed by AST hash, but
    // the post-optimization pipeline may have changed).
    let beam_config = prep_config(
        OptimizerConfig::builder()
            .strategy(OptStrategy::Beam { width: 2 })
            .beam(BeamConfig::builder().disable_cache(true).build())
            .build(),
    );

    c.prepare_with(&beam_config).expect("beam search prepare should succeed");
}

/// All-ones operands: every output element is exactly `size`, so a mis-tiled
/// vectorization or upcast shows up as a wrong sum rather than a wrong shape.
#[test_case(64; "64x64")]
#[test_case(512; "512x512")]
fn test_matmul_ones_is_exactly_the_inner_dimension(size: usize) {
    let a = Tensor::from_ndarray(&Array2::<f32>::ones((size, size)));
    let b = Tensor::from_ndarray(&Array2::<f32>::ones((size, size)));
    let c = a.matmul(&b).unwrap();
    // from_env() so SVOD_OUTPUT_UPCAST and friends still steer the kernel.
    c.realize_with(&env_config()).unwrap();

    let result = c.as_vec::<f32>().unwrap();
    assert_eq!(result.len(), size * size);
    assert!(result.iter().all(|value| (value - size as f32).abs() < 0.01), "got {}", result[0]);
}

// ========== Validated Matmul Tests (64x64 with env_config) ==========

#[test]
fn test_matmul_validated_64x64() {
    // 64x64 test with varied data
    const SIZE: usize = 64;
    let a_data: Vec<f32> = (0..SIZE * SIZE).map(|x| ((x as f32) * 0.01).sin()).collect();
    let b_data: Vec<f32> = (0..SIZE * SIZE).map(|x| ((x as f32) * 0.02).cos()).collect();

    let a_nd = Array2::from_shape_vec((SIZE, SIZE), a_data).unwrap();
    let b_nd = Array2::from_shape_vec((SIZE, SIZE), b_data).unwrap();
    let a = Tensor::from_ndarray(&a_nd);
    let b = Tensor::from_ndarray(&b_nd);

    let config = env_config();
    let c = a.matmul(&b).unwrap();
    c.realize_with(&config).unwrap();

    let expected = a_nd.dot(&b_nd);

    // Larger tolerance for accumulated floating point error
    assert_matmul_close(&c.as_vec::<f32>().unwrap(), &expected, 1e-1);
}

// ========== Large Dimension Validated Tests ==========

// Square matrix tests with increasing sizes
#[test_case(128, 0.5; "128x128")]
#[test_case(256, 1.0; "256x256")]
#[test_case(500, 1.5; "500x500 non-power-of-2")]
#[test_case(512, 2.0; "512x512")]
#[test_case(1024, 3.0; "1024x1024")]
fn test_matmul_validated_square(size: usize, tol: f32) {
    setup_test_tracing();
    run_validated_square_matmul(size, tol);
}

// Non-square matrix tests
#[test_case(512, 256, 384, 2.0; "512x256 @ 256x384")]
#[test_case(1024, 64, 128, 1.0; "1024x64 @ 64x128 tall-skinny")]
#[test_case(64, 512, 64, 1.5; "64x512 @ 512x64 wide")]
#[test_case(256, 1024, 256, 2.5; "256x1024 @ 1024x256 large-K")]
#[test_case(2, 384, 51865, 0.05; "2x384 @ 384x51865 whisper logits")]
#[test_case(1, 512, 10007, 0.05; "1x512 @ 512x10007 prime vocabulary")]
#[test_case(2, 64, 10007, 0.01; "2x64 @ 64x10007 prime vocabulary")]
fn test_matmul_validated_non_square(m: usize, k: usize, n: usize, tol: f32) {
    run_validated_matmul(m, k, n, tol);
}
