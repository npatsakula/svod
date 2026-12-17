use crate::*;
use ndarray::{Array2, Array4, array};
use svod_dtype::DType;
use svod_ir::ops;
use svod_schedule::{
    BeamConfig, HeuristicsConfig, OptStrategy, OptimizerConfig, TcOptLevel, TcSelect, testing::setup_test_tracing,
};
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

        let plan = build().prepare_with(&config).unwrap();
        let rdna3 = match a.device() {
            DeviceSpec::Amd { device_id } => svod_device::registry::resolve_amd_arch_from_topology(device_id)
                .is_ok_and(|arch| !arch.is_cdna() && !arch.is_rdna4()),
            _ => false,
        };
        if rdna3 {
            assert!(
                plan.kernels().any(|kernel| kernel.code.contains("llvm.amdgcn.wmma.i32.16x16x16.iu8")),
                "rdna3 must lower the widened int8 GEMM through the integer WMMA"
            );
        }

        let c = build();
        c.realize_with(&config).unwrap();
        assert_eq!(c.as_vec::<i32>().unwrap(), a_nd.dot(&b_nd).iter().copied().collect::<Vec<i32>>());
    }
}

// =========================================================================
// AMD tensor-core lowering. Compile-only: every test below stops at LLVM text
// (plus an ELF check when an amdgpu target is installed) and never opens a GPU.
// =========================================================================

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;
use svod_dtype::{AmdArch, DeviceSpec};
use svod_ir::{BinaryOp, ConstValue, Op, RendererDevice, UOp};
use svod_schedule::{OptimizerRenderer, optimize_kernel_with_config};

/// The single kernel AST the scheduler produces for `a·b` accumulating in `out`.
fn matmul_kernel_ast(a_shape: &[usize], b_shape: &[usize], in_dtype: DType, out: DType) -> Arc<UOp> {
    fused_matmul_kernel_ast(a_shape, b_shape, in_dtype, out, |a| a)
}

/// Like [`matmul_kernel_ast`], with `producer` applied to `a` before the matmul.
fn fused_matmul_kernel_ast(
    a_shape: &[usize],
    b_shape: &[usize],
    in_dtype: DType,
    out: DType,
    producer: impl Fn(Tensor) -> Tensor,
) -> Arc<UOp> {
    let a = producer(Tensor::empty(a_shape, in_dtype.clone()));
    let b = Tensor::empty(b_shape, in_dtype);
    let c = a.matmul_with().other(&b).dtype(out).call().expect("tensor matmul");
    production_kernel_ast(c)
}

fn production_pre_schedule(output: Tensor) -> crate::schedule::PreSchedule {
    let rangeified = svod_schedule::rangeify_with_map(UOp::sink(vec![output.uop().contiguous()]))
        .expect("rangeify production graph");
    let (kernel_graph, _) = svod_schedule::try_get_kernel_graph(rangeified.sink).expect("split kernels");
    crate::schedule::create_pre_schedule(kernel_graph).expect("prepare tensor schedule")
}

fn production_kernel_ast(output: Tensor) -> Arc<UOp> {
    let pre = production_pre_schedule(output);
    assert_eq!(pre.items.len(), 1, "production graph must remain one tensor kernel");
    pre.items[0].ast.clone()
}

fn narrow_storage(values: &[f32], dtype: &DType) -> Vec<u16> {
    let scalar = dtype.scalar().unwrap();
    values
        .iter()
        .map(|value| {
            let committed = svod_dtype::cast::commit_float(*value as f64, scalar).unwrap();
            svod_dtype::cast::committed_float_bits(committed, scalar).unwrap() as u16
        })
        .collect()
}

fn narrow_float(bits: u16, dtype: &DType) -> f32 {
    if *dtype == DType::Float16 {
        svod_dtype::cast::f16_bits_to_float(bits) as f32
    } else {
        f32::from_bits(u32::from(bits) << 16)
    }
}

fn narrow_tensor(values: &[f32], shape: &[usize], dtype: DType) -> Tensor {
    let bits = narrow_storage(values, &dtype);
    let bytes = bits.iter().flat_map(|bits| bits.to_le_bytes()).collect::<Vec<_>>();
    Tensor::from_raw_bytes(&bytes, shape, dtype).unwrap()
}

fn narrow_output(plan: &svod_runtime::ExecutionPlan, elements: usize) -> Vec<u16> {
    let mut bytes = vec![0u8; elements * 2];
    plan.output_buffer().unwrap().copyout_prefix(&mut bytes).unwrap();
    bytes.chunks_exact(2).map(|bytes| u16::from_le_bytes([bytes[0], bytes[1]])).collect()
}

fn narrow_expectation(a: &[u16], b: &[u16], m: usize, n: usize, k: usize, dtype: &DType) -> Vec<u16> {
    let scalar = dtype.scalar().unwrap();
    let mut output = vec![0u16; m * n];
    let workers = std::thread::available_parallelism().map_or(1, usize::from).min(16).min(m);
    let rows_per_worker = m.div_ceil(workers);
    std::thread::scope(|scope| {
        for (chunk, output) in output.chunks_mut(rows_per_worker * n).enumerate() {
            let first_row = chunk * rows_per_worker;
            scope.spawn(move || {
                for (offset, output) in output.chunks_exact_mut(n).enumerate() {
                    let row = first_row + offset;
                    for (column, output) in output.iter_mut().enumerate() {
                        let sum = (0..k).fold(0.0f32, |sum, reduction| {
                            sum + narrow_float(a[row * k + reduction], dtype)
                                * narrow_float(b[reduction * n + column], dtype)
                        });
                        *output = svod_dtype::cast::committed_float_bits(
                            svod_dtype::cast::commit_float(sum as f64, scalar).unwrap(),
                            scalar,
                        )
                        .unwrap() as u16;
                    }
                }
            });
        }
    });
    output
}

fn execute_narrow(plan: &svod_runtime::ExecutionPlan) {
    plan.execute().unwrap();
    plan.output_buffer().unwrap().synchronize().unwrap();
}

fn fill_narrow_sentinel(plan: &svod_runtime::ExecutionPlan, elements: usize) {
    let mut output = plan.output_buffer().unwrap().clone();
    output.copyin(&vec![0xcdu8; elements * 2]).unwrap();
}

fn check_narrow_cube_plan(
    a: &Tensor,
    b: &Tensor,
    m: usize,
    n: usize,
    k: usize,
    dtype: DType,
    a_values: &[Vec<f32>],
    b_values: &[Vec<f32>],
) -> svod_runtime::ExecutionPlan {
    let config = env_config();
    let build = || a.matmul(b).unwrap();
    assert_eq!(build().uop().dtype(), dtype);
    let production = production_kernel_ast(build());
    let decision = svod_codegen::ascend::cube::plan_kernel_detailed(
        &production,
        &svod_codegen::ascend::cube::CubeTarget::ascend_910b3().with_automatic_tile(),
    );
    assert!(
        matches!(decision, svod_codegen::ascend::cube::CubePlanDecision::Claimed(_)),
        "production Cube decline: {decision:?}\n{}",
        production.tree()
    );
    let plan = build().prepare_with(&config).unwrap();
    assert_eq!(plan.kernels().count(), 1);
    let code = &plan.kernels().next().unwrap().code;
    assert!(code.contains("__cube__"), "16-bit matmul did not select Cube:\n{code}");
    assert!(code.contains("tile=16x16x16"), "{code}");
    assert!(code.contains("accumulator=Scalar(Float32)"), "{code}");
    assert!(plan.kernels().all(|kernel| kernel.sequence.is_none()), "16-bit SiLU composition is not yet legal");

    let a_bits = a_values.iter().map(|values| narrow_storage(values, &dtype)).collect::<Vec<_>>();
    let b_bits = b_values.iter().map(|values| narrow_storage(values, &dtype)).collect::<Vec<_>>();
    let mut first = Vec::new();
    for set in 0..2 {
        a.buffer()
            .unwrap()
            .copyin(&a_bits[set].iter().flat_map(|bits| bits.to_le_bytes()).collect::<Vec<_>>())
            .unwrap();
        b.buffer()
            .unwrap()
            .copyin(&b_bits[set].iter().flat_map(|bits| bits.to_le_bytes()).collect::<Vec<_>>())
            .unwrap();
        fill_narrow_sentinel(&plan, m * n);
        execute_narrow(&plan);
        let got = narrow_output(&plan, m * n);
        assert!(!got.iter().any(|bits| *bits == 0xcdcd), "output contains an unwritten sentinel");
        let expected = narrow_expectation(&a_bits[set], &b_bits[set], m, n, k, &dtype);
        for (index, (got, expected)) in got.iter().zip(&expected).enumerate() {
            let got_float = narrow_float(*got, &dtype);
            let expected_float = narrow_float(*expected, &dtype);
            if expected_float.is_nan() {
                assert!(got_float.is_nan(), "{dtype:?} output {index} should be NaN");
            } else {
                assert_eq!(got, expected, "{dtype:?} output {index}: got {got_float}, expected {expected_float}");
            }
        }
        first.push(got);
    }
    for iteration in 0..20 {
        let set = iteration % 2;
        a.buffer()
            .unwrap()
            .copyin(&a_bits[set].iter().flat_map(|bits| bits.to_le_bytes()).collect::<Vec<_>>())
            .unwrap();
        b.buffer()
            .unwrap()
            .copyin(&b_bits[set].iter().flat_map(|bits| bits.to_le_bytes()).collect::<Vec<_>>())
            .unwrap();
        fill_narrow_sentinel(&plan, m * n);
        execute_narrow(&plan);
        assert_eq!(narrow_output(&plan, m * n), first[set], "non-bit-exact 16-bit stress replay");
    }
    plan
}

fn batched_narrow_expectation(
    a: &[u16],
    a_shape: &[usize],
    b: &[u16],
    b_shape: &[usize],
    m: usize,
    n: usize,
    k: usize,
    dtype: &DType,
) -> Vec<u16> {
    let a_batch = if a_shape.len() == 1 { &[][..] } else { &a_shape[..a_shape.len() - 2] };
    let b_batch = if b_shape.len() == 1 { &[][..] } else { &b_shape[..b_shape.len() - 2] };
    let rank = a_batch.len().max(b_batch.len());
    let output_batch = (0..rank)
        .map(|axis| {
            let a_extent = a_batch.get(axis + a_batch.len().saturating_sub(rank)).copied().unwrap_or(1);
            let b_extent = b_batch.get(axis + b_batch.len().saturating_sub(rank)).copied().unwrap_or(1);
            assert!(a_extent == b_extent || a_extent == 1 || b_extent == 1);
            a_extent.max(b_extent)
        })
        .collect::<Vec<_>>();
    let batches = output_batch.iter().product::<usize>();
    let scalar = dtype.scalar().unwrap();
    let mut output = vec![0u16; batches * m * n];
    for batch in 0..batches {
        let mut remaining = batch;
        let mut coordinates = vec![0; rank];
        for axis in (0..rank).rev() {
            coordinates[axis] = remaining % output_batch[axis];
            remaining /= output_batch[axis];
        }
        let batch_offset = |shape: &[usize]| {
            let prefix = if shape.len() == 1 { &[][..] } else { &shape[..shape.len() - 2] };
            let offset = rank - prefix.len();
            prefix.iter().enumerate().fold(0usize, |flat, (axis, extent)| {
                flat * extent + if *extent == 1 { 0 } else { coordinates[offset + axis] }
            })
        };
        let a_batch = batch_offset(a_shape);
        let b_batch = batch_offset(b_shape);
        for row in 0..m {
            for column in 0..n {
                let sum = (0..k).fold(0.0f32, |sum, reduction| {
                    sum + narrow_float(a[(a_batch * m + row) * k + reduction], dtype)
                        * narrow_float(b[(b_batch * k + reduction) * n + column], dtype)
                });
                output[(batch * m + row) * n + column] = svod_dtype::cast::committed_float_bits(
                    svod_dtype::cast::commit_float(sum as f64, scalar).unwrap(),
                    scalar,
                )
                .unwrap() as u16;
            }
        }
    }
    output
}

fn check_batched_narrow_cube_plan(
    a: &Tensor,
    b: &Tensor,
    m: usize,
    n: usize,
    k: usize,
    dtype: DType,
    a_values: &[Vec<f32>],
    b_values: &[Vec<f32>],
) {
    let config = env_config();
    let build = || a.matmul(b).unwrap();
    let output_shape = build().shape().unwrap().iter().map(|dim| dim.as_const().unwrap()).collect::<Vec<_>>();
    let output_elements = output_shape.iter().product::<usize>();
    let production = production_kernel_ast(build());
    let decision = svod_codegen::ascend::cube::plan_kernel_detailed(
        &production,
        &svod_codegen::ascend::cube::CubeTarget::ascend_910b3().with_automatic_tile(),
    );
    assert!(
        matches!(decision, svod_codegen::ascend::cube::CubePlanDecision::Claimed(_)),
        "batched production Cube decline: {decision:?}\n{}",
        production.tree()
    );
    let optimized =
        svod_schedule::optimizer::apply_pre_optimization(production.clone()).expect("pre-optimize batched production");
    let optimized_decision = svod_codegen::ascend::cube::plan_kernel_detailed(
        &optimized,
        &svod_codegen::ascend::cube::CubeTarget::ascend_910b3().with_automatic_tile(),
    );
    assert!(
        matches!(optimized_decision, svod_codegen::ascend::cube::CubePlanDecision::Claimed(_)),
        "optimized batched Cube decline: {optimized_decision:?}\n{}",
        optimized.tree()
    );
    let plan = build().prepare_with(&config).unwrap();
    assert_eq!(plan.kernels().count(), 1);
    let code = &plan.kernels().next().unwrap().code;
    assert!(code.contains("__cube__"), "batched {dtype:?} matmul did not select Cube:\n{code}");
    assert!(code.contains("tile=16x16x16"), "{code}");
    let a_bits = a_values.iter().map(|values| narrow_storage(values, &dtype)).collect::<Vec<_>>();
    let b_bits = b_values.iter().map(|values| narrow_storage(values, &dtype)).collect::<Vec<_>>();
    let mut first = Vec::new();
    for iteration in 0..22 {
        let set = iteration % 2;
        for (tensor, bits) in [(a, &a_bits[set]), (b, &b_bits[set])] {
            tensor
                .buffer()
                .unwrap()
                .copyin(&bits.iter().flat_map(|bits| bits.to_le_bytes()).collect::<Vec<_>>())
                .unwrap();
        }
        fill_narrow_sentinel(&plan, output_elements);
        execute_narrow(&plan);
        let got = narrow_output(&plan, output_elements);
        assert!(!got.iter().any(|bits| *bits == 0xcdcd), "output contains an unwritten sentinel");
        let expected = batched_narrow_expectation(
            &a_bits[set],
            &a.shape().unwrap().iter().map(|dim| dim.as_const().unwrap()).collect::<Vec<_>>(),
            &b_bits[set],
            &b.shape().unwrap().iter().map(|dim| dim.as_const().unwrap()).collect::<Vec<_>>(),
            m,
            n,
            k,
            &dtype,
        );
        for (index, (got, expected)) in got.iter().zip(&expected).enumerate() {
            let got_float = narrow_float(*got, &dtype);
            let expected_float = narrow_float(*expected, &dtype);
            if expected_float.is_nan() {
                assert!(got_float.is_nan(), "{dtype:?} output {index} should be NaN");
            } else {
                assert_eq!(
                    got, expected,
                    "{dtype:?} output {index} at iteration {iteration}: got {got_float}, expected {expected_float}\n{code}"
                );
            }
        }
        if iteration < 2 {
            first.push(got);
        } else {
            assert_eq!(got, first[set], "non-bit-exact batched 16-bit stress replay");
        }
    }
}

#[test_case(DType::Float16; "f16")]
#[test_case(DType::BFloat16; "bf16")]
fn test_matmul_ascend_cube_16bit_batched_and_broadcast(dtype: DType) {
    if !matches!(Tensor::from_slice([0.0f32]).device(), DeviceSpec::Ascend { .. })
        || !std::env::var("SVOD_ASCEND_CUBE").is_ok_and(|value| value == "1")
    {
        eprintln!("skipped: Ascend Cube is not enabled");
        return;
    }
    for (a_shape, b_shape, m, n, k) in [
        (vec![1, 1, 1], vec![1, 1, 1], 1, 1, 1),
        (vec![2, 16, 8], vec![2, 8, 16], 16, 16, 8),
        (vec![3, 17, 7], vec![3, 7, 47], 17, 47, 7),
        (vec![2, 3, 16, 8], vec![2, 3, 8, 16], 16, 16, 8),
        (vec![16, 8], vec![2, 8, 16], 16, 16, 8),
        (vec![2, 16, 8], vec![8, 16], 16, 16, 8),
        (vec![2, 1, 16, 8], vec![1, 3, 8, 16], 16, 16, 8),
        (vec![8], vec![2, 8, 16], 1, 16, 8),
        (vec![2, 16, 8], vec![8], 16, 1, 8),
    ] {
        let a_elements = a_shape.iter().product::<usize>();
        let b_elements = b_shape.iter().product::<usize>();
        let data =
            |count, phase| (0..count).map(|index| ((index * 7 + phase) % 17) as f32 / 32.0 - 0.25).collect::<Vec<_>>();
        let a = data(a_elements, 0);
        let b = data(b_elements, 3);
        let changed_a = a.iter().map(|value| value + 0.03125).collect::<Vec<_>>();
        let changed_b = b.iter().map(|value| value - 0.03125).collect::<Vec<_>>();
        check_batched_narrow_cube_plan(
            &narrow_tensor(&a, &a_shape, dtype.clone()),
            &narrow_tensor(&b, &b_shape, dtype.clone()),
            m,
            n,
            k,
            dtype.clone(),
            &[a, changed_a],
            &[b, changed_b],
        );
    }
}

fn batched_f32_expectation(
    a: &[f32],
    a_shape: &[usize],
    b: &[f32],
    b_shape: &[usize],
    m: usize,
    n: usize,
    k: usize,
) -> Vec<f32> {
    let a_batch = if a_shape.len() == 1 { &[][..] } else { &a_shape[..a_shape.len() - 2] };
    let b_batch = if b_shape.len() == 1 { &[][..] } else { &b_shape[..b_shape.len() - 2] };
    let rank = a_batch.len().max(b_batch.len());
    let output_batch = (0..rank)
        .map(|axis| {
            let a_extent = a_batch.get(axis + a_batch.len().saturating_sub(rank)).copied().unwrap_or(1);
            let b_extent = b_batch.get(axis + b_batch.len().saturating_sub(rank)).copied().unwrap_or(1);
            a_extent.max(b_extent)
        })
        .collect::<Vec<_>>();
    let batches = output_batch.iter().product::<usize>();
    let mut output = vec![0.0f32; batches * m * n];
    for batch in 0..batches {
        let mut remaining = batch;
        let mut coordinates = vec![0; rank];
        for axis in (0..rank).rev() {
            coordinates[axis] = remaining % output_batch[axis];
            remaining /= output_batch[axis];
        }
        let batch_offset = |shape: &[usize]| {
            let prefix = if shape.len() == 1 { &[][..] } else { &shape[..shape.len() - 2] };
            let offset = rank - prefix.len();
            prefix.iter().enumerate().fold(0usize, |flat, (axis, extent)| {
                flat * extent + if *extent == 1 { 0 } else { coordinates[offset + axis] }
            })
        };
        let a_batch = batch_offset(a_shape);
        let b_batch = batch_offset(b_shape);
        for row in 0..m {
            for column in 0..n {
                let mut sum = 0.0f64;
                for reduction in 0..k {
                    sum += a[(a_batch * m + row) * k + reduction] as f64
                        * b[(b_batch * k + reduction) * n + column] as f64;
                }
                output[(batch * m + row) * n + column] = sum as f32;
            }
        }
    }
    output
}

fn check_batched_f32_cube_plan(
    a: &Tensor,
    b: &Tensor,
    m: usize,
    n: usize,
    k: usize,
    a_values: &[Vec<f32>],
    b_values: &[Vec<f32>],
) {
    let config = env_config();
    let build = || a.matmul(b).unwrap();
    let output = build();
    let output_shape = output.shape().unwrap().iter().map(|dim| dim.as_const().unwrap()).collect::<Vec<_>>();
    let output_elements = output_shape.iter().product::<usize>();
    let production = production_kernel_ast(output);
    let analysis = svod_schedule::optimizer::matmul::analyze_matmul(&production);
    assert_eq!(analysis.candidates.len(), 1, "{:?}\n{}", analysis.declines, production.tree());
    let mut plan = build().prepare_with(&config).unwrap();
    assert_eq!(plan.kernels().count(), 1);
    let code = plan.kernels().next().unwrap().code.clone();
    assert!(code.contains("__cube__"), "batched f32 matmul did not select Cube:\n{code}");
    let inputs = [a, b].map(|input| {
        let id = input.buffer().unwrap().id();
        plan.buffers().iter().position(|buffer| buffer.id() == id).unwrap()
    });
    let mut first = Vec::new();
    for iteration in 0..22 {
        let set = iteration % 2;
        for (&index, values) in inputs.iter().zip([&a_values[set], &b_values[set]]) {
            let bytes = unsafe { std::slice::from_raw_parts(values.as_ptr().cast::<u8>(), values.len() * 4) };
            plan.buffer_at_mut(index).unwrap().copyin_at(0, bytes).unwrap();
        }
        let output = plan.output_buffer_idx().unwrap();
        plan.buffer_at_mut(output).unwrap().copyin_at(0, &vec![0xcdu8; output_elements * 4]).unwrap();
        plan.execute().unwrap();
        plan.output_buffer().unwrap().synchronize().unwrap();
        let got = copy_plan_f32_output(&plan, output_elements);
        assert!(!got.iter().any(|value| value.to_bits() == 0xcdcd_cdcd));
        let expected = batched_f32_expectation(
            &a_values[set],
            &a.shape().unwrap().iter().map(|dim| dim.as_const().unwrap()).collect::<Vec<_>>(),
            &b_values[set],
            &b.shape().unwrap().iter().map(|dim| dim.as_const().unwrap()).collect::<Vec<_>>(),
            m,
            n,
            k,
        );
        for (index, (got, expected)) in got.iter().zip(&expected).enumerate() {
            assert!(
                (got - expected).abs() <= 1e-5 * expected.abs().max(1.0),
                "batched f32 output {index}: got {got}, expected {expected}\n{code}"
            );
        }
        if iteration < 2 {
            first.push(got);
        } else {
            assert!(
                got.iter().zip(&first[set]).all(|(got, first)| got.to_bits() == first.to_bits()),
                "non-bit-exact batched f32 stress replay"
            );
        }
    }
}

#[test]
fn test_matmul_ascend_cube_f32_batched_and_broadcast() {
    if !matches!(Tensor::from_slice([0.0f32]).device(), DeviceSpec::Ascend { .. })
        || !std::env::var("SVOD_ASCEND_CUBE").is_ok_and(|value| value == "1")
    {
        eprintln!("skipped: Ascend Cube is not enabled");
        return;
    }
    for (a_shape, b_shape, m, n, k) in [
        (vec![1, 1, 1], vec![1, 1, 1], 1, 1, 1),
        (vec![2, 16, 8], vec![2, 8, 16], 16, 16, 8),
        (vec![3, 17, 7], vec![3, 7, 47], 17, 47, 7),
        (vec![2, 3, 16, 8], vec![2, 3, 8, 16], 16, 16, 8),
        (vec![16, 8], vec![2, 8, 16], 16, 16, 8),
        (vec![2, 16, 8], vec![8, 16], 16, 16, 8),
        (vec![2, 1, 16, 8], vec![1, 3, 8, 16], 16, 16, 8),
        (vec![8], vec![2, 8, 16], 1, 16, 8),
        (vec![2, 16, 8], vec![8], 16, 1, 8),
    ] {
        let data =
            |count, phase| (0..count).map(|index| ((index * 7 + phase) % 17) as f32 / 32.0 - 0.25).collect::<Vec<_>>();
        let a = data(a_shape.iter().product(), 0);
        let b = data(b_shape.iter().product(), 3);
        let changed_a = a.iter().map(|value| value + 0.03125).collect::<Vec<_>>();
        let changed_b = b.iter().map(|value| value - 0.03125).collect::<Vec<_>>();
        check_batched_f32_cube_plan(
            &Tensor::from_slice(a.clone()).try_reshape(a_shape).unwrap(),
            &Tensor::from_slice(b.clone()).try_reshape(b_shape).unwrap(),
            m,
            n,
            k,
            &[a, changed_a],
            &[b, changed_b],
        );
    }
}

#[test_case(5, 7, 8, 16; "m and n owner")]
#[test_case(0, 24, 32, 16; "n owner with parent ldc")]
#[test_case(5, 0, 8, 64; "m owner with full width")]
fn test_matmul_ascend_cube_owned_output_slice_replay(m0: usize, n0: usize, owned_m: usize, owned_n: usize) {
    if !matches!(Tensor::from_slice([0.0f32]).device(), DeviceSpec::Ascend { .. })
        || !std::env::var("SVOD_ASCEND_CUBE").is_ok_and(|value| value == "1")
    {
        eprintln!("skipped: Ascend Cube is not enabled");
        return;
    }
    let (parent_m, parent_n, k) = (32, 64, 16);
    let original_a = (0..parent_m * k).map(|index| (index % 13) as f32 / 32.0 - 0.1875).collect::<Vec<_>>();
    let original_b = (0..k * parent_n).map(|index| (index % 17) as f32 / 64.0 - 0.125).collect::<Vec<_>>();
    let changed_a = original_a.iter().map(|value| value + 0.03125).collect::<Vec<_>>();
    let changed_b = original_b.iter().map(|value| value - 0.015625).collect::<Vec<_>>();
    let a = Tensor::from_slice(original_a.clone()).try_reshape([parent_m, k]).unwrap();
    let b = Tensor::from_slice(original_b.clone()).try_reshape([k, parent_n]).unwrap();
    let parent = Tensor::from_slice(vec![0.25f32; parent_m * parent_n]).try_reshape([parent_m, parent_n]).unwrap();
    parent.realize().unwrap();
    let parent_id = parent.buffer().unwrap().id();
    let product = a.matmul(&b).unwrap();
    let product = product.try_shrink([(m0, m0 + owned_m), (n0, n0 + owned_n)]).unwrap();
    parent.try_shrink([(m0, m0 + owned_m), (n0, n0 + owned_n)]).unwrap().assign(&product);
    let zero = Tensor::from_slice(vec![0.0f32; parent_m * parent_n]).try_reshape([parent_m, parent_n]).unwrap();
    let output = (&parent + &zero).unwrap();
    let pre = production_pre_schedule(output.clone());
    let mut claims = Vec::new();
    for item in &pre.items {
        let analysis = svod_schedule::optimizer::matmul::analyze_matmul(&item.ast);
        if analysis.candidates.is_empty() {
            continue;
        }
        let ast = svod_schedule::optimizer::apply_pre_optimization(item.ast.clone()).unwrap();
        let decision = svod_codegen::ascend::cube::plan_kernel_detailed(
            &ast,
            &svod_codegen::ascend::cube::CubeTarget::ascend_910b3().with_automatic_tile(),
        );
        let svod_codegen::ascend::cube::CubePlanDecision::Claimed(claim) = decision else {
            panic!("sliced production matmul declined: {decision:?}\n{}", ast.tree());
        };
        claims.push(claim.pending.addressing().clone());
    }
    assert_eq!(claims.len(), 1, "expected one owned Cube output region");
    assert_eq!(claims[0].m_origin, m0 as u32);
    assert_eq!(claims[0].n_origin, n0 as u32);
    assert_eq!(claims[0].ldc, parent_n as u32);

    let mut plan = output.prepare_with(&env_config()).unwrap();
    assert!(
        plan.kernels().any(|kernel| kernel.code.contains(&format!("origin={m0}x{n0};ldc={parent_n}"))),
        "prepared plan did not retain the owned Cube region"
    );
    let inputs = [&a, &b].map(|input| {
        let id = input.buffer().unwrap().id();
        plan.buffers().iter().position(|buffer| buffer.id() == id).unwrap()
    });
    let parent_index = plan.buffers().iter().position(|buffer| buffer.id() == parent_id).unwrap();
    let mut first = Vec::new();
    for iteration in 0..22 {
        let set = iteration % 2;
        let (a_values, b_values) = if set == 0 { (&original_a, &original_b) } else { (&changed_a, &changed_b) };
        for (&index, values) in inputs.iter().zip([a_values, b_values]) {
            let bytes = unsafe { std::slice::from_raw_parts(values.as_ptr().cast::<u8>(), values.len() * 4) };
            plan.buffer_at_mut(index).unwrap().copyin_at(0, bytes).unwrap();
        }
        plan.buffer_at_mut(parent_index).unwrap().copyin_at(0, &vec![0x40u8; parent_m * parent_n * 4]).unwrap();
        let output_index = plan.output_buffer_idx().unwrap();
        plan.buffer_at_mut(output_index).unwrap().copyin_at(0, &vec![0xcdu8; parent_m * parent_n * 4]).unwrap();
        plan.execute().unwrap();
        plan.output_buffer().unwrap().synchronize().unwrap();
        let got = copy_plan_f32_output(&plan, parent_m * parent_n);
        assert!(!got.iter().any(|value| value.to_bits() == 0xcdcd_cdcd));
        let expected_full =
            batched_f32_expectation(a_values, &[parent_m, k], b_values, &[k, parent_n], parent_m, parent_n, k);
        for row in 0..parent_m {
            for column in 0..parent_n {
                let index = row * parent_n + column;
                let owned = (m0..m0 + owned_m).contains(&row) && (n0..n0 + owned_n).contains(&column);
                let expected = if owned { expected_full[index] } else { f32::from_bits(0x4040_4040) };
                assert!(
                    (got[index] - expected).abs() <= 1e-5 * expected.abs().max(1.0),
                    "owned output {row},{column}: got {}, expected {expected}",
                    got[index]
                );
            }
        }
        if iteration < 2 {
            first.push(got);
        } else {
            assert!(got.iter().zip(&first[set]).all(|(got, first)| got.to_bits() == first.to_bits()));
        }
    }
}

#[test_case(DType::Float16; "f16")]
#[test_case(DType::BFloat16; "bf16")]
fn test_matmul_ascend_cube_16bit_owned_output_slice_replay(dtype: DType) {
    if !matches!(Tensor::from_slice([0.0f32]).device(), DeviceSpec::Ascend { .. })
        || !std::env::var("SVOD_ASCEND_CUBE").is_ok_and(|value| value == "1")
    {
        eprintln!("skipped: Ascend Cube is not enabled");
        return;
    }
    let (parent_m, parent_n, k, m0, n0, owned_m, owned_n) = (32, 64, 16, 5, 7, 8, 16);
    let original_a = (0..parent_m * k).map(|index| (index % 13) as f32 / 32.0 - 0.1875).collect::<Vec<_>>();
    let original_b = (0..k * parent_n).map(|index| (index % 17) as f32 / 64.0 - 0.125).collect::<Vec<_>>();
    let changed_a = original_a.iter().map(|value| value + 0.03125).collect::<Vec<_>>();
    let changed_b = original_b.iter().map(|value| value - 0.015625).collect::<Vec<_>>();
    let a = narrow_tensor(&original_a, &[parent_m, k], dtype.clone());
    let b = narrow_tensor(&original_b, &[k, parent_n], dtype.clone());
    let parent = narrow_tensor(&vec![1.0; parent_m * parent_n], &[parent_m, parent_n], dtype.clone());
    parent.realize().unwrap();
    let parent_id = parent.buffer().unwrap().id();
    let product = a.matmul(&b).unwrap().try_shrink([(m0, m0 + owned_m), (n0, n0 + owned_n)]).unwrap();
    parent.try_shrink([(m0, m0 + owned_m), (n0, n0 + owned_n)]).unwrap().assign(&product);
    let zero = narrow_tensor(&vec![0.0; parent_m * parent_n], &[parent_m, parent_n], dtype.clone());
    let output = (&parent + &zero).unwrap();
    let mut plan = output.prepare_with(&env_config()).unwrap();
    assert!(plan.kernels().any(|kernel| kernel.code.contains("tile=16x16x16")
        && kernel.code.contains(&format!("origin={m0}x{n0};ldc={parent_n}"))));
    let inputs = [&a, &b].map(|input| {
        let id = input.buffer().unwrap().id();
        plan.buffers().iter().position(|buffer| buffer.id() == id).unwrap()
    });
    let parent_index = plan.buffers().iter().position(|buffer| buffer.id() == parent_id).unwrap();
    let parent_bytes = narrow_storage(&vec![1.0; parent_m * parent_n], &dtype)
        .iter()
        .flat_map(|bits| bits.to_le_bytes())
        .collect::<Vec<_>>();
    let mut first = Vec::new();
    for iteration in 0..22 {
        let set = iteration % 2;
        let (a_values, b_values) = if set == 0 { (&original_a, &original_b) } else { (&changed_a, &changed_b) };
        let a_bits = narrow_storage(a_values, &dtype);
        let b_bits = narrow_storage(b_values, &dtype);
        for (&index, bits) in inputs.iter().zip([&a_bits, &b_bits]) {
            plan.buffer_at_mut(index)
                .unwrap()
                .copyin_at(0, &bits.iter().flat_map(|bits| bits.to_le_bytes()).collect::<Vec<_>>())
                .unwrap();
        }
        plan.buffer_at_mut(parent_index).unwrap().copyin_at(0, &parent_bytes).unwrap();
        fill_narrow_sentinel(&plan, parent_m * parent_n);
        execute_narrow(&plan);
        let got = narrow_output(&plan, parent_m * parent_n);
        assert!(!got.iter().any(|bits| *bits == 0xcdcd));
        let expected_full = narrow_expectation(&a_bits, &b_bits, parent_m, parent_n, k, &dtype);
        for row in 0..parent_m {
            for column in 0..parent_n {
                let index = row * parent_n + column;
                let owned = (m0..m0 + owned_m).contains(&row) && (n0..n0 + owned_n).contains(&column);
                let expected = if owned { expected_full[index] } else { narrow_storage(&[1.0], &dtype)[0] };
                assert_eq!(got[index], expected, "{dtype:?} owned output {row},{column}");
            }
        }
        if iteration < 2 {
            first.push(got);
        } else {
            assert_eq!(got, first[set], "non-bit-exact sliced 16-bit replay");
        }
    }
}

#[test_case(DType::Float16; "f16")]
#[test_case(DType::BFloat16; "bf16")]
fn test_matmul_ascend_cube_16bit_generated_boundaries(dtype: DType) {
    if !matches!(Tensor::from_slice([0.0f32]).device(), DeviceSpec::Ascend { .. })
        || !std::env::var("SVOD_ASCEND_CUBE").is_ok_and(|value| value == "1")
    {
        eprintln!("skipped: Ascend Cube is not enabled");
        return;
    }
    for (m, n, k) in [
        (1, 1, 1),
        (1, 16, 8),
        (16, 1, 8),
        (16, 16, 1),
        (16, 16, 16),
        (32, 32, 32),
        (17, 47, 7),
        (32, 47, 16),
        (32, 48, 7),
        (17, 1, 9),
        (33, 65, 33),
        (64, 64, 64),
    ] {
        let data =
            |count, phase| (0..count).map(|index| ((index * 7 + phase) % 17) as f32 / 32.0 - 0.25).collect::<Vec<_>>();
        check_narrow_cube_plan(
            &narrow_tensor(&data(m * k, 0), &[m, k], dtype.clone()),
            &narrow_tensor(&data(k * n, 3), &[k, n], dtype.clone()),
            m,
            n,
            k,
            dtype.clone(),
            &[data(m * k, 0), data(m * k, 5)],
            &[data(k * n, 3), data(k * n, 9)],
        );
    }
}

#[test_case(DType::Float16; "f16")]
#[test_case(DType::BFloat16; "bf16")]
fn test_matmul_ascend_cube_16bit_rank1_and_accumulation(dtype: DType) {
    if !matches!(Tensor::from_slice([0.0f32]).device(), DeviceSpec::Ascend { .. })
        || !std::env::var("SVOD_ASCEND_CUBE").is_ok_and(|value| value == "1")
    {
        eprintln!("skipped: Ascend Cube is not enabled");
        return;
    }
    for (a_shape, b_shape, m, n, k) in
        [(vec![1], vec![1], 1, 1, 1), (vec![8], vec![8, 16], 1, 16, 8), (vec![16, 8], vec![8], 16, 1, 8)]
    {
        let a = (0..m * k).map(|index| (index % 5) as f32 / 16.0 - 0.125).collect::<Vec<_>>();
        let b = (0..k * n).map(|index| (index % 7) as f32 / 32.0 - 0.09375).collect::<Vec<_>>();
        check_narrow_cube_plan(
            &narrow_tensor(&a, &a_shape, dtype.clone()),
            &narrow_tensor(&b, &b_shape, dtype.clone()),
            m,
            n,
            k,
            dtype.clone(),
            &[a.clone(), a.iter().map(|value| value + 0.03125).collect()],
            &[b.clone(), b.iter().map(|value| value - 0.03125).collect()],
        );
    }

    let a = vec![1.0; 16];
    let mut b = vec![0.0009765625; 16];
    b[0] = 1.0;
    check_narrow_cube_plan(
        &narrow_tensor(&a, &[1, 16], dtype.clone()),
        &narrow_tensor(&b, &[16, 1], dtype.clone()),
        1,
        1,
        16,
        dtype,
        &[a.clone(), vec![1.0; 16]],
        &[b.clone(), {
            let mut changed = b.clone();
            changed.reverse();
            changed
        }],
    );
}

#[test_case(DType::Float16; "f16")]
#[test_case(DType::BFloat16; "bf16")]
fn test_matmul_ascend_cube_16bit_special_values_and_rounding(dtype: DType) {
    if !matches!(Tensor::from_slice([0.0f32]).device(), DeviceSpec::Ascend { .. })
        || !std::env::var("SVOD_ASCEND_CUBE").is_ok_and(|value| value == "1")
    {
        eprintln!("skipped: Ascend Cube is not enabled");
        return;
    }
    let (half_ulp, maximum, minimum) = if dtype == DType::Float16 {
        (2f32.powi(-11), 65504.0, 2f32.powi(-24))
    } else {
        (2f32.powi(-9), f32::from_bits(0x7f7f_0000), 2f32.powi(-133))
    };
    let mut a = vec![0.0f32; 32];
    let mut b = vec![0.0f32; 32];
    let mut set = |column, av: [f32; 2], bv: [f32; 2]| {
        a[column * 2..column * 2 + 2].copy_from_slice(&av);
        b[column] = bv[0];
        b[16 + column] = bv[1];
    };
    set(0, [1.0, 1.0], [0.0, 0.0]);
    set(1, [-1.0, -1.0], [0.0, 0.0]);
    set(2, [1.0, 1.0], [-0.0, -0.0]);
    set(3, [1.0, 1.0], [1.0, half_ulp]);
    set(4, [1.0, 1.0], [1.0, 3.0 * half_ulp]);
    set(5, [1.0, 1.0], [maximum, 0.0]);
    set(6, [1.0, 1.0], [maximum, maximum]);
    set(7, [minimum, minimum], [0.5, 0.5]);
    set(8, [minimum, minimum], [1.5, 1.5]);
    set(9, [f32::INFINITY, 1.0], [1.0, 0.0]);
    set(10, [f32::NEG_INFINITY, 1.0], [1.0, 0.0]);
    set(11, [f32::NAN, 1.0], [1.0, 0.0]);
    set(12, [1.0, 1.0], [f32::INFINITY, f32::NEG_INFINITY]);
    set(13, [-0.0, -0.0], [1.0, 1.0]);
    set(14, [1.0, -1.0], [maximum, maximum]);
    set(15, [1.0, 1.0], [minimum, -minimum]);
    check_narrow_cube_plan(
        &narrow_tensor(&a, &[16, 2], dtype.clone()),
        &narrow_tensor(&b, &[2, 16], dtype.clone()),
        16,
        16,
        2,
        dtype.clone(),
        &[a, vec![0.25; 32]],
        &[b, vec![-0.125; 32]],
    );
}

#[test]
fn test_matmul_ascend_cube_16bit_prepared_benchmark() {
    let Ok(mode) = std::env::var("SVOD_ASCEND_CUBE_DTYPE_BENCH") else { return };
    if !matches!(Tensor::from_slice([0.0f32]).device(), DeviceSpec::Ascend { .. })
        || !std::env::var("SVOD_ASCEND_CUBE").is_ok_and(|value| value == "1")
    {
        panic!("dtype benchmark requires ASCEND:0 with SVOD_ASCEND_CUBE=1");
    }
    let shapes: &[[usize; 3]] = match mode.as_str() {
        "small" => &[[64, 64, 64], [256, 256, 256]],
        "ffn" => &[[2750, 3072, 768], [2750, 768, 3072]],
        _ => panic!("SVOD_ASCEND_CUBE_DTYPE_BENCH expects small or ffn"),
    };
    for dtype in [DType::Float16, DType::BFloat16] {
        for &[m, n, k] in shapes {
            let a = (0..m * k).map(|index| (index % 17) as f32 / 64.0 - 0.125).collect::<Vec<_>>();
            let b = (0..k * n).map(|index| (index % 19) as f32 / 64.0 - 0.140625).collect::<Vec<_>>();
            let changed_a = a.iter().map(|value| value + 0.015625).collect::<Vec<_>>();
            let changed_b = b.iter().map(|value| value - 0.015625).collect::<Vec<_>>();
            let plan = check_narrow_cube_plan(
                &narrow_tensor(&a, &[m, k], dtype.clone()),
                &narrow_tensor(&b, &[k, n], dtype.clone()),
                m,
                n,
                k,
                dtype.clone(),
                &[a, changed_a],
                &[b, changed_b],
            );
            for _ in 0..10 {
                execute_narrow(&plan);
            }
            let mut samples = Vec::with_capacity(200);
            for _ in 0..200 {
                let start = std::time::Instant::now();
                execute_narrow(&plan);
                samples.push(start.elapsed().as_secs_f64());
            }
            samples.sort_by(f64::total_cmp);
            let seconds = (samples[99] + samples[100]) / 2.0;
            let blocks = m.div_ceil(16) * n.div_ceil(16);
            eprintln!(
                "ascend-cube-dtype {dtype:?} {m}x{n}x{k}: tile=16x16x16 blocks={blocks} median={:.6}ms throughput={:.3}GFLOP/s",
                seconds * 1e3,
                2.0 * m as f64 * n as f64 * k as f64 / seconds / 1e9
            );
        }
    }
}

#[test_case(1, 1, 1; "scalar outer product")]
#[test_case(1, 16, 8; "unit M")]
#[test_case(16, 1, 8; "unit N")]
#[test_case(1, 47, 7; "unit M with N and K tails")]
#[test_case(17, 1, 9; "unit N with M and K tails")]
#[test_case(17, 16, 1; "outer product")]
#[test_case(17, 47, 7; "ordinary tails")]
fn production_unit_output_axes_retain_shared_matmul_semantics(m: usize, n: usize, k: usize) {
    let ast = matmul_kernel_ast(&[m, k], &[k, n], DType::Float32, DType::Float32);
    let analysis = svod_schedule::optimizer::matmul::analyze_matmul(&ast);
    assert_eq!(analysis.candidates.len(), 1, "{:?}\n{}", analysis.declines, ast.tree());
    let spec = &analysis.candidates[0].spec;
    let extent =
        |binding: &svod_schedule::optimizer::matmul::AxisBinding| binding.end.vmax().try_int().unwrap() as usize;
    assert_eq!(spec.axes.m.iter().map(&extent).collect::<Vec<_>>(), [m]);
    assert_eq!(spec.axes.n.iter().map(&extent).collect::<Vec<_>>(), [n]);
    assert_eq!(spec.axes.k.iter().map(extent).collect::<Vec<_>>(), [k]);
    assert_eq!(spec.output.dims.len(), 2);
    if m == 1 || n == 1 || k == 1 {
        assert!(spec.axis_choices.is_empty(), "existing tensor-core trials must not acquire unit axes");
    }

    let ast = svod_schedule::optimizer::apply_pre_optimization(ast).expect("pre-optimize production matmul");
    let mut scheduler = svod_schedule::Scheduler::new(ast, svod_schedule::OptimizerRenderer::ascend_910b());
    scheduler.convert_loop_to_global().expect("convert production output loops");
    let ast = scheduler.ast().clone();
    let target = svod_codegen::ascend::cube::CubeTarget::ascend_910b3().with_automatic_tile();
    let svod_codegen::ascend::cube::CubePlanDecision::Claimed(claim) =
        svod_codegen::ascend::cube::plan_kernel_detailed(&ast, &target)
    else {
        panic!(
            "production {m}x{n}x{k} did not claim Cube: {:?}\n{}",
            svod_codegen::ascend::cube::plan_kernel_detailed(&ast, &target),
            ast.tree()
        );
    };
    assert_eq!(claim.pending.shape(), svod_codegen::ascend::cube::CubeShape { m: m as u32, n: n as u32, k: k as u32 });
    if m == 1 || n == 1 || k == 1 {
        assert_eq!(claim.pending.tile(), svod_codegen::ascend::cube::CubeTile::BASELINE);
    }
    claim.pending.validate_post(&claim.sink).expect("production unit-axis post validation");
}

#[test_case(&[2, 16, 8], &[2, 8, 16]; "batched")]
#[test_case(&[2, 3, 16, 8], &[2, 3, 8, 16]; "two batch axes")]
#[test_case(&[2, 16, 8], &[8, 16]; "broadcast b")]
#[test_case(&[16, 8], &[2, 8, 16]; "broadcast a")]
fn production_batched_matmul_preserves_batch_ownership(a_shape: &[usize], b_shape: &[usize]) {
    let ast = matmul_kernel_ast(a_shape, b_shape, DType::Float32, DType::Float32);
    let analysis = svod_schedule::optimizer::matmul::analyze_matmul(&ast);
    assert_eq!(analysis.candidates.len(), 1, "{:?}\n{}", analysis.declines, ast.tree());
    let spec = &analysis.candidates[0].spec;
    let expected_batch = a_shape.len().max(b_shape.len()) - 2;
    assert_eq!(spec.axes.batch.len(), expected_batch, "{}\n{spec:?}", ast.tree());
    assert_eq!(spec.axes.m.len(), 1);
    assert_eq!(spec.axes.n.len(), 1);
    assert_eq!(spec.output.dims.len(), expected_batch + 2);

    let ast = svod_schedule::optimizer::apply_pre_optimization(ast).expect("pre-optimize batched matmul");
    let target = svod_codegen::ascend::cube::CubeTarget::ascend_910b3().with_automatic_tile();
    let svod_codegen::ascend::cube::CubePlanDecision::Claimed(claim) =
        svod_codegen::ascend::cube::plan_kernel_detailed(&ast, &target)
    else {
        panic!(
            "production batched matmul did not claim Cube: {:?}\n{}",
            svod_codegen::ascend::cube::plan_kernel_detailed(&ast, &target),
            ast.tree()
        );
    };
    let batch_product = claim.pending.addressing().batch_extents.iter().product::<u32>();
    let a_batch = &a_shape[..a_shape.len() - 2];
    let b_batch = &b_shape[..b_shape.len() - 2];
    let a_product = a_batch.iter().product::<usize>();
    let b_product = b_batch.iter().product::<usize>();
    let expected_product = if a_batch == b_batch { a_product } else { a_product.max(b_product) };
    assert!(
        batch_product == 1 || batch_product as usize == expected_product,
        "post-preopt shape {:?}, addressing {:?}\n{}",
        claim.pending.shape(),
        claim.pending.addressing(),
        ast.tree()
    );
    assert_eq!(claim.pending.addressing().m_origin, 0);
    assert_eq!(claim.pending.addressing().n_origin, 0);
    claim.pending.validate_post(&claim.sink).expect("batched production post validation");
}

#[test]
fn unit_axis_provenance_does_not_claim_reductions_or_squeezed_elementwise() {
    let a = Tensor::empty(&[1, 8], DType::Float32);
    let b = Tensor::empty(&[1, 8], DType::Float32);
    let scalar = a.sum(1).unwrap();
    let product_reduction = a.try_mul(&b).unwrap().sum(1).unwrap();
    let squeezed = a.try_add(&b).unwrap().try_reshape([8]).unwrap();
    for output in [scalar, product_reduction, squeezed] {
        let ast = production_kernel_ast(output);
        let analysis = svod_schedule::optimizer::matmul::analyze_matmul(&ast);
        assert!(analysis.candidates.is_empty(), "non-matmul was claimed: {}", ast.tree());
    }
}

#[test]
fn unit_axis_provenance_is_released_for_generic_optimization() {
    let vector = Tensor::empty(&[8], DType::Float32);
    let matrix = Tensor::empty(&[8, 16], DType::Float32);
    let outputs = [
        vector.matmul(&matrix).unwrap(),
        vector.sum(0).unwrap(),
        vector.try_add(&vector).unwrap().try_reshape([1, 8]).unwrap().try_reshape([8]).unwrap(),
    ];
    let config = OptimizerConfig::builder().strategy(OptStrategy::None).build();
    let renderer =
        svod_schedule::OptimizerRenderer::cpu().with_rewrite_capabilities(svod_ir::RendererOps::all(), None, None);
    for output in outputs {
        let ast = production_kernel_ast(output);
        let optimized =
            svod_schedule::optimize_kernel_with_config(ast, &renderer, &config).expect("generic unit-axis release");
        assert!(
            optimized.toposort().iter().all(|node| {
                node.tag().as_ref().is_none_or(|tags| !tags.contains(&svod_ir::uop::canonical::TAG_UNIT_AXIS))
            }),
            "temporary unit-axis provenance escaped into generic lowering"
        );
    }
}

fn copy_plan_f32_output(plan: &svod_runtime::ExecutionPlan, elements: usize) -> Vec<f32> {
    let mut output = vec![0.0f32; elements];
    let bytes = unsafe {
        std::slice::from_raw_parts_mut(output.as_mut_ptr().cast::<u8>(), elements * std::mem::size_of::<f32>())
    };
    plan.output_buffer().unwrap().copyout_prefix(bytes).unwrap();
    output
}

fn validate_rank_one_cube(a: Tensor, b: Tensor, m: usize, n: usize, k: usize, config: &PrepareConfig) {
    a.realize().unwrap();
    b.realize().unwrap();
    let original = [
        (0..m * k).map(|i| ((i * 3 % 11) as f32 - 5.0) * 0.125).collect::<Vec<f32>>(),
        (0..k * n).map(|i| ((i * 5 % 13) as f32 - 6.0) * 0.0625).collect::<Vec<f32>>(),
    ];
    let changed = [
        (0..m * k).map(|i| ((i * 7 % 17) as f32 - 8.0) * 0.03125).collect::<Vec<f32>>(),
        (0..k * n).map(|i| ((i * 2 % 19) as f32 - 9.0) * 0.125).collect::<Vec<f32>>(),
    ];
    let output = a.matmul(&b).unwrap();
    let ast = production_kernel_ast(output.clone());
    let analysis = svod_schedule::optimizer::matmul::analyze_matmul(&ast);
    assert_eq!(analysis.candidates.len(), 1, "rank-1 {m}x{n}x{k} analysis: {:?}", analysis.declines);
    let ast = svod_schedule::optimizer::apply_pre_optimization(ast).unwrap();
    let target = svod_codegen::ascend::cube::CubeTarget::ascend_910b3().with_automatic_tile();
    assert!(
        matches!(
            svod_codegen::ascend::cube::plan_kernel_detailed(&ast, &target),
            svod_codegen::ascend::cube::CubePlanDecision::Claimed(_)
        ),
        "rank-1 {m}x{n}x{k} direct plan: {:?}\n{}",
        svod_codegen::ascend::cube::plan_kernel_detailed(&ast, &target),
        ast.tree()
    );
    let mut plan = output.prepare_with(config).unwrap();
    assert_eq!(plan.kernels().count(), 1);
    assert!(
        plan.kernels().all(|kernel| kernel.code.contains("__cube__")),
        "rank-1 {m}x{n}x{k} must select Cube: {}",
        plan.kernels().map(|kernel| kernel.code.as_str()).collect::<Vec<_>>().join("\n")
    );
    let inputs = [&a, &b].map(|input| {
        let id = input.buffer().unwrap().id();
        plan.buffers().iter().position(|buffer| buffer.id() == id).unwrap()
    });
    let mut stable = [Vec::new(), Vec::new()];
    for iteration in 0..22 {
        let set = iteration % 2;
        let data = if set == 0 { &original } else { &changed };
        for (&index, values) in inputs.iter().zip(data) {
            let bytes = unsafe {
                std::slice::from_raw_parts(values.as_ptr().cast::<u8>(), values.len() * std::mem::size_of::<f32>())
            };
            plan.buffer_at_mut(index).unwrap().copyin_at(0, bytes).unwrap();
        }
        let output = plan.output_buffer_idx().unwrap();
        plan.buffer_at_mut(output).unwrap().copyin_at(0, &vec![0xcdu8; m * n * 4]).unwrap();
        plan.execute().unwrap();
        plan.output_buffer().unwrap().synchronize().unwrap();
        let got = copy_plan_f32_output(&plan, m * n);
        assert!(!got.iter().any(|value| value.to_bits() == 0xcdcd_cdcd));
        let mut expected = vec![0.0f64; m * n];
        for row in 0..m {
            for col in 0..n {
                for reduction in 0..k {
                    expected[row * n + col] +=
                        data[0][row * k + reduction] as f64 * data[1][reduction * n + col] as f64;
                }
            }
        }
        for (index, (&got, want)) in got.iter().zip(&expected).enumerate() {
            assert!((got as f64 - want).abs() <= 1e-5, "rank-1 output {index}: got {got}, want {want}");
        }
        if iteration < 2 {
            stable[set] = got;
        } else {
            assert!(got.iter().zip(&stable[set]).all(|(got, stable)| got.to_bits() == stable.to_bits()));
        }
    }
}

#[test]
fn rank_one_matmuls_use_validated_cube_plans_on_ascend() {
    let enabled =
        std::env::var("SVOD_ASCEND_CUBE").is_ok_and(|value| value == "1" || value.eq_ignore_ascii_case("true"));
    if !enabled || !matches!(svod_dtype::default_device::default_device(), DeviceSpec::Ascend { .. }) {
        eprintln!("skipped: requires ASCEND with SVOD_ASCEND_CUBE=1");
        return;
    }
    let config = PrepareConfig::from_env();
    validate_rank_one_cube(
        Tensor::from_slice((0..8).map(|i| i as f32).collect::<Vec<_>>()),
        Tensor::from_slice((0..8 * 16).map(|i| i as f32).collect::<Vec<_>>()).try_reshape([8, 16]).unwrap(),
        1,
        16,
        8,
        &config,
    );
    validate_rank_one_cube(
        Tensor::from_slice((0..16 * 8).map(|i| i as f32).collect::<Vec<_>>()).try_reshape([16, 8]).unwrap(),
        Tensor::from_slice((0..8).map(|i| i as f32).collect::<Vec<_>>()),
        16,
        1,
        8,
        &config,
    );
    validate_rank_one_cube(Tensor::from_slice([1.0f32]), Tensor::from_slice([2.0f32]), 1, 1, 1, &config);
}

/// `decompose_with` carries the renderer's dtype decompositor — FP8 emulation
/// needs it, native tensor-core paths must run without it.
/// The optimizer renderer as the AMD runtime wires it: the target's
/// decompositions plus the AMD extra matcher, which widens non-native fp8
/// casts through f32 for the `v_cvt_*_fp8` path.
fn amd_optimizer(arch: AmdArch, decompose_with: Option<&svod_codegen::llvm::LlvmTextRenderer>) -> OptimizerRenderer {
    OptimizerRenderer::for_amd_arch(arch).with_rewrite_capabilities(
        svod_ir::RendererOps::all(),
        decompose_with.and_then(svod_codegen::traits::Renderer::decompositor),
        Some(svod_codegen::llvm::amd_extra_matcher()),
    )
}

fn pinned_tc_config(tc_index: usize, tc_opt: TcOptLevel) -> OptimizerConfig {
    let heuristics =
        HeuristicsConfig::builder().tc_opt(tc_opt).tc_select(TcSelect::Index(tc_index)).matvec_enabled(false).build();
    OptimizerConfig::builder().strategy(OptStrategy::Heuristic).heuristics(heuristics).build()
}

fn find_wmma<'a>(nodes: impl IntoIterator<Item = &'a Arc<UOp>>) -> &'a Arc<UOp> {
    nodes.into_iter().find(|u| matches!(u.op(), Op::Wmma(..))).expect("lowered matmul must emit a tensor-core op")
}

/// PROGRAM → LINEAR → LLVM text for `arch`, asserting the object assembles when
/// an amdgpu target is installed.
fn render_amd(optimized: Arc<UOp>, arch: AmdArch, name: &str) -> (Arc<UOp>, svod_codegen::RenderedKernel) {
    let program = svod_codegen::program_pipeline::program_from_sink(optimized, DeviceSpec::Amd { device_id: 0 })
        .expect("final target graph");
    let linearized = svod_codegen::program_pipeline::do_linearize(&program).expect("linearize");
    let linear = linearized.toposort().into_iter().find(|u| matches!(u.op(), Op::Linear(..))).expect("LINEAR stage");
    let renderer = svod_codegen::llvm::LlvmTextRenderer::amd(arch);
    let rendered = svod_codegen::traits::Renderer::render(&renderer, &linear, Some(name)).expect("render LLVM text");
    if svod_runtime::amd::compile::has_amdgpu_target() {
        let object =
            svod_runtime::amd::compile::compile_ir_to_amd_object(&rendered.code, arch).expect("assemble amdgpu object");
        assert_eq!(&object[..4], b"\x7fELF");
    }
    (linear, rendered)
}

/// RDNA4 has no FP8 matrix core, so an FP8 matmul takes the f16→f32 gfx12
/// WMMA either way; the operands differ. OCP FP8 is stored as such and widened
/// by the `v_cvt_f32_fp8` family, while the FNUZ encodings are emulated as
/// bytes with the arithmetic widened to f16.
#[test_case(DType::FP8E4M3, true, "llvm.amdgcn.cvt.f32.fp8"; "e4m3 converts natively")]
#[test_case(DType::FP8E5M2, true, "llvm.amdgcn.cvt.f32.bf8"; "e5m2 converts natively")]
#[test_case(DType::FP8E4M3FNUZ, false, ""; "e4m3fnuz decomposes")]
fn test_matmul_fp8_gfx1201_uses_f16_wmma_compile_only(dtype: DType, native: bool, convert: &str) {
    use svod_dtype::ScalarDType;

    let ast = matmul_kernel_ast(&[16, 16], &[16, 16], dtype.clone(), DType::Float32);
    let renderer = svod_codegen::llvm::LlvmTextRenderer::amd(AmdArch::Gfx1201);
    let optimized = optimize_kernel_with_config(
        ast,
        &amd_optimizer(AmdArch::Gfx1201, Some(&renderer)),
        &pinned_tc_config(0, TcOptLevel::Strict),
    )
    .expect("gfx1201 FP8 TC optimization");

    let nodes = optimized.toposort();
    let Op::Wmma(ops::Wmma { metadata: wmma, .. }) = find_wmma(&nodes).op() else { unreachable!() };
    assert_eq!((wmma.dtype_in.clone(), wmma.dtype_out.clone()), (DType::Float16, DType::Float32));
    assert_eq!((wmma.device, wmma.threads), (RendererDevice::AmdRdna4, 32));
    let storage = |scalar: ScalarDType| {
        nodes.iter().any(|u| matches!(u.op(), Op::Param(ops::Param { arg, .. }) if arg.dtype.base() == scalar))
    };
    if native {
        assert!(storage(dtype.base()), "{dtype:?} storage must stay fp8");
    } else {
        assert!(!nodes.iter().any(|u| u.dtype().base() == dtype.base()), "{dtype:?} arithmetic must be decomposed");
        assert!(storage(ScalarDType::UInt8), "{dtype:?} storage must remain byte-addressed");
    }

    let (_, rendered) = render_amd(optimized, AmdArch::Gfx1201, "matmul_fp8_gfx1201");
    assert!(
        rendered.code.contains("llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v8f16"),
        "{dtype:?} must select gfx12 f16 WMMA"
    );
    let converts =
        ["llvm.amdgcn.cvt.f32.fp8", "llvm.amdgcn.cvt.f32.bf8"].iter().any(|name| rendered.code.contains(name));
    assert_eq!(converts, native, "{dtype:?} conversion path");
    if native {
        assert!(rendered.code.contains(convert), "{dtype:?} must widen through {convert}");
    }
    assert!(!rendered.code.contains("16x16x16.fp8"), "{dtype:?} must not claim native FP8 WMMA");
    assert!(!rendered.code.contains("16x16x16.bf8"), "{dtype:?} must not alias E5M2 to native BF8 WMMA");
}

/// Native AMD tensor-core selection, compile-only: the pinned tensor core is
/// chosen, its WMMA metadata matches, and the rendered text names the intrinsic.
/// `int8 · int8 → int32` widens the operands before the product, so the matcher
/// must look through those casts; gfx950 keeps OCP FP8 operands for its scaled
/// K=128 MFMA and selects the format per dtype.
#[test_case(AmdArch::Gfx1151, DType::Int8, DType::Int32, (16, 16, 16), "llvm.amdgcn.wmma.i32.16x16x16.iu8", None; "gfx1151 int8 wmma")]
#[test_case(AmdArch::Gfx950, DType::FP8E4M3, DType::Float32, (16, 16, 128), "llvm.amdgcn.mfma.scale.f32.16x16x128.f8f6f4", Some("i32 0, i32 0"); "gfx950 e4m3 scaled mfma")]
#[test_case(AmdArch::Gfx950, DType::FP8E5M2, DType::Float32, (16, 16, 128), "llvm.amdgcn.mfma.scale.f32.16x16x128.f8f6f4", Some("i32 1, i32 1"); "gfx950 e5m2 scaled mfma")]
fn native_amd_tensor_core_compile_only(
    arch: AmdArch,
    in_dtype: DType,
    out_dtype: DType,
    dims: (usize, usize, usize),
    intrinsic: &str,
    format_selectors: Option<&str>,
) {
    let ast = matmul_kernel_ast(&[16, dims.2], &[dims.2, 16], in_dtype.clone(), out_dtype.clone());
    let optimizer = amd_optimizer(arch, None);
    let tc_index = optimizer
        .tensor_cores
        .iter()
        .position(|tc| tc.dtype_in == in_dtype && tc.dtype_out == out_dtype && tc.dims == dims)
        .expect("native tensor core");
    let optimized = optimize_kernel_with_config(ast, &optimizer, &pinned_tc_config(tc_index, TcOptLevel::Strict))
        .expect("native TC optimization");

    let nodes = optimized.toposort();
    let Op::Wmma(ops::Wmma { metadata, .. }) = find_wmma(&nodes).op() else { unreachable!() };
    assert_eq!((metadata.dims, metadata.dtype_in.clone(), metadata.dtype_out.clone()), (dims, in_dtype, out_dtype));

    let (_, rendered) = render_amd(optimized, arch, "native_tc");
    assert!(rendered.code.contains(intrinsic), "must select {intrinsic}");
    if let Some(format_selectors) = format_selectors {
        assert!(rendered.code.contains(format_selectors), "wrong scaled format selectors");
    }
}

/// A fused elementwise producer (`relu(a) @ b`) keeps the WMMA legal; the
/// hand-coded path must select it as tinygrad does.
#[test]
fn test_matmul_fused_producer_gfx1151_uses_wmma_compile_only() {
    let ast = fused_matmul_kernel_ast(&[16, 16], &[16, 16], DType::Float16, DType::Float32, |a| a.relu().unwrap());
    let optimizer = amd_optimizer(AmdArch::Gfx1151, None);
    let heuristics = HeuristicsConfig::builder().matvec_enabled(false).build();
    let config = OptimizerConfig::builder().strategy(OptStrategy::Heuristic).heuristics(heuristics).build();
    let optimized = optimize_kernel_with_config(ast, &optimizer, &config).expect("heuristic optimization");
    let nodes = optimized.toposort();
    let Op::Wmma(ops::Wmma { metadata, .. }) = find_wmma(&nodes).op() else { unreachable!() };
    assert_eq!((metadata.dtype_in.clone(), metadata.dtype_out.clone()), (DType::Float16, DType::Float32));
}

fn eval_lane(u: &Arc<UOp>, lane: i64) -> i64 {
    match u.op() {
        Op::Const(value) => value.0.try_int().expect("integer constant"),
        Op::Special(ops::Special { name, .. }) if name == "lidx0" => lane,
        Op::Cast(ops::Cast { src, .. }) => eval_lane(src, lane),
        Op::Binary(op, a, b) => {
            let (a, b) = (eval_lane(a, lane), eval_lane(b, lane));
            match op {
                BinaryOp::Add => a + b,
                BinaryOp::Mul => a * b,
                BinaryOp::And => a & b,
                BinaryOp::Shl => a << b,
                BinaryOp::Shr => a >> b,
                _ => panic!("unexpected lane-index operation {op:?}"),
            }
        }
        Op::Ternary(svod_ir::TernaryOp::MulAcc, a, b, c) => {
            eval_lane(a, lane) * eval_lane(b, lane) + eval_lane(c, lane)
        }
        _ => panic!("unexpected lane-index node {}", u.op().as_ref()),
    }
}

fn eval_gate(u: &Arc<UOp>, lane: i64) -> bool {
    match u.op() {
        Op::Binary(BinaryOp::Lt, lhs, rhs) => eval_lane(lhs, lane) < eval_lane(rhs, lane),
        _ => panic!("unexpected validity gate {}", u.op().as_ref()),
    }
}

fn memory_param_slot(index: &Arc<UOp>) -> Option<usize> {
    let buffer = match index.op() {
        Op::Index(ops::Index { buffer, .. }) => buffer,
        Op::Shrink(ops::Shrink { src, .. }) => src,
        _ => return None,
    };
    match buffer.op() {
        Op::Param(ops::Param { arg, .. }) => Some(arg.slot),
        _ => None,
    }
}

fn is_zero_stack(u: &Arc<UOp>, lanes: usize) -> bool {
    let is_zero = |u: &Arc<UOp>| matches!(u.op(), Op::Const(value) if value.0 == ConstValue::Float(0.0));
    matches!(u.op(), Op::Stack(ops::Stack { sources }) if sources.len() == lanes && sources.iter().all(is_zero))
}

fn is_lidx_lt(gate: &Arc<UOp>, bound: i64) -> bool {
    matches!(gate.op(), Op::Binary(BinaryOp::Lt, lhs, rhs)
        if rhs.vmin().try_int() == Some(bound)
            && rhs.vmax().try_int() == Some(bound)
            && lhs.toposort().iter().any(|u| matches!(u.op(), Op::Special(ops::Special { end, name })
                if name == "lidx0" && end.vmax().try_int() == Some(32))))
}

struct AFragment {
    load: Arc<UOp>,
    index: Arc<UOp>,
    offsets: Arc<UOp>,
    gate: Arc<UOp>,
    alt: Arc<UOp>,
}

/// Lanes per pinned A access: one 16-byte bf16 access, the widest fold the late
/// coalescing makes on the LLVM GPU targets.
const A_LANES: usize = 8;
/// Shaped A loads per 16-wide fragment row.
const A_LOADS: usize = 16 / A_LANES;

/// The memory fragments of a padded WMMA kernel, collected from either the
/// optimized graph or the linearized op list — both must describe the same
/// bytes, so `assert_padded_5x16` runs against each.
struct Fragments {
    a: Vec<AFragment>,
    /// Address expression of each scalar B load.
    b: Vec<Arc<UOp>>,
    c: Vec<CStore>,
}

/// One C store: (address, gate in force, WMMA result lane).
type CStore = (Arc<UOp>, Option<Arc<UOp>>, Arc<UOp>);

impl Fragments {
    /// `store_gate` maps a store and its own gate to the gate actually in force:
    /// the store's own before linearization, the enclosing IF condition after.
    fn collect<'a>(
        ops: impl IntoIterator<Item = &'a Arc<UOp>>,
        wmma: &Arc<UOp>,
        store_gate: impl Fn(&Arc<UOp>, &Option<Arc<UOp>>) -> Option<Arc<UOp>>,
    ) -> Self {
        let mut fragments = Fragments { a: Vec::new(), b: Vec::new(), c: Vec::new() };
        for u in ops {
            if let Op::Load(ops::Load { index, alt, gate }) = u.op() {
                match memory_param_slot(index) {
                    Some(1) => {
                        let Op::Shrink(ops::Shrink { offsets, sizes, .. }) = index.op() else {
                            panic!("every A load must use a shaped SHRINK address: {}", u.tree())
                        };
                        let shape = u
                            .shape()
                            .unwrap()
                            .unwrap()
                            .iter()
                            .filter_map(|extent| extent.as_const())
                            .collect::<Vec<_>>();
                        assert_eq!(shape, [A_LANES]);
                        assert_eq!(eval_lane(sizes, 0), A_LANES as i64, "each pinned A access is one 16-byte run");
                        let alt = alt.as_ref().expect("padded A loads require a shaped zero alternative");
                        let gate = gate.as_ref().expect("padded A loads require a validity gate");
                        assert!(
                            is_zero_stack(alt, A_LANES),
                            "every invalid padded A lane must contribute zero: {}",
                            alt.tree()
                        );
                        assert!(is_lidx_lt(gate, 5), "A loads must be guarded by row < M: {}", gate.tree());
                        fragments.a.push(AFragment {
                            load: u.clone(),
                            index: index.clone(),
                            offsets: offsets.clone(),
                            gate: gate.clone(),
                            alt: alt.clone(),
                        });
                    }
                    Some(2) => {
                        let Op::Index(ops::Index { indices, .. }) = index.op() else {
                            panic!("every B load must use a scalar INDEX address: {}", u.tree())
                        };
                        assert_eq!(indices.len(), 1, "B loads must have one address expression");
                        assert!(alt.is_none() && gate.is_none(), "unpadded B fragment loads must remain ungated");
                        assert!(u.shape().unwrap().unwrap().is_empty(), "B loads must remain scalar");
                        fragments.b.push(indices[0].clone());
                    }
                    slot => panic!("unexpected or malformed load (slot {slot:?}): {}", u.tree()),
                }
            }
            if let Op::Store(ops::Store { index, value, gate }) = u.op() {
                assert_eq!(memory_param_slot(index), Some(0), "only C stores are permitted: {}", u.tree());
                let Op::Index(ops::Index { indices, .. }) = index.op() else {
                    panic!("C stores must use scalar INDEX addresses")
                };
                assert_eq!(indices.len(), 1);
                let Op::Index(ops::Index { buffer, indices: value_indices }) = value.op() else {
                    panic!("C store value must index the WMMA result: {}", value.tree())
                };
                assert!(Arc::ptr_eq(buffer, wmma), "C store must consume this graph's WMMA accumulator");
                assert_eq!(value_indices.len(), 1);
                fragments.c.push((indices[0].clone(), store_gate(u, gate), value_indices[0].clone()));
            }
        }
        fragments
    }

    /// A 5x16 operand padded into a 16x16 tile: A[0..80] and C[0..80] are real,
    /// A[80..256] and C[80..96] are the padded tails the gates must disable.
    fn assert_padded_5x16(&self, stage: &str) {
        assert_eq!(self.a.len(), A_LOADS, "{stage}: padded WMMA A fragment must contain {A_LOADS} shaped loads");
        let (mut loaded_a, mut padded_a) = (BTreeSet::new(), BTreeSet::new());
        for AFragment { offsets, gate, .. } in &self.a {
            for lane in 0..32 {
                for shaped_lane in 0..A_LANES as i64 {
                    let index = eval_lane(offsets, lane) + shaped_lane;
                    assert!((0..256).contains(&index), "{stage}: raw padded A index escaped the 16x16 tile");
                    if eval_gate(gate, lane) {
                        loaded_a.insert(index);
                    } else {
                        padded_a.insert(index);
                    }
                }
            }
        }
        assert_eq!(loaded_a, (0..80).collect(), "{stage}: enabled A loads must cover exactly the real allocation");
        assert_eq!(padded_a, (80..256).collect(), "{stage}: zero-fill lanes must cover exactly the padded A tail");

        assert_eq!(self.b.len(), 16, "{stage}: WMMA B fragment must retain its 16 scalar column loads");
        let mut loaded_b = BTreeMap::new();
        for index in &self.b {
            for lane in 0..32 {
                *loaded_b.entry(eval_lane(index, lane)).or_insert(0usize) += 1;
            }
        }
        assert_eq!(loaded_b.keys().copied().collect::<BTreeSet<_>>(), (0..256).collect());
        assert!(
            loaded_b.values().all(|count| *count == 2),
            "{stage}: wave32 duplicates each B value across its two WMMA lane halves"
        );

        assert_eq!(self.c.len(), 3, "{stage}: WMMA must cover C with three per-lane output fragments");
        assert_eq!(self.c.iter().filter(|(_, gate, _)| gate.is_some()).count(), 1);
        let (mut stored_c, mut padded_c, mut result_lanes) = (BTreeSet::new(), BTreeSet::new(), BTreeSet::new());
        for (index, gate, value_index) in &self.c {
            result_lanes.insert(eval_lane(value_index, 0));
            if let Some(gate) = gate {
                assert!(is_lidx_lt(gate, 16), "{stage}: the partial C fragment must be guarded by lane<16");
            }
            for lane in 0..32 {
                let index = eval_lane(index, lane);
                if gate.as_ref().is_none_or(|gate| eval_gate(gate, lane)) {
                    assert!((0..80).contains(&index), "{stage}: enabled C store escaped the 5x16 allocation");
                    assert!(stored_c.insert(index), "{stage}: C index {index} must be stored exactly once");
                } else {
                    assert!((80..96).contains(&index), "{stage}: only the final C fragment tail may be disabled");
                    padded_c.insert(index);
                }
            }
        }
        assert_eq!(stored_c, (0..80).collect(), "{stage}: stores must cover exactly C[0..80]");
        assert_eq!(padded_c, (80..96).collect(), "{stage}: the partial C fragment must gate exactly C[80..96]");
        assert_eq!(result_lanes, [0, 1, 2].into_iter().collect(), "{stage}: C stores must consume WMMA lanes 0,1,2");
    }
}

/// Compile-only regression for tinygrad 8c8b43de's padded tensor-core path:
/// M=5 padded into gfx1151's 16-row WMMA tile. The address coverage is asserted
/// both before and after linearization, which must lift the partial C store's
/// gate into IF/ENDIF without moving a byte.
#[test]
fn test_matmul_m5_gfx1151_padded_wmma_compile_only() {
    let ast = matmul_kernel_ast(&[5, 16], &[16, 16], DType::Float16, DType::Float32);
    let optimized = optimize_kernel_with_config(
        ast,
        &amd_optimizer(AmdArch::Gfx1151, None),
        &pinned_tc_config(0, TcOptLevel::Unbounded),
    )
    .expect("gfx1151 padded tensor-core optimization");

    let nodes = optimized.toposort();
    assert!(
        nodes.iter().all(|u| !matches!(u.op(), Op::Reduce(..))),
        "pre-coalescing M=5 WMMA must not retain an operand-side range as a residual REDUCE",
    );
    let params = nodes
        .iter()
        .filter_map(|u| match u.op() {
            Op::Param(ops::Param { shape, arg }) => Some((arg.slot, u.dtype(), shape.vmax().try_int())),
            _ => None,
        })
        .collect::<Vec<_>>();
    assert_eq!(
        params,
        vec![(0, DType::Float32, Some(80)), (1, DType::Float16, Some(80)), (2, DType::Float16, Some(256))],
        "kernel ABI must be C[5x16], A[5x16], B[16x16]",
    );

    let wmma_node = find_wmma(&nodes);
    let Op::Wmma(ops::Wmma { metadata: wmma, c: accumulator, .. }) = wmma_node.op() else { unreachable!() };
    assert_eq!(wmma.dims, (16, 16, 16));
    assert_eq!((wmma.dtype_in.clone(), wmma.dtype_out.clone()), (DType::Float16, DType::Float32));
    assert_eq!((wmma.device, wmma.threads), (RendererDevice::AmdRdna3, 32));
    assert!(wmma.upcast_axes.is_none(), "expander must consume WMMA axis metadata");
    assert_eq!(
        accumulator.shape().unwrap().unwrap().last().and_then(|extent| extent.as_const()),
        Some(8),
        "gfx1151 must retain its eight-register hardware accumulator fragment",
    );
    Fragments::collect(&nodes, wmma_node, |_, gate| gate.clone()).assert_padded_5x16("optimized");

    let (linear, rendered) = render_amd(optimized, AmdArch::Gfx1151, "matmul_m5_gfx1151");
    let Op::Linear(ops::Linear { ops }) = linear.op() else { unreachable!() };

    let positions = |wanted: fn(&Op) -> bool| {
        ops.iter().enumerate().filter(|(_, u)| wanted(u.op())).map(|(position, _)| position).collect::<Vec<_>>()
    };
    let ifs = positions(|op| matches!(op, Op::If(..)));
    let endifs = positions(|op| matches!(op, Op::EndIf(..)));
    assert_eq!((ifs.len(), endifs.len()), (1, 1), "LINEAR must contain exactly the partial C store IF/ENDIF");
    let (if_position, if_node) = (ifs[0], &ops[ifs[0]]);
    let Op::If(ops::If { condition: if_condition, body: if_body }) = if_node.op() else { unreachable!() };
    let Op::EndIf(ops::EndIf { if_op: endif_owner }) = ops[endifs[0]].op() else { unreachable!() };
    assert!(is_lidx_lt(if_condition, 16), "partial C store IF must be lane<16");
    assert!(Arc::ptr_eq(endif_owner, if_node), "ENDIF must reference the partial-store IF by source identity");
    assert_eq!(if_body.len(), 1, "partial-store IF must own exactly one address dependency");
    assert_eq!(endifs[0], if_position + 2, "ENDIF must immediately follow the partial C store");
    let guarded_store = &ops[if_position + 1];
    let Op::Store(ops::Store { index: guarded_address, value: guarded_value, .. }) = guarded_store.op() else {
        panic!("the partial C store must immediately follow its IF")
    };
    assert!(Arc::ptr_eq(&if_body[0], guarded_address), "IF body must own the partial store address by identity");

    let linear_fragments = Fragments::collect(ops, find_wmma(ops), |store, gate| {
        assert!(gate.is_none(), "LINEAR cleanup must move C gates to IF/ENDIF");
        Arc::ptr_eq(store, guarded_store).then(|| if_condition.clone())
    });
    linear_fragments.assert_padded_5x16("linearized");

    assert!(rendered.code.contains("llvm.amdgcn.wmma.f32.16x16x16.f16"), "must select gfx11 f16 WMMA");
    assert!(!rendered.code.contains("mfma"), "gfx1151 must not select CDNA MFMA");
    let rendered_op =
        |id| rendered.operations.iter().find(|operation| operation.uop_id == id).expect("rendered UOp metadata");
    let result_of = |id| rendered_op(id).result.clone().expect("rendered result name");
    for AFragment { load, index, gate, alt, .. } in &linear_fragments.a {
        let (load_render, index_render) = (rendered_op(load.id), rendered_op(index.id));
        let (address_name, gate_name, alt_name) = (result_of(index.id), result_of(gate.id), result_of(alt.id));
        assert_eq!(index_render.lines.len(), 1, "each A address must render one GEP");
        assert!(
            index_render.lines[0].contains("getelementptr") && index_render.lines[0].contains("half"),
            "A address metadata must own its half-vector GEP: {:?}",
            index_render.lines
        );
        assert!(load_render.lines.iter().any(|line| line.contains("br i1") && line.contains(&gate_name)));
        let (load_ty, phi_ty) = (format!("load <{A_LANES} x half>"), format!("phi <{A_LANES} x half>"));
        assert!(load_render.lines.iter().any(|line| line.contains(&load_ty) && line.contains(&address_name)));
        assert!(load_render.lines.iter().any(|line| line.contains(&phi_ty) && line.contains(&alt_name)));
        assert_eq!(
            load_render.source_ids,
            vec![index.id, alt.id, gate.id],
            "rendered A load sources must preserve ownership"
        );
    }

    let (address_name, value_name) = (result_of(guarded_address.id), result_of(guarded_value.id));
    let if_render = rendered_op(if_node.id);
    assert_eq!(if_render.source_ids, vec![if_condition.id, guarded_address.id]);
    assert!(if_render.lines.iter().any(|line| line.contains("br i1") && line.contains(&result_of(if_condition.id))));
    assert!(rendered_op(guarded_address.id).lines.iter().any(|line| line.contains("getelementptr")));
    assert!(
        rendered_op(guarded_store.id)
            .lines
            .iter()
            .any(|line| { line.contains("store float") && line.contains(&address_name) && line.contains(&value_name) })
    );
    assert_eq!(rendered_op(guarded_store.id).source_ids, vec![guarded_address.id, guarded_value.id]);
    let endif_render = rendered_op(ops[endifs[0]].id);
    assert_eq!(endif_render.source_ids, vec![if_node.id]);
    assert!(endif_render.lines.iter().any(|line| line.contains("br label") && line.contains("if_end_")));
}

/// Hardware acceptance for the compile-only regression above. This test exits
/// before dispatch unless the selected device is exactly AMD:0 on gfx1151.
///
/// Run once after a clean boot:
/// `SVOD_DEVICE=AMD:0 cargo test -p svod-tensor test_matmul_m5_gfx1151_padded_wmma_amd -- --ignored --nocapture --test-threads=1`.
#[test]
#[ignore = "requires AMD:0 with gfx1151; dispatches a real padded WMMA kernel"]
fn test_matmul_m5_gfx1151_padded_wmma_amd() {
    use svod_dtype::{AmdArch, DeviceSpec};

    setup_test_tracing();
    let device = DeviceSpec::Amd { device_id: 0 };
    assert_eq!(svod_device::registry::resolve_amd_arch_from_topology(0).expect("AMD:0 topology"), AmdArch::Gfx1151);

    let a_data = (0..5 * 16).map(|i| (i as f32 % 11.0 - 5.0) * 0.125).collect::<Vec<_>>();
    let b_data = (0..16 * 16).map(|i| (i as f32 % 13.0 - 6.0) * 0.0625).collect::<Vec<_>>();
    let expected = (0..5)
        .flat_map(|m| {
            let a_data = &a_data;
            let b_data = &b_data;
            (0..16).map(move |n| (0..16).map(|k| a_data[m * 16 + k] * b_data[k * 16 + n]).sum::<f32>())
        })
        .collect::<Vec<_>>();

    let a = Tensor::from_slice(&a_data).try_reshape([5, 16]).unwrap().cast(DType::Float16);
    let b = Tensor::from_slice(&b_data).try_reshape([16, 16]).unwrap().cast(DType::Float16);
    assert_eq!(a.device(), device, "set SVOD_DEVICE=AMD:0; refusing to dispatch elsewhere");
    assert_eq!(b.device(), device, "set SVOD_DEVICE=AMD:0; refusing to dispatch elsewhere");

    let heuristics = HeuristicsConfig::builder()
        .tc_opt(TcOptLevel::Padded)
        .tc_select(TcSelect::Index(0))
        .matvec_enabled(false)
        .build();
    let optimizer = OptimizerConfig::builder().strategy(OptStrategy::Heuristic).heuristics(heuristics).build();
    let config = prep_config(optimizer);
    let c = a.matmul_with().other(&b).dtype(DType::Float32).call().expect("tensor matmul");
    assert_eq!(c.device(), device);

    let plan = c.prepare_with(&config).expect("prepare padded WMMA on AMD:0");
    assert!(
        plan.kernels().any(|kernel| kernel.code.contains("llvm.amdgcn.wmma.f32.16x16x16.f16")),
        "prepared plan must contain gfx11 f16-to-f32 WMMA before execution"
    );

    plan.execute().expect("dispatch padded WMMA");
    let output = plan.output_buffer().expect("matmul output buffer");
    output.synchronize().expect("synchronize padded WMMA immediately after dispatch");
    let mut actual = vec![0.0f32; 5 * 16];
    output
        .copyout(unsafe {
            std::slice::from_raw_parts_mut(actual.as_mut_ptr().cast::<u8>(), actual.len() * std::mem::size_of::<f32>())
        })
        .expect("copy padded WMMA output to host");

    for (i, (&actual, &expected)) in actual.iter().zip(&expected).enumerate() {
        assert!(
            (actual - expected).abs() <= 2e-2,
            "mismatch at output {i}: GPU={actual}, CPU={expected}, diff={}",
            (actual - expected).abs()
        );
    }
}

/// Ampere+ tensor cores end to end on `CUDA:0`: an `in_dtype` matmul
/// accumulating in `out_dtype` must lower through `mma.sync` (asserted on the
/// rendered IR of the prepared plan) and match the f32 reference. The inputs
/// are small integers, exact in f16, bf16 and int8, so only accumulation order
/// separates the float GPU sums from the reference; the int8 `m16n8k32`
/// (`satfinite.s8`, the quantized-linear path) accumulates in int32 and must
/// match exactly.
#[test_case(DType::Float16, DType::Float32, 0, "m16n8k16.row.col.f32.f32"; "f16")]
#[test_case(DType::BFloat16, DType::Float32, 1, "m16n8k16.row.col.bf16"; "bf16")]
#[test_case(DType::Int8, DType::Int32, 5, "m16n8k32.row.col.satfinite.s8"; "int8")]
fn test_matmul_cuda_tensor_core_matches_reference(in_dtype: DType, out_dtype: DType, tc_index: usize, intrinsic: &str) {
    setup_test_tracing();
    let Some(config) = PrepareConfig::for_cuda_if_available() else {
        eprintln!("skipped: default device is not a CUDA GPU");
        return;
    };
    let arch = crate::config::cuda_test_arch().expect("the CUDA test device is open");
    if !arch.has_bf16_mma() {
        eprintln!("skipped: {arch} has no m16n8k16 tensor cores");
        return;
    }
    let size = 64;
    let a_nd = Array2::from_shape_fn((size, size), |(m, k)| ((m * 7 + k) % 7) as f32 - 3.0);
    let b_nd = Array2::from_shape_fn((size, size), |(k, n)| ((k * 5 + n) % 5) as f32 - 2.0);
    let a = Tensor::from_ndarray(&a_nd).cast(in_dtype.clone());
    let b = Tensor::from_ndarray(&b_nd).cast(in_dtype);
    let heuristics = HeuristicsConfig::builder().tc_select(TcSelect::Index(tc_index)).matvec_enabled(false).build();
    let optimizer = OptimizerConfig::builder().strategy(OptStrategy::Heuristic).heuristics(heuristics).build();
    let config = PrepareConfig { optimizer, ..config };

    let build = || a.matmul_with().other(&b).dtype(out_dtype.clone()).call().unwrap();
    let plan = build().prepare_with(&config).unwrap();
    let mma = format!("@llvm.nvvm.mma.{intrinsic}(");
    assert!(
        plan.kernels().any(|kernel| kernel.code.contains(&mma)),
        "the prepared plan must carry {mma}:\n{}",
        plan.kernels().map(|kernel| kernel.code.as_str()).collect::<Vec<_>>().join("\n")
    );
    let c = build();
    assert_eq!(c.uop().dtype(), out_dtype);
    c.realize_with(&config).unwrap();
    let (actual, tolerance) = if out_dtype.is_float() {
        (c.as_vec::<f32>().unwrap(), 1e-3)
    } else {
        (c.as_vec::<i32>().unwrap().into_iter().map(|value| value as f32).collect(), 0.5)
    };
    assert_matmul_close(&actual, &a_nd.dot(&b_nd), tolerance);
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

/// gfx942 (CDNA3) MFMA tensor-core matmul: end-to-end proof + numerical
/// validation, parameterized over the low-precision input dtype. A
/// `in_dtype·in_dtype` matmul accumulating in f32 matches a cdna3 tensor core,
/// so BEAM must lower it to `intrinsic`. Inputs are small integers (−3..3 /
/// −2..2, all exact in bf16/f16/fp8e4m3), so the MFMA result — accumulated
/// across the residual K-tile loop and fanned out across the M/N output tiles —
/// must equal the f32 reference exactly. Guards both the reduce-loop lowering
/// and the per-tile expansion. `tol` stays small because the inputs round-trip
/// losslessly and the accumulation is in f32.
fn validate_mfma_square(size: usize, in_dtype: DType, intrinsic: &str, tol: f32) {
    let a_data: Vec<f32> = (0..size * size).map(|x| ((x % 7) as f32) - 3.0).collect();
    let b_data: Vec<f32> = (0..size * size).map(|x| ((x % 5) as f32) - 2.0).collect();
    let a_nd = Array2::from_shape_vec((size, size), a_data).unwrap();
    let b_nd = Array2::from_shape_vec((size, size), b_data).unwrap();

    let beam = prep_config(
        OptimizerConfig::builder()
            .strategy(OptStrategy::Beam { width: 2 })
            .beam(BeamConfig::builder().disable_cache(true).build())
            .build(),
    );
    let build = || {
        let a = Tensor::from_ndarray(&a_nd).cast(in_dtype.clone());
        let b = Tensor::from_ndarray(&b_nd).cast(in_dtype.clone());
        a.matmul_with().other(&b).dtype(DType::Float32).call().unwrap()
    };

    // 1) The selected kernel must actually use the expected MFMA (not a fallback).
    let probe = build();
    let plan = probe.prepare_with(&beam).expect("prepare should succeed");
    let saw_mfma = plan.prepared_kernels().iter().any(|k| k.kernel.code.contains(intrinsic));
    assert!(saw_mfma, "BEAM did not select {intrinsic} for a {in_dtype:?} {size}x{size} matmul on gfx942");

    // 2) The MFMA result must match the f32 reference (exact for integer inputs).
    let c = build();
    c.realize_with(&beam).unwrap();
    let expected = a_nd.dot(&b_nd);
    assert_matmul_close(&c.as_vec::<f32>().unwrap(), &expected, tol);
}

/// Hardware-gated: `SVOD_DEVICE=AMD:0 cargo test -p svod-tensor test_matmul_bf16_mfma_validated -- --ignored --nocapture`.
#[test]
#[ignore]
fn test_matmul_bf16_mfma_validated() {
    validate_mfma_square(512, DType::BFloat16, "llvm.amdgcn.mfma.f32.16x16x16bf16.1k", 1.0);
}

/// gfx942 f16 16×16×16 MFMA (the `f16` plain form).
#[test]
#[ignore]
fn test_matmul_f16_mfma_validated() {
    validate_mfma_square(512, DType::Float16, "llvm.amdgcn.mfma.f32.16x16x16f16", 1.0);
}

/// gfx942 fp8 (e4m3) 16×16×32 MFMA. The cdna3 fp8 tensor core is K=32, so this
/// also exercises the K=32 reduce-tile lowering and i64 operand packing. Uses a
/// smaller matrix: the fp8 path compiles many BEAM candidates (each with the
/// fp8-conversion prelude), so 512² BEAM is ~8min; 128² keeps it tractable while
/// still tiling into the 16×16×32 core.
#[test]
#[ignore]
fn test_matmul_fp8_mfma_validated() {
    validate_mfma_square(128, DType::FP8E4M3, "llvm.amdgcn.mfma.f32.16x16x32.fp8.fp8", 1.0);
}

// ========== Validated Matmul Tests (64x64 with env_config) ==========

#[test]
fn test_independent_reduce_plus_matmul_uses_one_kernel() {
    let a_nd = Array2::from_shape_fn((16, 16), |(m, k)| ((m + k) % 7) as f32 / 16.0);
    let b_nd = Array2::from_shape_fn((16, 16), |(k, n)| ((k + 2 * n) % 5) as f32 / 16.0);
    let a = Tensor::from_ndarray(&a_nd).cast(DType::Float16);
    let b = Tensor::from_ndarray(&b_nd).cast(DType::Float16);
    a.realize().unwrap();
    b.realize().unwrap();
    let x = Tensor::from_slice((0..16).map(|value| value as f32 / 8.0).collect::<Vec<_>>());
    let build = || a.matmul(&b).unwrap().try_add(x.sum(0).unwrap()).unwrap();
    let config: PrepareConfig = OptimizerConfig::builder()
        .strategy(OptStrategy::Heuristic)
        .heuristics(HeuristicsConfig::builder().tc_opt(TcOptLevel::Padded).build())
        .build()
        .into();

    let plan = build().prepare_with(&config).unwrap();
    assert_eq!(plan.kernels().count(), 1, "the independent reduction and GEMM must reach one optimizer call");
    if matches!(a.device(), DeviceSpec::Cuda { .. }) {
        assert!(
            plan.kernels().any(|kernel| kernel.code.contains("mma.sync") || kernel.code.contains("llvm.nvvm.mma")),
            "CUDA must claim the second GEMM"
        );
    }

    let result = build();
    result.realize_with(&config).unwrap();
    let expected = a_nd.dot(&b_nd).mapv(|value| value + 15.0);
    assert_matmul_close(&result.cast(DType::Float32).as_vec::<f32>().unwrap(), &expected, 1e-3);
}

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

/// Whisper's decoder logits `[rows, 384] x [384, 51865]`: the vocabulary axis
/// (5·11·23·41) has no standard block divisor, so the heuristic pads it to a
/// multiple of 32 and masks the tail. The launch must fill at least a warp per
/// block and the padded lanes must not leak into the result.
#[test_case(2, DType::Float32, 1e-3; "two rows f32")]
#[test_case(2, DType::Float16, 0.1; "two rows f16")]
#[test_case(1, DType::Float32, 1e-3; "one row f32 matvec")]
#[test_case(1, DType::Float16, 0.1; "one row f16 matvec")]
fn test_matmul_cuda_padded_vocabulary_axis(rows: usize, dtype: DType, tol: f32) {
    let Some(config) = PrepareConfig::for_cuda_if_available() else {
        eprintln!("skipped: default device is not a CUDA GPU");
        return;
    };
    let (k, n) = (384, 51865);
    // Zero-mean multiples of 1/32: exact in f16, so the f32 reference sees the same inputs.
    let a_nd = Array2::from_shape_fn((rows, k), |(m, i)| (((m * 17 + i) % 23) as f32 - 11.0) / 32.0);
    let b_nd = Array2::from_shape_fn((k, n), |(i, j)| (((i * 13 + j) % 29) as f32 - 14.0) / 32.0);
    let a = Tensor::from_ndarray(&a_nd).cast(dtype.clone());
    let b = Tensor::from_ndarray(&b_nd).cast(dtype);
    a.realize().unwrap();
    b.realize().unwrap();

    let build = || a.matmul(&b).unwrap();
    let plan = build().prepare_with(&config).unwrap();
    let reduce_kernels: Vec<_> = plan.kernels().filter(|kernel| kernel.entry_point.starts_with("r_")).collect();
    assert_eq!(reduce_kernels.len(), 1, "one matmul kernel expected");
    let local = reduce_kernels[0].local_size.as_ref().expect("the matmul launches with a block size");
    let threads: i64 = local.iter().map(|dim| dim.vmax().try_int().expect("constant block dim")).product();
    assert!(threads >= 32, "{}: {threads} threads per block", reduce_kernels[0].entry_point);

    let c = build();
    c.realize_with(&config).unwrap();
    let c = c.cast(DType::Float32);
    c.realize().unwrap();
    assert_matmul_close(&c.as_vec::<f32>().unwrap(), &a_nd.dot(&b_nd), tol);
}
