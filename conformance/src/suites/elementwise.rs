//! Elementwise arithmetic, unary math, broadcasting, comparisons, casts, f64, and bitwise ops.

use svod_dtype::DType;
use svod_tensor::Tensor;

use crate::capabilities::{BackendCapabilities, DTypeSet, FeatureFlags, Requirements};
use crate::runner::ConformanceCase;
use crate::suites::{check_against_cpu, primary_float, tensor_f32, tensor_float, tensor_float_from_slice};

pub fn cases() -> Vec<ConformanceCase> {
    let mut out: Vec<ConformanceCase> = [
        (
            "elementwise::f32_binary_arith",
            DTypeSet::F32,
            DType::Float32,
            101u64,
            102u64,
            -3.0f32,
            3.0f32,
            0.5f32,
            4.0f32,
        ),
        ("elementwise::f16_binary_arith", DTypeSet::F16, DType::Float16, 103, 104, -2.0, 2.0, 0.5, 3.0),
        ("elementwise::bf16_binary_arith", DTypeSet::BF16, DType::BFloat16, 113, 114, -2.0, 2.0, 0.5, 3.0),
    ]
    .into_iter()
    .map(|(name, req_dt, dtype, sa, sb, loa, hia, lob, hib)| {
        ConformanceCase::new(name, Requirements::dtypes(req_dt), move |caps| {
            check_against_cpu(caps, &dtype, name, || {
                let a = tensor_float(&dtype, &[2, 4, 8], sa, loa, hia)?;
                let b = tensor_float(&dtype, &[2, 4, 8], sb, lob, hib)?;
                let add = a.try_add(&b).map_err(|e| e.to_string())?;
                let sub = a.try_sub(&b).map_err(|e| e.to_string())?;
                add.try_mul(&sub).and_then(|t| t.try_div(&b)).map_err(|e| e.to_string())
            })
        })
    })
    .collect();

    out.extend([
        ConformanceCase::new("elementwise::f32_unary_math", Requirements::dtypes(DTypeSet::F32), f32_unary_math),
        ConformanceCase::new("elementwise::broadcasting", Requirements::any_float(), broadcasting),
        ConformanceCase::new(
            "elementwise::comparisons_and_where",
            Requirements::any_float().with_dtypes(DTypeSet::BOOL),
            comparisons_and_where,
        ),
        ConformanceCase::new(
            "elementwise::f16_f32_cast",
            Requirements::dtypes(DTypeSet::F16 | DTypeSet::F32),
            f16_f32_cast,
        ),
        ConformanceCase::new("elementwise::f64_arith", Requirements::dtypes(DTypeSet::F64), f64_arith),
        ConformanceCase::new(
            "elementwise::bitwise_ops",
            Requirements::new(DTypeSet::I32, FeatureFlags::BITWISE),
            bitwise_ops,
        ),
    ]);
    out
}

fn f32_unary_math(caps: &BackendCapabilities) -> Result<(), String> {
    check_against_cpu(caps, &DType::Float32, "elementwise::f32_unary_math", || {
        let x = tensor_f32(&[4, 8], 105, -2.0, 2.0)?;
        let pos = tensor_f32(&[4, 8], 106, 0.25, 4.0)?;
        let neg_abs = x.neg().abs();
        let sq = x.square();
        let sr = pos.try_sqrt().map_err(|e| e.to_string())?;
        let rsr = pos.try_rsqrt().map_err(|e| e.to_string())?;
        let ex = x.try_exp().map_err(|e| e.to_string())?;
        let lg = pos.try_log().map_err(|e| e.to_string())?;
        neg_abs
            .try_add(&sq)
            .and_then(|t| t.try_add(&sr))
            .and_then(|t| t.try_add(&rsr))
            .and_then(|t| t.try_add(&ex))
            .and_then(|t| t.try_add(&lg))
            .map_err(|e| e.to_string())
    })
}

fn broadcasting(caps: &BackendCapabilities) -> Result<(), String> {
    let dtype = primary_float(caps)?;
    check_against_cpu(caps, &dtype, "elementwise::broadcasting_3d", || {
        let scalar = tensor_float(&dtype, &[1, 1, 1], 107, -1.0, 1.0)?;
        let full = tensor_float(&dtype, &[2, 4, 8], 108, -2.0, 2.0)?;
        let row = tensor_float(&dtype, &[1, 8], 109, 0.5, 2.5)?;
        let col = tensor_float(&dtype, &[4, 1], 110, -1.5, 1.5)?;
        scalar.try_add(&full).and_then(|t| t.try_mul(&row)).and_then(|t| t.try_add(&col)).map_err(|e| e.to_string())
    })
}

fn comparisons_and_where(caps: &BackendCapabilities) -> Result<(), String> {
    let dtype = primary_float(caps)?;
    check_against_cpu(caps, &dtype, "elementwise::comparisons_and_where", || {
        let a = tensor_float_from_slice(&dtype, &[-2.0, -1.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0], &[8])?;
        let b = tensor_float_from_slice(&dtype, &[0.0, -1.0, 1.0, 0.5, 2.0, 4.0, 3.0, 5.0], &[8])?;
        let lt = a.try_lt(&b).map_err(|e| e.to_string())?;
        let gt = a.try_gt(&b).map_err(|e| e.to_string())?;
        let eq = a.try_eq(&b).map_err(|e| e.to_string())?;
        let ne = a.try_ne(&b).map_err(|e| e.to_string())?;

        let zero = Tensor::zeros(&[8], dtype.clone());
        let c1 = Tensor::ones(&[8], dtype.clone()).where_(&lt, &zero).map_err(|e| e.to_string())?;
        let c2 = Tensor::full(&[8], 2.0f32, dtype.clone()).where_(&gt, &zero).map_err(|e| e.to_string())?;
        let c3 = Tensor::full(&[8], 4.0f32, dtype.clone()).where_(&eq, &zero).map_err(|e| e.to_string())?;
        let c4 = Tensor::full(&[8], 8.0f32, dtype.clone()).where_(&ne, &zero).map_err(|e| e.to_string())?;
        c1.try_add(&c2).and_then(|t| t.try_add(&c3)).and_then(|t| t.try_add(&c4)).map_err(|e| e.to_string())
    })
}

fn f16_f32_cast(caps: &BackendCapabilities) -> Result<(), String> {
    check_against_cpu(caps, &DType::Float16, "elementwise::f16_f32_cast", || {
        let x32 = tensor_f32(&[4, 8], 111, -3.5, 3.5)?;
        let back32 = x32.cast(DType::Float16).cast(DType::Float32);
        let bias = tensor_f32(&[4, 8], 112, -0.5, 0.5)?;
        back32.try_add(&bias).map_err(|e| e.to_string())
    })
}

fn f64_arith(caps: &BackendCapabilities) -> Result<(), String> {
    let a_vals: Vec<f64> = vec![1e8, -2.5e7, std::f64::consts::PI, 0.125, -42.75, 100.25, 7.5, -0.5];
    let b_vals: Vec<f64> = vec![1e-3, 1.25e-2, std::f64::consts::E, 0.375, 12.5, -50.125, 2.5, 4.0];
    let a = Tensor::from_slice(a_vals.clone());
    let b = Tensor::from_slice(b_vals.clone());
    let out = a
        .try_add(&b)
        .and_then(|t| t.try_sub(&a))
        .and_then(|t| t.try_mul(&b))
        .and_then(|t| t.try_add(&b))
        .map_err(|e| e.to_string())?;
    out.realize_with(&caps.prepare_config).map_err(|e| format!("f64 realize failed: {e}"))?;
    let got = out.as_vec::<f64>().map_err(|e| format!("f64 as_vec failed: {e}"))?;

    for (idx, ((&x, &y), &g)) in a_vals.iter().zip(b_vals.iter()).zip(got.iter()).enumerate() {
        let expected = ((x + y) - x) * y + y;
        let diff = (g - expected).abs();
        let tol = 1e-10 + 1e-10 * expected.abs();
        if diff > tol {
            return Err(format!("elementwise::f64_arith mismatch at {idx}: got={g}, expected={expected}, diff={diff}"));
        }
    }
    Ok(())
}

fn bitwise_ops(caps: &BackendCapabilities) -> Result<(), String> {
    let a_vals: Vec<i32> = vec![0x0F0F_1234, -1, 0x55AA_00FF, 0x1234_5678, 0, 42, -12345, 0x7FFF_0001];
    let b_vals: Vec<i32> =
        vec![0x00FF_ABCD, 0x0F0F_0F0F, 0xAA55_FF00u32.cast_signed(), 0x0F0F_F0F0, 123, 99, 0x00FF_00FF, 0x0000_FFFF];
    let a = Tensor::from_slice(a_vals.clone());
    let b = Tensor::from_slice(b_vals.clone());

    for (op_name, t, exp) in [
        ("AND", a.try_bitand(&b), a_vals.iter().zip(&b_vals).map(|(&x, &y)| x & y).collect::<Vec<_>>()),
        ("OR", a.try_bitor(&b), a_vals.iter().zip(&b_vals).map(|(&x, &y)| x | y).collect::<Vec<_>>()),
        ("XOR", a.try_bitxor(&b), a_vals.iter().zip(&b_vals).map(|(&x, &y)| x ^ y).collect::<Vec<_>>()),
    ] {
        let t = t.map_err(|e| e.to_string())?;
        t.realize_with(&caps.prepare_config).map_err(|e| e.to_string())?;
        let got = t.as_vec::<i32>().map_err(|e| e.to_string())?;
        if got != exp {
            return Err(format!("bitwise {op_name} mismatch: got {got:?}, expected {exp:?}"));
        }
    }
    Ok(())
}
