//! Matrix multiplication, linear, convolution, padding, and strided slice conformance suite.

use svod_dtype::DType;
use svod_tensor::nn::{Layer, Linear};

use crate::capabilities::{DTypeSet, Requirements};
use crate::runner::ConformanceCase;
use crate::suites::{check_against_cpu, primary_float, tensor_float};

pub fn cases() -> Vec<ConformanceCase> {
    let mut out: Vec<ConformanceCase> = [
        (
            "matmul_conv::matmul_2d_f32",
            Requirements::dtypes(DTypeSet::F32),
            Some(DType::Float32),
            &[16usize, 24][..],
            &[24usize, 12][..],
            401u64,
            402u64,
            1.0f32,
        ),
        (
            "matmul_conv::matmul_2d_f16",
            Requirements::dtypes(DTypeSet::F16),
            Some(DType::Float16),
            &[16, 24],
            &[24, 12],
            403,
            404,
            0.75,
        ),
        (
            "matmul_conv::batched_matmul_4d",
            Requirements::any_float(),
            None,
            &[2, 3, 8, 12],
            &[2, 3, 12, 6],
            409,
            410,
            1.0,
        ),
    ]
    .into_iter()
    .map(|(name, req, fixed_dtype, sa, sb, seed_a, seed_b, bound)| {
        ConformanceCase::new(name, req, move |caps| {
            let dtype = match &fixed_dtype {
                Some(dt) => dt.clone(),
                None => primary_float(caps)?,
            };
            check_against_cpu(caps, &dtype, name, || {
                let a = tensor_float(&dtype, sa, seed_a, -bound, bound)?;
                let b = tensor_float(&dtype, sb, seed_b, -bound, bound)?;
                a.matmul(&b).map_err(|e| e.to_string())
            })
        })
    })
    .collect();

    out.extend([
        ConformanceCase::new("matmul_conv::batched_matmul_3d", Requirements::any_float(), |caps| {
            let dtype = primary_float(caps)?;
            for (ctx, batch, sa, sb) in
                [("matmul_conv::batched_matmul_3d_b1", 1, 405, 406), ("matmul_conv::batched_matmul_3d_b4", 4, 407, 408)]
            {
                check_against_cpu(caps, &dtype, ctx, || {
                    let a = tensor_float(&dtype, &[batch, 8, 12], sa, -1.0, 1.0)?;
                    let b = tensor_float(&dtype, &[batch, 12, 6], sb, -1.0, 1.0)?;
                    a.matmul(&b).map_err(|e| e.to_string())
                })?;
            }
            Ok(())
        }),
        ConformanceCase::new("matmul_conv::linear_with_bias", Requirements::any_float(), |caps| {
            let dtype = primary_float(caps)?;
            check_against_cpu(caps, &dtype, "matmul_conv::linear_with_bias", || {
                let x = tensor_float(&dtype, &[2, 6, 16], 411, -1.0, 1.0)?;
                let w = tensor_float(&dtype, &[10, 16], 412, -0.5, 0.5)?;
                let b = tensor_float(&dtype, &[10], 413, -0.25, 0.25)?;
                Linear::new(w, Some(b)).forward(&x).map_err(|e| e.to_string())
            })
        }),
        ConformanceCase::new("matmul_conv::conv1d_depthwise_bias", Requirements::any_float(), |caps| {
            let dtype = primary_float(caps)?;
            check_against_cpu(caps, &dtype, "matmul_conv::conv1d_depthwise_bias", || {
                let x = tensor_float(&dtype, &[2, 4, 12], 414, -1.0, 1.0)?;
                let w = tensor_float(&dtype, &[4, 1, 3], 415, -0.5, 0.5)?;
                let b = tensor_float(&dtype, &[4], 416, -0.25, 0.25)?;
                x.conv1d().weight(&w).bias(&b).groups(4).padding((1, 1)).call().map_err(|e| e.to_string())
            })
        }),
        ConformanceCase::new("matmul_conv::conv2d_3x3_bias", Requirements::any_float(), |caps| {
            let dtype = primary_float(caps)?;
            check_against_cpu(caps, &dtype, "matmul_conv::conv2d_3x3_bias", || {
                let x = tensor_float(&dtype, &[1, 3, 8, 8], 417, -1.0, 1.0)?;
                let w = tensor_float(&dtype, &[4, 3, 3, 3], 418, -0.5, 0.5)?;
                let b = tensor_float(&dtype, &[4], 419, -0.25, 0.25)?;
                x.conv2d().weight(&w).bias(&b).padding(&[(1, 1), (1, 1)]).call().map_err(|e| e.to_string())
            })
        }),
        ConformanceCase::new("matmul_conv::pad_strided_slice_unaligned", Requirements::any_float(), |caps| {
            let dtype = primary_float(caps)?;
            check_against_cpu(caps, &dtype, "matmul_conv::pad_strided_slice_unaligned", || {
                let x = tensor_float(&dtype, &[3, 5, 7], 420, -2.0, 2.0)?;
                let padded = x.try_pad(&[(1, 1), (0, 2), (1, 0)]).map_err(|e| e.to_string())?;
                let sliced = padded
                    .slice_with()
                    .starts(&[0, 0, 0])
                    .ends([5i64, 7, 8].as_slice())
                    .steps(&[2, 1, 2])
                    .call()
                    .map_err(|e| e.to_string())?;
                let scale = tensor_float(&dtype, &[1, 1, 4], 421, 0.5, 1.5)?;
                sliced.try_mul(&scale).map_err(|e| e.to_string())
            })
        }),
    ]);
    out
}
