//! Reduction conformance suite: sum, max, mean across axes, keepdim, non-contiguous, and f16.

use svod_dtype::DType;

use crate::capabilities::{DTypeSet, Requirements};
use crate::runner::ConformanceCase;
use crate::suites::{check_against_cpu, primary_float, tensor_f16, tensor_float};

pub fn cases() -> Vec<ConformanceCase> {
    vec![
        ConformanceCase::new("reduce::sum_last_axis", Requirements::any_float(), |caps| {
            let dtype = primary_float(caps)?;
            check_against_cpu(caps, &dtype, "reduce::sum_last_axis", || {
                tensor_float(&dtype, &[2, 4, 8], 301, -2.0, 2.0)?.sum(-1isize).map_err(|e| e.to_string())
            })
        }),
        ConformanceCase::new("reduce::sum_middle_axis", Requirements::any_float(), |caps| {
            let dtype = primary_float(caps)?;
            check_against_cpu(caps, &dtype, "reduce::sum_middle_axis", || {
                tensor_float(&dtype, &[2, 4, 8], 302, -2.0, 2.0)?.sum(1isize).map_err(|e| e.to_string())
            })
        }),
        ConformanceCase::new("reduce::sum_multi_axis_keepdim", Requirements::any_float(), |caps| {
            let dtype = primary_float(caps)?;
            check_against_cpu(caps, &dtype, "reduce::sum_multi_axis_keepdim", || {
                let out = tensor_float(&dtype, &[2, 3, 4, 5], 303, -2.0, 2.0)?
                    .sum_with()
                    .axes([1isize, 3].as_slice())
                    .keepdim(true)
                    .call()
                    .map_err(|e| e.to_string())?;
                let dims = out.dims().map_err(|e| e.to_string())?;
                if dims != vec![2, 1, 4, 1] {
                    return Err(format!("expected keepdim shape [2, 1, 4, 1], got {dims:?}"));
                }
                Ok(out)
            })
        }),
        ConformanceCase::new("reduce::max_last_and_middle_axis", Requirements::any_float(), |caps| {
            let dtype = primary_float(caps)?;
            for (ctx, seed, axis) in [("reduce::max_last_axis", 304, -1isize), ("reduce::max_middle_axis", 305, 1)] {
                check_against_cpu(caps, &dtype, ctx, || {
                    tensor_float(&dtype, &[2, 4, 8], seed, -5.0, 5.0)?.max(axis).map_err(|e| e.to_string())
                })?;
            }
            Ok(())
        }),
        ConformanceCase::new("reduce::mean_last_and_keepdim", Requirements::any_float(), |caps| {
            let dtype = primary_float(caps)?;
            check_against_cpu(caps, &dtype, "reduce::mean_last_axis", || {
                tensor_float(&dtype, &[2, 4, 8], 306, -3.0, 3.0)?.mean(-1isize).map_err(|e| e.to_string())
            })?;
            check_against_cpu(caps, &dtype, "reduce::mean_middle_keepdim", || {
                let out = tensor_float(&dtype, &[2, 4, 8], 307, -3.0, 3.0)?
                    .mean_with()
                    .axes(1isize)
                    .keepdim(true)
                    .call()
                    .map_err(|e| e.to_string())?;
                let dims = out.dims().map_err(|e| e.to_string())?;
                if dims != vec![2, 1, 8] {
                    return Err(format!("expected keepdim shape [2, 1, 8], got {dims:?}"));
                }
                Ok(out)
            })
        }),
        ConformanceCase::new("reduce::permuted_non_contiguous", Requirements::any_float(), |caps| {
            let dtype = primary_float(caps)?;
            check_against_cpu(caps, &dtype, "reduce::permuted_sum", || {
                let x = tensor_float(&dtype, &[2, 4, 6], 308, -2.0, 2.0)?
                    .try_permute(&[2, 0, 1])
                    .map_err(|e| e.to_string())?;
                x.sum(-1isize).map_err(|e| e.to_string())
            })?;
            check_against_cpu(caps, &dtype, "reduce::permuted_max", || {
                let x = tensor_float(&dtype, &[2, 4, 6], 309, -2.0, 2.0)?
                    .try_permute(&[2, 0, 1])
                    .map_err(|e| e.to_string())?;
                x.max(1isize).map_err(|e| e.to_string())
            })
        }),
        ConformanceCase::new("reduce::f16_sum_and_mean", Requirements::dtypes(DTypeSet::F16), |caps| {
            check_against_cpu(caps, &DType::Float16, "reduce::f16_sum", || {
                tensor_f16(&[2, 4, 8], 310, -1.5, 1.5)?.sum(-1isize).map_err(|e| e.to_string())
            })?;
            check_against_cpu(caps, &DType::Float16, "reduce::f16_mean", || {
                tensor_f16(&[2, 4, 8], 311, -1.5, 1.5)?.mean(-1isize).map_err(|e| e.to_string())
            })
        }),
    ]
}
