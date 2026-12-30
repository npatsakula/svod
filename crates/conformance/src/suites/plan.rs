//! ExecutionPlan conformance suite: mutating input replay, concurrent `replicate()`,
//! `profile()`, symbolic `Variable` dynamic shape replay, baked-weight immutability &
//! replacement rejection, and companion fallback.

use svod_device::{Buffer, BufferSpec};
use svod_dtype::{DType, DeviceSpec};
use svod_ir::SInt;
use svod_runtime::ProfileOptions;
use svod_tensor::{Tensor, Variable};

use crate::capabilities::{BackendCapabilities, FeatureFlags, Requirements};
use crate::runner::ConformanceCase;
use crate::suites::{
    check_against_cpu, decode_float_bytes, encode_float_bytes, primary_float, tensor_float, tensor_float_from_slice,
};

pub fn cases() -> Vec<ConformanceCase> {
    vec![
        ConformanceCase::new(
            "plan::repeated_execute_mutating_inputs",
            Requirements::any_float().with_features(FeatureFlags::MUTATING_INPUTS),
            repeated_execute_mutating_inputs,
        ),
        ConformanceCase::new(
            "plan::replicate_concurrent_2_threads",
            Requirements::any_float().with_features(FeatureFlags::REPLICATE),
            replicate_concurrent_2_threads,
        ),
        ConformanceCase::new(
            "plan::profile_plan",
            Requirements::any_float().with_features(FeatureFlags::PROFILING),
            profile_plan,
        ),
        ConformanceCase::new(
            "plan::dynamic_shapes_symbolic_replay",
            Requirements::any_float().with_features(FeatureFlags::DYNAMIC_SHAPES),
            dynamic_shapes_symbolic_replay,
        ),
        ConformanceCase::new(
            "plan::symbolic_shape_declined_cleanly",
            Requirements::any_float(),
            symbolic_shape_declined_cleanly,
        ),
        ConformanceCase::new(
            "plan::baked_weights_immutable_and_replacement_rejected",
            Requirements::any_float().with_features(FeatureFlags::BAKED_WEIGHTS),
            baked_weights_immutable_and_replacement_rejected,
        ),
        ConformanceCase::new(
            "plan::companion_fallback",
            Requirements::any_float().with_features(FeatureFlags::COMPANION_FALLBACK),
            companion_fallback,
        ),
    ]
}

fn read_float_buf(buf: &Buffer, dtype: &DType, count: usize) -> Result<Vec<f32>, String> {
    let mut raw = vec![0u8; count * dtype.bytes()];
    buf.copyout_prefix(&mut raw).map_err(|e| format!("copyout_prefix failed: {e}"))?;
    decode_float_bytes(dtype, &raw)
}

fn write_float_buf(buf: &mut Buffer, dtype: &DType, vals: &[f32]) -> Result<(), String> {
    let raw = encode_float_bytes(dtype, vals)?;
    buf.copyin(&raw).map_err(|e| format!("copyin failed: {e}"))
}

fn repeated_execute_mutating_inputs(caps: &BackendCapabilities) -> Result<(), String> {
    let dtype = primary_float(caps)?;
    let x = tensor_float_from_slice(&dtype, &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], &[8])?;
    let bias_vals = [0.5f32, -0.5, 1.0, -1.0, 2.0, -2.0, 0.25, -0.25];
    let bias = tensor_float_from_slice(&dtype, &bias_vals, &[8])?;
    let two = Tensor::const_(2.0, dtype.clone());
    let y = x.try_mul(&two).and_then(|t| t.try_add(&bias)).map_err(|e| e.to_string())?;
    let plan = y.prepare_with(&caps.prepare_config).map_err(|e| format!("prepare_with failed: {e}"))?;

    plan.execute().map_err(|e| format!("first execute failed: {e}"))?;
    let out1 = read_float_buf(plan.output_buffer().ok_or("missing output buffer")?, &dtype, 8)?;
    let exp1 = [2.5f32, 3.5, 7.0, 7.0, 12.0, 10.0, 14.25, 15.75];
    caps.assert_close_f32(&dtype, &out1, &exp1, "plan::mutating_inputs iter 1")?;

    let mut x_buf = x.buffer().ok_or("input tensor missing buffer")?;
    let new_x = [-1.0f32, 0.0, 10.0, -4.0, 3.0, 2.0, -0.5, 1.5];
    write_float_buf(&mut x_buf, &dtype, &new_x)?;

    plan.execute().map_err(|e| format!("second execute failed: {e}"))?;
    let out2 = read_float_buf(plan.output_buffer().ok_or("missing output buffer")?, &dtype, 8)?;
    let exp2: Vec<f32> = new_x.iter().zip(bias_vals).map(|(&xv, bv)| xv * 2.0 + bv).collect();
    caps.assert_close_f32(&dtype, &out2, &exp2, "plan::mutating_inputs iter 2")
}

fn replicate_concurrent_2_threads(caps: &BackendCapabilities) -> Result<(), String> {
    let dtype = primary_float(caps)?;
    let w_vals = [0.5f32, 1.5, -1.0, 2.0, 0.25, -0.5, 3.0, -2.0];
    let b_vals = [1.0f32, -1.0, 0.5, -0.5, 2.0, -2.0, 0.0, 1.0];
    let x = tensor_float_from_slice(&dtype, &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], &[8])?;
    let w = tensor_float_from_slice(&dtype, &w_vals, &[8])?;
    let b = tensor_float_from_slice(&dtype, &b_vals, &[8])?;
    let y = x.try_mul(&w).and_then(|t| t.try_add(&b)).map_err(|e| e.to_string())?;

    let mut plan_a = y.prepare_with(&caps.prepare_config).map_err(|e| format!("prepare_with failed: {e}"))?;
    let x_storage = x.buffer().ok_or("input missing buffer")?.storage_id();
    let x_idx = plan_a
        .buffers()
        .iter()
        .position(|buf| buf.storage_id() == x_storage)
        .ok_or("could not locate input buffer in plan")?;
    plan_a.declare_input(x_idx).map_err(|e| format!("declare_input failed: {e}"))?;

    let mut plan_b = plan_a.replicate().map_err(|e| format!("replicate failed: {e}"))?;
    if plan_a.buffers()[x_idx].storage_id() == plan_b.buffers()[x_idx].storage_id() {
        return Err("replicated plan shared declared input storage with original".to_string());
    }

    let in_a = [2.0f32, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0, 16.0];
    let in_b = [-3.0f32, 1.0, -5.0, 7.0, -2.0, 9.0, -1.0, 4.0];
    write_float_buf(plan_a.buffer_at_mut(x_idx).ok_or("missing x_idx in plan_a")?, &dtype, &in_a)?;
    write_float_buf(plan_b.buffer_at_mut(x_idx).ok_or("missing x_idx in plan_b")?, &dtype, &in_b)?;

    let dtype_a = dtype.clone();
    let dtype_b = dtype.clone();
    let (res_a, res_b): (Result<Vec<f32>, String>, Result<Vec<f32>, String>) = std::thread::scope(|s| {
        let ha = s.spawn(move || {
            for _ in 0..4 {
                plan_a.execute().map_err(|e| format!("plan_a execute failed: {e}"))?;
            }
            read_float_buf(plan_a.output_buffer().ok_or("plan_a missing output")?, &dtype_a, 8)
        });
        let hb = s.spawn(move || {
            for _ in 0..4 {
                plan_b.execute().map_err(|e| format!("plan_b execute failed: {e}"))?;
            }
            read_float_buf(plan_b.output_buffer().ok_or("plan_b missing output")?, &dtype_b, 8)
        });
        (ha.join().expect("thread A panicked"), hb.join().expect("thread B panicked"))
    });

    let out_a = res_a?;
    let out_b = res_b?;
    let exp_a: Vec<f32> = in_a.iter().zip(&w_vals).zip(&b_vals).map(|((&xv, &wv), &bv)| xv * wv + bv).collect();
    let exp_b: Vec<f32> = in_b.iter().zip(&w_vals).zip(&b_vals).map(|((&xv, &wv), &bv)| xv * wv + bv).collect();

    caps.assert_close_f32(&dtype, &out_a, &exp_a, "plan::replicate thread A")?;
    caps.assert_close_f32(&dtype, &out_b, &exp_b, "plan::replicate thread B")
}

fn profile_plan(caps: &BackendCapabilities) -> Result<(), String> {
    let dtype = primary_float(caps)?;
    let a = tensor_float(&dtype, &[8, 12], 601, -1.0, 1.0)?;
    let b = tensor_float(&dtype, &[12, 8], 602, -1.0, 1.0)?;
    let out = a.matmul(&b).and_then(|t| t.relu()).map_err(|e| e.to_string())?;
    let plan = out.prepare_with(&caps.prepare_config).map_err(|e| format!("prepare_with failed: {e}"))?;

    let report = plan.profile(&ProfileOptions::default()).map_err(|e| format!("plan.profile failed: {e}"))?;
    if report.stages.is_empty() {
        return Err("plan.profile() returned zero stages".to_string());
    }
    let total_kernels: usize = report.stages.iter().map(|s| s.kernels.len()).sum();
    if total_kernels == 0 {
        return Err("plan.profile() returned zero profiled kernels".to_string());
    }
    let table = report.render_table();
    if table.trim().is_empty() {
        return Err("RunProfile::render_table() returned empty output".to_string());
    }
    Ok(())
}

fn dynamic_shapes_symbolic_replay(caps: &BackendCapabilities) -> Result<(), String> {
    let dtype = primary_float(caps)?;
    let (max_rows, cols) = (8usize, 4usize);
    let xs: Vec<f32> = (0..max_rows * cols).map(|i| (i as f32) * 0.5 - 3.0).collect();
    let x = tensor_float_from_slice(&dtype, &xs, &[max_rows, cols])?;

    let n = Variable::new("n", 1, max_rows as i64);
    let xb = x
        .try_shrink([Some((SInt::Const(0), n.bind(3).map_err(|e| e.to_string())?.as_sint())), None])
        .map_err(|e| e.to_string())?;
    let two = Tensor::const_(2.0, dtype.clone());
    let one = Tensor::const_(1.0, dtype.clone());
    let out = xb.try_mul(&two).and_then(|t| t.try_add(&one)).map_err(|e| e.to_string())?.contiguous();

    let mut plan = Tensor::prepare_batch_with([&out], &caps.prepare_config)
        .map_err(|e| format!("prepare_batch_with failed: {e}"))?;

    for rows in [3usize, 1, 8, 5] {
        let bound = n.bind(rows as i64).map_err(|e| e.to_string())?;
        plan.execute_with_vars(&[bound.as_var_val()])
            .map_err(|e| format!("execute_with_vars(n={rows}) failed: {e}"))?;
        let out_buf = out.buffer().ok_or("dynamic output tensor missing buffer")?;
        let got = read_float_buf(&out_buf, &dtype, rows * cols)?;
        let expected: Vec<f32> = xs[..rows * cols].iter().map(|&v| v * 2.0 + 1.0).collect();
        caps.assert_close_f32(&dtype, &got, &expected, &format!("plan::dynamic_shapes n={rows}"))?;
    }
    Ok(())
}

fn baked_weights_immutable_and_replacement_rejected(caps: &BackendCapabilities) -> Result<(), String> {
    let dtype = primary_float(caps)?;
    let x = tensor_float(&dtype, &[2, 8], 610, -1.0, 1.0)?;
    let w = tensor_float(&dtype, &[8, 8], 611, -0.5, 0.5)?;
    let y = x.linear().weight(&w).call().map_err(|e| e.to_string())?;
    let mut plan = y.prepare_with(&caps.prepare_config).map_err(|e| format!("prepare_with failed: {e}"))?;

    let weight_buf_idx = plan
        .prepared_graphs()
        .iter()
        .flat_map(|g| g.weight_indices.iter().filter_map(|&pos| g.buffer_indices.get(pos).copied()))
        .next()
        .ok_or_else(|| {
            "backend advertised FeatureFlags::BAKED_WEIGHTS but prepared linear plan has no baked weight slots"
                .to_string()
        })?;

    let mut w_buf = plan.buffers()[weight_buf_idx].clone();
    if !w_buf.is_immutable() {
        return Err(format!("baked weight buffer at index {weight_buf_idx} was not sealed immutable"));
    }
    let zeros = vec![0u8; w_buf.size()];
    match w_buf.copyin(&zeros) {
        Err(svod_device::Error::ImmutableBuffer { .. }) => {}
        Err(other) => return Err(format!("expected ImmutableBuffer on baked weight copyin, got {other:?}")),
        Ok(()) => return Err("baked weight allowed host copyin".to_string()),
    }

    let allocator =
        svod_device::registry::registry().get(&caps.device).map_err(|e| format!("allocator lookup: {e}"))?;
    let replacement = Buffer::allocate(allocator, w_buf.dtype(), w_buf.shape().to_vec(), BufferSpec::default())
        .map_err(|e| format!("replacement alloc failed: {e}"))?;
    *plan.buffer_at_mut(weight_buf_idx).ok_or("missing weight_buf_idx")? = replacement;

    match plan.execute() {
        Err(_) => Ok(()),
        Ok(()) => Err("plan.execute() succeeded after replacing a baked weight buffer".to_string()),
    }
}

fn companion_fallback(caps: &BackendCapabilities) -> Result<(), String> {
    let dtype = primary_float(caps)?;

    // 1. Transcendental + reduction mix that exercises companion fallback on graph-only backends.
    check_against_cpu(caps, &dtype, "plan::companion_fallback_ops", || {
        let x = tensor_float(&dtype, &[2, 5, 7], 620, -1.5, 1.5)?;
        let s = x.sin().map_err(|e| e.to_string())?;
        let c = x.cos().map_err(|e| e.to_string())?;
        s.try_add(&c).and_then(|t| t.sum(-1isize)).map_err(|e| e.to_string())
    })?;

    // 2. Size-1 cross-device broadcast comparison (regression guard for companion routing).
    let len_on_target = Tensor::from_slice_with().source([3i32]).device(DeviceSpec::cpu()).call().to(caps.device);
    len_on_target.realize_with(&caps.prepare_config).map_err(|e| format!("len copy failed: {e}"))?;
    let arange = Tensor::arange(0, Some(6), Some(1)).map_err(|e| e.to_string())?;
    let expanded = len_on_target.try_reshape([1]).and_then(|t| t.try_expand([6])).map_err(|e| e.to_string())?;
    let mask = arange.try_lt(&expanded).map_err(|e| e.to_string())?.cast(dtype.clone());
    let got = caps.realize_f32(&mask)?;
    caps.assert_close_f32(&dtype, &got, &[1.0, 1.0, 1.0, 0.0, 0.0, 0.0], "plan::companion_fallback_mask")
}

/// Regression guard ensuring backends without `DYNAMIC_SHAPES` decline or fall
/// back cleanly on symbolic shapes without panicking (e.g. `shape::to_static`
/// panicking on symbolic dims), while `DYNAMIC_SHAPES` backends execute accurately.
fn symbolic_shape_declined_cleanly(caps: &BackendCapabilities) -> Result<(), String> {
    let dtype = primary_float(caps)?;
    let (max_rows, cols) = (8usize, 4usize);
    let xs: Vec<f32> = (0..max_rows * cols).map(|i| (i as f32) * 0.25 - 1.0).collect();
    let x = tensor_float_from_slice(&dtype, &xs, &[max_rows, cols])?;
    let n = Variable::new("sym_n", 1, max_rows as i64);
    let xb = x
        .try_shrink([Some((SInt::Const(0), n.bind(3).map_err(|e| e.to_string())?.as_sint())), None])
        .map_err(|e| e.to_string())?;
    let out = xb.try_add(Tensor::const_(1.0, dtype.clone())).map_err(|e| e.to_string())?.contiguous();

    match Tensor::prepare_batch_with([&out], &caps.prepare_config) {
        Ok(mut plan) => {
            let bound = n.bind(3).map_err(|e| e.to_string())?;
            plan.execute_with_vars(&[bound.as_var_val()])
                .map_err(|e| format!("symbolic_shape execute_with_vars failed: {e}"))?;
            let out_buf = out.buffer().ok_or("symbolic output missing buffer")?;
            let got = read_float_buf(&out_buf, &dtype, 3 * cols)?;
            let expected: Vec<f32> = xs[..3 * cols].iter().map(|&v| v + 1.0).collect();
            caps.assert_close_f32(&dtype, &got, &expected, "plan::symbolic_shape_declined_cleanly")
        }
        Err(err) => {
            if caps.features.contains(FeatureFlags::DYNAMIC_SHAPES) {
                Err(format!("backend advertised DYNAMIC_SHAPES but failed to prepare symbolic shape: {err}"))
            } else {
                // Static-shape backend declined cleanly with a structured error (no panic).
                Ok(())
            }
        }
    }
}
