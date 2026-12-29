//! Real Apple Neural Engine (ANE) hardware integration tests covering
//! ANE-internal mechanics not exercised by `svod-conformance`:
//! - Handle-only `IOSurface` storage (`!supports_views()`, `device_address` / `view` errors)
//! - Zero-copy fp16 `IOSurface` binding & strided non-64B-aligned packing
//! - `AneMetrics` execution / foreign-copy / stream-submit counters
//! - Multi-weight baking into one `CompiledGraph` + `origin_attribution`
//! - `AneStreamExecutor` / `SharedE5Stream` batching, staging forwarding, and profile interleaving

use std::sync::atomic::Ordering;

use svod_ane::{AneConfig, AneMetrics, ane_device, f16_bits_to_f32, f32_to_f16_bits};
use svod_device::Error as DeviceError;
use svod_dtype::default_device::with_default_device;
use svod_dtype::{DType, DeviceSpec};
use svod_runtime::ProfileOptions;
use svod_tensor::Tensor;

fn init_ane() -> std::sync::Arc<AneMetrics> {
    svod_cpu::register();
    assert!(
        svod_ane::has_devices(),
        "ANE hardware tests require Apple Neural Engine (`hw-tests`): {}",
        svod_ane::ffi::runtime_unavailable_reason().unwrap_or_default()
    );
    static METRICS: std::sync::OnceLock<std::sync::Arc<AneMetrics>> = std::sync::OnceLock::new();
    let metrics = METRICS.get_or_init(|| {
        let cache_dir = std::env::temp_dir().join("svod_ane_hw_test_cache");
        svod_ane::register_with_config(AneConfig::default().with_cache_dir(cache_dir))
    });
    std::sync::Arc::clone(metrics)
}

fn make_f32_data(len: usize, seed: usize) -> Vec<f32> {
    (0..len).map(|i| (((i.wrapping_mul(37).wrapping_add(seed * 13)) % 29) as f32 - 14.0) * 0.05).collect()
}

fn f32_slice_to_f16_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter().flat_map(|&v| f32_to_f16_bits(v).to_le_bytes()).collect()
}

fn f16_bytes_to_f32_vec(bytes: &[u8]) -> Vec<f32> {
    bytes.as_chunks::<2>().0.iter().map(|c| f16_bits_to_f32(u16::from_le_bytes(*c))).collect()
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b.iter()).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max)
}

#[test]
fn ane_iosurface_handle_contract_and_zero_copy_fp16_execution() {
    let metrics = init_ane();
    let ane = ane_device(0);

    let (m, k, n) = (64, 64, 64);
    let a_f16_bytes = f32_slice_to_f16_bytes(&make_f32_data(m * k, 1));
    let w_f16_bytes = f32_slice_to_f16_bytes(&make_f32_data(k * n, 2));

    let a_q = f16_bytes_to_f32_vec(&a_f16_bytes);
    let w_q = f16_bytes_to_f32_vec(&w_f16_bytes);
    let ref_mm = with_default_device(DeviceSpec::cpu(), || {
        let ta = Tensor::from_slice(&a_q).try_reshape([m as isize, k as isize]).unwrap();
        let tw = Tensor::from_slice(&w_q).try_reshape([k as isize, n as isize]).unwrap();
        let out = ta.matmul(&tw).unwrap();
        out.realize().unwrap();
        out.as_vec::<f32>().unwrap()
    });

    let before_exec = metrics.executions.load(Ordering::Relaxed);
    let ane_mm_f16 = with_default_device(ane, || {
        let ta = Tensor::from_raw_bytes(&a_f16_bytes, &[m, k], DType::Float16).unwrap();
        let tw = Tensor::from_raw_bytes(&w_f16_bytes, &[k, n], DType::Float16).unwrap();

        let buf_a = ta.buffer().expect("input buffer");
        assert!(!buf_a.supports_views(), "ANE IOSurface must not advertise sub-views");
        assert!(matches!(buf_a.device_address(), Err(DeviceError::Unsupported { op: "device_address" })));
        assert!(matches!(buf_a.view(0, 16), Err(DeviceError::Unsupported { op: "view" })));

        let out = ta.matmul(&tw).unwrap();
        let plan = out.prepare().expect("ANE fp16 matmul prepare must succeed");
        assert_eq!(plan.prepared_graphs().len(), 1, "matmul must offload as one CompiledGraph");
        assert!(plan.prepared_kernels().is_empty(), "pure ANE matmul must emit zero kernels");

        plan.execute().expect("ANE fp16 matmul execute");
        let out_buf = out.buffer().expect("output buffer");
        let mut raw = vec![0u8; out_buf.size()];
        out_buf.copyout(&mut raw).unwrap();
        f16_bytes_to_f32_vec(&raw)
    });

    assert!(metrics.executions.load(Ordering::Relaxed) > before_exec);
    let err_mm = max_abs_diff(&ane_mm_f16, &ref_mm);
    assert!(err_mm < 2e-2, "ANE fp16 matmul max abs error vs CPU fp32 = {err_mm}");
}

#[test]
fn ane_companion_cpu_fallback_hits_direct_foreign_copy_metrics() {
    let metrics = init_ane();
    let ane = ane_device(0);

    let a_vals = make_f32_data(64 * 64, 21);
    let w_vals = make_f32_data(64 * 64, 22);

    let ref_out = with_default_device(DeviceSpec::cpu(), || {
        let ta = Tensor::from_slice(&a_vals).try_reshape([64, 64]).unwrap();
        let tw = Tensor::from_slice(&w_vals).try_reshape([64, 64]).unwrap();
        let scale = Tensor::const_(0.25f32, DType::Float32);
        let out = ta.matmul(&tw).unwrap().try_mul(&scale).unwrap().tan().unwrap();
        out.realize().unwrap();
        out.as_vec::<f32>().unwrap()
    });

    let before_foreign = metrics.foreign_copies.load(Ordering::Relaxed);
    let ane_out = with_default_device(ane, || {
        let ta = Tensor::from_slice(&a_vals).try_reshape([64, 64]).unwrap();
        let tw = Tensor::from_slice(&w_vals).try_reshape([64, 64]).unwrap();
        let scale = Tensor::const_(0.25f32, DType::Float32);
        // `matmul * 0.25` runs on ANE (`CompiledGraph`), `tan` falls back to
        // companion CPU (`CompiledProgram`) via explicit `Op::Copy` boundaries!
        let out = ta.matmul(&tw).unwrap().try_mul(&scale).unwrap().tan().unwrap();
        let plan = out.prepare().expect("mixed ANE + companion CPU graph must prepare");
        assert_eq!(plan.prepared_graphs().len(), 1, "matmul must execute as ANE CompiledGraph");
        assert!(!plan.prepared_kernels().is_empty(), "unclaimed tan must execute as companion CPU kernel");
        plan.execute().expect("mixed ANE + companion CPU plan execute");
        out.as_vec::<f32>().unwrap()
    });

    let after_foreign = metrics.foreign_copies.load(Ordering::Relaxed);
    assert!(
        after_foreign > before_foreign,
        "companion CPU -> ANE copy back must hit try_copy_from_foreign direct path"
    );

    let diff = max_abs_diff(&ane_out, &ref_out);
    assert!(diff < 3e-2, "mixed ANE + CPU tan max abs diff = {diff}");
}

#[test]
fn ane_origin_attribution_in_profile_report() {
    let _metrics = init_ane();
    let _capture = svod_ir::origin::capture_for_thread(true);
    let ane = ane_device(0);

    with_default_device(ane, || {
        let x = Tensor::from_slice(make_f32_data(64 * 64, 30)).try_reshape([64, 64]).unwrap();
        let w = Tensor::from_slice(make_f32_data(64 * 64, 31)).try_reshape([64, 64]).unwrap();
        let y = {
            let _scope = svod_ir::origin::OriginScope::module("ane_ffn_proj");
            x.matmul(&w).unwrap()
        };
        let plan = y.prepare().expect("prepare ANE plan for profiling");
        let report = plan
            .profile(&ProfileOptions { iters: 3, static_analysis: true, ..Default::default() })
            .expect("ANE profile");
        assert_eq!(report.stages[0].kernels.len(), 1);
        assert!(report.stages[0].kernels[0].gpu_or_wall().as_nanos() > 0);
        assert!(report.render_table().contains("ane_ffn_proj"));
    });
}

#[test]
fn ane_two_layer_silu_mlp_weight_baking_and_strided_iosurface_packing() {
    let _metrics = init_ane();
    let ane = ane_device(0);

    let x_vals = make_f32_data(32 * 64, 41);
    let w1_vals = make_f32_data(64 * 64, 42);
    let b1_vals = make_f32_data(64, 43);
    let w2_vals = make_f32_data(64 * 32, 44);
    let b2_vals = make_f32_data(32, 45);

    let ref_mlp = with_default_device(DeviceSpec::cpu(), || {
        let x = Tensor::from_slice(&x_vals).try_reshape([32, 64]).unwrap();
        let w1 = Tensor::from_slice(&w1_vals).try_reshape([64, 64]).unwrap();
        let b1 = Tensor::from_slice(&b1_vals).try_reshape([64]).unwrap();
        let w2 = Tensor::from_slice(&w2_vals).try_reshape([32, 64]).unwrap();
        let b2 = Tensor::from_slice(&b2_vals).try_reshape([32]).unwrap();
        let h = x.linear().weight(&w1).bias(&b1).call().unwrap().silu().unwrap();
        let out = h.linear().weight(&w2).bias(&b2).call().unwrap();
        out.realize().unwrap();
        out.as_vec::<f32>().unwrap()
    });

    let ane_mlp = with_default_device(ane, || {
        let x = Tensor::from_slice(&x_vals).try_reshape([32, 64]).unwrap();
        let w1 = Tensor::from_slice(&w1_vals).try_reshape([64, 64]).unwrap();
        let b1 = Tensor::from_slice(&b1_vals).try_reshape([64]).unwrap();
        let w2 = Tensor::from_slice(&w2_vals).try_reshape([32, 64]).unwrap();
        let b2 = Tensor::from_slice(&b2_vals).try_reshape([32]).unwrap();
        let h = x.linear().weight(&w1).bias(&b1).call().unwrap().silu().unwrap();
        let out = h.linear().weight(&w2).bias(&b2).call().unwrap();
        let plan = out.prepare().expect("two-layer SiLU MLP prepare on ANE");
        assert_eq!(plan.prepared_graphs().len(), 1, "two-layer SiLU MLP must fuse into one ANE CompiledGraph");
        assert!(plan.prepared_kernels().is_empty(), "two-layer SiLU MLP must emit zero CPU kernels");
        assert_eq!(plan.prepared_graphs()[0].weight_indices.len(), 4, "all 4 weights must be baked");
        plan.execute().expect("two-layer SiLU MLP execute on ANE");
        out.as_vec::<f32>().unwrap()
    });

    let err_mlp = max_abs_diff(&ane_mlp, &ref_mlp);
    let max_ref = ref_mlp.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
    let tol_mlp = 5e-2 + 5e-3 * max_ref;
    assert!(err_mlp < tol_mlp, "two-layer SiLU MLP max abs diff = {err_mlp} (tol = {tol_mlp}, max |ref| = {max_ref})");

    // Non-64B-aligned odd dimensions (`13x17 @ 17x19`) exercising strided IOSurface packing.
    let oa = make_f32_data(13 * 17, 51);
    let ow = make_f32_data(17 * 19, 52);
    let ref_odd = with_default_device(DeviceSpec::cpu(), || {
        let ta = Tensor::from_slice(&oa).try_reshape([13, 17]).unwrap();
        let tw = Tensor::from_slice(&ow).try_reshape([17, 19]).unwrap();
        let out = ta.matmul(&tw).unwrap();
        out.realize().unwrap();
        out.as_vec::<f32>().unwrap()
    });
    let ane_odd = with_default_device(ane, || {
        let ta = Tensor::from_slice(&oa).try_reshape([13, 17]).unwrap();
        let tw = Tensor::from_slice(&ow).try_reshape([17, 19]).unwrap();
        let out = ta.matmul(&tw).unwrap();
        out.realize().expect("odd-shaped matmul on ANE");
        out.as_vec::<f32>().unwrap()
    });
    let err_odd = max_abs_diff(&ane_odd, &ref_odd);
    assert!(err_odd < 2e-2, "odd-shaped 13x17@17x19 ANE max abs diff = {err_odd}");
}

#[test]
fn ane_async_stream_batching_surface_forwarding_and_profile_interleaving() {
    let _metrics = init_ane();
    let ane = ane_device(0);

    let cache_dir = std::env::temp_dir().join("svod_ane_stream_batch_test_cache");
    let mut ane_cfg = AneConfig::default().with_cache_dir(cache_dir);
    ane_cfg.planner.max_subgraph_ops = 5;
    ane_cfg.planner.min_flops = 1;
    let batch_metrics = svod_ane::AneMetrics::new();
    let planner: std::sync::Arc<dyn svod_device::GraphPlanner> =
        std::sync::Arc::new(svod_ane::AneGraphPlanner::new(ane_cfg.planner, std::sync::Arc::clone(&batch_metrics)));
    let compiler: std::sync::Arc<dyn svod_device::GraphCompiler> =
        std::sync::Arc::new(svod_ane::AneGraphCompiler::new(ane_cfg.compiler, std::sync::Arc::clone(&batch_metrics)));
    let alloc = svod_device::registry::registry().get(&ane).expect("ANE allocator");
    let ane_dev_obj = std::sync::Arc::new(
        svod_device::device::Device::without_kernel(ane, alloc)
            .with_graph_planner(std::sync::Arc::clone(&planner))
            .with_graph_compiler(compiler),
    );

    struct StreamBatchResolver {
        ane: DeviceSpec,
        ane_dev: std::sync::Arc<svod_device::device::Device>,
        planner: std::sync::Arc<dyn svod_device::GraphPlanner>,
        base: svod_tensor::PrepareConfig,
    }
    impl svod_tensor::DeviceResolver for StreamBatchResolver {
        fn resolve(
            &self,
            spec: &DeviceSpec,
            alloc_reg: &svod_device::registry::DeviceRegistry,
        ) -> svod_tensor::error::Result<std::sync::Arc<svod_device::device::Device>> {
            if *spec == self.ane {
                Ok(std::sync::Arc::clone(&self.ane_dev))
            } else {
                self.base.resolve_device(spec, alloc_reg)
            }
        }
        fn graph_planner(&self, spec: &DeviceSpec) -> Option<std::sync::Arc<dyn svod_device::GraphPlanner>> {
            if *spec == self.ane { Some(std::sync::Arc::clone(&self.planner)) } else { None }
        }
    }

    let base_cfg = svod_tensor::PrepareConfig::from_env();
    let mut prep_cfg = base_cfg.clone().with_resolver(std::sync::Arc::new(StreamBatchResolver {
        ane,
        ane_dev: ane_dev_obj,
        planner,
        base: base_cfg,
    }));
    prep_cfg.disable_schedule_cache = true;

    let x_vals = make_f32_data(32 * 64, 71);
    let ws: Vec<Vec<f32>> =
        (0..4).map(|i| make_f32_data(64 * 64, 72 + i).into_iter().map(|v| v * 0.25).collect()).collect();

    let ref_out = with_default_device(DeviceSpec::cpu(), || {
        let mut h = Tensor::from_slice(&x_vals).try_reshape([32, 64]).unwrap();
        for w_vals in &ws {
            let w = Tensor::from_slice(w_vals).try_reshape([64, 64]).unwrap();
            h = h.matmul(&w).unwrap().relu().unwrap();
        }
        h.realize().unwrap();
        h.as_vec::<f32>().unwrap()
    });

    with_default_device(ane, || {
        let mut h = Tensor::from_slice(&x_vals).try_reshape([32, 64]).unwrap();
        for w_vals in &ws {
            let w = Tensor::from_slice(w_vals).try_reshape([64, 64]).unwrap();
            h = h.matmul(&w).unwrap().relu().unwrap();
        }
        let plan = h.prepare_with(&prep_cfg).expect("prepare multi-graph ANE plan");
        assert!(
            plan.prepared_graphs().len() >= 2,
            "expected >= 2 chained ANE graphs, got {}",
            plan.prepared_graphs().len()
        );

        let before = batch_metrics.stream_submits.load(Ordering::Relaxed);
        plan.execute().expect("first batched execute");
        let after1 = batch_metrics.stream_submits.load(Ordering::Relaxed);
        assert_eq!(after1 - before, 1, "all chained ANE graphs must submit in 1 stream");
        let out1 = h.as_vec::<f32>().unwrap();
        let max_rel_err = |got: &[f32], expected: &[f32]| -> Option<(usize, f32, f32)> {
            got.iter()
                .zip(expected.iter())
                .enumerate()
                .find(|&(_, (&g, &e))| (g - e).abs() > 2e-2 + 1e-2 * e.abs())
                .map(|(i, (&g, &e))| (i, g, e))
        };
        assert_eq!(
            max_rel_err(&out1, &ref_out),
            None,
            "batched execute parity mismatch (max_abs_diff={})",
            max_abs_diff(&out1, &ref_out)
        );

        // Interleave `profile()` (single-op stream) and `execute()` (multi-op stream)
        // to verify clean `SharedE5Stream` detach/re-encode handoff.
        let prof = plan.profile(&ProfileOptions::default()).expect("profile after batched execute");
        assert!(!prof.stages.is_empty());
        assert!(prof.stages.iter().map(|s| s.wall.as_nanos()).sum::<u128>() > 0);
        plan.execute().expect("batched execute after profile");
        let after2 = batch_metrics.stream_submits.load(Ordering::Relaxed);
        assert_eq!(after2 - after1, 1, "post-profile replay must re-batch into 1 stream");
        let out2 = h.as_vec::<f32>().unwrap();
        assert_eq!(
            max_rel_err(&out2, &ref_out),
            None,
            "post-profile batched parity mismatch (max_abs_diff={})",
            max_abs_diff(&out2, &ref_out)
        );

        let replica = plan.replicate().expect("replicate batched ANE plan");
        std::thread::scope(|s| {
            let j1 = s.spawn(|| plan.execute());
            let j2 = s.spawn(|| replica.execute());
            j1.join().unwrap().unwrap();
            j2.join().unwrap().unwrap();
        });
    });
}

#[test]
fn ane_firered_vad_depthwise_1d_conv_asymmetric_and_large_padding() {
    // FireRedVAD FSMN depthwise 1D convolutions use
    // `K = 20`, `groups = C`, and asymmetric / `pad >= K` padding (`[19, 0]` and `[0, 20]`).
    let _metrics = init_ane();
    let ane = ane_device(0);

    let (b, c, t, k) = (2usize, 128usize, 64usize, 20usize);
    let x_vals = make_f32_data(b * c * t, 81);
    let w_vals = make_f32_data(c * k, 82);

    for (pad_l, pad_r) in [(0isize, 0isize), (19isize, 0isize), (0isize, 20isize)] {
        let ref_out = with_default_device(DeviceSpec::cpu(), || {
            let x = Tensor::from_slice(&x_vals).try_reshape([b as isize, c as isize, t as isize]).unwrap();
            let w = Tensor::from_slice(&w_vals).try_reshape([c as isize, 1, k as isize]).unwrap();
            let y = x.conv1d().weight(&w).groups(c).padding((pad_l, pad_r)).call().unwrap();
            y.realize().unwrap();
            y.as_vec::<f32>().unwrap()
        });

        let ane_out = with_default_device(ane, || {
            let x = Tensor::from_slice(&x_vals).try_reshape([b as isize, c as isize, t as isize]).unwrap();
            let w = Tensor::from_slice(&w_vals).try_reshape([c as isize, 1, k as isize]).unwrap();
            let y = x.conv1d().weight(&w).groups(c).padding((pad_l, pad_r)).call().unwrap();
            y.realize().expect("FireRedVAD depthwise 1D conv must execute cleanly on ANE:0");
            y.as_vec::<f32>().unwrap()
        });

        let diff = max_abs_diff(&ane_out, &ref_out);
        assert!(
            diff < 5e-2,
            "FireRedVAD depthwise 1D conv (K={k}, pad=[{pad_l}, {pad_r}]) max abs diff = {diff}\nane[..8]={:?}\nref[..8]={:?}",
            &ane_out[..8],
            &ref_out[..8]
        );
    }
}
