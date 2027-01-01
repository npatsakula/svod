//! Planner admission/ranking, wall-clock tuning, unified CPU strategy checks,
//! phi/relayout aliasing soundness, vectorized `Bool`/`Where`, and `nearest`
//! edge cases (NaN scores, `live == 0`, unaligned `d`, Int8 GEMV depth guard).

use test_case::test_case;

use super::*;
use crate::build::{BF16, F16, F32};
use crate::ir::{BinaryOp, Block, Const, Stmt, TileOp, Var};
use crate::kernels::conv::{ConvGeom, ConvSpec, conv as conv_kernel};
use crate::kernels::nearest::{INT8_GEMV_MAX_D, RescoreSpec, nearest_rescore_for};
use crate::lower;
use crate::ops::config::GemmProblem;
use crate::ops::{Linear, Nearest, k_nearest, linear, nearest};

/// Shared verification across the unified CPU capability space (`packed` vs
/// unpacked vs `Core::Wide` SIMD for `linear`, and `Way::Gemv` vs tiled
/// `Way::Matrix` for `nearest`).
fn verify_unified_cpu_strategies(tune: bool) {
    traced();
    with_cpu(tune, || {
        let target = &crate::ops::planner(&DeviceSpec::cpu()).unwrap().device.target;
        let (has_pack, has_matrix) = (target.has_panel_pack(Core::Warp), target.has_cpu_matrix());
        let make = |shape: &[usize], dt: DType| {
            let vals: Vec<f32> = (0..shape.iter().product()).map(|i| ((i % 29) as f32 - 14.0) * 0.05).collect();
            make_tensor(&vals, shape, dt)
        };
        let pick_cfg = || match chosen() {
            Some(Chosen::Kernel { cfg, .. }) => cfg,
            other => panic!("expected TK kernel, got {other:?}"),
        };

        for (m, label, expect_pack) in [(1usize, "decode", false), (256, "prefill", true)] {
            for dt in [DType::Float32, DType::Float16] {
                let y =
                    linear(&make(&[m, 1024], dt.clone()), &make(&[1024, 1024], dt.clone()), Linear::default()).unwrap();
                let cfg = pick_cfg();
                y.realize().unwrap();
                if tune {
                    eprintln!("TUNER linear {label} {m}x1024x1024 {dt:?}: {cfg}");
                }
                if expect_pack {
                    if has_pack {
                        assert!(cfg.contains("core: Warp") && cfg.contains("packed: true"), "prefill M={m}: {cfg}");
                    }
                } else {
                    assert!(!cfg.contains("packed: true"), "decode M={m} {dt:?} should not pack: {cfg}");
                }
            }
        }

        for (n, is_i8) in [(1usize, false), (32, false), (32, true)] {
            let (x, c) = if is_i8 {
                let xr: Vec<i8> = (0..(n * 256)).map(|i| ((i % 29) as i8) - 14).collect();
                let cr: Vec<i8> = (0..(4096 * 256)).map(|i| (((i * 7) % 29) as i8) - 14).collect();
                (
                    Tensor::from_slice(&xr).try_reshape([n, 256]).unwrap(),
                    Tensor::from_slice(&cr).try_reshape([4096, 256]).unwrap(),
                )
            } else {
                (make(&[n, 256], DType::Float32), make(&[4096, 256], DType::Float32))
            };
            let (s, idx) = k_nearest(&x, &c, 8usize, Nearest::default()).unwrap();
            let cfg = pick_cfg();
            Tensor::realize_batch([&s, &idx]).unwrap();
            if tune {
                eprintln!("TUNER nearest {n}x4096x256 k=8 {}: {cfg}", if is_i8 { "Int8" } else { "Float32" });
            }
            if n == 1 {
                assert!(cfg.contains("list: Gemv"), "thin nearest N=1 should select Way::Gemv: {cfg}");
            } else if has_matrix {
                assert!(cfg.contains("core: Warp") && cfg.contains("list: Matrix("), "batched N={n}: {cfg}");
            }
        }
    });
}

#[test]
fn live_cpu_unified_ranking_and_execution() {
    verify_unified_cpu_strategies(false);
}

#[test]
#[ignore = "live wall-clock CPU tuner verification; run alone with --ignored --nocapture"]
fn live_cpu_unified_tuner_picks_optimal_strategies() {
    verify_unified_cpu_strategies(true);
}

#[test]
fn cpu_problem_does_not_enable_gpu_tail_split() {
    let planner = cpu_planner(&synthetic_profile(CpuArchKind::X86_64, 64, 32, 16));
    let ranked = planner.gemm_ranked(1, 32, 32, 256, &Epilogue::DEFAULT);
    assert!(!ranked.is_empty() && ranked.iter().all(|c| c.tail.is_none()), "no GPU tail splits on CPU");
    let problem = GemmProblem::new(1, 32, 32, 256, &Epilogue::DEFAULT);
    for cfg in ranked.iter() {
        let (ns, _) = problem.admit(&planner, cfg).unwrap();
        assert!(ns.is_finite() && ns > 0.0);
    }
}

#[test]
fn cpu_tk_linear_decode_m1_skips_panel_pack() {
    let sme = cpu_planner(&sme2_profile());
    assert!(!sme.gemm_ranked(1, 1, 1024, 1024, &Epilogue::DEFAULT)[0].packed);
    assert!(sme.gemm_ranked(1, 256, 1024, 1024, &Epilogue::DEFAULT)[0].packed);

    with_cpu_untuned(|| {
        let (x1, x256, w) = (
            rand_tensor(&[1, 512], 967, 0.3, DType::Float32),
            rand_tensor(&[256, 512], 971, 0.3, DType::Float32),
            rand_tensor(&[512, 512], 977, 0.3, DType::Float32),
        );
        let y1 = linear(&x1, &w, Linear::default()).unwrap();
        assert!(!has_call(&y1, "sme_pack_pair") && !has_call(&y1, "simd_pack_pair"));
        assert_tensor_close("decode M=1", &y1, &crate::ops::linear::graph(&x1, &w, Linear::default()).unwrap(), 1e-4);

        let y256 = linear(&x256, &w, Linear::default()).unwrap();
        let planner = crate::ops::planner(&DeviceSpec::cpu()).unwrap();
        if planner.gemm_ranked(1, 256, 512, 512, &Epilogue::DEFAULT).first().is_some_and(|c| c.packed) {
            assert!(has_call(&y256, "sme_pack_pair") || has_call(&y256, "simd_pack_pair"));
        }
        assert_tensor_close(
            "prefill M=256",
            &y256,
            &crate::ops::linear::graph(&x256, &w, Linear::default()).unwrap(),
            1e-4,
        );
    });
}

#[test]
fn cpu_tk_conv2d_cin32_kh2_kw2_admits_sme2() {
    let sme = cpu_planner(&sme2_profile());
    let geom =
        ConvGeom { h: 16, w: 16, cin: 32, cout: 64, kernel: [2, 2], stride: [1, 1], pad: [0, 0], dilation: [1, 1] };
    let [ho, wo] = geom.out_hw();
    let ranked = sme.conv_ranked(1, ho * wo, &geom, &Epilogue::DEFAULT);
    let sme_cfg = ranked.iter().copied().find(|c| c.gemm.core == Core::Warp).expect("conv2d cin=32 admits SME2");
    assert_eq!(sme_cfg.gemm.tile[2], 32);
    let spec = ConvSpec {
        batch: crate::kernels::Batch::Static(1),
        geom,
        epilogue: Epilogue::DEFAULT,
        split: 1,
        windows: Default::default(),
    }
    .admitted(&sme, sme_cfg.gemm)
    .unwrap();
    for (prog, needle) in [
        (conv_kernel::<F16>(&spec), "@llvm.aarch64.sme.mopa.wide.nxv8f16("),
        (conv_kernel::<BF16>(&spec), "@llvm.aarch64.sme.mopa.wide.nxv8bf16("),
    ] {
        assert!(lower::render(prog, &sme_cfg.gemm.lowering(&sme.device)).unwrap().contains(needle));
    }
}

#[test]
fn large_l3_pure_simd_cpu_ranks_gemv_for_thin_nearest() {
    let mut profile = synthetic_profile(CpuArchKind::X86_64, 64, 32, 16);
    (profile.l2_bytes, profile.l3_bytes) = (1024 * 1024, 64 * 1024 * 1024);
    let target = Target::for_cpu(&profile);
    let mut costs = cpu_costs(target.cpu_info().unwrap()).costs;
    (costs.l2_byte, costs.l2_bytes, costs.global_byte) = (0.025, 64.0 * 1024.0 * 1024.0, 0.30);
    (costs.ladder[0], costs.ladder[1]) = ((1024 * 1024, 0.020), (64 * 1024 * 1024, 0.025));
    let planner = Planner::new(Device { target, costs }).unwrap();
    let thin = crate::ops::config::NearestProblem {
        n: 1,
        m: 4096,
        d: 256,
        dtype: ScalarDType::Float32,
        k: 8,
        metric: Metric::SquaredL2,
        floors: Floors::default(),
        groups: false,
    };
    assert!(planner.nearest_ranked(thin).first().is_some_and(|c| c.is_gemv()));
}

#[test]
fn live_cpu_tk_wall_clock_tuning_times_and_caches() {
    with_cpu_untuned(|| {
        let (x, w) =
            (rand_tensor(&[32, 32], 937, 0.3, DType::Float32), rand_tensor(&[32, 32], 941, 0.3, DType::Float32));
        assert!(crate::tune::run(&linear(&x, &w, Linear::default()).unwrap().prepare().unwrap()).is_some());
    });
    with_cpu(true, || {
        let scratch = Scratch::new("cpu-wall-tune");
        let store = crate::tune::TuneStore::at(Some(scratch.to_path_buf()));
        let planner = crate::ops::planner(&DeviceSpec::cpu()).unwrap();
        let ranked = planner.gemm_ranked(1, 32, 32, 32, &Epilogue::DEFAULT);
        let spec = gemm_spec(32, 32, 32);
        assert_eq!(
            crate::ops::tuned::gemm_probe(&store, &planner, DType::Float32, &ranked, spec.clone()).cfg(),
            crate::ops::tuned::gemm_probe(&store, &planner, DType::Float32, &ranked, spec).cfg()
        );
        let persisted = std::fs::read_dir(&*scratch)
            .unwrap()
            .filter_map(Result::ok)
            .filter(|e| e.path().extension().is_some_and(|ext| ext == "txt"))
            .any(|e| std::fs::read_to_string(e.path()).unwrap_or_default().contains("choice|"));
        assert!(persisted, "CPU wall-clock tuning must persist a measured choice");

        let (x, w) =
            (rand_tensor(&[32, 32], 947, 0.3, DType::Float32), rand_tensor(&[32, 32], 953, 0.3, DType::Float32));
        assert_tensor_close(
            "tuned linear",
            &linear(&x, &w, Linear::default()).unwrap(),
            &crate::ops::linear::graph(&x, &w, Linear::default()).unwrap(),
            1e-4,
        );
    });
}

fn casts_to_relayout(block: &mut Block) {
    for stmt in &mut block.0 {
        match stmt {
            Stmt::Let { op, .. } => {
                if let TileOp::Cast { src, to: ScalarDType::Float32, .. } = *op {
                    *op = TileOp::Relayout { src };
                }
            }
            Stmt::Loop(l) => casts_to_relayout(&mut l.body),
            Stmt::If { then, otherwise, .. } => {
                casts_to_relayout(then);
                casts_to_relayout(otherwise);
            }
            Stmt::Warps { body } => casts_to_relayout(body),
            Stmt::Copy { .. } | Stmt::Sync(_) | Stmt::Pipeline(_) => {}
        }
    }
}

fn check_interp_and_cpu(name: &str, prog: Program, params: Vec<Vec<f64>>, wants: &[(usize, &[f64])]) {
    let i_out = interp::run(&prog, params.clone(), &[]).expect(name);
    for &(idx, want) in wants {
        assert_abs_close(&format!("{name} interp out[{idx}]"), &i_out[idx], want, 1e-6);
    }
    with_cpu_untuned(|| {
        let low = Lowering::new(&crate::ops::planner(&DeviceSpec::cpu()).unwrap().device);
        let d_out = targets::on_device(prog, &low, &params);
        for &(idx, want) in wants {
            assert_abs_close(&format!("{name} device out[{idx}]"), d_out[idx].as_ref().unwrap(), want, 1e-6);
        }
    });
}

#[test]
fn cpu_tk_loop_init_and_relayout_identity_phi_aliasing_soundness() {
    let (tile, n) = (Shape::new(1, 32), 32);

    let nested = Kernel::record("nested_loop_init_alias", |k| {
        k.warps(1);
        let y = k.output::<F32>("y", n);
        let (init, one, zero) =
            (k.fill::<F32>(tile, Const::Float(10.0)), k.fill::<F32>(tile, Const::Float(1.0)), k.zeros::<F32>(tile));
        let [total] = k.loop_(3, [zero], |k, _, [total]| {
            let [inner] = k.loop_(2, [init], |k, _, [acc]| [k.binary(*acc, one, BinaryOp::Add).into()]);
            [k.binary(*total, *inner, BinaryOp::Add).into()]
        });
        let v = k.view(y, 0, [n, 1], tile, [None, None]);
        k.store(v, *total);
    });

    let mut relayout_src_phi = Kernel::record("relayout_id_src_phi", |k| {
        k.warps(1);
        let (yc, yp) = (k.output::<F32>("y_cur", n), k.output::<F32>("y_prev", n));
        let (one, zero) = (k.fill::<F32>(tile, Const::Float(1.0)), k.zeros::<F32>(tile));
        let [cur, prev] = k.loop_(3, [one, zero], |k, _, [cur, _]| {
            let saved = k.cast::<F32, F32>(*cur);
            [k.binary(*cur, one, BinaryOp::Add).into(), saved.into()]
        });
        let (vc, vp) = (k.view(yc, 0, [n, 1], tile, [None, None]), k.view(yp, 0, [n, 1], tile, [None, None]));
        k.store(vc, *cur);
        k.store(vp, *prev);
    });
    casts_to_relayout(&mut relayout_src_phi.body);

    let mut relayout_init_phi = Kernel::record("relayout_id_init_phi", |k| {
        k.warps(1);
        let (yl, yb) = (k.output::<F32>("y_loop", n), k.output::<F32>("y_base", n));
        let (base, one) = (k.fill::<F32>(tile, Const::Float(5.0)), k.fill::<F32>(tile, Const::Float(1.0)));
        let rel = k.cast::<F32, F32>(base);
        let [acc] = k.loop_(2, [rel], |k, _, [acc]| [k.binary(*acc, one, BinaryOp::Add).into()]);
        let (vl, vb) = (k.view(yl, 0, [n, 1], tile, [None, None]), k.view(yb, 0, [n, 1], tile, [None, None]));
        k.store(vl, *acc);
        k.store(vb, base);
    });
    casts_to_relayout(&mut relayout_init_phi.body);

    check_interp_and_cpu("nested_loop_init_alias", nested, vec![vec![0.0; n]], &[(0, &vec![36.0; n])]);
    check_interp_and_cpu(
        "relayout_id_src_phi",
        relayout_src_phi,
        vec![vec![0.0; n]; 2],
        &[(0, &vec![4.0; n]), (1, &vec![3.0; n])],
    );
    check_interp_and_cpu(
        "relayout_id_init_phi",
        relayout_init_phi,
        vec![vec![0.0; n]; 2],
        &[(0, &vec![7.0; n]), (1, &vec![5.0; n])],
    );
}

#[test]
fn cpu_next_phi_aliasing_soundness_and_vectorized_bool_where() {
    let tile = Shape::new(1, 32);
    let read_after_next = Kernel::record("phi_read_after_next", |k| {
        k.warps(1);
        let (yc, yp) = (k.output::<F32>("y_cur", 32), k.output::<F32>("y_prev", 32));
        let (one, ten, zero) =
            (k.fill::<F32>(tile, Const::Float(1.0)), k.fill::<F32>(tile, Const::Float(10.0)), k.zeros::<F32>(tile));
        let [cur, prev] = k.loop_(3, [one, zero], |k, _, [cur, _]| {
            [k.binary(*cur, one, BinaryOp::Add).into(), k.binary(*cur, ten, BinaryOp::Add).into()]
        });
        let (vc, vp) = (k.view(yc, 0, [32, 1], tile, [None, None]), k.view(yp, 0, [32, 1], tile, [None, None]));
        k.store(vc, *cur);
        k.store(vp, *prev);
    });

    let big = Shape::new(4, 16);
    let vec_where = Kernel::record("vec_bool_where_64", |k| {
        k.warps(1);
        let (x, y) = (k.input::<F32>("x", 64), k.output::<F32>("y", 64));
        let vx = k.view(x, 0, [16, 1], big, [None, None]);
        let (rx, thresh, neg) =
            (k.load(vx), k.fill::<F32>(Shape::new(4, 1), Const::Float(0.0)), k.fill::<F32>(big, Const::Float(-99.0)));
        let pred = k.compare(rx, thresh, crate::build::CmpOp::Lt);
        let out = k.where_(pred, neg, rx);
        let vy = k.view(y, 0, [16, 1], big, [None, None]);
        k.store(vy, out);
    });

    let planner = cpu_planner(&synthetic_profile(CpuArchKind::AArch64, 16, 32, 4));
    let ir = lower::standalone(vec_where.clone(), &Lowering::new(&planner.device))
        .unwrap()
        .text(&planner.device.target)
        .unwrap();
    assert_contains_all(&ir, &["<4 x i1>", "select <4 x i1>"], "vec_where");

    check_interp_and_cpu(
        "phi_read_after_next",
        read_after_next,
        vec![vec![0.0; 32]; 2],
        &[(0, &vec![4.0; 32]), (1, &vec![13.0; 32])],
    );
    let x_in: Vec<f64> = (0..64).map(|i| (i as f64) - 31.5).collect();
    let w_want: Vec<f64> = x_in.iter().map(|&v| if v < 0.0 { -99.0 } else { v }).collect();
    check_interp_and_cpu("vec_where", vec_where, vec![x_in, vec![0.0; 64]], &[(1, &w_want)]);
}

#[test]
fn cpu_tk_nearest_rescore_live_zero_and_unaligned_d() {
    let (n, m, d, cols, live_r) = (8, 16, 37, 4, 5);
    let spec = RescoreSpec {
        n,
        m,
        d,
        cols,
        metric: Metric::SquaredL2,
        floors: Floors::default(),
        live: Live { rows: Some((Var { name: "r".into(), min: 0, max: n as i64 }, 0)), k: None },
    };
    let prog = nearest_rescore_for(&spec, 1);
    let x: Vec<f64> = det_f32(n * d, 719, 0.5).into_iter().map(f64::from).collect();
    let c: Vec<f64> = det_f32(m * d, 727, 0.5).into_iter().map(f64::from).collect();
    let idx: Vec<f64> = (0..n * cols).map(|i| ((i * 5) % m) as f64).collect();
    let mut want = vec![0.0f64; live_r * cols];
    for r in 0..live_r {
        for slot in 0..cols {
            let j = idx[r * cols + slot] as usize;
            want[r * cols + slot] = (0..d).map(|k| (x[r * d + k] - c[j * d + k]).powi(2)).sum();
        }
    }
    let params = vec![x, c, idx, vec![-99.0; n * cols]];
    assert!(interp::run(&prog, params.clone(), &[("r", 0)]).unwrap()[3].iter().all(|&v| v == -99.0));
    assert_rel_close(
        "rescore interp d=37",
        &interp::run(&prog, params.clone(), &[("r", live_r as i64)]).unwrap()[3][..live_r * cols],
        &want,
        1e-4,
    );
    with_cpu_untuned(|| {
        let low = Lowering::new(&crate::ops::planner(&DeviceSpec::cpu()).unwrap().device);
        assert!(
            targets::on_device_with(prog.clone(), &low, &params, &[("r", 0)])[3]
                .as_ref()
                .unwrap()
                .iter()
                .all(|&v| v == -99.0)
        );
        let dev5 = targets::on_device_with(prog, &low, &params, &[("r", live_r as i64)]);
        assert_rel_close("rescore device d=37", &dev5[3].as_ref().unwrap()[..live_r * cols], &want, 1e-4);
    });
}

#[test_case(35, 1; "k1 argmin ignores NaN")]
#[test_case(35, 8; "k8 register topk ignores NaN")]
#[test_case(48, 16; "k16 seed_direct ignores NaN")]
#[test_case(50, 40; "k40 smem topk ignores NaN")]
fn cpu_tk_select_single_lane_ignores_nan_scores(cols: usize, k: usize) {
    let mut scores: Vec<f64> = det_f32(2 * cols, 811 + k as u64, 5.0).into_iter().map(f64::from).collect();
    for r in 0..2 {
        for pos in [0, 3, 15, 16, cols - 1] {
            if pos < cols {
                scores[r * cols + pos] = f64::NAN;
            }
        }
    }
    check_select_interp_and_cpu(&format!("NaN cols={cols} k={k}"), &scores, 2, cols, k, true);
}

#[test]
fn live_cpu_tk_nearest_op_ignores_nan_corpus_rows() {
    with_cpu_untuned(|| {
        let (n, m, d) = (2, 33, 32);
        let x_data = det_f32(n * d, 821, 0.5);
        let mut c_data = det_f32(m * d, 823, 0.5);
        for bad in [0, 5, 16, 32] {
            c_data[bad * d] = f32::NAN;
        }
        let (x, c) = (make_tensor(&x_data, &[n, d], DType::Float32), make_tensor(&c_data, &[m, d], DType::Float32));
        let (gs_t, gi_t) = nearest(&x, &c, Nearest { metric: Metric::NegDot, ..Nearest::default() }).unwrap();
        let (gs, gi) = (cpu_plan_eval(&gs_t), cpu_plan_eval_i32(&gi_t));
        for r in 0..n {
            let xi = &x_data[r * d..(r + 1) * d];
            let (ws, wi) = (0..m)
                .filter_map(|j| {
                    let dot: f64 =
                        xi.iter().zip(&c_data[j * d..(j + 1) * d]).map(|(&a, &b)| f64::from(a) * f64::from(b)).sum();
                    (!dot.is_nan()).then_some((-dot as f32, j as i32))
                })
                .min_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)))
                .unwrap();
            assert!((gs[r] - ws).abs() <= 1e-4 * ws.abs().max(1.0) && gi[r] == wi);
        }
    });
}

#[test]
fn live_cpu_tk_nearest_int8_gemv_depth_guard() {
    with_cpu_untuned(|| {
        let opts = Nearest { metric: Metric::NegDot, ..Nearest::default() };
        for (d, want_gemv) in [(64usize, true), (INT8_GEMV_MAX_D + 1, false)] {
            let x = Tensor::from_slice(vec![1i8; d]).try_reshape([1isize, d as isize]).unwrap();
            let c = Tensor::from_slice(vec![1i8; d]).try_reshape([1isize, d as isize]).unwrap();
            let _ = nearest(&x, &c, opts).unwrap();
            assert_eq!(format!("{:?}", chosen()).contains("Gemv"), want_gemv, "d={d} got {:?}", chosen());
        }
    });
}
