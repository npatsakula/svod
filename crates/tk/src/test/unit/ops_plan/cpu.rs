//! CPU planner admission/ranking, unified strategy selection, panel-pack
//! gating, conv2d SME2 admission, L3 GEMV ranking, and wall-clock tuning cache.

use super::super::cpu::*;
use crate::build::{BF16, F16};
use crate::kernels::conv::{ConvGeom, ConvSpec, conv as conv_kernel};
use crate::ops::config::{GemmProblem, NearestProblem};
use crate::ops::{Linear, Nearest, k_nearest, linear, linear as lin_op};

/// Shared verification across the unified CPU capability space (`packed` vs
/// unpacked vs `Core::Wide` SIMD for `linear`, and `Way::Gemv` vs tiled
/// `Way::Matrix` for `nearest`).
fn verify_unified_cpu_strategies(tune: bool) {
    traced();
    with_cpu(tune, || {
        let target = &crate::ops::planner(&DeviceSpec::cpu()).unwrap().device.target;
        let (has_pack, has_matrix) = (target.has_panel_pack(Core::Warp), target.has_cpu_matrix());
        let make = |sh: &[usize], dt| {
            let v: Vec<f32> = (0..sh.iter().product()).map(|i| ((i % 29) as f32 - 14.0) * 0.05).collect();
            make_tensor(&v, sh, dt)
        };
        let pick_cfg = || match chosen() {
            Some(Chosen::Kernel { cfg, .. }) => cfg,
            other => panic!("expected TK kernel, got {other:?}"),
        };

        for (m, label, expect_pack) in [(1usize, "decode", false), (256, "prefill", true)] {
            for dt in [DType::Float32, DType::Float16] {
                let (x, w) = (make(&[m, 1024], dt.clone()), make(&[1024, 1024], dt.clone()));
                let y = linear(&x, &w, Linear::default()).unwrap();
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
                let mk = |rows: usize, mul: usize| {
                    let v: Vec<i8> = (0..(rows * 256)).map(|i| (((i * mul) % 29) as i8) - 14).collect();
                    Tensor::from_slice(&v).try_reshape([rows, 256]).unwrap()
                };
                (mk(n, 1), mk(4096, 7))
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
        let r = |sh: &[usize], sd| rand_tensor(sh, sd, 0.3, DType::Float32);
        let (x1, x256, w) = (r(&[1, 512], 967), r(&[256, 512], 971), r(&[512, 512], 977));
        let y1 = linear(&x1, &w, Linear::default()).unwrap();
        assert!(!has_call(&y1, "sme_pack_pair") && !has_call(&y1, "simd_pack_pair"));
        assert_tensor_close("decode M=1", &y1, &lin_op::graph(&x1, &w, Linear::default()).unwrap(), 1e-4);
        let y256 = linear(&x256, &w, Linear::default()).unwrap();
        let planner = crate::ops::planner(&DeviceSpec::cpu()).unwrap();
        if planner.gemm_ranked(1, 256, 512, 512, &Epilogue::DEFAULT).first().is_some_and(|c| c.packed) {
            assert!(has_call(&y256, "sme_pack_pair") || has_call(&y256, "simd_pack_pair"));
        }
        assert_tensor_close("prefill M=256", &y256, &lin_op::graph(&x256, &w, Linear::default()).unwrap(), 1e-4);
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
    let (batch, epilogue, windows) = (Batch::Static(1), Epilogue::DEFAULT, Default::default());
    let spec = ConvSpec { batch, geom, epilogue, split: 1, windows }.admitted(&sme, sme_cfg.gemm).unwrap();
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
    let (dtype, metric, floors) = (ScalarDType::Float32, Metric::SquaredL2, Floors::default());
    let thin = NearestProblem { n: 1, m: 4096, d: 256, dtype, k: 8, metric, floors, groups: false };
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
        let (ranked, spec) = (planner.gemm_ranked(1, 32, 32, 32, &Epilogue::DEFAULT), gemm_spec(32, 32, 32));
        let probe = |s| crate::ops::tuned::gemm_probe(&store, &planner, DType::Float32, &ranked, s).cfg();
        assert_eq!(probe(spec.clone()), probe(spec));
        let ok = std::fs::read_dir(&*scratch).unwrap().filter_map(Result::ok).any(|e| {
            e.path().extension().is_some_and(|x| x == "txt")
                && std::fs::read_to_string(e.path()).unwrap_or_default().contains("choice|")
        });
        assert!(ok, "CPU wall-clock tuning must persist a measured choice");

        let (x, w) =
            (rand_tensor(&[32, 32], 947, 0.3, DType::Float32), rand_tensor(&[32, 32], 953, 0.3, DType::Float32));
        let (got, want) =
            (linear(&x, &w, Linear::default()).unwrap(), lin_op::graph(&x, &w, Linear::default()).unwrap());
        assert_tensor_close("tuned linear", &got, &want, 1e-4);
    });
}
