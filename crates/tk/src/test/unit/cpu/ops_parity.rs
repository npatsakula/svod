//! Interpreter GEMM parity, live CPU TK op vs graph-reference parity across
//! linear, norms, heads, attention, conv2d, nearest, and reranked nearest, plus
//! host auto-vs-SIMD and ARM NEON `sdot`/`bfdot` execution parity.

use svod_tensor::Variable;
use test_case::test_case;

use super::*;
use crate::build::{BF16, F16, F32};
use crate::kernels::attention::attention as fa_kernel;
use crate::kernels::gemm::gemm;
use crate::kernels::nearest::nearest as nearest_kernel;
use crate::kernels::rows::Norm;
use crate::lower;
use crate::ops::{
    Act, Attn, Conv, KeyMask, Linear, Nearest, Qkv, Quantized, Rerank, Search, add_layer_norm, add_rms_norm, attention,
    conv2d, heads, k_nearest, k_nearest_reranked, layer_norm, linear, nearest, rms_norm,
};

#[test]
fn cpu_tk_gemm_matches_interpreter_across_dtypes_and_epilogues() {
    let planner = cpu_planner(&synthetic_profile(CpuArchKind::AArch64, 16, 32, 4));
    let ep = Epilogue { bias: true, act: Act::Silu, gated: true, ..Epilogue::DEFAULT };
    let spec = GemmSpec { epilogue: ep, ..gemm_spec(16, 16, 16) }
        .admitted(&planner, planner.gemm_ranked(1, 16, 16, 16, &ep)[0])
        .unwrap();
    for (dt, prog, tol) in [
        (ScalarDType::Float32, gemm::<F32>(&spec), 1e-4),
        (ScalarDType::Float16, gemm::<F16>(&spec), 2e-2),
        (ScalarDType::BFloat16, gemm::<BF16>(&spec), 3e-2),
    ] {
        let mut seed = 42u64;
        let (a, b, bias) = (
            rounded(dt, 256, &mut seed, |x| x * 0.5),
            rounded(dt, 512, &mut seed, |x| x * 0.5),
            rounded(dt, 32, &mut seed, |x| x * 0.25),
        );
        let mut want = vec![0.0f64; 256];
        for i in 0..16 {
            for j in 0..16 {
                let gate: f64 = (0..16).map(|k| a[i * 16 + k] * b[j * 16 + k]).sum::<f64>() + bias[j];
                let up: f64 = (0..16).map(|k| a[i * 16 + k] * b[(16 + j) * 16 + k]).sum::<f64>() + bias[16 + j];
                want[i * 16 + j] = (gate / (1.0 + (-gate).exp())) * up;
            }
        }
        let out = interp::run(&prog, vec![a, b, bias, vec![0.0; 256]], &[]).unwrap();
        assert_rel_close(&format!("gemm interp {dt:?}"), &out[3], &want, tol);
    }
}

#[test_case(DType::Float32, 32, 32, 32, 1e-4; "f32 32x32x32")]
#[test_case(DType::Float32, 19, 40, 64, 1e-4; "f32 ragged 19x40x64")]
#[test_case(DType::Float16, 24, 32, 32, 2e-2; "f16 24x32x32")]
#[test_case(DType::Float16, 32, 32, 16, 2e-2; "f16 narrow k 32x32x16")]
#[test_case(DType::BFloat16, 29, 48, 64, 3e-2; "bf16 ragged 29x48x64")]
fn live_cpu_tk_linear_matches_graph_reference(dtype: DType, m: usize, n: usize, k: usize, tol: f64) {
    with_cpu_untuned(|| {
        let (x, w) = (rand_tensor(&[m, k], 11, 0.4, dtype.clone()), rand_tensor(&[n, k], 23, 0.4, dtype.clone()));
        realize_lowp(&dtype, &[&x, &w]);
        let got = linear(&x, &w, Linear::default()).unwrap();
        assert_chosen_kernel("linear", Some("gemm"));
        assert_tensor_close(
            &format!("{dtype:?} {m}x{n}x{k}"),
            &got,
            &crate::ops::linear::graph(&x, &w, Linear::default()).unwrap(),
            tol,
        );
    });
}

#[test]
fn live_cpu_tk_linear_epilogues_and_batched_match_graph_reference() {
    with_cpu_untuned(|| {
        let (x, w) =
            (rand_tensor(&[2, 13, 32], 101, 0.3, DType::Float32), rand_tensor(&[24, 32], 202, 0.3, DType::Float32));
        let (bias, res) =
            (rand_tensor(&[24], 303, 0.2, DType::Float32), rand_tensor(&[2, 13, 24], 404, 0.2, DType::Float32));
        let opts =
            Linear { bias: Some(&bias), act: Act::Silu, residual: Some(&res), scale: Some(0.5), ..Linear::default() };
        assert_tensor_close(
            "batched fused",
            &linear(&x, &w, opts).unwrap(),
            &crate::ops::linear::graph(&x, &w, opts).unwrap(),
            1e-4,
        );
        assert_chosen_kernel("linear", Some("gemm"));

        let (x2, w2, b2) = (
            rand_tensor(&[17, 32], 505, 0.3, DType::Float32),
            rand_tensor(&[32, 32], 606, 0.3, DType::Float32),
            rand_tensor(&[32], 707, 0.2, DType::Float32),
        );
        let opts2 = Linear { bias: Some(&b2), act: Act::Silu, gated: true, ..Linear::default() };
        let got2 = linear(&x2, &w2, opts2).unwrap();
        assert_chosen_kernel("linear", Some("gemm"));
        assert_tensor_close("gated swiglu", &got2, &crate::ops::linear::graph(&x2, &w2, opts2).unwrap(), 1e-4);

        let replay = linear(&x2, &w2, opts2).unwrap();
        let plan = replay.prepare().unwrap();
        plan.execute().unwrap();
        let r1 = replay.to_vec::<f32>().unwrap();
        plan.execute().unwrap();
        assert_eq!(r1, replay.to_vec::<f32>().unwrap(), "ExecutionPlan replay must be deterministic");

        let (x3, w3) =
            (rand_tensor(&[8, 16], 808, 0.3, DType::Float32), rand_tensor(&[13, 16], 909, 0.3, DType::Float32));
        let got3 = linear(&x3, &w3, Linear::default()).unwrap();
        assert!(matches!(chosen(), Some(Chosen::Graph { op: "linear", .. })));
        assert_tensor_close(
            "fallback n=13",
            &got3,
            &crate::ops::linear::graph(&x3, &w3, Linear::default()).unwrap(),
            1e-4,
        );
    });
}

#[test_case(DType::Float32, 2, 19, 768, 1e-4; "f32 2x19x768")]
#[test_case(DType::Float32, 1, 7, 64, 1e-4; "f32 1x7x64")]
#[test_case(DType::Float16, 2, 13, 384, 2e-2; "f16 2x13x384")]
#[test_case(DType::BFloat16, 2, 17, 1024, 3e-2; "bf16 2x17x1024")]
fn live_cpu_tk_norms_match_graph_reference(dtype: DType, b: usize, t: usize, d: usize, tol: f64) {
    with_cpu_untuned(|| {
        let (x, res) =
            (rand_tensor(&[b, t, d], 11, 0.5, dtype.clone()), rand_tensor(&[b, t, d], 17, 0.5, dtype.clone()));
        let (w, bias) = (rand_tensor(&[d], 23, 0.5, dtype.clone()), rand_tensor(&[d], 29, 0.3, dtype.clone()));
        realize_lowp(&dtype, &[&x, &res, &w, &bias]);

        for (kind, op, b_opt) in [(Norm::Rms, "rms_norm", None), (Norm::Layer, "layer_norm", Some(&bias))] {
            let g = if kind == Norm::Rms { rms_norm(&x, &w, 1e-5) } else { layer_norm(&x, &w, b_opt, 1e-5) }.unwrap();
            assert_chosen_kernel(op, None);
            assert_tensor_close(op, &g, &crate::ops::norm::graph(kind, &x, None, &w, b_opt, 1e-5).unwrap().1, tol);

            let (gs, gy) = if kind == Norm::Rms {
                add_rms_norm(&x, &res, &w, 1e-5)
            } else {
                add_layer_norm(&x, &res, &w, b_opt, 1e-5)
            }
            .unwrap();
            assert_chosen_kernel(op, None);
            let (ws, wy) = crate::ops::norm::graph(kind, &x, Some(&res), &w, b_opt, 1e-5).unwrap();
            assert_tensor_close("add sum", &gs, &ws.unwrap(), tol);
            assert_tensor_close("add y", &gy, &wy, tol);
        }
    });
}

#[test_case(DType::Float32, 1e-4; "f32")]
#[test_case(DType::Float16, 2e-2; "f16")]
#[test_case(DType::BFloat16, 3e-2; "bf16")]
fn live_cpu_tk_heads_matches_graph_reference(dtype: DType, tol: f64) {
    with_cpu_untuned(|| {
        let (b, t, nh, nkv, d) = (2, 11, 6, 2, 64);
        let qkv = rand_tensor(&[b, t, (nh + 2 * nkv) * d], 31, 0.4, dtype.clone());
        let (qw, kw) = (rand_tensor(&[d], 37, 0.5, dtype.clone()), rand_tensor(&[d], 41, 0.5, dtype.clone()));
        let (cos, sin) = (
            rand_tensor(&[1, t, 1, d / 2], 43, 0.8, dtype.clone()),
            rand_tensor(&[1, t, 1, d / 2], 47, 0.8, dtype.clone()),
        );
        realize_lowp(&dtype, &[&qkv, &qw, &kw, &cos, &sin]);
        let opts = Qkv {
            heads: nh,
            kv_heads: nkv,
            head_dim: d,
            q_norm: Some(&qw),
            k_norm: Some(&kw),
            eps: 1e-5,
            rope: Some((&cos, &sin)),
        };
        let (gq, gk, gv) = heads(&qkv, opts).unwrap();
        assert_chosen_kernel("heads", Some("heads"));
        let (wq, wk, wv) = crate::ops::heads::graph(&qkv, opts).unwrap();
        for (tag, g, w) in [("q", &gq, &wq), ("k", &gk, &wk), ("v", &gv, &wv)] {
            assert_tensor_close(tag, g, w, tol);
        }
    });
}

#[test_case(DType::Float32, 2, 41, 53, 6, 2, 64, false, false, 1e-4; "f32 gqa ragged d64")]
#[test_case(DType::Float32, 1, 50, 50, 4, 4, 64, true, false, 1e-4; "f32 causal d64")]
#[test_case(DType::Float32, 1, 35, 67, 4, 2, 128, false, true, 1e-4; "f32 lens+bias d128")]
#[test_case(DType::Float16, 2, 37, 45, 4, 2, 64, true, false, 2e-2; "f16 causal gqa d64")]
#[test_case(DType::BFloat16, 1, 40, 48, 4, 4, 64, false, false, 3e-2; "bf16 d64")]
#[allow(clippy::too_many_arguments)]
fn live_cpu_tk_attention_matches_graph_reference(
    dtype: DType,
    b: usize,
    t: usize,
    tk: usize,
    nh: usize,
    nkv: usize,
    d: usize,
    causal: bool,
    with_bias: bool,
    tol: f64,
) {
    with_cpu_untuned(|| {
        let q = rand_tensor(&[b, t, nh, d], 101, 0.3, dtype.clone());
        let k = rand_tensor(&[b, tk, nkv, d], 103, 0.3, dtype.clone());
        let v = rand_tensor(&[b, tk, nkv, d], 107, 0.3, dtype.clone());
        let lens = Tensor::from_slice((0..b).map(|i| ((tk * (i + 1)) / (b + 1)).max(1) as i32).collect::<Vec<_>>());
        let bias = with_bias.then(|| rand_tensor(&[b, nh, t, tk], 109, 0.2, dtype.clone()));
        let mut to_realize: Vec<&Tensor> = vec![&q, &k, &v];
        if let Some(ref bt) = bias {
            to_realize.push(bt);
        }
        realize_lowp(&dtype, &to_realize);
        let opts = Attn { causal, keys: KeyMask::Lens(&lens), bias: bias.as_ref(), ..Attn::default() };
        let got = attention(&q, &k, &v, opts).unwrap();
        assert_chosen_kernel("attention", Some("flash_attention"));
        assert_tensor_close(
            &format!("attn {dtype:?}"),
            &got,
            &crate::ops::attention::graph(&q, &k, &v, opts).unwrap(),
            tol,
        );
    });
}

#[test]
fn live_cpu_tk_attention_splits_and_conv2d_f32_match_graph_reference() {
    with_cpu_untuned(|| {
        let (q, k, v) = (
            rand_tensor(&[1, 16, 4, 64], 211, 0.3, DType::Float32),
            rand_tensor(&[1, 128, 2, 64], 223, 0.3, DType::Float32),
            rand_tensor(&[1, 128, 2, 64], 227, 0.3, DType::Float32),
        );
        let opts = Attn { splits: Some(2), ..Attn::default() };
        let got = attention(&q, &k, &v, opts).unwrap();
        assert_chosen_kernel("attention", Some("flash_attention"));
        assert_tensor_close("attn split=2", &got, &crate::ops::attention::graph(&q, &k, &v, opts).unwrap(), 1e-4);

        let (x, w, bias) = (
            rand_tensor(&[1, 16, 16, 32], 307, 0.3, DType::Float32),
            rand_tensor(&[32, 3, 3, 32], 311, 0.2, DType::Float32),
            rand_tensor(&[32], 313, 0.1, DType::Float32),
        );
        let c_opts = Conv { pad: [1, 1], bias: Some(&bias), act: Act::Silu, ..Conv::default() };
        let got_c = conv2d(&x, &w, c_opts.clone()).unwrap();
        assert_chosen_kernel("conv2d", Some("conv"));
        assert_tensor_close("conv2d f32", &got_c, &crate::ops::conv::graph(&x, &w, c_opts).unwrap(), 1e-4);
    });
}

#[test_case(DType::Float32, 67, 83, 37, 1, Metric::ShiftedL2, false, false, 1e-4; "f32 kmeans k1")]
#[test_case(DType::Float16, 50, 64, 64, 1, Metric::SquaredL2, false, false, 2e-2; "f16 squared l2 k1")]
#[test_case(DType::BFloat16, 45, 60, 48, 8, Metric::L2, true, true, 5e-2; "bf16 l2 floors groups k8")]
#[test_case(DType::Float32, 40, 96, 256, 16, Metric::NegDot, false, false, 1e-4; "f32 streamed neg dot k16")]
#[test_case(DType::Float32, 36, 120, 64, 48, Metric::SquaredL2, false, false, 1e-4; "f32 matrix select k48")]
#[test_case(DType::Int8, 48, 80, 128, 1, Metric::SquaredL2, false, false, 1e-5; "i8 exact k1")]
#[test_case(DType::Int8, 48, 80, 128, 8, Metric::NegDot, false, true, 1e-5; "i8 exact groups k8")]
#[test_case(DType::Float32, 1, 83, 37, 8, Metric::NegDot, true, true, 1e-4; "f32 gemv n1 odd d m floors groups k8")]
#[test_case(DType::Float32, 2, 65, 64, 4, Metric::L2, false, false, 1e-4; "f32 gemv n2 l2 k4")]
#[test_case(DType::Float16, 3, 128, 64, 1, Metric::SquaredL2, false, false, 2e-2; "f16 gemv n3 k1")]
#[test_case(DType::BFloat16, 4, 47, 48, 4, Metric::ShiftedL2, false, false, 5e-2; "bf16 gemv n4 shifted l2 k4")]
#[test_case(DType::Float32, 5, 53, 40, 4, Metric::SquaredL2, false, false, 1e-4; "f32 gemv n5 multi panel k4")]
#[test_case(DType::Float32, 15, 41, 32, 4, Metric::NegDot, false, false, 1e-4; "f32 gemv n15 max rows k4")]
#[test_case(DType::Float32, 1, 2, 32, 8, Metric::SquaredL2, false, false, 1e-4; "f32 gemv k gt m padding")]
#[test_case(DType::Float32, 2, 31, 7, 4, Metric::L2, false, false, 1e-4; "f32 gemv d lt 32 tail only")]
#[test_case(DType::Int8, 1, 95, 130, 8, Metric::SquaredL2, false, true, 1e-5; "i8 gemv n1 exact k8")]
#[allow(clippy::too_many_arguments)]
fn live_cpu_tk_nearest_matches_graph_reference(
    dtype: DType,
    n: usize,
    m: usize,
    d: usize,
    k: usize,
    metric: Metric,
    with_floors: bool,
    with_groups: bool,
    tol: f64,
) {
    with_cpu_untuned(|| {
        let make_rows = |rows: usize, seed: u64| {
            if dtype == DType::Int8 {
                let vals: Vec<i8> = det_f32(rows * d, seed, 12.0).into_iter().map(|v| v.round() as i8).collect();
                Tensor::from_slice(&vals).try_reshape([rows as isize, d as isize]).unwrap()
            } else {
                rand_tensor(&[rows, d], seed, 0.5, dtype.clone())
            }
        };
        let (x, c) = (make_rows(n, 401), make_rows(m, 409));
        let (rf, cf) = (
            with_floors.then(|| Tensor::from_slice(det_f32(n, 419, 1.0))),
            with_floors.then(|| Tensor::from_slice(det_f32(m, 421, 1.0))),
        );
        let (rg, cg) = (
            with_groups.then(|| Tensor::from_slice((0..n).map(|i| (i % 5) as i32).collect::<Vec<_>>())),
            with_groups.then(|| Tensor::from_slice((0..m).map(|j| (j % 5) as i32).collect::<Vec<_>>())),
        );
        realize_lowp(&dtype, &[&x, &c]);
        let opts =
            Nearest { metric, row_floor: rf.as_ref(), col_floor: cf.as_ref(), groups: rg.as_ref().zip(cg.as_ref()) };
        let (got_s, got_i) = if k == 1 { nearest(&x, &c, opts) } else { k_nearest(&x, &c, k, opts) }.unwrap();
        assert_chosen_kernel("nearest", Some("nearest"));
        let (gs, gi) = (cpu_plan_eval(&got_s), cpu_plan_eval_i32(&got_i));
        let (ws, wi) = if (k > 8 || k > m) && !with_floors && !with_groups && dtype == DType::Float32 {
            host_ref_nearest(&x.to_vec::<f32>().unwrap(), &c.to_vec::<f32>().unwrap(), (n, m, d, k), metric)
        } else {
            let (ws, wi) = if k == 1 {
                crate::ops::nearest::graph(&x, &c, opts)
            } else {
                crate::ops::nearest::graph_k(&x, &c, k, opts)
            }
            .unwrap();
            (cpu_plan_eval(&ws), cpu_plan_eval_i32(&wi))
        };
        assert_scores_close(&format!("nearest {dtype:?} {n}x{m}x{d} k={k}"), &gs, &ws, tol);
        if dtype == DType::Int8 || dtype == DType::Float32 {
            assert_eq!(gi, wi, "exact index match for {dtype:?} {n}x{m}x{d} k={k}");
        }
    });
}

#[test_case(1, 128, 128, 8; "n1 gemv reranked")]
#[test_case(4, 128, 128, 8; "n4 gemv reranked")]
#[test_case(48, 128, 128, 8; "n48 matrix reranked")]
fn live_cpu_tk_nearest_reranked_reuses_sq_norm_and_matches_graph(n: usize, m: usize, d: usize, k: usize) {
    with_cpu_untuned(|| {
        let (x, c) = (rand_tensor(&[n, d], 503, 0.5, DType::Float32), rand_tensor(&[m, d], 509, 0.5, DType::Float32));
        let (x8, c8) = (Quantized::new(&x).unwrap(), Quantized::new(&c).unwrap());
        assert!(x8.sq_norm.is_some() && c8.sq_norm.is_some());
        x8.realize().unwrap();
        c8.realize().unwrap();
        for (metric, search) in [
            (Metric::SquaredL2, Search::Int8),
            (Metric::NegDot, Search::Int8),
            (Metric::NegDot, Search::Half(ScalarDType::Float16)),
            (Metric::SquaredL2, Search::Auto),
        ] {
            let opts = Nearest { metric, ..Nearest::default() };
            let (gs, gi) =
                k_nearest_reranked(&x, &c, k, opts, Rerank { margin: 24, x8: Some(&x8), c8: Some(&c8), search })
                    .unwrap();
            assert_chosen_kernel("k_nearest_reranked", Some("nearest"));
            let (ws, wi) = crate::ops::nearest::graph_k(&x, &c, k, opts).unwrap();
            assert_tensor_close(&format!("reranked n={n} {metric:?} {search:?}"), &gs, &ws, 1e-4);
            assert_eq!(cpu_plan_eval_i32(&gi), cpu_plan_eval_i32(&wi));
        }
    });
}

#[test_case(2; "nearest_gemv path")]
#[test_case(32; "matrix path")]
fn live_cpu_tk_nearest_symbolic_k_one_stays_2d(n: usize) {
    with_cpu_untuned(|| {
        let (x, c) =
            (rand_tensor(&[n, 32], 613, 0.5, DType::Float32), rand_tensor(&[64, 32], 617, 0.5, DType::Float32));
        let k_var = Variable::new("k_one", 1, 1).bind(1).unwrap();
        let opts = Nearest { metric: Metric::SquaredL2, ..Nearest::default() };
        let (got_s, got_i) = k_nearest(&x, &c, k_var.as_sint(), opts).unwrap();
        assert_eq!((got_s.ndim().unwrap(), got_i.ndim().unwrap()), (2, 2));
        assert_eq!(got_s.shape().unwrap().to_vec(), [n.into(), k_var.as_sint()]);
        assert_eq!(got_i.shape().unwrap().to_vec(), [n.into(), k_var.as_sint()]);
        Tensor::prepare_batch([&got_s, &got_i]).unwrap().execute_with_vars(&[("k_one", 1)]).unwrap();
        let (want_s, want_i) = crate::ops::nearest::graph_k(&x, &c, 1, opts).unwrap();
        let (mut sb, mut ib) = (vec![0u8; n * 4], vec![0u8; n * 4]);
        got_s.buffer().unwrap().copyout(&mut sb).unwrap();
        got_i.buffer().unwrap().copyout(&mut ib).unwrap();
        let gs: Vec<f32> = sb.as_chunks::<4>().0.iter().copied().map(f32::from_le_bytes).collect();
        let gi: Vec<i32> = ib.as_chunks::<4>().0.iter().copied().map(i32::from_le_bytes).collect();
        assert_rel_close("symbolic k=1 scores", &gs, &cpu_plan_eval(&want_s), 1e-4);
        assert_eq!(gi, cpu_plan_eval_i32(&want_i));
    });
}

type DeviceOuts = Vec<Option<Vec<f64>>>;

fn run_pair(
    a_prog: Program,
    a_low: &Lowering,
    s_prog: Program,
    s_low: &Lowering,
    p: &[Vec<f64>],
    needles: &[&str],
) -> (DeviceOuts, DeviceOuts) {
    if !needles.is_empty() {
        assert_contains_all(&lower::render(s_prog.clone(), s_low).unwrap(), needles, "SIMD IR");
    }
    (targets::on_device(a_prog, a_low, p), targets::on_device(s_prog, s_low, p))
}

fn assert_auto_vs_simd_gemm(
    auto: &Planner,
    simd: &Planner,
    dt: ScalarDType,
    (m, n, k): (usize, usize, usize),
    mut seed: u64,
    tol: f64,
    needles: &[&str],
) {
    let (as_, ss) = (admit_gemm(auto, m, n, k), admit_gemm(simd, m, n, k));
    let (ap, sp) = match dt {
        ScalarDType::Float32 => (gemm::<F32>(&as_), gemm::<F32>(&ss)),
        ScalarDType::Float16 => (gemm::<F16>(&as_), gemm::<F16>(&ss)),
        ScalarDType::BFloat16 => (gemm::<BF16>(&as_), gemm::<BF16>(&ss)),
        _ => unreachable!(),
    };
    let p =
        vec![rounded(dt, m * k, &mut seed, |x| x * 0.4), rounded(dt, n * k, &mut seed, |x| x * 0.4), vec![0.0; m * n]];
    let (oa, os) = run_pair(ap, &as_.cfg().lowering(&auto.device), sp, &ss.cfg().lowering(&simd.device), &p, needles);
    assert_rel_close(&format!("gemm {dt:?} {m}x{n}x{k}"), os[2].as_ref().unwrap(), oa[2].as_ref().unwrap(), tol);
}

fn assert_auto_vs_simd_attn(
    auto: &Planner,
    simd: &Planner,
    dt: ScalarDType,
    causal: bool,
    mut seed: u64,
    tol: f64,
    needles: &[&str],
) {
    let mask = AttnMask { causal, ..AttnMask::default() };
    let (as_, ss) =
        (admit_attn(auto, (32, 32, 4, 2, 64), mask, false), admit_attn(simd, (32, 32, 4, 2, 64), mask, false));
    let (ap, sp) = match dt {
        ScalarDType::Float32 => (fa_kernel::<F32>(&as_), fa_kernel::<F32>(&ss)),
        ScalarDType::BFloat16 => (fa_kernel::<BF16>(&as_), fa_kernel::<BF16>(&ss)),
        _ => unreachable!(),
    };
    let p = vec![
        rounded(dt, 32 * 4 * 64, &mut seed, |x| x * 0.3),
        rounded(dt, 32 * 2 * 64, &mut seed, |x| x * 0.3),
        rounded(dt, 32 * 2 * 64, &mut seed, |x| x * 0.3),
        vec![0.0; 32 * 4 * 64],
    ];
    let (oa, os) = run_pair(ap, &as_.cfg().lowering(&auto.device), sp, &ss.cfg().lowering(&simd.device), &p, needles);
    assert_rel_close(&format!("attn {dt:?} causal={causal}"), os[3].as_ref().unwrap(), oa[3].as_ref().unwrap(), tol);
}

fn assert_auto_vs_simd_nearest(auto: &Planner, simd: &Planner, dt: ScalarDType, needles: &[&str]) {
    let base = nearest_spec(48, 64, 64, dt, Metric::NegDot, 1);
    let (as_, ss) = (admit_nearest(auto, base.clone(), |c| !c.is_gemv()), admit_nearest(simd, base, |c| !c.is_gemv()));
    let (ap, sp, p, slot) = match dt {
        ScalarDType::Float32 => {
            let mut s = 929u64;
            let p = vec![
                rounded(dt, 48 * 64, &mut s, |x| x * 0.5),
                rounded(dt, 64 * 64, &mut s, |x| x * 0.5),
                vec![0.0; 48],
                vec![0.0; 48],
            ];
            (nearest_kernel::<F32>(&as_), nearest_kernel::<F32>(&ss), p, 2)
        }
        ScalarDType::Int8 => {
            let p = vec![
                det_f32(48 * 64, 1009, 25.0).into_iter().map(|v| f64::from(v.round() as i8)).collect(),
                det_f32(64 * 64, 1013, 25.0).into_iter().map(|v| f64::from(v.round() as i8)).collect(),
                vec![1.0; 48],
                vec![1.0; 64],
                vec![0.0; 48],
                vec![0.0; 48],
            ];
            (nearest_kernel::<I8>(&as_), nearest_kernel::<I8>(&ss), p, 4)
        }
        _ => unreachable!(),
    };
    let (oa, os) = run_pair(ap, &as_.cfg().lowering(&auto.device), sp, &ss.cfg().lowering(&simd.device), &p, needles);
    if dt == ScalarDType::Int8 {
        assert_eq!(os[slot], oa[slot], "i8 nearest scores bit-exact");
    } else {
        assert_rel_close("nearest f32 scores", oa[slot].as_ref().unwrap(), os[slot].as_ref().unwrap(), 1e-4);
    }
    assert_eq!(os[slot + 1], oa[slot + 1], "nearest {dt:?} indices");
}

#[test]
fn live_cpu_tk_auto_vs_simd_parity() {
    with_cpu_untuned(|| {
        let Some((_, auto, simd)) = probe_host_auto_and_simd() else { return };
        assert_auto_vs_simd_gemm(&auto, &simd, ScalarDType::Float32, (32, 32, 64), 901, 1e-4, &[]);
        assert_auto_vs_simd_gemm(&auto, &simd, ScalarDType::Float16, (32, 32, 64), 901, 2e-2, &[]);
        assert_auto_vs_simd_attn(&auto, &simd, ScalarDType::Float32, true, 919, 1e-4, &[]);
        assert_auto_vs_simd_nearest(&auto, &simd, ScalarDType::Float32, &[]);
    });
}

#[test]
fn live_cpu_neon_sdot_and_bfdot_execution_parity() {
    with_cpu_untuned(|| {
        let Some((profile, auto, simd)) = probe_host_auto_and_simd() else { return };
        if profile.isa.arch != CpuArchKind::AArch64 || !profile.isa.dotprod_i8 || !profile.isa.native_bf16 {
            return;
        }
        let (sdot, bfdot) = ("@llvm.aarch64.neon.sdot.v4i32.v16i8(", "@llvm.aarch64.neon.bfdot.v4f32.v8bf16(");

        for b_t in [true, false] {
            let (m, n, k_dim) = (16usize, 16usize, 32usize);
            let prog = make_i8_gemm_prog(format!("live_neon_sdot_bt_{b_t}"), m, n, k_dim, b_t);
            let ir = lower::standalone(prog.clone(), &Lowering::new(&simd.device))
                .unwrap()
                .text(&simd.device.target)
                .unwrap();
            assert!(ir.contains(sdot));
            let edge = [-128i8, -127, -64, -1, 0, 1, 63, 127];
            let av: Vec<f64> = (0..m * k_dim).map(|i| f64::from(edge[(i * 3 + 1) % edge.len()])).collect();
            let bv: Vec<f64> = (0..n * k_dim).map(|i| f64::from(edge[(i * 5 + 2) % edge.len()])).collect();
            let mut want = vec![0.0f64; m * n];
            for i in 0..m {
                for j in 0..n {
                    let s: i32 = (0..k_dim)
                        .map(|kk| {
                            (av[i * k_dim + kk] as i32) * (if b_t { bv[j * k_dim + kk] } else { bv[kk * n + j] } as i32)
                        })
                        .sum();
                    want[i * n + j] = f64::from(s);
                }
            }
            let got =
                targets::on_device(prog, &Lowering::new(&simd.device), &[av, bv, vec![0.0; m * n]])[2].clone().unwrap();
            assert_eq!(got, want, "live NEON sdot GEMM b_t={b_t} bit-exact");
        }

        assert_auto_vs_simd_nearest(&auto, &simd, ScalarDType::Int8, &[sdot]);
        assert_auto_vs_simd_gemm(&auto, &simd, ScalarDType::BFloat16, (32, 32, 64), 1053, 3e-2, &[bfdot]);
        assert_auto_vs_simd_gemm(&auto, &simd, ScalarDType::BFloat16, (29, 48, 64), 1050, 3e-2, &[bfdot]);
        assert_auto_vs_simd_attn(&auto, &simd, ScalarDType::BFloat16, false, 1031, 4e-2, &[bfdot]);
        assert_auto_vs_simd_attn(
            &auto,
            &simd,
            ScalarDType::BFloat16,
            true,
            1032,
            4e-2,
            &[bfdot, "<4 x i1>", "select <4 x i1>"],
        );
    });
}
