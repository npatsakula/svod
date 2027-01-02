//! Live CPU TK op vs graph-reference parity (linear, norms, heads, attention,
//! packed/split attention, conv2d, packed SIMD GEMM), interpreter GEMM parity,
//! host auto-vs-SIMD parity, and ARM NEON `sdot`/`bfdot` execution parity.

use svod_tensor::Variable;
use test_case::test_case;

use super::super::cpu::*;
use crate::build::{BF16, F16, F32};
use crate::ir::Var;
use crate::kernels::attention::attention as fa_kernel;
use crate::kernels::gemm::{GemmCfg, Scale, gemm, gemm_packed, pack_pair};
use crate::kernels::nearest::nearest as nearest_kernel;
use crate::kernels::rows::Norm;
use crate::kernels::{FlatRows, LiveDim, LiveRows, PerBatch};
use crate::launch::{graph_launch_all, graph_launch_ranged};
use crate::ops::config::gemm_lattice;
use crate::ops::{
    Act, Attn, Conv, KeyMask, Linear, Qkv, add_layer_norm, add_rms_norm, attention, attention as attn_op,
    attention_packed, conv as conv_op, conv2d, heads, heads as heads_op, layer_norm, linear, linear as lin_op,
    norm as norm_op, rms_norm,
};

#[test]
fn cpu_tk_gemm_matches_interpreter_across_dtypes_and_epilogues() {
    let planner = cpu_planner(&synthetic_profile(CpuArchKind::AArch64, 16, 32, 4));
    let ep = Epilogue { bias: true, act: Act::Silu, gated: true, ..Epilogue::DEFAULT };
    let cfg = planner.gemm_ranked(1, 16, 16, 16, &ep)[0];
    let spec = GemmSpec { epilogue: ep, ..gemm_spec(16, 16, 16) }.admitted(&planner, cfg).unwrap();
    for (dt, prog, tol) in [
        (ScalarDType::Float32, gemm::<F32>(&spec), 1e-4),
        (ScalarDType::Float16, gemm::<F16>(&spec), 2e-2),
        (ScalarDType::BFloat16, gemm::<BF16>(&spec), 3e-2),
    ] {
        let mut s = 42u64;
        let (a, b, bias) = (
            rounded(dt, 256, &mut s, |x| x * 0.5),
            rounded(dt, 512, &mut s, |x| x * 0.5),
            rounded(dt, 32, &mut s, |x| x * 0.25),
        );
        let mut want = vec![0.0f64; 256];
        for i in 0..16 {
            for j in 0..16 {
                let g: f64 = (0..16).map(|k| a[i * 16 + k] * b[j * 16 + k]).sum::<f64>() + bias[j];
                let u: f64 = (0..16).map(|k| a[i * 16 + k] * b[(16 + j) * 16 + k]).sum::<f64>() + bias[16 + j];
                want[i * 16 + j] = (g / (1.0 + (-g).exp())) * u;
            }
        }
        let out = interp::run(&prog, vec![a, b, bias, vec![0.0; 256]], &[]).unwrap();
        assert_rel_close(&format!("gemm interp {dt:?}"), &out[3], &want, tol);
    }
}

#[test_case(DType::Float32, (32, 32, 32), 1e-4; "f32 32x32x32")]
#[test_case(DType::Float32, (19, 40, 64), 1e-4; "f32 ragged 19x40x64")]
#[test_case(DType::Float16, (24, 32, 32), 2e-2; "f16 24x32x32")]
#[test_case(DType::Float16, (32, 32, 16), 2e-2; "f16 narrow k 32x32x16")]
#[test_case(DType::BFloat16, (29, 48, 64), 3e-2; "bf16 ragged 29x48x64")]
fn live_cpu_tk_linear_matches_graph_reference(dtype: DType, (m, n, k): (usize, usize, usize), tol: f64) {
    with_cpu_untuned(|| {
        let (x, w) = (rand_tensor(&[m, k], 11, 0.4, dtype.clone()), rand_tensor(&[n, k], 23, 0.4, dtype.clone()));
        realize_lowp(&dtype, &[&x, &w]);
        let (got, want) =
            (linear(&x, &w, Linear::default()).unwrap(), lin_op::graph(&x, &w, Linear::default()).unwrap());
        assert_chosen_kernel("linear", Some("gemm"));
        assert_tensor_close(&format!("{dtype:?} {m}x{n}x{k}"), &got, &want, tol);
    });
}

#[test]
fn live_cpu_tk_linear_epilogues_and_batched_match_graph_reference() {
    with_cpu_untuned(|| {
        let r = |sh: &[usize], sd, sc| rand_tensor(sh, sd, sc, DType::Float32);
        let (x, w, bias, res) =
            (r(&[2, 13, 32], 101, 0.3), r(&[24, 32], 202, 0.3), r(&[24], 303, 0.2), r(&[2, 13, 24], 404, 0.2));
        let opts =
            Linear { bias: Some(&bias), act: Act::Silu, residual: Some(&res), scale: Some(0.5), ..Linear::default() };
        let (got, want) = (linear(&x, &w, opts).unwrap(), lin_op::graph(&x, &w, opts).unwrap());
        assert_chosen_kernel("linear", Some("gemm"));
        assert_tensor_close("batched fused", &got, &want, 1e-4);

        let (x2, w2, b2) = (r(&[17, 32], 505, 0.3), r(&[32, 32], 606, 0.3), r(&[32], 707, 0.2));
        let opts2 = Linear { bias: Some(&b2), act: Act::Silu, gated: true, ..Linear::default() };
        let got2 = linear(&x2, &w2, opts2).unwrap();
        assert_chosen_kernel("linear", Some("gemm"));
        assert_tensor_close("gated swiglu", &got2, &lin_op::graph(&x2, &w2, opts2).unwrap(), 1e-4);

        let replay = linear(&x2, &w2, opts2).unwrap();
        let plan = replay.prepare().unwrap();
        plan.execute().unwrap();
        let r1 = replay.to_vec::<f32>().unwrap();
        plan.execute().unwrap();
        assert_eq!(r1, replay.to_vec::<f32>().unwrap(), "ExecutionPlan replay must be deterministic");

        let (x3, w3) = (r(&[8, 16], 808, 0.3), r(&[13, 16], 909, 0.3));
        let got3 = linear(&x3, &w3, Linear::default()).unwrap();
        assert!(matches!(chosen(), Some(Chosen::Graph { op: "linear", .. })));
        assert_tensor_close("fallback n=13", &got3, &lin_op::graph(&x3, &w3, Linear::default()).unwrap(), 1e-4);
    });
}

#[test_case(DType::Float32, (2, 19, 768), 1e-4; "f32 2x19x768")]
#[test_case(DType::Float32, (1, 7, 64), 1e-4; "f32 1x7x64")]
#[test_case(DType::Float16, (2, 13, 384), 2e-2; "f16 2x13x384")]
#[test_case(DType::BFloat16, (2, 17, 1024), 3e-2; "bf16 2x17x1024")]
fn live_cpu_tk_norms_match_graph_reference(dtype: DType, (b, t, d): (usize, usize, usize), tol: f64) {
    with_cpu_untuned(|| {
        let r = |sh: &[usize], sd, sc| rand_tensor(sh, sd, sc, dtype.clone());
        let (x, res, w, bias) = (r(&[b, t, d], 11, 0.5), r(&[b, t, d], 17, 0.5), r(&[d], 23, 0.5), r(&[d], 29, 0.3));
        realize_lowp(&dtype, &[&x, &res, &w, &bias]);
        for (kind, op, b_opt) in [(Norm::Rms, "rms_norm", None), (Norm::Layer, "layer_norm", Some(&bias))] {
            let g = if kind == Norm::Rms { rms_norm(&x, &w, 1e-5) } else { layer_norm(&x, &w, b_opt, 1e-5) }.unwrap();
            assert_chosen_kernel(op, None);
            assert_tensor_close(op, &g, &norm_op::graph(kind, &x, None, &w, b_opt, 1e-5).unwrap().1, tol);
            let add = if kind == Norm::Rms {
                add_rms_norm(&x, &res, &w, 1e-5)
            } else {
                add_layer_norm(&x, &res, &w, b_opt, 1e-5)
            };
            let ((gs, gy), (ws, wy)) = (add.unwrap(), norm_op::graph(kind, &x, Some(&res), &w, b_opt, 1e-5).unwrap());
            assert_chosen_kernel(op, None);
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
        let r = |sh: &[usize], sd, sc| rand_tensor(sh, sd, sc, dtype.clone());
        let (qkv, qw, kw) = (r(&[b, t, (nh + 2 * nkv) * d], 31, 0.4), r(&[d], 37, 0.5), r(&[d], 41, 0.5));
        let (cos, sin) = (r(&[1, t, 1, d / 2], 43, 0.8), r(&[1, t, 1, d / 2], 47, 0.8));
        realize_lowp(&dtype, &[&qkv, &qw, &kw, &cos, &sin]);
        let (q_norm, k_norm, rope) = (Some(&qw), Some(&kw), Some((&cos, &sin)));
        let opts = Qkv { heads: nh, kv_heads: nkv, head_dim: d, q_norm, k_norm, eps: 1e-5, rope };
        let ((gq, gk, gv), (wq, wk, wv)) = (heads(&qkv, opts).unwrap(), heads_op::graph(&qkv, opts).unwrap());
        assert_chosen_kernel("heads", Some("heads"));
        [("q", &gq, &wq), ("k", &gk, &wk), ("v", &gv, &wv)]
            .iter()
            .for_each(|(t, g, w)| assert_tensor_close(t, g, w, tol));
    });
}

#[test_case(DType::Float32, (2, 41, 53, 6, 2, 64), (false, false), 1e-4; "f32 gqa ragged d64")]
#[test_case(DType::Float32, (1, 50, 50, 4, 4, 64), (true, false), 1e-4; "f32 causal d64")]
#[test_case(DType::Float32, (1, 35, 67, 4, 2, 128), (false, true), 1e-4; "f32 lens+bias d128")]
#[test_case(DType::Float16, (2, 37, 45, 4, 2, 64), (true, false), 2e-2; "f16 causal gqa d64")]
#[test_case(DType::BFloat16, (1, 40, 48, 4, 4, 64), (false, false), 3e-2; "bf16 d64")]
fn live_cpu_tk_attention_matches_graph_reference(
    dtype: DType,
    dims: (usize, usize, usize, usize, usize, usize),
    flags: (bool, bool),
    tol: f64,
) {
    let ((b, t, tk, nh, nkv, d), (causal, with_bias)) = (dims, flags);
    with_cpu_untuned(|| {
        let r = |sh: &[usize], sd, sc| rand_tensor(sh, sd, sc, dtype.clone());
        let (q, k, v) = (r(&[b, t, nh, d], 101, 0.3), r(&[b, tk, nkv, d], 103, 0.3), r(&[b, tk, nkv, d], 107, 0.3));
        let lens = Tensor::from_slice((0..b).map(|i| ((tk * (i + 1)) / (b + 1)).max(1) as i32).collect::<Vec<_>>());
        let bias = with_bias.then(|| r(&[b, nh, t, tk], 109, 0.2));
        let to_realize: Vec<&Tensor> = [Some(&q), Some(&k), Some(&v), bias.as_ref()].into_iter().flatten().collect();
        realize_lowp(&dtype, &to_realize);
        let opts = Attn { causal, keys: KeyMask::Lens(&lens), bias: bias.as_ref(), ..Attn::default() };
        let got = attention(&q, &k, &v, opts).unwrap();
        assert_chosen_kernel("attention", Some("flash_attention"));
        assert_tensor_close(&format!("attn {dtype:?}"), &got, &attn_op::graph(&q, &k, &v, opts).unwrap(), tol);
    });
}

#[test]
fn live_cpu_tk_attention_splits_and_conv2d_f32_match_graph_reference() {
    with_cpu_untuned(|| {
        let r = |sh: &[usize], sd, sc| rand_tensor(sh, sd, sc, DType::Float32);
        let (q, k, v) = (r(&[1, 16, 4, 64], 211, 0.3), r(&[1, 128, 2, 64], 223, 0.3), r(&[1, 128, 2, 64], 227, 0.3));
        let opts = Attn { splits: Some(2), ..Attn::default() };
        let got = attention(&q, &k, &v, opts).unwrap();
        assert_chosen_kernel("attention", Some("flash_attention"));
        assert_tensor_close("attn split=2", &got, &attn_op::graph(&q, &k, &v, opts).unwrap(), 1e-4);

        // Regression: packed QKV attention (`operands.len() == 1`) with `splits: Some(2)`
        // must slice split outputs from `out_base = operands.len()` rather than 3.
        let (nh, nkv, t, d) = (4usize, 2usize, 128usize, 64usize);
        let qkv = r(&[1, t, (nh + 2 * nkv) * d], 229, 0.3);
        let got_p = attention_packed(&qkv, nh, nkv, opts).unwrap();
        assert_chosen_kernel("attention", Some("flash_attention"));
        assert!(format!("{:?}", chosen()).contains("splits: 2"), "expected splits=2, got {:?}", chosen());
        let p = qkv.split(&[nh * d, nkv * d, nkv * d], -1).unwrap();
        let sh = |i: usize, h| p[i].try_reshape([1, t, h, d]).unwrap();
        let want_p = attn_op::graph(&sh(0, nh), &sh(1, nkv), &sh(2, nkv), opts).unwrap();
        assert_tensor_close("attn packed split=2", &got_p, &want_p, 1e-4);

        let (x, w, bias) = (r(&[1, 16, 16, 32], 307, 0.3), r(&[32, 3, 3, 32], 311, 0.2), r(&[32], 313, 0.1));
        let c_opts = Conv { pad: [1, 1], bias: Some(&bias), act: Act::Silu, ..Conv::default() };
        let got_c = conv2d(&x, &w, c_opts.clone()).unwrap();
        assert_chosen_kernel("conv2d", Some("conv"));
        assert_tensor_close("conv2d f32", &got_c, &conv_op::graph(&x, &w, c_opts).unwrap(), 1e-4);
    });
}

fn run_packed_gemm(simd: &Planner, cfg: GemmCfg, x: &Tensor, w: &Tensor, ep: Epilogue, opts: Linear<'_>) -> Tensor {
    let (dev, [bm, bn, _]) = (&simd.device, cfg.tile);
    let (m, k) = (x.dim_const(0).unwrap(), x.dim_const(1).unwrap());
    let (halves, n) = if ep.gated { (2, w.dim_const(0).unwrap() / 2) } else { (1, w.dim_const(0).unwrap()) };
    let spec = GemmSpec { epilogue: ep, ..gemm_spec(m, n, k) }.admitted(simd, cfg).unwrap();
    let (pack_prog, prog) = match x.dtype().base() {
        ScalarDType::Float32 => (pack_pair::<F32>(&spec), gemm_packed::<F32>(&spec)),
        ScalarDType::Float16 => (pack_pair::<F16>(&spec), gemm_packed::<F16>(&spec)),
        ScalarDType::BFloat16 => (pack_pair::<BF16>(&spec), gemm_packed::<BF16>(&spec)),
        ScalarDType::Int8 => (pack_pair::<I8>(&spec), gemm_packed::<I8>(&spec)),
        other => panic!("unexpected dtype {other:?}"),
    };
    let (ap_buf, bp_buf) = (
        Tensor::empty(&[m.div_ceil(bm) * bm * k], x.dtype()),
        Tensor::empty(&[halves * n.div_ceil(bn) * bn * k], x.dtype()),
    );
    let low = cfg.lowering(dev);
    let mut packed = graph_launch_all(pack_prog, &low, &[x, w, &ap_buf, &bp_buf]).unwrap();
    let bp = packed.pop().unwrap();
    let ap = packed.pop().unwrap();
    assert!(has_call(&ap, "pack_pair"));
    let y = Tensor::empty(&[m, n], if ep.out_f32 { DType::Float32 } else { x.dtype() });
    let ins: Vec<&Tensor> = [Some(&ap), Some(&bp), opts.bias, opts.residual, Some(&y)].into_iter().flatten().collect();
    graph_launch_ranged(prog, &low, &ins, &vec![None; ins.len()]).unwrap()
}

#[test]
fn live_cpu_simd_packed_gemm_execution_parity() {
    with_cpu_untuned(|| {
        let Some((_, _, simd)) = probe_host_auto_and_simd() else { return };
        let (dev, lat) = (&simd.device, gemm_lattice(&simd.device.target));
        let cfg = lat
            .iter()
            .copied()
            .find(|c| c.packed && c.tile[0] == 12 && c.tile[1] == 8)
            .or_else(|| lat.into_iter().find(|c| c.packed))
            .unwrap();
        let check = |tag: &str, x: &Tensor, w: &Tensor, ep, opts: Linear<'_>, tol| {
            assert_tensor_close(
                tag,
                &run_packed_gemm(&simd, cfg, x, w, ep, opts),
                &lin_op::graph(x, w, opts).unwrap(),
                tol,
            );
        };

        // 1. Plain linear across F32, F16, BF16 (aligned + ragged M, N, K).
        for (dt, m, n, k, tol) in [
            (DType::Float32, 48usize, 32usize, 64usize, 1e-4),
            (DType::Float32, 29, 27, 24, 1e-4),
            (DType::Float16, 37, 28, 64, 2e-2),
            (DType::BFloat16, 29, 48, 64, 3e-2),
            (DType::BFloat16, 37, 27, 24, 3e-2),
        ] {
            let (x, w) = (
                rand_tensor(&[m, k], 2001 + m as u64, 0.35, dt.clone()),
                rand_tensor(&[n, k], 3001 + n as u64, 0.35, dt.clone()),
            );
            realize_lowp(&dt, &[&x, &w]);
            check(&format!("packed {dt:?} {m}x{n}x{k}"), &x, &w, Epilogue::DEFAULT, Linear::default(), tol);
        }

        // 2. Int8 (`k_rem > 0` at k=24 and `k_main == 0` at k=8) on ragged M and N.
        let edge = [-128i8, -64, -7, -1, 0, 1, 13, 63, 127];
        for (m, n, k) in [(29usize, 27usize, 24usize), (17, 19, 8)] {
            let xv: Vec<i8> = (0..m * k).map(|i| edge[(i * 3 + 1) % edge.len()]).collect();
            let wv: Vec<i8> = (0..n * k).map(|i| edge[(i * 5 + 2) % edge.len()]).collect();
            let mk = |v: &[i8], r| Tensor::from_slice(v).try_reshape([r, k]).unwrap();
            let (x, w) = (mk(&xv, m), mk(&wv, n));
            let ep = Epilogue { out_f32: true, ..Epilogue::DEFAULT };
            let got = cpu_plan_eval(&run_packed_gemm(&simd, cfg, &x, &w, ep, Linear::default()));
            let mut want = vec![0.0f32; m * n];
            for i in 0..m {
                for j in 0..n {
                    want[i * n + j] =
                        (0..k).map(|kk| i32::from(xv[i * k + kk]) * i32::from(wv[j * k + kk])).sum::<i32>() as f32;
                }
            }
            assert_eq!(got, want, "live packed simd i8 {m}x{n}x{k} bit-exact");
        }

        // 3. Fused bias+SiLU+scale+residual & 4. Gated SwiGLU (`halves_b = 2`), ragged F32 & BF16.
        for (dt, tol) in [(DType::Float32, 1e-4), (DType::BFloat16, 3e-2)] {
            let (m, n, k, act) = (29usize, 27usize, 64usize, Act::Silu);
            let r = |sh: &[usize], sd, sc| rand_tensor(sh, sd, sc, dt.clone());
            let (x, w, bias, res) =
                (r(&[m, k], 4001, 0.3), r(&[n, k], 4002, 0.3), r(&[n], 4003, 0.2), r(&[m, n], 4004, 0.2));
            realize_lowp(&dt, &[&x, &w, &bias, &res]);
            let ep = Epilogue { bias: true, act, residual: true, scale: Some(Scale::new(0.5)), ..Epilogue::DEFAULT };
            let lo = Linear { bias: Some(&bias), act, residual: Some(&res), scale: Some(0.5), ..Linear::default() };
            check(&format!("fused {dt:?}"), &x, &w, ep, lo, tol);

            let (x2, w2, b2) = (r(&[m, k], 5001, 0.3), r(&[2 * n, k], 5002, 0.3), r(&[2 * n], 5003, 0.2));
            realize_lowp(&dt, &[&x2, &w2, &b2]);
            let ep2 = Epilogue { bias: true, act, gated: true, ..Epilogue::DEFAULT };
            check(
                &format!("swiglu {dt:?}"),
                &x2,
                &w2,
                ep2,
                Linear { bias: Some(&b2), act, gated: true, ..Linear::default() },
                tol,
            );
        }

        // 5. Dynamic `LiveRows::Flat` (multi-batch flattened gather with padded per-batch stride).
        let (b_cap, t_cap, n, k, t_live) = (2usize, 16usize, 24usize, 64usize, 11usize);
        let (x_data, w_data) = (det_f32(b_cap * t_cap * k, 6001, 0.3), det_f32(n * k, 6002, 0.3));
        let (x, w) =
            (make_tensor(&x_data, &[b_cap, t_cap, k], DType::Float32), make_tensor(&w_data, &[n, k], DType::Float32));
        let _t_var = Variable::new("t_pk", 1, t_cap as i64);
        let x_sym = x.try_shrink([(0, b_cap as isize), (0, t_cap as isize), (0, k as isize)]).unwrap();
        let pb = PerBatch::Dim(LiveDim::unit(Var { name: "t_pk".into(), min: 1, max: t_cap as i64 }));
        let live = LiveRows::Flat(FlatRows { batch: PerBatch::Static(b_cap), per_batch: pb, cap_per_batch: t_cap });
        let spec =
            GemmSpec { live: Some(live.clone()), ..gemm_spec(b_cap * t_cap, n, k) }.admitted(&simd, cfg).unwrap();
        let (bm, bn, low) = (cfg.tile[0], cfg.tile[1], cfg.lowering(dev));
        let ap_buf = Tensor::empty(&[(b_cap * t_cap).div_ceil(bm) * bm * k], DType::Float32);
        let bp_buf = Tensor::empty(&[n.div_ceil(bn) * bn * k], DType::Float32);
        let mut packed = graph_launch_all(pack_pair::<F32>(&spec), &low, &[&x_sym, &w, &ap_buf, &bp_buf]).unwrap();
        let bp = packed.pop().unwrap();
        let ap = packed.pop().unwrap();
        let y = Tensor::empty(&[b_cap, t_cap, n], DType::Float32);
        let out = graph_launch_ranged(gemm_packed::<F32>(&spec), &low, &[&ap, &bp, &y], &[None, None, None]).unwrap();
        out.prepare().unwrap().execute_with_vars(&[("t_pk", t_live as i64)]).unwrap();
        let got = out.to_vec::<f32>().unwrap();
        for (b, r, c) in (0..b_cap).flat_map(|b| (0..t_live).flat_map(move |r| (0..n).map(move |c| (b, r, c)))) {
            let want: f32 = (0..k).map(|kk| x_data[(b * t_cap + r) * k + kk] * w_data[c * k + kk]).sum();
            let g = got[(b * t_cap + r) * n + c];
            assert!((g - want).abs() <= 1e-4 * want.abs().max(1.0), "flat live [{b},{r},{c}]={g}, want {want}");
        }
    });
}

type Outs = Vec<Option<Vec<f64>>>;
type Pair<'a> = (&'a Planner, &'a Planner);
type Sh3 = (usize, usize, usize);

fn run_pair(ap: Program, al: &Lowering, sp: Program, sl: &Lowering, p: &[Vec<f64>], needles: &[&str]) -> (Outs, Outs) {
    if !needles.is_empty() {
        assert_contains_all(&lower::render(sp.clone(), sl).unwrap(), needles, "SIMD IR");
    }
    (targets::on_device(ap, al, p), targets::on_device(sp, sl, p))
}

fn check_auto_simd_gemm((a, s): Pair<'_>, dt: ScalarDType, sh: Sh3, (mut sd, tol): (u64, f64), nd: &[&str]) {
    let (m, n, k) = sh;
    let (as_, ss) = (admit_gemm(a, m, n, k), admit_gemm(s, m, n, k));
    let (ap, sp) = match dt {
        ScalarDType::Float32 => (gemm::<F32>(&as_), gemm::<F32>(&ss)),
        ScalarDType::Float16 => (gemm::<F16>(&as_), gemm::<F16>(&ss)),
        ScalarDType::BFloat16 => (gemm::<BF16>(&as_), gemm::<BF16>(&ss)),
        _ => unreachable!(),
    };
    let p = vec![rounded(dt, m * k, &mut sd, |x| x * 0.4), rounded(dt, n * k, &mut sd, |x| x * 0.4), vec![0.0; m * n]];
    let (oa, os) = run_pair(ap, &as_.cfg().lowering(&a.device), sp, &ss.cfg().lowering(&s.device), &p, nd);
    assert_rel_close(&format!("gemm {dt:?} {m}x{n}x{k}"), os[2].as_ref().unwrap(), oa[2].as_ref().unwrap(), tol);
}

fn check_auto_simd_attn((a, s): Pair<'_>, dt: ScalarDType, causal: bool, (mut sd, tol): (u64, f64), nd: &[&str]) {
    let mask = AttnMask { causal, ..AttnMask::default() };
    let (as_, ss) = (admit_attn(a, (32, 32, 4, 2, 64), mask, false), admit_attn(s, (32, 32, 4, 2, 64), mask, false));
    let (ap, sp) = match dt {
        ScalarDType::Float32 => (fa_kernel::<F32>(&as_), fa_kernel::<F32>(&ss)),
        ScalarDType::BFloat16 => (fa_kernel::<BF16>(&as_), fa_kernel::<BF16>(&ss)),
        _ => unreachable!(),
    };
    let mut draw = |n| rounded(dt, n, &mut sd, |x| x * 0.3);
    let p = vec![draw(32 * 4 * 64), draw(32 * 2 * 64), draw(32 * 2 * 64), vec![0.0; 32 * 4 * 64]];
    let (oa, os) = run_pair(ap, &as_.cfg().lowering(&a.device), sp, &ss.cfg().lowering(&s.device), &p, nd);
    assert_rel_close(&format!("attn {dt:?} causal={causal}"), os[3].as_ref().unwrap(), oa[3].as_ref().unwrap(), tol);
}

fn check_auto_simd_nearest((a, s): Pair<'_>, dt: ScalarDType, nd: &[&str]) {
    let base = nearest_spec(48, 64, 64, dt, Metric::NegDot, 1);
    let (as_, ss) = (admit_nearest(a, base.clone(), |c| !c.is_gemv()), admit_nearest(s, base, |c| !c.is_gemv()));
    let (ap, sp, p, slot) = match dt {
        ScalarDType::Float32 => {
            let mut sd = 929u64;
            let mut draw = |n: usize| rounded(dt, n * 64, &mut sd, |x| x * 0.5);
            let p = vec![draw(48), draw(64), vec![0.0; 48], vec![0.0; 48]];
            (nearest_kernel::<F32>(&as_), nearest_kernel::<F32>(&ss), p, 2)
        }
        ScalarDType::Int8 => {
            let row =
                |n: usize, sd| det_f32(n * 64, sd, 25.0).into_iter().map(|v| f64::from(v.round() as i8)).collect();
            let p = vec![row(48, 1009), row(64, 1013), vec![1.0; 48], vec![1.0; 64], vec![0.0; 48], vec![0.0; 48]];
            (nearest_kernel::<I8>(&as_), nearest_kernel::<I8>(&ss), p, 4)
        }
        _ => unreachable!(),
    };
    let (oa, os) = run_pair(ap, &as_.cfg().lowering(&a.device), sp, &ss.cfg().lowering(&s.device), &p, nd);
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
        let pl = (&auto, &simd);
        check_auto_simd_gemm(pl, ScalarDType::Float32, (32, 32, 64), (901, 1e-4), &[]);
        check_auto_simd_gemm(pl, ScalarDType::Float16, (32, 32, 64), (901, 2e-2), &[]);
        check_auto_simd_attn(pl, ScalarDType::Float32, true, (919, 1e-4), &[]);
        check_auto_simd_nearest(pl, ScalarDType::Float32, &[]);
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
        let low = Lowering::new(&simd.device);
        for b_t in [true, false] {
            let (m, n, k) = (16usize, 16usize, 32usize);
            let prog = make_i8_gemm_prog(format!("live_neon_sdot_bt_{b_t}"), m, n, k, b_t);
            assert!(render_standalone(prog.clone(), &low, &simd.device.target).contains(sdot));
            let edge = [-128i8, -127, -64, -1, 0, 1, 63, 127];
            let av: Vec<f64> = (0..m * k).map(|i| f64::from(edge[(i * 3 + 1) % edge.len()])).collect();
            let bv: Vec<f64> = (0..n * k).map(|i| f64::from(edge[(i * 5 + 2) % edge.len()])).collect();
            let mut want = vec![0.0f64; m * n];
            for i in 0..m {
                for j in 0..n {
                    let b_at = |kk| if b_t { bv[j * k + kk] } else { bv[kk * n + j] };
                    want[i * n + j] =
                        f64::from((0..k).map(|kk| (av[i * k + kk] as i32) * (b_at(kk) as i32)).sum::<i32>());
                }
            }
            let got = targets::on_device(prog, &low, &[av, bv, vec![0.0; m * n]])[2].clone().unwrap();
            assert_eq!(got, want, "live NEON sdot GEMM b_t={b_t} bit-exact");
        }
        let pl = (&auto, &simd);
        check_auto_simd_nearest(pl, ScalarDType::Int8, &[sdot]);
        check_auto_simd_gemm(pl, ScalarDType::BFloat16, (32, 32, 64), (1053, 3e-2), &[bfdot]);
        check_auto_simd_gemm(pl, ScalarDType::BFloat16, (29, 48, 64), (1050, 3e-2), &[bfdot]);
        check_auto_simd_attn(pl, ScalarDType::BFloat16, false, (1031, 4e-2), &[bfdot]);
        check_auto_simd_attn(pl, ScalarDType::BFloat16, true, (1032, 4e-2), &[bfdot, "<4 x i1>", "select <4 x i1>"]);
    });
}
