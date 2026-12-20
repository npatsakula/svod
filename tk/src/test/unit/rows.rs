//! GEMM epilogues and row kernels: interpreter against f64 references on the
//! host, and the lowered programs against both on the device.

use proptest::prelude::*;
use svod_dtype::ScalarDType;
use test_case::test_case;

use super::device::poisoned;
use super::targets::on_device;
use super::{assert_rel_close, declared, gemm_spec};
use crate::atoms::sm86;
use crate::build::BF16;
use crate::interp::{round_to, run};
use crate::ir::*;
use crate::kernels::gemm::{Epilogue, GemmCfg, GemmSpec, Scale, gemm};
use crate::kernels::rows::{Norm, NormCfg, NormSpec, norm};
use crate::kernels::{Act, Batch};
use crate::lower::Lowering;
use crate::ops::config::gemm_cfg;
use crate::sweep::assumed;

fn gemm_nt_epilogue(m: usize, n: usize, k: usize, cfg: GemmCfg, epilogue: Epilogue) -> Program {
    gemm::<BF16>(&assumed(GemmSpec { epilogue, ..gemm_spec(m, n, k) }, cfg))
}

fn norm_rows(norm_: Norm, rows: usize, d: usize, br: usize, eps: f64, residual: bool, bias: bool) -> Program {
    let spec = NormSpec {
        norm: norm_,
        rows,
        d,
        batch: Batch::Static(1),
        live_rows: None,
        eps,
        residual,
        bias,
        cfg: NormCfg { br },
    };
    norm::<BF16>(&spec)
}

fn bf16s(n: usize, seed: &mut u64, f: impl Fn(f64) -> f64) -> Vec<f64> {
    super::rounded(ScalarDType::BFloat16, n, seed, f)
}

// ---- GEMM epilogues ---------------------------------------------------------

fn gemm_inputs(m: usize, n: usize, k: usize, epi: Epilogue) -> Vec<Vec<f64>> {
    let halves = if epi.gated { 2 } else { 1 };
    let mut seed = 17;
    let mut params = vec![bf16s(m * k, &mut seed, |x| x), bf16s(halves * n * k, &mut seed, |x| x)];
    if epi.bias {
        params.push(bf16s(halves * n, &mut seed, |x| 2.0 * x));
    }
    if epi.residual {
        params.push(bf16s(m * n, &mut seed, |x| 4.0 * x));
    }
    params.push(vec![0.0; m * n]);
    params
}

fn gemm_reference(m: usize, n: usize, k: usize, epi: Epilogue, p: &[Vec<f64>]) -> Vec<f64> {
    let (a, b) = (&p[0], &p[1]);
    let bias = epi.bias.then(|| &p[2]);
    let residual = epi.residual.then(|| &p[2 + usize::from(epi.bias)]);
    let silu = |x: f64| x / (1.0 + (-x).exp());
    let half = |i: usize, j: usize, h: usize| {
        let row = h * n + j;
        let dot: f64 = (0..k).map(|kk| a[i * k + kk] * b[row * k + kk]).sum();
        dot + bias.map_or(0.0, |v| v[row])
    };
    (0..m * n)
        .map(|e| {
            let (i, j) = (e / n, e % n);
            let x = half(i, j, 0);
            let y = match epi.act {
                Act::None => x,
                Act::Gelu => 0.5 * x * (1.0 + libm::erf(x * std::f64::consts::FRAC_1_SQRT_2)),
                Act::Silu => silu(x),
            };
            let y = if epi.gated { y * half(i, j, 1) } else { y };
            let y = y * epi.scale.map_or(1.0, |s| f64::from(s.get()));
            round_to(ScalarDType::BFloat16, y + residual.map_or(0.0, |r| r[e]))
        })
        .collect()
}

const EPILOGUES: [Epilogue; 8] = [
    Epilogue { bias: true, ..Epilogue::DEFAULT },
    Epilogue { residual: true, ..Epilogue::DEFAULT },
    Epilogue { bias: true, act: Act::Gelu, ..Epilogue::DEFAULT },
    Epilogue { bias: true, residual: true, act: Act::Silu, ..Epilogue::DEFAULT },
    Epilogue { bias: true, act: Act::Silu, gated: true, ..Epilogue::DEFAULT },
    Epilogue { residual: true, act: Act::Gelu, gated: true, ..Epilogue::DEFAULT },
    Epilogue { bias: true, residual: true, scale: Some(Scale::new(0.5)), ..Epilogue::DEFAULT },
    Epilogue { bias: true, act: Act::Silu, gated: true, scale: Some(Scale::new(-1.5)), ..Epilogue::DEFAULT },
];

/// The interpreter applies every epilogue as the f64 reference does.
#[test_case(0; "bias")]
#[test_case(1; "residual")]
#[test_case(2; "bias gelu")]
#[test_case(3; "bias silu residual")]
#[test_case(4; "bias swiglu")]
#[test_case(5; "geglu residual")]
#[test_case(6; "bias half-scaled residual")]
#[test_case(7; "bias swiglu negative scale")]
fn epilogue_interpreter_matches_the_reference(which: usize) {
    let (m, n, k, epi) = (64, 64, 64, EPILOGUES[which]);
    let prog = gemm_nt_epilogue(m, n, k, gemm_cfg([32, 32, 16], 2, [2, 2], true), epi);
    let params = gemm_inputs(m, n, k, epi);
    let want = gemm_reference(m, n, k, epi, &params);
    let out = run(&prog, params, &[]).unwrap();
    assert_rel_close("c", out.last().unwrap(), &want, 1.6e-2);
}

/// A `[1, n]` bias loaded from global memory is held as the column vector of
/// the accumulator's C layout, so the broadcast add reads it in place.
#[test]
fn bias_vector_takes_the_accumulators_column_layout() {
    let epi = Epilogue { bias: true, ..Epilogue::default() };
    let prog = gemm_nt_epilogue(128, 128, 64, gemm_cfg([128, 128, 32], 2, [2, 4], true), epi);
    let prog = super::laid(prog, &declared(sm86())).unwrap();
    let lay = &prog.layouts;
    let add = prog
        .walk()
        .find_map(|(_, s)| match s {
            Stmt::Let { dst, op: TileOp::Binary { a, b, f: BinaryOp::Add } } => Some((*dst, *a, *b)),
            _ => None,
        })
        .expect("the bias add");
    let (acc, bias) = (lay[add.1.index()].clone().unwrap(), lay[add.2.index()].clone().unwrap());
    assert_eq!(prog.value(add.2).shape, Shape::new(1, 128));
    assert_eq!(bias, acc.col_vector());
    assert_eq!(lay[add.0.index()], Some(acc));
}

/// Every epilogue on the device matches the interpreter and the f64
/// reference, on one block and on a 256³ grid of blocks.
#[test_case(64, 64, 64, [64, 64, 32], 2, 2, 2; "small")]
#[test_case(256, 256, 256, [128, 64, 32], 2, 2, 2; "256 cubed")]
fn epilogues_match_on_device(m: usize, n: usize, k: usize, tile: [usize; 3], stages: usize, wr: u32, wc: u32) {
    let Some(target) = super::device_target() else { return };
    let cfg = gemm_cfg(tile, stages, [wr, wc], true);
    for epi in EPILOGUES {
        let prog = gemm_nt_epilogue(m, n, k, cfg, epi);
        let params = gemm_inputs(m, n, k, epi);
        let want = gemm_reference(m, n, k, epi, &params);
        let interp = run(&prog, params.clone(), &[]).unwrap();
        let got = on_device(prog.clone(), &cfg.lowering(&declared(target.clone())), &poisoned(&prog, &params));
        let (got, interp) = (got.last().unwrap().as_ref().expect("c"), interp.last().unwrap());
        let d_interp = assert_rel_close("c vs interpreter", got, interp, 1.6e-2);
        let d_ref = assert_rel_close("c vs reference", got, &want, 1.6e-2);
        eprintln!("{m}x{n}x{k} {epi:?}: max abs diff {d_interp:.3e} (interpreter), {d_ref:.3e} (f64)");
    }
}

// ---- row kernels -------------------------------------------------------------

fn norm_inputs(norm: Norm, rows: usize, d: usize, residual: bool, bias: bool, seed: u64) -> Vec<Vec<f64>> {
    let mut seed = seed;
    // An offset per element keeps the mean away from zero, so centering matters.
    let mut params = vec![bf16s(rows * d, &mut seed, |x| 2.0 * x + 1.5)];
    if residual {
        params.push(bf16s(rows * d, &mut seed, |x| x));
    }
    params.push(bf16s(d, &mut seed, |x| 1.0 + 0.5 * x));
    if norm == Norm::Layer && bias {
        params.push(bf16s(d, &mut seed, |x| 0.5 * x));
    }
    params.push(vec![0.0; rows * d]);
    if residual {
        params.push(vec![0.0; rows * d]);
    }
    params
}

/// `(out, sum)` in f64 from the bf16 inputs; the sum is rounded to bf16
/// before it is normalized, as the kernel stores and reads it.
fn norm_reference(
    norm: Norm,
    rows: usize,
    d: usize,
    eps: f64,
    residual: bool,
    bias: bool,
    p: &[Vec<f64>],
) -> (Vec<f64>, Vec<f64>) {
    let at = |i| &p[i];
    let x = at(0);
    let r = residual.then(|| at(1));
    let w = at(1 + usize::from(residual));
    let b = (norm == Norm::Layer && bias).then(|| at(2 + usize::from(residual)));
    let sum: Vec<f64> =
        (0..rows * d).map(|e| round_to(ScalarDType::BFloat16, x[e] + r.map_or(0.0, |r| r[e]))).collect();
    let mut out = vec![0.0; rows * d];
    for i in 0..rows {
        let row = &sum[i * d..(i + 1) * d];
        let mean = if norm == Norm::Layer { row.iter().sum::<f64>() / d as f64 } else { 0.0 };
        let var = row.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / d as f64;
        let inv = 1.0 / (var + eps).sqrt();
        for c in 0..d {
            let y = (row[c] - mean) * inv * w[c] + b.map_or(0.0, |b| b[c]);
            out[i * d + c] = round_to(ScalarDType::BFloat16, y);
        }
    }
    (out, sum)
}

/// Indices of `out` and `sum` among the parameters.
fn norm_outputs(norm: Norm, residual: bool, bias: bool) -> (usize, usize) {
    let out = 2 + usize::from(residual) + usize::from(norm == Norm::Layer && bias);
    (out, out + 1)
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(24))]
    /// Any row count, including a partial last block, normalizes every row
    /// and leaves nothing past the end touched.
    #[test]
    fn norm_interpreter_matches_the_reference(
        rows in 1usize..20,
        layer in any::<bool>(),
        residual in any::<bool>(),
        bias in any::<bool>(),
        seed in any::<u64>(),
    ) {
        let (norm, d, eps) = (if layer { Norm::Layer } else { Norm::Rms }, 256, 1e-5);
        let prog = norm_rows(norm, rows, d, 4, eps, residual, bias);
        let params = norm_inputs(norm, rows, d, residual, bias, seed);
        let (want, want_sum) = norm_reference(norm, rows, d, eps, residual, bias, &params);
        let out = run(&prog, params, &[]).unwrap();
        let (o, s) = norm_outputs(norm, residual, bias);
        assert_rel_close("out", &out[o], &want, 1e-2);
        if residual {
            assert_rel_close("sum", &out[s], &want_sum, 0.0);
        }
    }
}

/// LayerNorm and RMSNorm on the device match the interpreter and the f64
/// reference, with and without the fused residual, on a partial last block.
#[test_case(Norm::Layer, 512, false, true, 4; "layer 512")]
#[test_case(Norm::Layer, 512, false, false, 4; "layer 512 without a bias")]
#[test_case(Norm::Layer, 1024, true, true, 4; "layer 1024 residual")]
#[test_case(Norm::Rms, 512, true, false, 4; "rms 512 residual")]
#[test_case(Norm::Rms, 1024, false, false, 4; "rms 1024")]
#[test_case(Norm::Layer, 512, true, true, 8; "layer 512 residual, 8 rows a block")]
#[test_case(Norm::Rms, 2048, false, false, 16; "rms 2048, 16 rows a block")]
#[test_case(Norm::Layer, 768, false, false, 4; "layer 768 without a bias, three spans a row")]
fn norms_match_on_device(norm: Norm, d: usize, residual: bool, bias: bool, br: usize) {
    let Some(target) = super::device_target() else { return };
    let (rows, eps) = (37, 1e-5);
    let prog = norm_rows(norm, rows, d, br, eps, residual, bias);
    let params = norm_inputs(norm, rows, d, residual, bias, 5);
    let (want, want_sum) = norm_reference(norm, rows, d, eps, residual, bias, &params);
    let interp = run(&prog, params.clone(), &[]).unwrap();
    let got = on_device(prog.clone(), &Lowering::new(&declared(target)), &poisoned(&prog, &params));
    let (o, s) = norm_outputs(norm, residual, bias);
    let out = |i: usize| got[i].as_ref().expect("an output");
    let d_interp = assert_rel_close("out vs interpreter", out(o), &interp[o], 1e-2);
    let d_ref = assert_rel_close("out vs reference", out(o), &want, 1e-2);
    if residual {
        assert_rel_close("sum", out(s), &want_sum, 0.0);
    }
    eprintln!("{norm:?} d={d} residual={residual}: max abs diff {d_interp:.3e} (interpreter), {d_ref:.3e} (f64)");
}

/// A block's warps split its rows, one each: what a lane runs (its
/// reductions' shuffles here) is the same whatever the rows per block.
#[test]
fn a_lane_norms_one_row_whatever_the_block() {
    let shuffles = |br: usize| {
        let prog = norm_rows(Norm::Rms, 8192, 1024, br, 1e-5, false, false);
        super::targets::render(prog, &Lowering::new(&declared(sm86()))).matches("shfl").count()
    };
    let four = shuffles(4);
    assert!(four > 0);
    assert_eq!([shuffles(8), shuffles(16)], [four, four]);
}

/// GEMM and norm kernels with a live non-leading row variable (`live_m` /
/// `live_rows`), both under a static multi-batch and a `Batch::Var`, match the
/// static per-batch reference and never write past `live_m` / `live_rows` or
/// `live_b`, and lower cleanly across CUDA and AMD targets.
#[test]
fn live_sequence_rows_match_reference_in_gemm_and_norm() {
    use crate::ir::Var;
    use crate::kernels::gemm::Rope;

    let (b_cap, b_live, m_cap, m_live, n, k) = (3usize, 2usize, 64usize, 20usize, 128usize, 64usize);
    let l_var = Var { name: "l".into(), min: 1, max: m_cap as i64 };
    let cfg = gemm_cfg([32, 64, 32], 2, [2, 1], false);
    assert!(cfg.turns(64));

    for (batch, live_b, vars) in [
        (Batch::Static(b_cap), b_cap, vec![("l", m_live as i64)]),
        (Batch::var("b", 1, b_cap as i64), b_live, vec![("b", b_live as i64), ("l", m_live as i64)]),
    ] {
        let rope = Rope { heads: 1, head_dim: 64, seq: m_cap, per_batch: false, norm: None };
        let epilogue = Epilogue { rope: Some(rope), ..Epilogue::DEFAULT };
        let spec = assumed(
            GemmSpec {
                m: m_cap,
                n,
                k,
                batch: batch.clone(),
                live_m: Some(l_var.clone().into()),
                flat: None,
                epilogue,
                windows: Default::default(),
            },
            cfg,
        );
        let prog = gemm::<BF16>(&spec);
        for target in [
            sm86(),
            crate::sweep::hopper(),
            crate::sweep::amd(svod_dtype::AmdArch::Gfx942, 304),
            crate::sweep::amd(svod_dtype::AmdArch::Gfx1201, 64),
        ] {
            if cfg.fits(&target) {
                let _ = super::targets::render(prog.clone(), &cfg.lowering(&declared(target)));
            }
        }
        let mut seed = 17u64;
        let a = bf16s(b_cap * m_cap * k, &mut seed, |x| x);
        let b = bf16s(n * k, &mut seed, |x| 0.5 * x);
        let cos = bf16s(m_cap * 32, &mut seed, |x| x.cos());
        let sin = bf16s(m_cap * 32, &mut seed, |x| x.sin());
        let c = vec![0.0; b_cap * m_cap * n];
        let got = run(&prog, vec![a.clone(), b.clone(), cos.clone(), sin.clone(), c], &vars).unwrap().pop().unwrap();

        let ref_epilogue = Epilogue { rope: Some(Rope { seq: m_live, ..rope }), ..Epilogue::DEFAULT };
        let ref_spec = assumed(
            GemmSpec {
                m: m_live,
                n,
                k,
                batch: Batch::Static(1),
                live_m: None,
                flat: None,
                epilogue: ref_epilogue,
                windows: Default::default(),
            },
            cfg,
        );
        let ref_prog = gemm::<BF16>(&ref_spec);
        for bb in 0..live_b {
            let a_row = a[bb * m_cap * k..bb * m_cap * k + m_live * k].to_vec();
            let want = run(
                &ref_prog,
                vec![a_row, b.clone(), cos[..m_live * 32].to_vec(), sin[..m_live * 32].to_vec(), vec![0.0; m_live * n]],
                &[],
            )
            .unwrap()
            .pop()
            .unwrap();
            let got_slice = &got[bb * m_cap * n..bb * m_cap * n + m_live * n];
            assert_rel_close("gemm live_m", got_slice, &want, 1e-2);
            assert!(got[bb * m_cap * n + m_live * n..(bb + 1) * m_cap * n].iter().all(|&x| x == 0.0));
        }
        assert!(got[live_b * m_cap * n..].iter().all(|&x| x == 0.0));
    }

    let d = 256usize;
    let norm_spec = NormSpec {
        norm: Norm::Layer,
        rows: m_cap,
        d,
        batch: Batch::var("b", 1, b_cap as i64),
        live_rows: Some(l_var.into()),
        eps: 1e-5,
        residual: true,
        bias: true,
        cfg: NormCfg { br: 4 },
    };
    let nprog = norm::<BF16>(&norm_spec);
    for target in [
        sm86(),
        crate::sweep::hopper(),
        crate::sweep::amd(svod_dtype::AmdArch::Gfx942, 304),
        crate::sweep::amd(svod_dtype::AmdArch::Gfx1201, 64),
    ] {
        let _ = super::targets::render(nprog.clone(), &Lowering::new(&declared(target)));
    }
    let mut seed = 23u64;
    let x = bf16s(b_cap * m_cap * d, &mut seed, |v| 2.0 * v);
    let res = bf16s(b_cap * m_cap * d, &mut seed, |v| v);
    let w = bf16s(d, &mut seed, |v| 0.5 + v);
    let bias = bf16s(d, &mut seed, |v| v);
    let out = vec![0.0; b_cap * m_cap * d];
    let sum = vec![0.0; b_cap * m_cap * d];
    let got =
        run(&nprog, vec![x.clone(), res.clone(), w.clone(), bias.clone(), out, sum], &[("b", 2), ("l", 20)]).unwrap();
    for bb in 0..2 {
        let x_b = x[bb * m_cap * d..bb * m_cap * d + m_live * d].to_vec();
        let r_b = res[bb * m_cap * d..bb * m_cap * d + m_live * d].to_vec();
        let (want_out, want_sum) =
            norm_reference(Norm::Layer, m_live, d, 1e-5, true, true, &[x_b, r_b, w.clone(), bias.clone()]);
        assert_rel_close("norm live_rows out", &got[4][bb * m_cap * d..bb * m_cap * d + m_live * d], &want_out, 1e-2);
        assert_rel_close("norm live_rows sum", &got[5][bb * m_cap * d..bb * m_cap * d + m_live * d], &want_sum, 0.0);
        assert!(got[4][bb * m_cap * d + m_live * d..(bb + 1) * m_cap * d].iter().all(|&v| v == 0.0));
    }
    assert!(got[4][2 * m_cap * d..].iter().all(|&v| v == 0.0));
}

#[test]
fn per_batch_rope_live_rows_match_reference_in_gemm() {
    use crate::kernels::gemm::Rope;

    let plain = Rope { heads: 1, head_dim: 64, seq: 64, per_batch: false, norm: None };
    assert_eq!(format!("{plain:?}"), "Rope { heads: 1, head_dim: 64, seq: 64 }");
    let pb = Rope { per_batch: true, ..plain };
    assert_eq!(format!("{pb:?}"), "Rope { heads: 1, head_dim: 64, seq: 64, per_batch: true }");

    let (b_cap, b_live, m_cap, m_live, n, k, head_dim, heads) =
        (3usize, 2usize, 64usize, 20usize, 128usize, 64usize, 64usize, 1usize);
    let half = head_dim / 2;
    let l_var = Var { name: "l".into(), min: 1, max: m_cap as i64 };
    let cfg = gemm_cfg([32, 64, 32], 2, [2, 1], false);
    assert!(cfg.turns(head_dim));

    for norm in [None, Some(Scale::new(1e-6))] {
        for (batch, live_b, vars) in [
            (Batch::Static(b_cap), b_cap, vec![("l", m_live as i64)]),
            (Batch::var("b", 1, b_cap as i64), b_live, vec![("b", b_live as i64), ("l", m_live as i64)]),
        ] {
            let rope = Rope { heads, head_dim, seq: m_cap, per_batch: true, norm };
            let epilogue = Epilogue { rope: Some(rope), ..Epilogue::DEFAULT };
            let spec = assumed(
                GemmSpec {
                    m: m_cap,
                    n,
                    k,
                    batch: batch.clone(),
                    live_m: Some(l_var.clone().into()),
                    flat: None,
                    epilogue,
                    windows: Default::default(),
                },
                cfg,
            );
            let prog = gemm::<BF16>(&spec);
            for target in [
                sm86(),
                crate::sweep::hopper(),
                crate::sweep::amd(svod_dtype::AmdArch::Gfx942, 304),
                crate::sweep::amd(svod_dtype::AmdArch::Gfx1201, 64),
            ] {
                if cfg.fits(&target) {
                    let _ = super::targets::render(prog.clone(), &cfg.lowering(&declared(target)));
                }
            }
            let mut seed = if norm.is_some() { 53u64 } else { 31u64 };
            let a = bf16s(b_cap * m_cap * k, &mut seed, |x| x);
            let b = bf16s(n * k, &mut seed, |x| 0.5 * x);
            let cos = bf16s(b_cap * m_cap * half, &mut seed, |x| x.cos());
            let sin = bf16s(b_cap * m_cap * half, &mut seed, |x| x.sin());
            let w = norm.map(|_| bf16s(heads * head_dim, &mut seed, |x| 0.5 + 0.25 * x));
            let c = vec![0.0; b_cap * m_cap * n];
            let mut ins = vec![a.clone(), b.clone(), cos.clone(), sin.clone()];
            if let Some(ref w) = w {
                ins.push(w.clone());
            }
            ins.push(c);
            let got = run(&prog, ins, &vars).unwrap().pop().unwrap();

            let ref_epilogue =
                Epilogue { rope: Some(Rope { seq: m_live, per_batch: false, ..rope }), ..Epilogue::DEFAULT };
            let ref_spec = assumed(
                GemmSpec {
                    m: m_live,
                    n,
                    k,
                    batch: Batch::Static(1),
                    live_m: None,
                    flat: None,
                    epilogue: ref_epilogue,
                    windows: Default::default(),
                },
                cfg,
            );
            let ref_prog = gemm::<BF16>(&ref_spec);
            for bb in 0..live_b {
                let a_row = a[bb * m_cap * k..bb * m_cap * k + m_live * k].to_vec();
                let c_row = cos[bb * m_cap * half..bb * m_cap * half + m_live * half].to_vec();
                let s_row = sin[bb * m_cap * half..bb * m_cap * half + m_live * half].to_vec();
                let mut ref_ins = vec![a_row, b.clone(), c_row, s_row];
                if let Some(ref w) = w {
                    ref_ins.push(w.clone());
                }
                ref_ins.push(vec![0.0; m_live * n]);
                let want = run(&ref_prog, ref_ins, &[]).unwrap().pop().unwrap();
                let got_slice = &got[bb * m_cap * n..bb * m_cap * n + m_live * n];
                assert_rel_close("gemm per_batch rope live_m", got_slice, &want, 1e-2);
                assert!(got[bb * m_cap * n + m_live * n..(bb + 1) * m_cap * n].iter().all(|&x| x == 0.0));
            }
            assert!(got[live_b * m_cap * n..].iter().all(|&x| x == 0.0));
        }
    }
}

/// A GEMM whose rows are flattened across the batches ([`FlatRows`]): under a
/// bound batch of static rows, a bound sequence length (scaled by the static
/// rows a sequence row spans) under static or bound batches, and a rank-2
/// operand's bound rows, with a bias, an activation and a residual, and with
/// a per-batch or a shared turn, every batch's live rows match the static
/// reference, no padding row and no batch past the live count is written, and
/// the programs lower on every target.
#[test]
fn flattened_rows_match_reference_in_gemm() {
    use crate::kernels::gemm::Rope;
    use crate::kernels::{Act, FlatRows, LiveDim, PerBatch};

    let (b_cap, b_live, l_cap, l_live, inner, n, k, head_dim) =
        (3usize, 2usize, 64usize, 20usize, 2usize, 128usize, 64usize, 64usize);
    let half = head_dim / 2;
    let cap = l_cap * inner;
    let b_var = Var { name: "b".into(), min: 1, max: b_cap as i64 };
    let l_var = Var { name: "l".into(), min: 1, max: l_cap as i64 };
    let scaled = LiveDim::scaled(l_var.clone(), std::num::NonZeroUsize::new(inner).unwrap());
    let cfg = gemm_cfg([32, 64, 32], 2, [2, 1], false);
    assert!(cfg.turns(head_dim));
    let twice = LiveDim::scaled(b_var.clone(), std::num::NonZeroUsize::new(2).unwrap());
    // Every case: its partition, the variables it binds, the batches live.
    let cases = [
        (
            "a bound batch of static rows",
            FlatRows {
                batch: PerBatch::Dim(b_var.clone().into()),
                per_batch: PerBatch::Static(cap),
                cap_per_batch: cap,
            },
            vec![("b", b_live as i64)],
            b_live,
        ),
        (
            "a static batch under a bound length",
            FlatRows { batch: PerBatch::Static(b_cap), per_batch: PerBatch::Dim(scaled.clone()), cap_per_batch: cap },
            vec![("l", l_live as i64)],
            b_cap,
        ),
        (
            "a bound batch under a bound length",
            FlatRows {
                batch: PerBatch::Dim(b_var.clone().into()),
                per_batch: PerBatch::Dim(scaled),
                cap_per_batch: cap,
            },
            vec![("b", b_live as i64), ("l", l_live as i64)],
            b_live,
        ),
        (
            "a bound batch and length, a row a token",
            FlatRows {
                batch: PerBatch::Dim(b_var.clone().into()),
                per_batch: PerBatch::Dim(LiveDim::unit(l_var.clone())),
                cap_per_batch: l_cap,
            },
            vec![("b", b_live as i64), ("l", l_live as i64)],
            b_live,
        ),
        (
            "a rank-2 operand's bound rows",
            FlatRows {
                batch: PerBatch::Static(1),
                per_batch: PerBatch::Dim(LiveDim::unit(l_var.clone())),
                cap_per_batch: l_cap,
            },
            vec![("l", l_live as i64)],
            1,
        ),
        (
            "a scaled bound batch, two a variable",
            FlatRows {
                batch: PerBatch::Dim(twice),
                per_batch: PerBatch::Dim(LiveDim::unit(l_var.clone())),
                cap_per_batch: l_cap,
            },
            vec![("b", 1), ("l", l_live as i64)],
            2,
        ),
    ];
    for (what, flat, vars, live_b) in cases {
        // The live rows a batch holds: every one, or `l_live` of a sequence row's span.
        let rows = match &flat.per_batch {
            PerBatch::Static(_) => flat.cap_per_batch,
            PerBatch::Dim(ld) => l_live * ld.scale.get(),
        };
        let (cap, m) = (flat.cap_per_batch, flat.batch.capacity() * flat.cap_per_batch);
        let epilogues = [
            ("bias, silu and residual", Epilogue { bias: true, act: Act::Silu, residual: true, ..Epilogue::DEFAULT }),
            (
                "a per-batch turn",
                Epilogue {
                    rope: Some(Rope { heads: 1, head_dim, seq: cap, per_batch: true, norm: None }),
                    ..Epilogue::DEFAULT
                },
            ),
            (
                "a shared turn",
                Epilogue {
                    rope: Some(Rope { heads: 1, head_dim, seq: cap, per_batch: false, norm: None }),
                    ..Epilogue::DEFAULT
                },
            ),
        ];
        for (how, epilogue) in epilogues {
            let spec = assumed(
                GemmSpec {
                    m,
                    n,
                    k,
                    batch: Batch::Static(1),
                    live_m: None,
                    flat: Some(flat.clone()),
                    epilogue,
                    windows: Default::default(),
                },
                cfg,
            );
            let prog = gemm::<BF16>(&spec);
            for target in [
                sm86(),
                crate::sweep::hopper(),
                crate::sweep::amd(svod_dtype::AmdArch::Gfx942, 304),
                crate::sweep::amd(svod_dtype::AmdArch::Gfx1201, 64),
            ] {
                if cfg.fits(&target) {
                    let _ = super::targets::render(prog.clone(), &cfg.lowering(&declared(target)));
                }
            }
            let mut seed = 71u64;
            let a = bf16s(m * k, &mut seed, |x| x);
            let b = bf16s(n * k, &mut seed, |x| 0.5 * x);
            let bias = bf16s(n, &mut seed, |x| x);
            let residual = bf16s(m * n, &mut seed, |x| x);
            let turned = epilogue.rope.is_some_and(|r| r.per_batch);
            let table_rows = if turned { m } else { cap };
            let cos = bf16s(table_rows * half, &mut seed, |x| x.cos());
            let sin = bf16s(table_rows * half, &mut seed, |x| x.sin());
            let mut ins = vec![a.clone(), b.clone()];
            if epilogue.bias {
                ins.push(bias.clone());
            }
            if epilogue.residual {
                ins.push(residual.clone());
            }
            if epilogue.rope.is_some() {
                ins.extend([cos.clone(), sin.clone()]);
            }
            ins.push(vec![0.0; m * n]);
            let got = run(&prog, ins, &vars).unwrap().pop().unwrap();

            // The batch's live rows alone, the turn's tables at a position a row.
            let ref_epilogue = Epilogue {
                rope: epilogue.rope.map(|r| Rope { seq: rows.min(r.seq), per_batch: false, ..r }),
                ..epilogue
            };
            let ref_spec = assumed(
                GemmSpec {
                    m: rows,
                    n,
                    k,
                    batch: Batch::Static(1),
                    live_m: None,
                    flat: None,
                    epilogue: ref_epilogue,
                    windows: Default::default(),
                },
                cfg,
            );
            let ref_prog = gemm::<BF16>(&ref_spec);
            for bb in 0..live_b {
                let rows_of = |v: &[f64], w: usize| v[bb * cap * w..bb * cap * w + rows * w].to_vec();
                let mut ref_ins = vec![rows_of(&a, k), b.clone()];
                if epilogue.bias {
                    ref_ins.push(bias.clone());
                }
                if epilogue.residual {
                    ref_ins.push(rows_of(&residual, n));
                }
                if epilogue.rope.is_some() {
                    let table = |v: &[f64]| if turned { rows_of(v, half) } else { v[..rows * half].to_vec() };
                    ref_ins.extend([table(&cos), table(&sin)]);
                }
                ref_ins.push(vec![0.0; rows * n]);
                let want = run(&ref_prog, ref_ins, &[]).unwrap().pop().unwrap();
                let got_rows = &got[bb * cap * n..bb * cap * n + rows * n];
                assert_rel_close(&format!("{what}, {how}, batch {bb}"), got_rows, &want, 1e-2);
                let padding = &got[bb * cap * n + rows * n..(bb + 1) * cap * n];
                assert!(padding.iter().all(|&x| x == 0.0), "{what}, {how}: batch {bb}'s padding rows are stored");
            }
            let rest = &got[live_b * cap * n..];
            assert!(rest.iter().all(|&x| x == 0.0), "{what}, {how}: the batches past the live count are stored");
        }
    }
}

/// A flattened launch of no live rows: a batch bound to zero, or a length
/// bound to zero (which leaves the rows nothing to divide by), stores
/// nothing, every row of the output left as it was, and lowers on every
/// target.
#[test]
fn flattened_rows_of_no_live_rows_store_nothing() {
    use crate::kernels::{FlatRows, PerBatch};

    let (b_cap, l_cap, n, k) = (3usize, 64usize, 64usize, 64usize);
    let b_var = Var { name: "b".into(), min: 0, max: b_cap as i64 };
    let l_var = Var { name: "l".into(), min: 0, max: l_cap as i64 };
    let cfg = gemm_cfg([32, 64, 32], 2, [2, 1], false);
    let cases = [
        (
            FlatRows { batch: PerBatch::Dim(b_var.into()), per_batch: PerBatch::Static(l_cap), cap_per_batch: l_cap },
            vec![("b", 0)],
        ),
        (
            FlatRows { batch: PerBatch::Static(b_cap), per_batch: PerBatch::Dim(l_var.into()), cap_per_batch: l_cap },
            vec![("l", 0)],
        ),
    ];
    for (flat, vars) in cases {
        let spec = assumed(
            GemmSpec {
                m: b_cap * l_cap,
                n,
                k,
                batch: Batch::Static(1),
                live_m: None,
                flat: Some(flat),
                epilogue: Epilogue::DEFAULT,
                windows: Default::default(),
            },
            cfg,
        );
        let prog = gemm::<BF16>(&spec);
        for target in [
            sm86(),
            crate::sweep::hopper(),
            crate::sweep::amd(svod_dtype::AmdArch::Gfx942, 304),
            crate::sweep::amd(svod_dtype::AmdArch::Gfx1201, 64),
        ] {
            if cfg.fits(&target) {
                let _ = super::targets::render(prog.clone(), &cfg.lowering(&declared(target)));
            }
        }
        let mut seed = 97u64;
        let a = bf16s(b_cap * l_cap * k, &mut seed, |x| x);
        let b = bf16s(n * k, &mut seed, |x| 0.5 * x);
        let got = run(&prog, vec![a, b, vec![0.0; b_cap * l_cap * n]], &vars).unwrap().pop().unwrap();
        assert!(got.iter().all(|&x| x == 0.0), "a row of no live rows was stored");
    }
}
