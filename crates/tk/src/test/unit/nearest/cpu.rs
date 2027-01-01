//! CPU nearest-neighbor parity tests: matrix & GEMV `nearest`/`k_nearest`,
//! reranked search, symbolic `k = 1`, `nearest_rescore` live/unaligned `d`,
//! single-lane `nearest_select` (exact & NaN-ignoring), NaN corpus rows, and
//! the Int8 GEMV depth guard.

use svod_tensor::Variable;
use test_case::test_case;

use super::super::cpu::*;
use crate::ir::Var;
use crate::kernels::nearest::{INT8_GEMV_MAX_D, RescoreSpec, nearest_rescore_for, nearest_select_for};
use crate::ops::{Nearest, Quantized, Rerank, Search, k_nearest, k_nearest_reranked, nearest, nearest as nr_op};

type Shape4 = (usize, usize, usize, usize);

fn assert_scores_close(what: &str, got: &[f32], want: &[f32], tol: f64) {
    assert_eq!(got.len(), want.len(), "{what}: element count");
    for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
        if g != w {
            let (g, w) = (f64::from(g), f64::from(w));
            assert!((g - w).abs() <= tol * w.abs().max(1.0), "{what}[{i}] = {g}, want {w}");
        }
    }
}

fn check_select_interp_and_cpu(tag: &str, scores: &[f64], n: usize, cols: usize, k: usize, first: bool) {
    let mut params = vec![scores.to_vec(), vec![0.0, 1.0]];
    if !first {
        params.extend([vec![100.0; n * k], vec![-1.0; n * k]]);
    }
    params.extend([vec![0.0; n * k], vec![0.0; n * k]]);
    let prog = nearest_select_for(&select_spec(n, cols, k, Metric::NegDot, first), true);
    let check = |what: &str, out: &[Vec<f64>]| {
        let (got_s, got_i) = (&out[out.len() - 2], &out[out.len() - 1]);
        for r in 0..n {
            let row = &scores[r * cols..(r + 1) * cols];
            let mut fin: Vec<_> = row.iter().enumerate().filter(|(_, v)| !v.is_nan()).map(|(c, &v)| (v, c)).collect();
            fin.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
            for s in 0..k {
                let (ws, wi) = fin.get(s).copied().map_or((f64::INFINITY, -1.0), |(v, i)| (v, i as f64));
                let (gs, gi) = (got_s[r * k + s], got_i[r * k + s]);
                let ok = (gs == ws || (gs - ws).abs() <= 1e-5) && gi == wi;
                assert!(ok, "{what} {tag} r={r} s={s}: ({gs},{gi})!=({ws},{wi})");
            }
        }
    };
    check("interp", &interp::run(&prog, params.clone(), &[]).unwrap());
    with_cpu_untuned(|| {
        if let Some(p) = crate::ops::planner(&DeviceSpec::cpu()) {
            let outs = targets::on_device(prog, &Lowering::new(&p.device), &params);
            check("device", &outs.into_iter().map(Option::unwrap_or_default).collect::<Vec<_>>());
        }
    });
}

fn host_ref_nearest(x: &[f32], c: &[f32], (n, m, d, k): Shape4, mt: Metric) -> (Vec<f32>, Vec<i32>) {
    let (mut scores, mut indices) = (Vec::with_capacity(n * k), Vec::with_capacity(n * k));
    let sq = |s: &[f32]| s.iter().map(|&v| f64::from(v).powi(2)).sum::<f64>();
    let c_sq: Vec<f64> = (0..m).map(|j| sq(&c[j * d..(j + 1) * d])).collect();
    for i in 0..n {
        let (xi, x_sq) = (&x[i * d..(i + 1) * d], sq(&x[i * d..(i + 1) * d]));
        let mut row: Vec<_> = (0..m)
            .map(|j| {
                let dot: f64 = xi.iter().zip(&c[j * d..(j + 1) * d]).map(|(&a, &b)| f64::from(a) * f64::from(b)).sum();
                let s = match mt {
                    Metric::NegDot => -dot,
                    Metric::ShiftedL2 => c_sq[j] - 2.0 * dot,
                    Metric::SquaredL2 => x_sq + c_sq[j] - 2.0 * dot,
                    Metric::L2 => (x_sq + c_sq[j] - 2.0 * dot).max(0.0).sqrt(),
                };
                (s as f32, j as i32)
            })
            .collect();
        row.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        for slot in 0..k {
            let (s, idx) = row.get(slot).copied().unwrap_or((f32::INFINITY, -1));
            scores.push(s);
            indices.push(idx);
        }
    }
    (scores, indices)
}

#[test_case(DType::Float32, (67, 83, 37, 1), Metric::ShiftedL2, (false, false), 1e-4; "f32 kmeans k1")]
#[test_case(DType::Float16, (50, 64, 64, 1), Metric::SquaredL2, (false, false), 2e-2; "f16 squared l2 k1")]
#[test_case(DType::BFloat16, (45, 60, 48, 8), Metric::L2, (true, true), 5e-2; "bf16 l2 floors groups k8")]
#[test_case(DType::Float32, (40, 96, 256, 16), Metric::NegDot, (false, false), 1e-4; "f32 streamed neg dot k16")]
#[test_case(DType::Float32, (36, 120, 64, 48), Metric::SquaredL2, (false, false), 1e-4; "f32 matrix select k48")]
#[test_case(DType::Int8, (48, 80, 128, 1), Metric::SquaredL2, (false, false), 1e-5; "i8 exact k1")]
#[test_case(DType::Int8, (48, 80, 128, 8), Metric::NegDot, (false, true), 1e-5; "i8 exact groups k8")]
#[test_case(DType::Float32, (1, 83, 37, 8), Metric::NegDot, (true, true), 1e-4; "f32 gemv n1 odd d m floors groups k8")]
#[test_case(DType::Float32, (2, 65, 64, 4), Metric::L2, (false, false), 1e-4; "f32 gemv n2 l2 k4")]
#[test_case(DType::Float16, (3, 128, 64, 1), Metric::SquaredL2, (false, false), 2e-2; "f16 gemv n3 k1")]
#[test_case(DType::BFloat16, (4, 47, 48, 4), Metric::ShiftedL2, (false, false), 5e-2; "bf16 gemv n4 shifted l2 k4")]
#[test_case(DType::Float32, (5, 53, 40, 4), Metric::SquaredL2, (false, false), 1e-4; "f32 gemv n5 multi panel k4")]
#[test_case(DType::Float32, (15, 41, 32, 4), Metric::NegDot, (false, false), 1e-4; "f32 gemv n15 max rows k4")]
#[test_case(DType::Float32, (1, 2, 32, 8), Metric::SquaredL2, (false, false), 1e-4; "f32 gemv k gt m padding")]
#[test_case(DType::Float32, (2, 31, 7, 4), Metric::L2, (false, false), 1e-4; "f32 gemv d lt 32 tail only")]
#[test_case(DType::Int8, (1, 95, 130, 8), Metric::SquaredL2, (false, true), 1e-5; "i8 gemv n1 exact k8")]
fn live_cpu_tk_nearest_matches_graph_reference(dtype: DType, sh: Shape4, metric: Metric, fg: (bool, bool), tol: f64) {
    let ((n, m, d, k), (wf, wg)) = (sh, fg);
    with_cpu_untuned(|| {
        let make_rows = |rows: usize, seed: u64| {
            if dtype == DType::Int8 {
                let v: Vec<i8> = det_f32(rows * d, seed, 12.0).into_iter().map(|v| v.round() as i8).collect();
                Tensor::from_slice(&v).try_reshape([rows as isize, d as isize]).unwrap()
            } else {
                rand_tensor(&[rows, d], seed, 0.5, dtype.clone())
            }
        };
        let (x, c) = (make_rows(n, 401), make_rows(m, 409));
        let floor = |len, seed| wf.then(|| Tensor::from_slice(det_f32(len, seed, 1.0)));
        let grp = |len| wg.then(|| Tensor::from_slice((0..len).map(|i| (i % 5) as i32).collect::<Vec<_>>()));
        let ((rf, cf), (rg, cg)) = ((floor(n, 419), floor(m, 421)), (grp(n), grp(m)));
        realize_lowp(&dtype, &[&x, &c]);
        let opts =
            Nearest { metric, row_floor: rf.as_ref(), col_floor: cf.as_ref(), groups: rg.as_ref().zip(cg.as_ref()) };
        let (got_s, got_i) = if k == 1 { nearest(&x, &c, opts) } else { k_nearest(&x, &c, k, opts) }.unwrap();
        assert_chosen_kernel("nearest", Some("nearest"));
        let (gs, gi) = (cpu_plan_eval(&got_s), cpu_plan_eval_i32(&got_i));
        let (ws, wi) = if (k > 8 || k > m) && !wf && !wg && dtype == DType::Float32 {
            host_ref_nearest(&x.to_vec::<f32>().unwrap(), &c.to_vec::<f32>().unwrap(), (n, m, d, k), metric)
        } else {
            let (ws, wi) = if k == 1 { nr_op::graph(&x, &c, opts) } else { nr_op::graph_k(&x, &c, k, opts) }.unwrap();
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
        let cases = [
            (Metric::SquaredL2, Search::Int8),
            (Metric::NegDot, Search::Int8),
            (Metric::NegDot, Search::Half(ScalarDType::Float16)),
            (Metric::SquaredL2, Search::Auto),
        ];
        for (metric, search) in cases {
            let opts = Nearest { metric, ..Nearest::default() };
            let rr = Rerank { margin: 24, x8: Some(&x8), c8: Some(&c8), search };
            let (gs, gi) = k_nearest_reranked(&x, &c, k, opts, rr).unwrap();
            assert_chosen_kernel("k_nearest_reranked", Some("nearest"));
            let (ws, wi) = nr_op::graph_k(&x, &c, k, opts).unwrap();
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
        let sh = [n.into(), k_var.as_sint()];
        assert_eq!((got_s.ndim().unwrap(), got_i.ndim().unwrap()), (2, 2));
        assert_eq!((got_s.shape().unwrap().as_ref(), got_i.shape().unwrap().as_ref()), (&sh[..], &sh[..]));
        Tensor::prepare_batch([&got_s, &got_i]).unwrap().execute_with_vars(&[("k_one", 1)]).unwrap();
        let (want_s, want_i) = nr_op::graph_k(&x, &c, 1, opts).unwrap();
        let (mut sb, mut ib) = (vec![0u8; n * 4], vec![0u8; n * 4]);
        got_s.buffer().unwrap().copyout(&mut sb).unwrap();
        got_i.buffer().unwrap().copyout(&mut ib).unwrap();
        let gs: Vec<f32> = sb.as_chunks::<4>().0.iter().copied().map(f32::from_le_bytes).collect();
        let gi: Vec<i32> = ib.as_chunks::<4>().0.iter().copied().map(i32::from_le_bytes).collect();
        assert_rel_close("symbolic k=1 scores", &gs, &cpu_plan_eval(&want_s), 1e-4);
        assert_eq!(gi, cpu_plan_eval_i32(&want_i));
    });
}

#[test]
fn cpu_tk_nearest_rescore_live_zero_and_unaligned_d() {
    let (n, m, d, cols, live_r) = (8, 16, 37, 4, 5);
    let live = Live { rows: Some((Var { name: "r".into(), min: 0, max: n as i64 }, 0)), k: None };
    let spec = RescoreSpec { n, m, d, cols, metric: Metric::SquaredL2, floors: Floors::default(), live };
    let prog = nearest_rescore_for(&spec, 1);
    let x: Vec<f64> = det_f32(n * d, 719, 0.5).into_iter().map(f64::from).collect();
    let c: Vec<f64> = det_f32(m * d, 727, 0.5).into_iter().map(f64::from).collect();
    let idx: Vec<f64> = (0..n * cols).map(|i| ((i * 5) % m) as f64).collect();
    let mut want = vec![0.0f64; live_r * cols];
    for r in 0..live_r {
        for s in 0..cols {
            let j = idx[r * cols + s] as usize;
            want[r * cols + s] = (0..d).map(|k| (x[r * d + k] - c[j * d + k]).powi(2)).sum();
        }
    }
    let params = vec![x, c, idx, vec![-99.0; n * cols]];
    assert!(interp::run(&prog, params.clone(), &[("r", 0)]).unwrap()[3].iter().all(|&v| v == -99.0));
    let i5 = interp::run(&prog, params.clone(), &[("r", live_r as i64)]).unwrap();
    assert_rel_close("rescore interp d=37", &i5[3][..live_r * cols], &want, 1e-4);
    with_cpu_untuned(|| {
        let low = Lowering::new(&crate::ops::planner(&DeviceSpec::cpu()).unwrap().device);
        let run = |r| targets::on_device_with(prog.clone(), &low, &params, &[("r", r)])[3].clone().unwrap();
        assert!(run(0).iter().all(|&v| v == -99.0));
        assert_rel_close("rescore device d=37", &run(live_r as i64)[..live_r * cols], &want, 1e-4);
    });
}

#[test]
fn cpu_tk_select_single_lane_matches_interp_and_cpu() {
    let cases = [(32, 1, true), (35, 8, true), (64, 16, true), (80, 32, true), (80, 48, true), (40, 8, false)];
    for (cols, k, first) in cases {
        let scores: Vec<f64> = det_f32(3 * cols, 701 + k as u64, 5.0).into_iter().map(f64::from).collect();
        check_select_interp_and_cpu(&format!("cols={cols} k={k} first={first}"), &scores, 3, cols, k, first);
    }
}

#[test_case(35, 1; "k1 argmin ignores NaN")]
#[test_case(35, 8; "k8 register topk ignores NaN")]
#[test_case(48, 16; "k16 seed_direct ignores NaN")]
#[test_case(50, 40; "k40 smem topk ignores NaN")]
fn cpu_tk_select_single_lane_ignores_nan_scores(cols: usize, k: usize) {
    let mut scores: Vec<f64> = det_f32(2 * cols, 811 + k as u64, 5.0).into_iter().map(f64::from).collect();
    for r in 0..2 {
        [0, 3, 15, 16, cols - 1].into_iter().filter(|&p| p < cols).for_each(|p| scores[r * cols + p] = f64::NAN);
    }
    check_select_interp_and_cpu(&format!("NaN cols={cols} k={k}"), &scores, 2, cols, k, true);
}

#[test]
fn live_cpu_tk_nearest_op_ignores_nan_corpus_rows() {
    with_cpu_untuned(|| {
        let (n, m, d) = (2, 33, 32);
        let (x_data, mut c_data) = (det_f32(n * d, 821, 0.5), det_f32(m * d, 823, 0.5));
        [0, 5, 16, 32].into_iter().for_each(|bad| c_data[bad * d] = f32::NAN);
        let (x, c) = (make_tensor(&x_data, &[n, d], DType::Float32), make_tensor(&c_data, &[m, d], DType::Float32));
        let (gs_t, gi_t) = nearest(&x, &c, Nearest { metric: Metric::NegDot, ..Nearest::default() }).unwrap();
        let (gs, gi) = (cpu_plan_eval(&gs_t), cpu_plan_eval_i32(&gi_t));
        for r in 0..n {
            let xi = &x_data[r * d..(r + 1) * d];
            let (ws, wi) = (0..m)
                .filter_map(|j| {
                    let cj = &c_data[j * d..(j + 1) * d];
                    let dot: f64 = xi.iter().zip(cj).map(|(&a, &b)| f64::from(a) * f64::from(b)).sum();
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
        let ones = |rows, d| Tensor::from_slice(vec![1i8; rows * d]).try_reshape([rows as isize, d as isize]).unwrap();
        for (d, want_gemv) in [(64usize, true), (INT8_GEMV_MAX_D + 1, false)] {
            let _ = nearest(&ones(1, d), &ones(128, d), opts).unwrap();
            assert_eq!(format!("{:?}", chosen()).contains("Gemv"), want_gemv, "d={d} got {:?}", chosen());
        }
    });
}
