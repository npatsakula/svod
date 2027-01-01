//! Unit, lowering, interpreter, and live `ExecutionPlan` parity tests for
//! CPU capability registration and TK-DSL contraction lowering.

mod isa_asm;
mod ops_parity;
mod packed_simd;
mod tuner_soundness;

pub(super) use svod_device::cpu_profile::{CpuArchKind, CpuIsa, CpuMatrixIsa, CpuNodeProfile};
pub(super) use svod_dtype::{DType, DeviceSpec, ScalarDType};
pub(super) use svod_ir::{Op, ops as ir_ops};
pub(super) use svod_tensor::Tensor;

pub(super) use super::{Scratch, assert_abs_close, assert_rel_close, gemm_spec, rounded, targets, traced};
pub(super) use crate::atoms::{Core, Device, Target, TargetArch};
pub(super) use crate::build::{I8, I32, Kernel};
pub(super) use crate::interp;
pub(super) use crate::ir::{Program, Shape};
pub(super) use crate::kernels::attention::{AttnMask, AttnSpec};
pub(super) use crate::kernels::gemm::{Epilogue, GemmSpec};
pub(super) use crate::kernels::nearest::{
    Floors, Live, Metric, NearestSpec, SelectCfg, SelectSpec, nearest_select_for,
};
pub(super) use crate::kernels::{Admits, Admitted};
pub(super) use crate::lower::Lowering;
pub(super) use crate::ops::config::Planner;
pub(super) use crate::ops::{Chosen, chosen};
pub(super) use crate::probe::cpu_costs;

pub(super) fn synthetic_profile(arch: CpuArchKind, simd_b: usize, regs: usize, cores: usize) -> CpuNodeProfile {
    let p_cores: Vec<u32> = (0..cores as u32).collect();
    CpuNodeProfile {
        clusters: vec![p_cores.clone()],
        p_cores,
        l2_bytes: 4 << 20,
        l2_shared_by: cores.max(1),
        l3_bytes: 32 << 20,
        isa: CpuIsa {
            arch,
            simd_bytes: simd_b,
            simd_regs: regs,
            native_f16: true,
            native_bf16: true,
            dotprod_i8: true,
            ..CpuNodeProfile::synthetic_default().isa
        },
        ..CpuNodeProfile::synthetic_default()
    }
}

pub(super) fn matrix_profile(arch: CpuArchKind, simd_b: usize, cores: usize, matrix: CpuMatrixIsa) -> CpuNodeProfile {
    let mut p = synthetic_profile(arch, simd_b, 32, cores);
    p.l1d_bytes = 128 << 10;
    p.isa.matrix = matrix;
    p
}

pub(super) fn sme2_profile() -> CpuNodeProfile {
    let m = CpuMatrixIsa::ArmSme {
        sme2: true,
        svl_bytes: 64,
        f32f32: true,
        f16f32: true,
        b16f32: true,
        f16f16: false,
        b16b16: false,
        i8i32: true,
        f64f64: true,
    };
    matrix_profile(CpuArchKind::AArch64, 16, 10, m)
}

pub(super) fn apple_amx_profile() -> CpuNodeProfile {
    matrix_profile(CpuArchKind::AArch64, 16, 8, CpuMatrixIsa::AppleAmx { version: 2 })
}

pub(super) fn intel_amx_profile() -> CpuNodeProfile {
    matrix_profile(CpuArchKind::X86_64, 64, 16, CpuMatrixIsa::IntelAmx { bf16: true, fp16: true, int8: true })
}

pub(super) fn cpu_planner(profile: &CpuNodeProfile) -> Planner {
    let target = Target::for_cpu(profile);
    let TargetArch::Cpu(info) = target.arch else { unreachable!() };
    Planner::new(Device { target, costs: cpu_costs(info).costs }).expect("cpu planner")
}

pub(super) fn probe_host_auto_and_simd() -> Option<(CpuNodeProfile, Planner, Planner)> {
    let profile = CpuNodeProfile::probe(0).ok()?;
    let auto = cpu_planner(&profile);
    let mut simd = profile.clone();
    simd.isa.matrix = CpuMatrixIsa::None;
    Some((profile, auto, cpu_planner(&simd)))
}

pub(super) fn with_cpu<R>(tune: bool, f: impl FnOnce() -> R) -> R {
    svod_cpu::register();
    svod_dtype::default_device::with_default_device(DeviceSpec::cpu(), || crate::tune::scoped(tune, f))
}

pub(super) fn with_cpu_untuned<R>(f: impl FnOnce() -> R) -> R {
    with_cpu(false, f)
}

pub(super) fn det_f32(len: usize, mut seed: u64, scale: f32) -> Vec<f32> {
    (0..len).map(|_| super::lcg(&mut seed) as f32 * scale).collect()
}

pub(super) fn make_tensor(data: &[f32], shape: &[usize], dtype: DType) -> Tensor {
    let t = Tensor::from_slice(data).try_reshape(shape).unwrap();
    if dtype == DType::Float32 { t } else { t.cast(dtype) }
}

pub(super) fn rand_tensor(shape: &[usize], seed: u64, scale: f32, dtype: DType) -> Tensor {
    make_tensor(&det_f32(shape.iter().product(), seed, scale), shape, dtype)
}

pub(super) fn realize_lowp(dtype: &DType, tensors: &[&Tensor]) {
    if *dtype != DType::Float32 && *dtype != DType::Int8 {
        for t in tensors {
            t.prepare().unwrap().execute().unwrap();
        }
    }
}

pub(super) fn cpu_plan_eval(t: &Tensor) -> Vec<f32> {
    let f32_t = if t.dtype() == DType::Float32 { t.clone() } else { t.cast(DType::Float32) };
    f32_t.prepare().unwrap().execute().unwrap();
    f32_t.to_vec::<f32>().unwrap()
}

pub(super) fn cpu_plan_eval_i32(t: &Tensor) -> Vec<i32> {
    t.prepare().unwrap().execute().unwrap();
    t.to_vec::<i32>().unwrap()
}

pub(super) fn assert_tensor_close(what: &str, got: &Tensor, want: &Tensor, tol: f64) {
    assert_rel_close(what, &cpu_plan_eval(got), &cpu_plan_eval(want), tol);
}

pub(super) fn assert_chosen_kernel(op_name: &str, fam: Option<&str>) {
    let got = chosen();
    let ok = matches!(got.as_ref(), Some(Chosen::Kernel { op, family, .. }) if *op == op_name && fam.is_none_or(|f| *family == f));
    assert!(ok, "expected TK kernel ({op_name}, {fam:?}), got {got:?}");
}

pub(super) fn assert_contains_all(haystack: &str, needles: &[&str], ctx: &str) {
    for &n in needles {
        assert!(haystack.contains(n), "{ctx}: missing `{n}`");
    }
}

pub(super) fn assert_scores_close(what: &str, got: &[f32], want: &[f32], tol: f64) {
    assert_eq!(got.len(), want.len(), "{what}: element count");
    for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
        if g != w {
            let (g, w) = (f64::from(g), f64::from(w));
            assert!((g - w).abs() <= tol * w.abs().max(1.0), "{what}[{i}] = {g}, want {w}");
        }
    }
}

/// Compile `ir` with clang (`mode`: `"-c"` or `"-S"`) at `opt`.
pub(super) fn clang_check(triple: &str, mode: &str, opt: &str, ir: &str, name: &str) -> Option<String> {
    let Ok(tc) = svod_runtime::clang::ClangToolchain::discover(None) else { return None };
    let target_flag = format!("--target={triple}");
    let args: Vec<String> = ["-x", "ir", mode, opt, &target_flag, "-", "-o", "-"].map(str::to_string).into();
    match tc.compile_ir(&args, ir, name) {
        Ok(bytes) => {
            assert!(!bytes.is_empty(), "{name}: empty clang ({mode}) output for {triple}");
            Some(if mode == "-S" { String::from_utf8_lossy(&bytes).into_owned() } else { String::new() })
        }
        Err(err) => {
            let msg = err.to_string();
            if msg.contains("unable to create target") || msg.contains("no available targets are compatible") {
                eprintln!("skipped {name} ({triple}): clang lacks target backend");
                None
            } else {
                panic!("{name} ({triple}) IR failed to compile ({mode}):\n{msg}");
            }
        }
    }
}

/// Extract the assembly basic block containing `mnemonic` for zero-spill checks.
pub(super) fn extract_loop_block<'a>(asm: &'a str, mnemonic: &str) -> &'a str {
    let is_label = |l: &str| {
        let t = l.trim();
        t.starts_with("# %bb.")
            || t.starts_with("// %bb.")
            || t.split('#').next().unwrap_or("").split("//").next().unwrap_or("").trim().ends_with(':')
    };
    let pos = asm.find(mnemonic).unwrap_or_else(|| panic!("missing {mnemonic} in asm"));
    let start = asm[..pos].rfind('\n').map_or(0, |i| i + 1);
    let b_start = asm[..start]
        .rmatch_indices('\n')
        .find_map(|(i, _)| is_label(asm[i + 1..].lines().next().unwrap_or("")).then_some(i + 1))
        .unwrap_or(0);
    let after = &asm[pos..];
    let b_end = after
        .match_indices('\n')
        .find_map(|(i, _)| is_label(after[i + 1..].lines().next().unwrap_or("")).then_some(pos + i))
        .unwrap_or(asm.len());
    &asm[b_start..b_end]
}

pub(super) fn attn_spec(t: usize, tk: usize, heads: usize, kv_heads: usize, d: usize, mask: AttnMask) -> AttnSpec {
    AttnSpec {
        batch: crate::kernels::Batch::Static(1),
        t,
        tk,
        live_t: None,
        live_tk: None,
        heads,
        kv_heads,
        d,
        mask,
        cache: None,
        packed: false,
        scale: 1.0 / (d as f32).sqrt(),
    }
}

pub(super) fn nearest_spec(n: usize, m: usize, d: usize, dtype: ScalarDType, metric: Metric, k: usize) -> NearestSpec {
    NearestSpec { n, m, d, dtype, metric, floors: Floors::default(), groups: false, k, live: Live::default() }
}

pub(super) fn select_spec(n: usize, cols: usize, k: usize, metric: Metric, first: bool) -> SelectSpec {
    SelectSpec {
        n,
        cols,
        k,
        metric,
        first,
        cfg: SelectCfg { warps: 1, queue: 1, filter: false },
        live: Live::default(),
        wide: 1,
        filter: None,
        shares: 1,
    }
}

pub(super) fn admit_gemm<'a>(planner: &'a Planner, m: usize, n: usize, k: usize) -> Admitted<'a, GemmSpec> {
    let cfg = planner.gemm_ranked(1, m, n, k, &Epilogue::DEFAULT)[0];
    gemm_spec(m, n, k).admitted(planner, cfg).unwrap()
}

pub(super) fn admit_attn<'a>(
    planner: &'a Planner,
    (t, tk, nh, nkv, d): (usize, usize, usize, usize, usize),
    mask: AttnMask,
    warp_only: bool,
) -> Admitted<'a, AttnSpec> {
    let ranked = planner.attention_ranked(nh, t, tk, d, mask.causal, false);
    let cfg = if warp_only { ranked.iter().copied().find(|c| c.core == Core::Warp).unwrap() } else { ranked[0] };
    attn_spec(t, tk, nh, nkv, d, mask).admitted(planner, cfg).unwrap()
}

pub(super) fn admit_nearest<'a>(
    planner: &'a Planner,
    base: NearestSpec,
    pred: impl Fn(crate::kernels::nearest::NearestCfg) -> bool,
) -> Admitted<'a, NearestSpec> {
    let cfg = planner.nearest_ranked(base.problem()).iter().copied().find(|&c| pred(c)).unwrap();
    base.admitted(planner, cfg).unwrap()
}

pub(super) fn make_i8_gemm_prog(name: impl Into<String>, m: usize, n: usize, k_dim: usize, b_t: bool) -> Program {
    Kernel::record(name.into(), |k| {
        k.warps(1);
        let (a, b, c) = (k.input::<I8>("a", m * k_dim), k.input::<I8>("b", n * k_dim), k.output::<I32>("c", m * n));
        let va = k.view(a, 0, [k_dim, 1], Shape::new(m, k_dim), [None, None]);
        let vb = if b_t {
            k.view(b, 0, [k_dim, 1], Shape::new(n, k_dim), [None, None])
        } else {
            k.view(b, 0, [n, 1], Shape::new(k_dim, n), [None, None])
        };
        let (ra, rb, acc) = (k.load(va), k.load(vb), k.zeros::<I32>(Shape::new(m, n)));
        let out = k.mma::<I8, _, _>(acc, ra, false, rb, b_t);
        let vc = k.view(c, 0, [n, 1], Shape::new(m, n), [None, None]);
        k.store(vc, *out);
    })
}

pub(super) fn has_call(t: &Tensor, name: &str) -> bool {
    t.uop()
        .toposort()
        .iter()
        .any(|u| matches!(u.op(), Op::Call(ir_ops::Call { info, .. }) if info.name.as_deref() == Some(name)))
}

/// Run single-lane `nearest_select_for` on both interpreter and live CPU,
/// verifying top-`k` finite sorted scores and indices.
pub(super) fn check_select_interp_and_cpu(tag: &str, scores: &[f64], n: usize, cols: usize, k: usize, first: bool) {
    let mut params = vec![scores.to_vec(), vec![0.0, 1.0]];
    if !first {
        params.extend([vec![100.0; n * k], vec![-1.0; n * k]]);
    }
    params.extend([vec![0.0; n * k], vec![0.0; n * k]]);
    let prog = nearest_select_for(&select_spec(n, cols, k, Metric::NegDot, first), true);
    let check = |what: &str, out: &[Vec<f64>]| {
        let (got_s, got_i) = (&out[out.len() - 2], &out[out.len() - 1]);
        for r in 0..n {
            let mut fin: Vec<(f64, usize)> = (0..cols)
                .filter_map(|c| (!scores[r * cols + c].is_nan()).then_some((scores[r * cols + c], c)))
                .collect();
            fin.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
            for slot in 0..k {
                let (ws, wi) = fin.get(slot).copied().unwrap_or((f64::INFINITY, usize::MAX));
                let want_i = if wi == usize::MAX { -1.0 } else { wi as f64 };
                let (gs, gi) = (got_s[r * k + slot], got_i[r * k + slot]);
                assert!(
                    (gs == ws || (gs - ws).abs() <= 1e-5) && gi == want_i,
                    "{what} {tag} r={r} s={slot}: ({gs},{gi})!=({ws},{want_i})"
                );
            }
        }
    };
    check("interp", &interp::run(&prog, params.clone(), &[]).unwrap());
    with_cpu_untuned(|| {
        if let Some(planner) = crate::ops::planner(&DeviceSpec::cpu()) {
            let dev_out: Vec<Vec<f64>> = targets::on_device(prog, &Lowering::new(&planner.device), &params)
                .into_iter()
                .map(Option::unwrap_or_default)
                .collect();
            check("device", &dev_out);
        }
    });
}

pub(super) fn host_ref_nearest(
    x: &[f32],
    c: &[f32],
    (n, m, d, k): (usize, usize, usize, usize),
    metric: Metric,
) -> (Vec<f32>, Vec<i32>) {
    let (mut scores, mut indices) = (Vec::with_capacity(n * k), Vec::with_capacity(n * k));
    let c_sq: Vec<f64> = (0..m).map(|j| c[j * d..(j + 1) * d].iter().map(|&v| f64::from(v).powi(2)).sum()).collect();
    for i in 0..n {
        let xi = &x[i * d..(i + 1) * d];
        let x_sq: f64 = xi.iter().map(|&v| f64::from(v).powi(2)).sum();
        let mut row: Vec<(f32, i32)> = (0..m)
            .map(|j| {
                let dot: f64 = xi.iter().zip(&c[j * d..(j + 1) * d]).map(|(&a, &b)| f64::from(a) * f64::from(b)).sum();
                let s = match metric {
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
