//! Shared fixtures and helpers for CPU capability, lowering, interpreter,
//! planner, and live `ExecutionPlan` parity tests across domain submodules.

pub(super) use svod_device::cpu_profile::{CpuArchKind, CpuMatrixIsa, CpuNodeProfile};
pub(super) use svod_dtype::{DType, DeviceSpec, ScalarDType};
pub(super) use svod_ir::{Op, ops as ir_ops};
pub(super) use svod_tensor::Tensor;

pub(super) use super::{Scratch, assert_abs_close, assert_rel_close, gemm_spec, rounded, targets, traced};
pub(super) use crate::atoms::{Core, Device, Target, TargetArch};
pub(super) use crate::build::{I8, I32, Kernel};
pub(super) use crate::ir::{Program, Shape};
pub(super) use crate::kernels::attention::{AttnMask, AttnSpec};
pub(super) use crate::kernels::gemm::{Epilogue, GemmSpec};
pub(super) use crate::kernels::nearest::{
    Floors, Live, Metric, NearestCfg as Ncfg, NearestSpec, SelectCfg, SelectSpec,
};
pub(super) use crate::kernels::{Admits, Admitted, Batch};
pub(super) use crate::lower::{self, Lowering};
pub(super) use crate::ops::{Chosen, chosen, config::Planner};
pub(super) use crate::{interp, probe::cpu_costs};

pub(super) type AttnDims = (usize, usize, usize, usize, usize);

pub(super) fn synthetic_profile(arch: CpuArchKind, simd_b: usize, regs: usize, cores: usize) -> CpuNodeProfile {
    let p_cores: Vec<u32> = (0..cores as u32).collect();
    let mut p = CpuNodeProfile::synthetic_default();
    (p.clusters, p.p_cores) = (vec![p_cores.clone()], p_cores);
    (p.l2_bytes, p.l2_shared_by, p.l3_bytes) = (4 << 20, cores.max(1), 32 << 20);
    (p.isa.arch, p.isa.simd_bytes, p.isa.simd_regs) = (arch, simd_b, regs);
    (p.isa.native_f16, p.isa.native_bf16, p.isa.dotprod_i8) = (true, true, true);
    p
}

pub(super) fn matrix_profile(arch: CpuArchKind, simd_b: usize, cores: usize, matrix: CpuMatrixIsa) -> CpuNodeProfile {
    let mut p = synthetic_profile(arch, simd_b, 32, cores);
    (p.l1d_bytes, p.isa.matrix) = (128 << 10, matrix);
    p
}

pub(super) fn sme2_profile() -> CpuNodeProfile {
    use CpuMatrixIsa::ArmSme;
    let (t, f) = (true, false);
    let m =
        ArmSme { sme2: t, svl_bytes: 64, f32f32: t, f16f32: t, b16f32: t, f16f16: f, b16b16: f, i8i32: t, f64f64: t };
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
    let (auto, mut simd) = (cpu_planner(&profile), profile.clone());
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
        tensors.iter().for_each(|t| t.prepare().unwrap().execute().unwrap());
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
    needles.iter().for_each(|&n| assert!(haystack.contains(n), "{ctx}: missing `{n}`"));
}

/// Compile `ir` with clang (`mode`: `"-c"` or `"-S"`) at `opt`, passing explicit
/// foreign-target features on the command line (host builds use `-mcpu=native`).
pub(super) fn clang_check(
    triple: &str,
    features: &[&str],
    mode: &str,
    opt: &str,
    ir: &str,
    name: &str,
) -> Option<String> {
    let tc = svod_runtime::clang::ClangToolchain::discover(None).ok()?;
    let tf = format!("--target={triple}");
    let mut args: Vec<String> = ["-x", "ir", mode, opt, &tf].map(String::from).into();
    for &feat in features {
        args.extend(["-Xclang", "-target-feature", "-Xclang", feat].map(String::from));
    }
    args.extend(["-", "-o", "-"].map(String::from));
    match tc.compile_ir(&args, ir, name) {
        Ok(b) => {
            assert!(!b.is_empty(), "{name}: empty clang ({mode}) output for {triple}");
            Some(if mode == "-S" { String::from_utf8_lossy(&b).into_owned() } else { String::new() })
        }
        Err(e) if ["unable to create target", "no available targets"].iter().any(|s| e.to_string().contains(s)) => None,
        Err(e) => panic!("{name} ({triple}) IR failed to compile ({mode}):\n{e}"),
    }
}

/// Extract the assembly basic block containing `mnemonic` for zero-spill checks.
pub(super) fn extract_loop_block<'a>(a: &'a str, m: &str) -> &'a str {
    let lbl = |i: usize| {
        let t = a[i..].lines().next().unwrap_or("").trim();
        t.starts_with("# %bb.") || t.starts_with("// %bb.") || t.split(['#', '/']).next().unwrap().trim().ends_with(':')
    };
    let pos = a.find(m).unwrap_or_else(|| panic!("missing {m} in asm"));
    let st = a[..pos].rfind('\n').map_or(0, |i| i + 1);
    let bs = a[..st].rmatch_indices('\n').find_map(|(i, _)| lbl(i + 1).then_some(i + 1)).unwrap_or(0);
    let be = a[pos..].match_indices('\n').find_map(|(i, _)| lbl(pos + i + 1).then_some(pos + i)).unwrap_or(a.len());
    &a[bs..be]
}

pub(super) fn render_standalone(prog: Program, low: &Lowering, target: &Target) -> String {
    lower::standalone(prog, low).unwrap().text(target).unwrap()
}

pub(super) fn attn_spec(t: usize, tk: usize, heads: usize, kv_heads: usize, d: usize, mask: AttnMask) -> AttnSpec {
    let (batch, live_t, live_tk, cache, packed) = (Batch::Static(1), None, None, None, false);
    AttnSpec { batch, t, tk, live_t, live_tk, heads, kv_heads, d, mask, cache, packed, scale: 1.0 / (d as f32).sqrt() }
}

pub(super) fn nearest_spec(n: usize, m: usize, d: usize, dtype: ScalarDType, metric: Metric, k: usize) -> NearestSpec {
    NearestSpec { n, m, d, dtype, metric, floors: Floors::default(), groups: false, k, live: Live::default() }
}

pub(super) fn select_spec(n: usize, cols: usize, k: usize, metric: Metric, first: bool) -> SelectSpec {
    let (cfg, live) = (SelectCfg { warps: 1, queue: 1, filter: false }, Live::default());
    SelectSpec { n, cols, k, metric, first, cfg, live, wide: 1, filter: None, shares: 1 }
}

pub(super) fn admit_gemm<'a>(planner: &'a Planner, m: usize, n: usize, k: usize) -> Admitted<'a, GemmSpec> {
    gemm_spec(m, n, k).admitted(planner, planner.gemm_ranked(1, m, n, k, &Epilogue::DEFAULT)[0]).unwrap()
}

pub(super) fn admit_attn<'a>(p: &'a Planner, d: AttnDims, m: AttnMask, w: bool) -> Admitted<'a, AttnSpec> {
    let (t, tk, nh, nkv, hd) = d;
    let r = p.attention_ranked(nh, t, tk, hd, m.causal, false);
    let cfg = if w { r.iter().copied().find(|c| c.core == Core::Warp).unwrap() } else { r[0] };
    attn_spec(t, tk, nh, nkv, hd, m).admitted(p, cfg).unwrap()
}

pub(super) fn admit_nearest<'a>(p: &'a Planner, b: NearestSpec, f: impl Fn(Ncfg) -> bool) -> Admitted<'a, NearestSpec> {
    let cfg = p.nearest_ranked(b.problem()).iter().copied().find(|&c| f(c)).unwrap();
    b.admitted(p, cfg).unwrap()
}

pub(super) fn make_i8_gemm_prog(name: impl Into<String>, m: usize, n: usize, k_dim: usize, b_t: bool) -> Program {
    Kernel::record(name.into(), |k| {
        k.warps(1);
        let (a, b, c) = (k.input::<I8>("a", m * k_dim), k.input::<I8>("b", n * k_dim), k.output::<I32>("c", m * n));
        let (bs, bsh) = if b_t { ([k_dim, 1], Shape::new(n, k_dim)) } else { ([n, 1], Shape::new(k_dim, n)) };
        let (va, vb) =
            (k.view(a, 0, [k_dim, 1], Shape::new(m, k_dim), [None, None]), k.view(b, 0, bs, bsh, [None, None]));
        let (ra, rb, acc) = (k.load(va), k.load(vb), k.zeros::<I32>(Shape::new(m, n)));
        let (out, vc) =
            (k.mma::<I8, _, _>(acc, ra, false, rb, b_t), k.view(c, 0, [n, 1], Shape::new(m, n), [None, None]));
        k.store(vc, *out);
    })
}

pub(super) fn has_call(t: &Tensor, name: &str) -> bool {
    let ops = t.uop().toposort();
    ops.iter().any(|u| matches!(u.op(), Op::Call(ir_ops::Call { info, .. }) if info.name.as_deref() == Some(name)))
}
