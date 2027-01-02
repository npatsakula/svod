//! Unit, lowering, interpreter, and live `ExecutionPlan` parity tests for
//! CPU capability registration and TK-DSL contraction lowering.

use svod_codegen::Renderer;
use svod_device::cpu_profile::{CpuArchKind, CpuIsa, CpuMatrixIsa, CpuNodeProfile};
use svod_dtype::{DType, DeviceSpec, ScalarDType};
use svod_ir::{Op, ops as ir_ops};
use svod_tensor::{Tensor, Variable};
use test_case::test_case;

use crate::atoms::{AtomEmit, Core, Device, LaneMove, Target, TargetArch};
use crate::build::{BF16, F16, F32, I8, Kernel};
use crate::interp;
use crate::ir::{BinaryOp, Block, Const, Program, Shape, Stmt, TileOp, Var};
use crate::kernels::Admits;
use crate::kernels::attention::{AttnMask, AttnSpec, attention as fa_kernel};
use crate::kernels::conv::{ConvGeom, ConvSpec, conv as conv_kernel};
use crate::kernels::gemm::{Epilogue, GemmSpec, gemm, gemm_packed};
use crate::kernels::nearest::{
    Floors, INT8_GEMV_MAX_D, Live, Metric, NearestMergeSpec, NearestSpec, RescoreSpec, SelectCfg, SelectSpec,
    nearest as nearest_kernel, nearest_gemv_for, nearest_merge_for, nearest_rescore_for, nearest_select,
    nearest_select_for,
};
use crate::kernels::rows::{Norm, NormCfg, NormSpec, norm as norm_kernel};
use crate::lower::{self, Lowering};
use crate::ops::config::{GemmProblem, Planner, gemm_lattice, has_kernels};
use crate::ops::{
    Act, Attn, Chosen, Conv, KeyMask, Linear, Nearest, Qkv, Quantized, Rerank, Search, add_layer_norm, add_rms_norm,
    attention, chosen, conv2d, heads, k_nearest, k_nearest_reranked, layer_norm, linear, nearest, rms_norm,
};
use crate::probe::cpu_costs;

fn synthetic_profile(arch: CpuArchKind, simd_bytes: usize, simd_regs: usize, cores: usize) -> CpuNodeProfile {
    let p_cores: Vec<u32> = (0..cores as u32).collect();
    CpuNodeProfile {
        numa_node: 0,
        socket_id: 0,
        total_numa_nodes: 1,
        clusters: vec![p_cores.clone()],
        p_cores,
        e_cores: vec![],
        cache_line_bytes: 64,
        l1d_bytes: 64 << 10,
        l2_bytes: 4 << 20,
        l2_shared_by: cores.max(1),
        l3_bytes: 32 << 20,
        isa: CpuIsa {
            arch,
            simd_bytes,
            simd_regs,
            native_f16: true,
            native_bf16: true,
            dotprod_i8: true,
            i8mm: false,
            matrix: CpuMatrixIsa::None,
            llvm_cpu: String::new(),
            llvm_features: String::new(),
        },
    }
}

fn sme2_profile() -> CpuNodeProfile {
    let mut profile = synthetic_profile(CpuArchKind::AArch64, 16, 32, 10);
    profile.l1d_bytes = 128 << 10;
    profile.isa.matrix = CpuMatrixIsa::ArmSme {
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
    profile
}

fn apple_amx_profile() -> CpuNodeProfile {
    let mut profile = synthetic_profile(CpuArchKind::AArch64, 16, 32, 8);
    profile.l1d_bytes = 128 << 10;
    profile.isa.matrix = CpuMatrixIsa::AppleAmx { version: 2 };
    profile
}

fn intel_amx_profile() -> CpuNodeProfile {
    let mut profile = synthetic_profile(CpuArchKind::X86_64, 64, 32, 16);
    profile.l1d_bytes = 128 << 10;
    profile.isa.matrix = CpuMatrixIsa::IntelAmx { bf16: true, fp16: true, int8: true };
    profile
}

fn cpu_planner(profile: &CpuNodeProfile) -> Planner {
    let target = Target::for_cpu(profile);
    let TargetArch::Cpu(info) = target.arch else { unreachable!() };
    Planner::new(Device { target, costs: cpu_costs(info).costs }).expect("cpu planner")
}

fn with_cpu<R>(tune: bool, f: impl FnOnce() -> R) -> R {
    svod_cpu::register();
    svod_dtype::default_device::with_default_device(DeviceSpec::cpu(), || crate::tune::scoped(tune, f))
}

fn with_cpu_untuned<R>(f: impl FnOnce() -> R) -> R {
    with_cpu(false, f)
}

fn det_f32(len: usize, mut seed: u64, scale: f32) -> Vec<f32> {
    (0..len).map(|_| super::lcg(&mut seed) as f32 * scale).collect()
}

fn make_tensor(data: &[f32], shape: &[usize], dtype: DType) -> Tensor {
    let t = Tensor::from_slice(data).try_reshape(shape).unwrap();
    if dtype == DType::Float32 { t } else { t.cast(dtype) }
}

fn realize_lowp(dtype: &DType, tensors: &[&Tensor]) {
    if *dtype != DType::Float32 && *dtype != DType::Int8 {
        for t in tensors {
            t.prepare().unwrap().execute().unwrap();
        }
    }
}

fn cpu_plan_eval(t: &Tensor) -> Vec<f32> {
    let f32_t = if t.dtype() == DType::Float32 { t.clone() } else { t.cast(DType::Float32) };
    let plan = f32_t.prepare().expect("prepare CPU plan");
    plan.execute().expect("execute CPU plan");
    f32_t.to_vec::<f32>().expect("read back CPU result")
}

fn cpu_plan_eval_i32(t: &Tensor) -> Vec<i32> {
    let plan = t.prepare().expect("prepare CPU i32 plan");
    plan.execute().expect("execute CPU i32 plan");
    t.to_vec::<i32>().expect("readback CPU i32")
}

/// Like [`super::assert_rel_close`], but treats matching infinities (`+∞ == +∞`)
/// as equal for `nearest` slots past the admissible candidate count.
fn assert_scores_close(what: &str, got: &[f32], want: &[f32], tol: f64) {
    assert_eq!(got.len(), want.len(), "{what}: element count");
    for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
        if g == w {
            continue;
        }
        let (g, w) = (f64::from(g), f64::from(w));
        assert!((g - w).abs() <= tol * w.abs().max(1.0), "{what}[{i}] = {g}, want {w}");
    }
}

fn clang_compile_check(target_triple: &str, ir: &str, name: &str) {
    let Ok(tc) = svod_runtime::clang::ClangToolchain::discover(None) else { return };
    let args: Vec<String> = ["-x", "ir", "-c", "-O2", &format!("--target={target_triple}"), "-", "-o", "-"]
        .into_iter()
        .map(str::to_string)
        .collect();
    match tc.compile_ir(&args, ir, name) {
        Ok(obj) => assert!(!obj.is_empty(), "{name}: empty ELF object for {target_triple}"),
        Err(err) => {
            let msg = err.to_string();
            if msg.contains("unable to create target") || msg.contains("no available targets are compatible") {
                eprintln!("skipped {name} ({target_triple}): clang lacks target backend");
            } else {
                panic!("{name} ({target_triple}) IR failed to compile:\n{msg}");
            }
        }
    }
}

fn clang_asm_check(target_triple: &str, ir: &str, name: &str) -> Option<String> {
    let Ok(tc) = svod_runtime::clang::ClangToolchain::discover(None) else { return None };
    let args: Vec<String> = ["-x", "ir", "-S", "-O2", &format!("--target={target_triple}"), "-", "-o", "-"]
        .into_iter()
        .map(str::to_string)
        .collect();
    match tc.compile_ir(&args, ir, name) {
        Ok(bytes) => {
            assert!(!bytes.is_empty(), "{name}: empty asm for {target_triple}");
            Some(String::from_utf8_lossy(&bytes).into_owned())
        }
        Err(err) => {
            let msg = err.to_string();
            if msg.contains("unable to create target") || msg.contains("no available targets are compatible") {
                eprintln!("skipped {name} ({target_triple}): clang lacks target backend");
                None
            } else {
                panic!("{name} ({target_triple}) IR failed to compile to asm:\n{msg}");
            }
        }
    }
}

fn attn_spec(t: usize, tk: usize, heads: usize, kv_heads: usize, d: usize, mask: AttnMask) -> AttnSpec {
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

fn nearest_spec(n: usize, m: usize, d: usize, dtype: ScalarDType, metric: Metric, k: usize) -> NearestSpec {
    NearestSpec { n, m, d, dtype, metric, floors: Floors::default(), groups: false, k, live: Live::default() }
}

fn select_spec(n: usize, cols: usize, k: usize, metric: Metric, first: bool) -> SelectSpec {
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

fn has_call(t: &Tensor, name: &str) -> bool {
    t.uop()
        .toposort()
        .iter()
        .any(|u| matches!(u.op(), Op::Call(ir_ops::Call { info, .. }) if info.name.as_deref() == Some(name)))
}

#[test_case(CpuArchKind::AArch64, 16, 32, 10, (4, 4, 4), 4, 128; "aarch64 128b 32reg")]
#[test_case(CpuArchKind::X86_64, 16, 16, 8, (4, 4, 4), 4, 64; "x86_64 128b 16reg")]
#[test_case(CpuArchKind::X86_64, 32, 16, 8, (4, 8, 4), 8, 128; "x86_64 256b 16reg")]
#[test_case(CpuArchKind::X86_64, 64, 32, 16, (4, 16, 4), 16, 512; "x86_64 512b 32reg")]
#[test_case(CpuArchKind::RiscV64, 32, 32, 8, (4, 8, 4), 8, 256; "riscv64 256b 32reg")]
#[test_case(CpuArchKind::Other, 4, 4, 1, (1, 1, 4), 1, 4; "scalar 32b 4reg")]
fn cpu_target_registers_factual_capabilities_and_lowers(
    arch: CpuArchKind,
    simd_bytes: usize,
    simd_regs: usize,
    cores: usize,
    want_mnk: (u32, u32, u32),
    want_lanes: u32,
    want_regs: u32,
) {
    let profile = synthetic_profile(arch, simd_bytes, simd_regs, cores);
    let planner = cpu_planner(&profile);
    let device = &planner.device;
    let target = &device.target;
    assert!(target.is_cpu());
    assert_eq!(target.wave, 1);
    assert_eq!(target.lane_move, LaneMove::None);
    assert_eq!(target.sms, Some(cores as u32));
    assert_eq!(target.occupancy.registers, want_regs);
    assert_eq!(target.cpu_vec_lanes(), Some(want_lanes));
    assert!(has_kernels(target));

    for dtype_in in [ScalarDType::Float32, ScalarDType::Float16, ScalarDType::BFloat16] {
        let atom = target.mma(dtype_in, ScalarDType::Float32).expect("cpu mma atom registered");
        assert_eq!((atom.m, atom.n, atom.k), want_mnk);
        assert_eq!(atom.emit, AtomEmit::CpuSimd { vec_lanes: want_lanes });
        assert!(!atom.swappable(), "cpu atoms issue direct");
    }

    assert!(!gemm_lattice(target).is_empty(), "lattice generated for {arch:?}");
    let ranked = planner.gemm_ranked(1, 32, 32, 32, &Epilogue::DEFAULT);
    assert!(!ranked.is_empty(), "ranked configs exist for {arch:?}");

    let spec = super::gemm_spec(32, 32, 32).admitted(&planner, ranked[0]).expect("admitted");
    let lowered = lower::standalone(gemm::<F32>(&spec), &Lowering::new(device)).expect("lowers to CPU linear program");
    let has_core_id = lowered
        .linear
        .op()
        .sources()
        .iter()
        .any(|u| matches!(u.op(), svod_ir::Op::Param(p) if p.arg.name.as_deref() == Some("core_id")));
    assert_eq!(has_core_id, cores > 1, "core_id scalar param presence matches thread count");
    let ir = lowered.text(target).expect("renders CPU LLVM IR");
    assert!(!ir.contains("lidx0") && !ir.contains("gidx0"), "no GPU thread/block intrinsics on CPU");
    let needle = if want_lanes > 1 { format!("@llvm.fmuladd.v{want_lanes}f32(") } else { "@llvm.fmuladd.f32(".into() };
    assert!(ir.contains(&needle), "expected {needle} in LLVM IR:\n{ir}");
    assert!(ir.contains("align 64"), "L1d staging alloca should be 64-byte aligned");
}

#[test]
fn cpu_tk_gemm_matches_interpreter_across_dtypes_and_epilogues() {
    let planner = cpu_planner(&synthetic_profile(CpuArchKind::AArch64, 16, 32, 4));
    let epilogue = Epilogue { bias: true, act: Act::Silu, gated: true, ..Epilogue::DEFAULT };
    let ranked = planner.gemm_ranked(1, 16, 16, 16, &epilogue);
    assert!(!ranked.is_empty(), "gated CPU config admitted without register spill");
    let spec = GemmSpec { epilogue, ..super::gemm_spec(16, 16, 16) }.admitted(&planner, ranked[0]).unwrap();

    for (dtype, prog, tol) in [
        (ScalarDType::Float32, gemm::<F32>(&spec), 1e-4),
        (ScalarDType::Float16, gemm::<F16>(&spec), 2e-2),
        (ScalarDType::BFloat16, gemm::<BF16>(&spec), 3e-2),
    ] {
        let mut seed = 42u64;
        let a = super::rounded(dtype, 16 * 16, &mut seed, |x| x * 0.5);
        let b = super::rounded(dtype, 32 * 16, &mut seed, |x| x * 0.5);
        let bias = super::rounded(dtype, 32, &mut seed, |x| x * 0.25);
        let mut want = vec![0.0f64; 16 * 16];
        for i in 0..16 {
            for j in 0..16 {
                let gate: f64 = (0..16).map(|k| a[i * 16 + k] * b[j * 16 + k]).sum::<f64>() + bias[j];
                let up: f64 = (0..16).map(|k| a[i * 16 + k] * b[(16 + j) * 16 + k]).sum::<f64>() + bias[16 + j];
                want[i * 16 + j] = (gate / (1.0 + (-gate).exp())) * up;
            }
        }
        let out = interp::run(&prog, vec![a, b, bias, vec![0.0; 16 * 16]], &[]).expect("interpreter executes CPU GEMM");
        super::assert_rel_close(&format!("gemm interp {dtype:?}"), &out[3], &want, tol);
    }
}

#[test_case(DType::Float32, 32, 32, 32, 1e-4; "f32 32x32x32")]
#[test_case(DType::Float32, 19, 40, 64, 1e-4; "f32 ragged 19x40x64")]
#[test_case(DType::Float16, 24, 32, 32, 2e-2; "f16 24x32x32")]
#[test_case(DType::BFloat16, 29, 48, 64, 3e-2; "bf16 ragged 29x48x64")]
fn live_cpu_tk_linear_matches_graph_reference(dtype: DType, m: usize, n: usize, k: usize, tol: f64) {
    with_cpu_untuned(|| {
        let x = make_tensor(&det_f32(m * k, 11, 0.4), &[m, k], dtype.clone());
        let w = make_tensor(&det_f32(n * k, 23, 0.4), &[n, k], dtype.clone());
        realize_lowp(&dtype, &[&x, &w]);

        let got_t = linear(&x, &w, Linear::default()).expect("tk CPU linear");
        assert!(
            matches!(chosen(), Some(Chosen::Kernel { op: "linear", family: "gemm", .. })),
            "expected TK gemm kernel on CPU, got {:?}",
            chosen()
        );
        let got = cpu_plan_eval(&got_t);
        let want = cpu_plan_eval(&crate::ops::linear::graph(&x, &w, Linear::default()).expect("graph ref"));
        super::assert_rel_close(&format!("{dtype:?} {m}x{n}x{k}"), &got, &want, tol);
    });
}

#[test]
fn live_cpu_tk_linear_epilogues_and_batched_match_graph_reference() {
    with_cpu_untuned(|| {
        // 1. 3D batched [B=2, T=13, K=32] -> [2, 13, 24] with bias + SiLU + scale + residual.
        let (b, t, k, n) = (2, 13, 32, 24);
        let x = make_tensor(&det_f32(b * t * k, 101, 0.3), &[b, t, k], DType::Float32);
        let w = make_tensor(&det_f32(n * k, 202, 0.3), &[n, k], DType::Float32);
        let bias = make_tensor(&det_f32(n, 303, 0.2), &[n], DType::Float32);
        let res = make_tensor(&det_f32(b * t * n, 404, 0.2), &[b, t, n], DType::Float32);
        let opts = Linear {
            bias: Some(&bias),
            act: Act::Silu,
            gated: false,
            residual: Some(&res),
            scale: Some(0.5),
            rope: None,
            into: None,
        };
        let got_t = linear(&x, &w, opts).expect("tk CPU fused linear");
        assert!(matches!(chosen(), Some(Chosen::Kernel { op: "linear", family: "gemm", .. })));
        super::assert_rel_close(
            "batched fused silu+bias+scale+residual",
            &cpu_plan_eval(&got_t),
            &cpu_plan_eval(&crate::ops::linear::graph(&x, &w, opts).expect("graph ref")),
            1e-4,
        );

        // 2. Gated SwiGLU [17, 32] · [2*16, 32]^T + bias -> [17, 16].
        let (m, n2, k2) = (17, 16, 32);
        let x2 = make_tensor(&det_f32(m * k2, 505, 0.3), &[m, k2], DType::Float32);
        let w2 = make_tensor(&det_f32(2 * n2 * k2, 606, 0.3), &[2 * n2, k2], DType::Float32);
        let b2 = make_tensor(&det_f32(2 * n2, 707, 0.2), &[2 * n2], DType::Float32);
        let opts2 = Linear { bias: Some(&b2), act: Act::Silu, gated: true, ..Linear::default() };
        let got2_t = linear(&x2, &w2, opts2).expect("tk CPU swiglu");
        assert!(matches!(chosen(), Some(Chosen::Kernel { op: "linear", family: "gemm", .. })));
        super::assert_rel_close(
            "gated swiglu",
            &cpu_plan_eval(&got2_t),
            &cpu_plan_eval(&crate::ops::linear::graph(&x2, &w2, opts2).expect("graph ref")),
            1e-4,
        );

        // 3. Repeated ExecutionPlan replay is deterministic across runs.
        let replay_t = linear(&x2, &w2, opts2).expect("tk CPU swiglu replay");
        let plan = replay_t.prepare().expect("prepare replay plan");
        plan.execute().expect("replay 1");
        let r1 = replay_t.to_vec::<f32>().unwrap();
        plan.execute().expect("replay 2");
        assert_eq!(r1, replay_t.to_vec::<f32>().unwrap(), "ExecutionPlan replay must be deterministic");

        // 4. Non-multiple-of-8 N cleanly falls back to graph and matches.
        let x3 = make_tensor(&det_f32(8 * 16, 808, 0.3), &[8, 16], DType::Float32);
        let w3 = make_tensor(&det_f32(13 * 16, 909, 0.3), &[13, 16], DType::Float32);
        let got3_t = linear(&x3, &w3, Linear::default()).expect("fallback linear");
        assert!(matches!(chosen(), Some(Chosen::Graph { op: "linear", .. })));
        super::assert_rel_close(
            "fallback n=13",
            &cpu_plan_eval(&got3_t),
            &cpu_plan_eval(&crate::ops::linear::graph(&x3, &w3, Linear::default()).unwrap()),
            1e-4,
        );
    });
}

#[test]
fn cpu_problem_does_not_enable_gpu_tail_split() {
    let planner = cpu_planner(&synthetic_profile(CpuArchKind::X86_64, 64, 32, 16));
    let ranked = planner.gemm_ranked(1, 32, 32, 256, &Epilogue::DEFAULT);
    assert!(!ranked.is_empty());
    assert!(ranked.iter().all(|c| c.tail.is_none()), "CPU configs never schedule GPU warps(4) tail splits");
    let problem = GemmProblem::new(1, 32, 32, 256, &Epilogue::DEFAULT);
    for cfg in ranked.iter() {
        let (ns, _) = problem.admit(&planner, cfg).expect("ranked config admits");
        assert!(ns.is_finite() && ns > 0.0);
    }
}

#[test]
fn cpu_matrix_arm_sme2_registers_and_lowers_unpacked_and_packed() {
    let planner = cpu_planner(&sme2_profile());
    let device = &planner.device;
    let target = &device.target;
    assert!(target.has_cpu_matrix());
    assert_eq!(target.occupancy.acc_file, 1024);
    assert_eq!(target.sms, Some(10));
    for dt in [ScalarDType::Float32, ScalarDType::Float16, ScalarDType::BFloat16] {
        let atom = target.mma(dt, ScalarDType::Float32).expect("SME atom registered");
        assert_eq!(atom.emit, AtomEmit::CpuArmSme { sme2: true, svl_bytes: 64 });
        assert!(atom.reads_smem());
    }
    let ranked = planner.gemm_ranked(1, 64, 64, 64, &Epilogue::DEFAULT);
    assert!(!ranked.is_empty());
    let spec = super::gemm_spec(64, 64, 64).admitted(&planner, ranked[0]).unwrap();

    let unpacked = lower::standalone(gemm::<F32>(&spec), &Lowering::new(device)).unwrap().text(target).unwrap();
    for needle in [
        "\"no-builtins\"",
        "\"aarch64_pstate_sm_body\"",
        "\"aarch64_new_za\"",
        "@llvm.aarch64.sme.ld1w.horiz",
        "@llvm.aarch64.sme.st1w.vert",
        "@llvm.aarch64.sme.mopa.nxv4f32",
        "@llvm.aarch64.sme.st1w.horiz",
    ] {
        assert!(unpacked.contains(needle), "missing {needle} in unpacked SME IR");
    }

    let packed_f32 =
        lower::standalone(gemm_packed::<F32>(&spec), &Lowering::new(device)).unwrap().text(target).unwrap();
    assert!(packed_f32.contains("@llvm.aarch64.sme.zero(i32 255)"));
    assert!(packed_f32.contains("@llvm.aarch64.sme.mopa.nxv4f32"));
    assert!(!packed_f32.contains("@llvm.aarch64.sme.st1w.vert"), "packed GEMM performs no in-kernel transpose");
    assert!(!packed_f32.contains("alloca ["), "non-ragged f32 packed GEMM stores ZA directly without stack bounce");

    let packed_f16 =
        lower::standalone(gemm_packed::<F16>(&spec), &Lowering::new(device)).unwrap().text(target).unwrap();
    assert!(packed_f16.contains("@llvm.aarch64.sme.mopa.wide.nxv8f16"));

    let packed_bf16 =
        lower::standalone(gemm_packed::<BF16>(&spec), &Lowering::new(device)).unwrap().text(target).unwrap();
    assert!(packed_bf16.contains("@llvm.aarch64.sme.mopa.wide.nxv8bf16"));
}

#[test]
fn cpu_matrix_apple_amx_registers_and_lowers() {
    let planner = cpu_planner(&apple_amx_profile());
    let device = &planner.device;
    let target = &device.target;
    assert!(target.has_cpu_matrix());
    assert_eq!(target.occupancy.acc_file, 1024);
    let atom = target.mma(ScalarDType::Float32, ScalarDType::Float32).expect("Apple AMX f32 atom");
    assert_eq!(atom.emit, AtomEmit::CpuAppleAmx { version: 2 });
    assert!(atom.reads_smem());

    let ranked = planner.gemm_ranked(1, 64, 64, 64, &Epilogue::DEFAULT);
    assert!(!ranked.is_empty());
    let spec = super::gemm_spec(64, 64, 64).admitted(&planner, ranked[0]).unwrap();
    for (tag, prog) in [
        ("apple_amx_f32", gemm::<F32>(&spec)),
        ("apple_amx_f16", gemm::<F16>(&spec)),
        ("apple_amx_bf16", gemm::<BF16>(&spec)),
    ] {
        let ir = lower::standalone(prog, &spec.cfg().lowering(device)).unwrap().text(target).unwrap();
        // AMX_SET (0x00201220), ldz (0x00201080), ldy a_pack (0x00201020),
        // ldx b_pack (0x00201000), fma32 (0x00201180), stz (0x002010a0), AMX_CLR (0x00201221).
        for needle in ["0x00201220", "0x00201080", "0x00201020", "0x00201000", "0x00201180", "0x002010a0", "0x00201221"]
        {
            assert!(ir.contains(needle), "missing Apple AMX encoding {needle} in {tag} IR");
        }
        assert_eq!(ir.matches("0x00201220").count(), 1, "{tag}: AMX_SET must be hoisted once to kernel prologue");
        assert_eq!(ir.matches("0x00201221").count(), 1, "{tag}: AMX_CLR must be hoisted once to kernel epilogue");
        assert!(
            !ir.contains("0x00201180\", \"r,~{x0},~{memory}\""),
            "{tag}: register-to-register fma32 must not clobber memory"
        );
        assert!(!ir.contains("0x00201001"), "stale ldx-x1 encoding 0x00201001 must not appear in {tag}");
        let pos_ldy = ir.find("0x00201020").expect("ldy");
        let pos_ldx = ir.find("0x00201000").expect("ldx");
        assert!(pos_ldy < pos_ldx, "{tag}: a_pack must load via ldy (0x00201020) before b_pack ldx (0x00201000)");
        clang_compile_check("aarch64-none-unknown-elf", &ir, tag);
    }

    // Apple AMX attention IR compiles cleanly with hoisted AMX_SET/AMX_CLR and vectorized B pack.
    let fa_ranked = planner.attention_ranked(4, 64, 64, 64, false, false);
    let fa_cfg = fa_ranked.iter().copied().find(|c| c.core == Core::Warp).expect("Apple AMX Warp cfg");
    let fa_spec = attn_spec(64, 64, 4, 4, 64, AttnMask::default()).admitted(&planner, fa_cfg).unwrap();
    let fa_ir = lower::render(fa_kernel::<F32>(&fa_spec), &fa_cfg.lowering(device)).expect("Apple AMX attn renders");
    assert_eq!(fa_ir.matches("0x00201220").count(), 1, "apple_amx_attn: AMX_SET hoisted once");
    assert_eq!(fa_ir.matches("0x00201221").count(), 1, "apple_amx_attn: AMX_CLR hoisted once");
    assert!(fa_ir.contains("0x00201180"));
    assert!(fa_ir.contains("<4 x float>"), "apple_amx_attn: vectorized f32 pack/vector ops");
    clang_compile_check("aarch64-none-unknown-elf", &fa_ir, "apple_amx_attn");
}

#[test]
fn cpu_matrix_intel_amx_registers_and_lowers() {
    let planner = cpu_planner(&intel_amx_profile());
    let device = &planner.device;
    let target = &device.target;
    assert!(target.has_cpu_matrix());
    assert_eq!(target.occupancy.acc_file, 1024);
    assert_eq!(target.mma(ScalarDType::BFloat16, ScalarDType::Float32).unwrap().emit, AtomEmit::CpuIntelAmx);
    assert_eq!(target.mma(ScalarDType::Float16, ScalarDType::Float32).unwrap().emit, AtomEmit::CpuIntelAmx);
    assert_eq!(target.mma(ScalarDType::Int8, ScalarDType::Int32).unwrap().emit, AtomEmit::CpuIntelAmx);
    assert_eq!(
        target.mma(ScalarDType::Float32, ScalarDType::Float32).unwrap().emit,
        AtomEmit::CpuSimd { vec_lanes: 16 }
    );

    let ranked = planner.gemm_ranked(1, 64, 64, 64, &Epilogue::DEFAULT);
    assert!(!ranked.is_empty());
    let spec = super::gemm_spec(64, 64, 64).admitted(&planner, ranked[0]).unwrap();
    let i8_spec = nearest_spec(64, 128, 64, ScalarDType::Int8, Metric::NegDot, 1);
    let i8_cfg = planner
        .nearest_ranked(i8_spec.problem())
        .iter()
        .copied()
        .find(|c| c.core == Core::Warp)
        .expect("Intel AMX Warp i8 cfg");
    let i8_spec = i8_spec.admitted(&planner, i8_cfg).unwrap();

    for (tag, prog, lowering, want_feat, forbid_feats, tdp) in [
        (
            "intel_amx_bf16",
            gemm::<BF16>(&spec),
            spec.cfg().lowering(device),
            "\"target-features\"=\"+amx-tile,+amx-bf16\"",
            ["+amx-fp16", "+amx-int8"],
            "@llvm.x86.tdpbf16ps.internal",
        ),
        (
            "intel_amx_f16",
            gemm::<F16>(&spec),
            spec.cfg().lowering(device),
            "\"target-features\"=\"+amx-tile,+amx-fp16\"",
            ["+amx-bf16", "+amx-int8"],
            "@llvm.x86.tdpfp16ps.internal",
        ),
        (
            "intel_amx_i8",
            nearest_kernel::<I8>(&i8_spec),
            i8_cfg.lowering(device),
            "\"target-features\"=\"+amx-tile,+amx-int8\"",
            ["+amx-bf16", "+amx-fp16"],
            "@llvm.x86.tdpbssd.internal",
        ),
    ] {
        let ir = lower::standalone(prog, &lowering).unwrap().text(target).unwrap();
        for needle in [
            want_feat,
            "@llvm.x86.ldtilecfg",
            "@llvm.x86.tileloadd64.internal",
            tdp,
            "@llvm.x86.tilestored64.internal",
            "@llvm.x86.tilerelease",
        ] {
            assert!(ir.contains(needle), "missing Intel AMX {needle} in {tag} IR");
        }
        assert_eq!(
            ir.matches("call void @llvm.x86.ldtilecfg(").count(),
            1,
            "{tag}: ldtilecfg must be hoisted once to kernel prologue"
        );
        assert_eq!(
            ir.matches("call void @llvm.x86.tilerelease()").count(),
            1,
            "{tag}: tilerelease must be hoisted once to kernel epilogue"
        );
        for bad in forbid_feats {
            assert!(!ir.contains(bad), "{tag} must not request unrelated feature {bad}");
        }
        clang_compile_check("x86_64-none-unknown-elf", &ir, tag);
        if let Some(asm) = clang_asm_check("x86_64-none-unknown-elf", &ir, tag) {
            let tdp_mnem = match tag {
                "intel_amx_bf16" => "tdpbf16ps",
                "intel_amx_f16" => "tdpfp16ps",
                "intel_amx_i8" => "tdpbssd",
                _ => unreachable!(),
            };
            assert!(asm.contains(tdp_mnem), "{tag}: asm missing {tdp_mnem}");
            // Every `ldtilecfg` (hoisted prologue + LLVM auto-tilecfg) must precede the first `tdp*`
            // and every `tilerelease` must follow the last `tilestored` (zero inside K-loops).
            let first_tdp = asm.find(tdp_mnem).expect("first tdp");
            let last_ldtilecfg = asm.rfind("ldtilecfg").expect("ldtilecfg in asm");
            assert!(last_ldtilecfg < first_tdp, "{tag}: ldtilecfg must stay hoisted before compute loop");
            let last_tilestore = asm.rfind("tilestored").expect("tilestored in asm");
            let first_tilerelease = asm.find("tilerelease").expect("tilerelease in asm");
            assert!(first_tilerelease > last_tilestore, "{tag}: tilerelease must stay hoisted after compute loop");
        }
    }

    // Explicit 2×2 (`32×32`, `rm=2, rn=2`) Intel AMX micro-tile check: verify `%tmm0`..`%tmm6`
    // register reuse and halved `tileloadd` count across `4` `tdpbf16ps` instructions per K-block.
    let ranked_2x2 = planner.gemm_ranked(1, 128, 128, 64, &Epilogue::DEFAULT);
    let cfg_2x2 = ranked_2x2
        .iter()
        .copied()
        .find(|c| c.core == Core::Warp && c.tile[0] == 32 && c.tile[1] == 32)
        .expect("Intel AMX 32x32 2x2 config");
    let spec_2x2 = super::gemm_spec(128, 128, 64).admitted(&planner, cfg_2x2).unwrap();
    let ir_2x2 = lower::standalone(gemm::<BF16>(&spec_2x2), &cfg_2x2.lowering(device)).unwrap().text(target).unwrap();
    assert_eq!(ir_2x2.matches("call void @llvm.x86.ldtilecfg(").count(), 1, "intel_amx_2x2: hoisted ldtilecfg");
    assert_eq!(ir_2x2.matches("call void @llvm.x86.tilerelease()").count(), 1, "intel_amx_2x2: hoisted tilerelease");
    if let Some(asm) = clang_asm_check("x86_64-none-unknown-elf", &ir_2x2, "intel_amx_bf16_2x2") {
        assert!(asm.contains("tdpbf16ps"), "intel_amx_2x2: asm missing tdpbf16ps");
        for reg in ["%tmm0", "%tmm1", "%tmm2", "%tmm3", "%tmm4", "%tmm5", "%tmm6"] {
            assert!(asm.contains(reg), "intel_amx_2x2: expected 2x2 tile register {reg} in asm");
        }
        let first_tdp = asm.find("tdpbf16ps").expect("first tdpbf16ps");
        let last_ldtilecfg = asm.rfind("ldtilecfg").expect("ldtilecfg");
        assert!(last_ldtilecfg < first_tdp, "intel_amx_2x2: ldtilecfg must precede compute loop");
        let last_tilestore = asm.rfind("tilestored").expect("tilestored");
        let first_tilerelease = asm.find("tilerelease").expect("tilerelease");
        assert!(first_tilerelease > last_tilestore, "intel_amx_2x2: tilerelease must follow compute loop");
    }

    // Intel AMX attention (bf16) + explicit `b_is_reg` (`Place::Reg` B operand, both `b_t` orientations).
    let fa_ranked = planner.attention_ranked(4, 64, 64, 64, false, false);
    let fa_cfg = fa_ranked.iter().copied().find(|c| c.core == Core::Warp).expect("Intel AMX Warp cfg");
    let fa_spec = attn_spec(64, 64, 4, 4, 64, AttnMask::default()).admitted(&planner, fa_cfg).unwrap();
    let fa_ir = lower::render(fa_kernel::<BF16>(&fa_spec), &fa_cfg.lowering(device)).expect("Intel AMX attn renders");
    assert!(fa_ir.contains("@llvm.x86.tdpbf16ps.internal("));
    assert_eq!(fa_ir.matches("call void @llvm.x86.ldtilecfg(").count(), 1, "intel_amx_attn: hoisted ldtilecfg");
    assert_eq!(fa_ir.matches("call void @llvm.x86.tilerelease()").count(), 1, "intel_amx_attn: hoisted tilerelease");
    clang_compile_check("x86_64-none-unknown-elf", &fa_ir, "intel_amx_attn");

    for b_t in [true, false] {
        let prog = Kernel::record("intel_amx_b_reg", |k| {
            k.warps(1);
            let a = k.input::<BF16>("a", 16 * 32);
            let b = k.input::<BF16>("b", 16 * 32);
            let c = k.output::<F32>("c", 16 * 16);
            let va = k.view(a, 0, [32, 1], Shape::new(16, 32), [None, None]);
            let vb = if b_t {
                k.view(b, 0, [32, 1], Shape::new(16, 32), [None, None])
            } else {
                k.view(b, 0, [16, 1], Shape::new(32, 16), [None, None])
            };
            let (ra, rb) = (k.load(va), k.load(vb));
            let acc = k.zeros::<F32>(Shape::new(16, 16));
            let out = k.mma::<BF16, _, _>(acc, ra, false, rb, b_t);
            let vc = k.view(c, 0, [16, 1], Shape::new(16, 16), [None, None]);
            k.store(vc, *out);
        });
        let ir = lower::standalone(prog, &Lowering::new(device)).unwrap().text(target).unwrap();
        assert!(ir.contains("@llvm.x86.tdpbf16ps.internal("), "missing tdpbf16ps for b_is_reg b_t={b_t}");
        clang_compile_check("x86_64-none-unknown-elf", &ir, &format!("intel_amx_b_reg_bt_{b_t}"));
    }
}

#[test]
fn cpu_tk_norm_lowers_compact_non_streaming_vector_ir() {
    let planner = cpu_planner(&sme2_profile());
    let device = &planner.device;
    let target = &device.target;

    for kind in [Norm::Rms, Norm::Layer] {
        let spec = NormSpec {
            norm: kind,
            rows: 32,
            d: 768,
            batch: crate::kernels::Batch::Static(2),
            live_rows: None,
            eps: 1e-5,
            residual: true,
            bias: kind == Norm::Layer,
            cfg: NormCfg { br: 1 },
        };
        let lowered = lower::standalone(norm_kernel::<F32>(&spec), &Lowering::new(device)).expect("norm lowers");
        let ir = lowered.text(target).expect("norm renders");
        assert!(!ir.contains("@llvm.aarch64.sme."), "row norm should stay in native SIMD (non-streaming)");
        assert!(!ir.contains("aarch64_pstate_sm_body"), "row norm should not enter streaming SME mode");
        assert!(ir.contains("<4 x float>"), "non-streaming norm should vectorize at 128-bit NEON width (<4 x float>)");
        assert!(!ir.contains("<16 x float>"), "non-streaming norm must not widen to 512-bit SME SVL (<16 x float>)");
        assert!(lowered.instructions() < 512, "rolled norm IR should stay compact, got {}", lowered.instructions());
    }

    // Auxiliary non-streaming nearest kernels on an SME2 target must also stay
    // at native NEON `<4 x float>` width (never streaming `<16 x float>`).
    let select = select_spec(64, 128, 8, Metric::SquaredL2, true);
    let rescore = RescoreSpec {
        n: 64,
        m: 128,
        d: 64,
        cols: 16,
        metric: Metric::SquaredL2,
        floors: Floors::default(),
        live: Live::default(),
    };
    let gemv_spec = nearest_spec(4, 128, 64, ScalarDType::Float32, Metric::SquaredL2, 8);
    for (tag, prog) in [
        ("nearest_select_single", nearest_select_for(&select, true)),
        ("nearest_rescore_single", nearest_rescore_for(&rescore, 1)),
        ("nearest_gemv_f32", nearest_gemv_for::<F32>(&gemv_spec, true)),
    ] {
        let ir = lower::standalone(prog, &Lowering::new(device)).expect(tag).text(target).expect(tag);
        assert!(!ir.contains("aarch64_pstate_sm_body"), "{tag} must stay non-streaming");
        assert!(ir.contains("<4 x float>"), "{tag} must use native 128-bit NEON (<4 x float>)");
        assert!(!ir.contains("<16 x float>"), "{tag} must not use streaming SVL width (<16 x float>)");
    }
}

#[test_case(DType::Float32, 2, 19, 768, 1e-4; "f32 2x19x768")]
#[test_case(DType::Float32, 1, 7, 64, 1e-4; "f32 1x7x64")]
#[test_case(DType::Float16, 2, 13, 384, 2e-2; "f16 2x13x384")]
#[test_case(DType::BFloat16, 2, 17, 1024, 3e-2; "bf16 2x17x1024")]
fn live_cpu_tk_norms_match_graph_reference(dtype: DType, b: usize, t: usize, d: usize, tol: f64) {
    with_cpu_untuned(|| {
        let x = make_tensor(&det_f32(b * t * d, 11, 0.5), &[b, t, d], dtype.clone());
        let res = make_tensor(&det_f32(b * t * d, 17, 0.5), &[b, t, d], dtype.clone());
        let w = make_tensor(&det_f32(d, 23, 0.5), &[d], dtype.clone());
        let bias = make_tensor(&det_f32(d, 29, 0.3), &[d], dtype.clone());
        realize_lowp(&dtype, &[&x, &res, &w, &bias]);

        let got_rms = rms_norm(&x, &w, 1e-5).expect("tk CPU rms_norm");
        assert!(matches!(chosen(), Some(Chosen::Kernel { op: "rms_norm", .. })), "got {:?}", chosen());
        let want_rms = crate::ops::norm::graph(Norm::Rms, &x, None, &w, None, 1e-5).unwrap().1;
        super::assert_rel_close(
            &format!("rms {dtype:?} {d}"),
            &cpu_plan_eval(&got_rms),
            &cpu_plan_eval(&want_rms),
            tol,
        );

        let (got_s, got_y) = add_rms_norm(&x, &res, &w, 1e-5).expect("tk CPU add_rms_norm");
        assert!(matches!(chosen(), Some(Chosen::Kernel { op: "rms_norm", .. })));
        let (want_s, want_y) = crate::ops::norm::graph(Norm::Rms, &x, Some(&res), &w, None, 1e-5).unwrap();
        super::assert_rel_close(
            &format!("add_rms sum {dtype:?} {d}"),
            &cpu_plan_eval(&got_s),
            &cpu_plan_eval(&want_s.unwrap()),
            tol,
        );
        super::assert_rel_close(
            &format!("add_rms y {dtype:?} {d}"),
            &cpu_plan_eval(&got_y),
            &cpu_plan_eval(&want_y),
            tol,
        );

        let got_ln = layer_norm(&x, &w, Some(&bias), 1e-5).expect("tk CPU layer_norm");
        assert!(matches!(chosen(), Some(Chosen::Kernel { op: "layer_norm", .. })), "got {:?}", chosen());
        let want_ln = crate::ops::norm::graph(Norm::Layer, &x, None, &w, Some(&bias), 1e-5).unwrap().1;
        super::assert_rel_close(&format!("ln {dtype:?} {d}"), &cpu_plan_eval(&got_ln), &cpu_plan_eval(&want_ln), tol);

        let (got_ls, got_ly) = add_layer_norm(&x, &res, &w, Some(&bias), 1e-5).expect("tk CPU add_layer_norm");
        assert!(matches!(chosen(), Some(Chosen::Kernel { op: "layer_norm", .. })));
        let (want_ls, want_ly) = crate::ops::norm::graph(Norm::Layer, &x, Some(&res), &w, Some(&bias), 1e-5).unwrap();
        super::assert_rel_close(
            &format!("add_ln sum {dtype:?} {d}"),
            &cpu_plan_eval(&got_ls),
            &cpu_plan_eval(&want_ls.unwrap()),
            tol,
        );
        super::assert_rel_close(
            &format!("add_ln y {dtype:?} {d}"),
            &cpu_plan_eval(&got_ly),
            &cpu_plan_eval(&want_ly),
            tol,
        );
    });
}

#[test_case(DType::Float32, 1e-4; "f32")]
#[test_case(DType::Float16, 2e-2; "f16")]
#[test_case(DType::BFloat16, 3e-2; "bf16")]
fn live_cpu_tk_heads_matches_graph_reference(dtype: DType, tol: f64) {
    with_cpu_untuned(|| {
        let (b, t, nh, nkv, d) = (2, 11, 6, 2, 64);
        let slots = nh + 2 * nkv;
        let qkv = make_tensor(&det_f32(b * t * slots * d, 31, 0.4), &[b, t, slots * d], dtype.clone());
        let q_w = make_tensor(&det_f32(d, 37, 0.5), &[d], dtype.clone());
        let k_w = make_tensor(&det_f32(d, 41, 0.5), &[d], dtype.clone());
        let cos = make_tensor(&det_f32(t * (d / 2), 43, 0.8), &[1, t, 1, d / 2], dtype.clone());
        let sin = make_tensor(&det_f32(t * (d / 2), 47, 0.8), &[1, t, 1, d / 2], dtype.clone());
        realize_lowp(&dtype, &[&qkv, &q_w, &k_w, &cos, &sin]);
        let opts = Qkv {
            heads: nh,
            kv_heads: nkv,
            head_dim: d,
            q_norm: Some(&q_w),
            k_norm: Some(&k_w),
            eps: 1e-5,
            rope: Some((&cos, &sin)),
        };
        let (gq, gk, gv) = heads(&qkv, opts).expect("tk CPU heads");
        assert!(matches!(chosen(), Some(Chosen::Kernel { op: "heads", family: "heads", .. })), "got {:?}", chosen());
        let (wq, wk, wv) = crate::ops::heads::graph(&qkv, opts).expect("graph heads");
        super::assert_rel_close(&format!("heads q {dtype:?}"), &cpu_plan_eval(&gq), &cpu_plan_eval(&wq), tol);
        super::assert_rel_close(&format!("heads k {dtype:?}"), &cpu_plan_eval(&gk), &cpu_plan_eval(&wk), tol);
        super::assert_rel_close(&format!("heads v {dtype:?}"), &cpu_plan_eval(&gv), &cpu_plan_eval(&wv), tol);
    });
}

#[test]
fn cpu_tk_attention_lowers_across_simd_sme_and_amx() {
    // ARM SME (d = 64 and d = 128 for multi-pass ZA chunking, f32/f16/bf16)
    let sme = cpu_planner(&sme2_profile());
    for d in [64usize, 128] {
        let ranked = sme.attention_ranked(12, 96, 96, d, true, false);
        let sme_cfg = ranked.iter().copied().find(|c| c.core == Core::Warp).expect("SME Warp cfg");
        let spec = attn_spec(96, 96, 12, 4, d, AttnMask { causal: true, key_lens: true, ..AttnMask::default() })
            .admitted(&sme, sme_cfg)
            .expect("admitted SME attention");
        for (tag, prog, want_needle) in [
            ("f32", fa_kernel::<F32>(&spec), "@llvm.aarch64.sme.mopa.nxv4f32("),
            ("f16", fa_kernel::<F16>(&spec), "@llvm.aarch64.sve.zip1.nxv8f16("),
            ("bf16", fa_kernel::<BF16>(&spec), "@llvm.aarch64.sve.zip1.nxv8bf16("),
        ] {
            let ir = lower::render(prog, &sme_cfg.lowering(&sme.device)).expect("SME attention renders");
            assert!(ir.contains(want_needle), "expected {want_needle} for SME {tag} d={d}");
            assert!(ir.contains("vscale_range(4,4)"), "expected vscale_range(4,4) for SVL=64B SME {tag}");
            assert!(!ir.contains("@llvm.exp2."), "SME {tag} attention must use inline vector exp2, not libm");
        }
    }

    // Portable SIMD (f32, non-streaming, inline exp2)
    let simd = cpu_planner(&synthetic_profile(CpuArchKind::AArch64, 16, 32, 8));
    let ranked = simd.attention_ranked(4, 48, 48, 64, false, false);
    assert!(!ranked.is_empty(), "SIMD attention ranked");
    let spec = attn_spec(48, 48, 4, 4, 64, AttnMask::default()).admitted(&simd, ranked[0]).unwrap();
    let ir = lower::render(fa_kernel::<F32>(&spec), &Lowering::new(&simd.device)).expect("SIMD attention renders");
    assert!(ir.contains("@llvm.fmuladd.v4f32("), "expected 4-wide SIMD fmuladd in attention IR");
    assert!(!ir.contains("@llvm.exp2."), "SIMD attention must use inline vector exp2, not libm");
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
        let q = make_tensor(&det_f32(b * t * nh * d, 101, 0.3), &[b, t, nh, d], dtype.clone());
        let k = make_tensor(&det_f32(b * tk * nkv * d, 103, 0.3), &[b, tk, nkv, d], dtype.clone());
        let v = make_tensor(&det_f32(b * tk * nkv * d, 107, 0.3), &[b, tk, nkv, d], dtype.clone());
        let lens_vals: Vec<i32> = (0..b).map(|i| ((tk * (i + 1)) / (b + 1)).max(1) as i32).collect();
        let lens = Tensor::from_slice(&lens_vals);
        let bias = with_bias.then(|| make_tensor(&det_f32(b * nh * t * tk, 109, 0.2), &[b, nh, t, tk], dtype.clone()));
        let mut to_realize: Vec<&Tensor> = vec![&q, &k, &v];
        if let Some(ref b_t) = bias {
            to_realize.push(b_t);
        }
        realize_lowp(&dtype, &to_realize);
        let opts = Attn { causal, keys: KeyMask::Lens(&lens), bias: bias.as_ref(), ..Attn::default() };
        let got_t = attention(&q, &k, &v, opts).expect("tk CPU attention");
        assert!(
            matches!(chosen(), Some(Chosen::Kernel { op: "attention", family: "flash_attention", .. })),
            "expected TK flash_attention on CPU, got {:?}",
            chosen()
        );
        let want_t = crate::ops::attention::graph(&q, &k, &v, opts).expect("graph attention");
        super::assert_rel_close(
            &format!("attn {dtype:?} {b}x{t}x{tk} d={d}"),
            &cpu_plan_eval(&got_t),
            &cpu_plan_eval(&want_t),
            tol,
        );
    });
}

#[test]
fn live_cpu_tk_attention_splits_and_conv2d_f32_match_graph_reference() {
    with_cpu_untuned(|| {
        let (b, t, tk, nh, nkv, d) = (1, 16, 128, 4, 2, 64);
        let q = make_tensor(&det_f32(b * t * nh * d, 211, 0.3), &[b, t, nh, d], DType::Float32);
        let k = make_tensor(&det_f32(b * tk * nkv * d, 223, 0.3), &[b, tk, nkv, d], DType::Float32);
        let v = make_tensor(&det_f32(b * tk * nkv * d, 227, 0.3), &[b, tk, nkv, d], DType::Float32);
        let opts = Attn { splits: Some(2), ..Attn::default() };
        let got = attention(&q, &k, &v, opts).expect("tk CPU split attention");
        assert!(matches!(chosen(), Some(Chosen::Kernel { op: "attention", family: "flash_attention", .. })));
        let want = crate::ops::attention::graph(&q, &k, &v, opts).expect("graph attention");
        super::assert_rel_close("attn split=2", &cpu_plan_eval(&got), &cpu_plan_eval(&want), 1e-4);

        let x = make_tensor(&det_f32(16 * 16 * 32, 307, 0.3), &[1, 16, 16, 32], DType::Float32);
        let w = make_tensor(&det_f32(32 * 3 * 3 * 32, 311, 0.2), &[32, 3, 3, 32], DType::Float32);
        let bias = make_tensor(&det_f32(32, 313, 0.1), &[32], DType::Float32);
        let c_opts = Conv { pad: [1, 1], bias: Some(&bias), act: Act::Silu, ..Conv::default() };
        let got_c = conv2d(&x, &w, c_opts.clone()).expect("tk CPU conv2d f32");
        assert!(
            matches!(chosen(), Some(Chosen::Kernel { op: "conv2d", family: "conv", .. })),
            "expected TK conv on CPU, got {:?}",
            chosen()
        );
        let want_c = crate::ops::conv::graph(&x, &w, c_opts).expect("graph conv2d");
        super::assert_rel_close("conv2d f32", &cpu_plan_eval(&got_c), &cpu_plan_eval(&want_c), 1e-4);
    });
}

#[test]
fn cpu_tk_nearest_and_narrow_k_lower_across_sme_amx_and_simd() {
    let sme = cpu_planner(&sme2_profile());
    assert!(sme.device.target.supports_nearest());

    // SME2 nearest lowering: f32, f16, and i8 (smopa) plus merge, select, rescore.
    for (dtype, needle) in [
        (ScalarDType::Float32, "@llvm.aarch64.sme.mopa.nxv4f32("),
        (ScalarDType::Float16, "@llvm.aarch64.sme.mopa.wide.nxv8f16("),
        (ScalarDType::Int8, "@llvm.aarch64.sme.smopa.wide.nxv16i8("),
    ] {
        let base = nearest_spec(256, 128, 64, dtype, Metric::SquaredL2, 1);
        let ranked = sme.nearest_ranked(base.problem());
        let warp_cfg = ranked.iter().copied().find(|c| c.core == Core::Warp).expect("SME Warp nearest config");
        let spec = base.admitted(&sme, warp_cfg).expect("admitted SME nearest");
        let prog = match dtype {
            ScalarDType::Float32 => nearest_kernel::<F32>(&spec),
            ScalarDType::Float16 => nearest_kernel::<F16>(&spec),
            ScalarDType::Int8 => nearest_kernel::<I8>(&spec),
            _ => unreachable!(),
        };
        let ir = lower::render(prog, &spec.cfg().lowering(&sme.device)).expect("SME nearest renders");
        assert!(ir.contains(needle), "expected {needle} in SME nearest {dtype:?} IR");
    }

    let merge = NearestMergeSpec { n: 64, splits: 2, metric: Metric::SquaredL2, k: 8, live: Live::default() };
    let _ = lower::render(nearest_merge_for(&merge, 1), &Lowering::new(&sme.device)).expect("CPU nearest_merge");
    let select = select_spec(64, 128, 8, Metric::SquaredL2, true);
    let _ = lower::render(nearest_select(&select), &Lowering::new(&sme.device)).expect("CPU nearest_select");
    let _ = lower::render(nearest_select_for(&select, true), &Lowering::new(&sme.device)).expect("CPU select single");

    // Interpreter + live CPU check of single-lane `nearest_select_for` across k=1, 8, 16, 32, 48.
    for (cols, k, first) in
        [(32, 1, true), (35, 8, true), (64, 16, true), (80, 32, true), (80, 48, true), (40, 8, false)]
    {
        let n = 3;
        let scores: Vec<f64> = det_f32(n * cols, 701 + k as u64, 5.0).into_iter().map(f64::from).collect();
        let spec = select_spec(n, cols, k, Metric::NegDot, first);
        let mut params = vec![scores.clone(), vec![0.0, 1.0]];
        if !first {
            params.push(vec![100.0; n * k]);
            params.push(vec![-1.0; n * k]);
        }
        params.push(vec![0.0; n * k]);
        params.push(vec![0.0; n * k]);
        let prog = nearest_select_for(&spec, true);
        let got = interp::run(&prog, params.clone(), &[]).expect("interp single-lane select");
        let check_sel = |what: &str, out: &[Vec<f64>]| {
            let (got_s, got_i) = (&out[out.len() - 2], &out[out.len() - 1]);
            for r in 0..n {
                let mut pairs: Vec<(f64, usize)> = (0..cols).map(|c| (scores[r * cols + c], c)).collect();
                pairs.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
                for slot in 0..k {
                    let (ws, wi) = pairs[slot];
                    let (gs, gi) = (got_s[r * k + slot], got_i[r * k + slot]);
                    assert!(
                        (gs - ws).abs() <= 1e-5 && gi == wi as f64,
                        "{what} select cols={cols} k={k} first={first} row={r} slot={slot}: got=({gs},{gi}), want=({ws},{wi})"
                    );
                }
            }
        };
        check_sel("interp", &got);
        with_cpu_untuned(|| {
            if let Some(planner) = crate::ops::planner(&DeviceSpec::cpu()) {
                let dev_out: Vec<Vec<f64>> = super::targets::on_device(prog, &Lowering::new(&planner.device), &params)
                    .into_iter()
                    .map(|o| o.unwrap_or_default())
                    .collect();
                check_sel("device", &dev_out);
            }
        });
    }

    // Narrow-K GEMM (`K = 16` < SME2 16-bit atom `k = 32`) falls back to `Core::Wide` SIMD.
    let narrow_ranked = sme.gemm_ranked(1, 32, 32, 16, &Epilogue::DEFAULT);
    assert_eq!(narrow_ranked[0].core, Core::Wide);
    let narrow_spec = super::gemm_spec(32, 32, 16).admitted(&sme, narrow_ranked[0]).unwrap();
    let narrow_ir =
        lower::render(gemm::<F16>(&narrow_spec), &narrow_spec.cfg().lowering(&sme.device)).expect("narrow-K lowers");
    assert!(narrow_ir.contains("@llvm.fmuladd.v4f32("));

    // Portable SIMD Int8 + f32 nearest lowering.
    let simd = cpu_planner(&synthetic_profile(CpuArchKind::AArch64, 16, 32, 8));
    for dtype in [ScalarDType::Float32, ScalarDType::Int8] {
        let base = nearest_spec(64, 128, 64, dtype, Metric::NegDot, 1);
        let ranked = simd.nearest_ranked(base.problem());
        let spec = base.admitted(&simd, ranked[0]).unwrap();
        let prog = if dtype == ScalarDType::Int8 { nearest_kernel::<I8>(&spec) } else { nearest_kernel::<F32>(&spec) };
        let _ = lower::render(prog, &Lowering::new(&simd.device)).expect("SIMD nearest renders");
    }
}

fn host_ref_nearest(
    x: &[f32],
    c: &[f32],
    n: usize,
    m: usize,
    d: usize,
    k: usize,
    metric: Metric,
) -> (Vec<f32>, Vec<i32>) {
    let mut scores = Vec::with_capacity(n * k);
    let mut indices = Vec::with_capacity(n * k);
    let c_sq: Vec<f64> =
        (0..m).map(|j| c[j * d..(j + 1) * d].iter().map(|&v| f64::from(v) * f64::from(v)).sum()).collect();
    for i in 0..n {
        let xi = &x[i * d..(i + 1) * d];
        let x_sq: f64 = xi.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
        let mut row: Vec<(f32, i32)> = (0..m)
            .map(|j| {
                let cj = &c[j * d..(j + 1) * d];
                let dot: f64 = xi.iter().zip(cj).map(|(&a, &b)| f64::from(a) * f64::from(b)).sum();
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
        let make_rows = |rows: usize, seed: u64| -> Tensor {
            if dtype == DType::Int8 {
                let vals: Vec<i8> = det_f32(rows * d, seed, 12.0).into_iter().map(|v| v.round() as i8).collect();
                Tensor::from_slice(&vals).try_reshape([rows as isize, d as isize]).unwrap()
            } else {
                make_tensor(&det_f32(rows * d, seed, 0.5), &[rows, d], dtype.clone())
            }
        };
        let x = make_rows(n, 401);
        let c = make_rows(m, 409);
        let row_floor = with_floors.then(|| Tensor::from_slice(det_f32(n, 419, 1.0)));
        let col_floor = with_floors.then(|| Tensor::from_slice(det_f32(m, 421, 1.0)));
        let row_group = with_groups.then(|| Tensor::from_slice((0..n).map(|i| (i % 5) as i32).collect::<Vec<_>>()));
        let col_group = with_groups.then(|| Tensor::from_slice((0..m).map(|j| (j % 5) as i32).collect::<Vec<_>>()));
        let groups = row_group.as_ref().zip(col_group.as_ref());
        realize_lowp(&dtype, &[&x, &c]);
        let opts = Nearest { metric, row_floor: row_floor.as_ref(), col_floor: col_floor.as_ref(), groups };
        let (got_s, got_i) = if k == 1 {
            nearest(&x, &c, opts).expect("tk CPU nearest")
        } else {
            k_nearest(&x, &c, k, opts).expect("tk CPU k_nearest")
        };
        assert!(
            matches!(chosen(), Some(Chosen::Kernel { op: "nearest", family: "nearest", .. })),
            "expected TK nearest on CPU, got {:?}",
            chosen()
        );
        let (gs, gi) = (cpu_plan_eval(&got_s), cpu_plan_eval_i32(&got_i));
        let (ws, wi) = if (k > 8 || k > m) && !with_floors && !with_groups && dtype == DType::Float32 {
            host_ref_nearest(&x.to_vec::<f32>().unwrap(), &c.to_vec::<f32>().unwrap(), n, m, d, k, metric)
        } else {
            let (want_s, want_i) = if k == 1 {
                crate::ops::nearest::graph(&x, &c, opts).expect("graph nearest")
            } else {
                crate::ops::nearest::graph_k(&x, &c, k, opts).expect("graph k_nearest")
            };
            (cpu_plan_eval(&want_s), cpu_plan_eval_i32(&want_i))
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
        let x = make_tensor(&det_f32(n * d, 503, 0.5), &[n, d], DType::Float32);
        let c = make_tensor(&det_f32(m * d, 509, 0.5), &[m, d], DType::Float32);
        let x8 = Quantized::new(&x).expect("quantize x");
        let c8 = Quantized::new(&c).expect("quantize c");
        assert!(x8.sq_norm.is_some() && c8.sq_norm.is_some(), "Quantized::new populates sq_norm");
        x8.realize().expect("realize x8");
        c8.realize().expect("realize c8");

        for (metric, search) in [
            (Metric::SquaredL2, Search::Int8),
            (Metric::NegDot, Search::Int8),
            (Metric::NegDot, Search::Half(ScalarDType::Float16)),
            (Metric::SquaredL2, Search::Auto),
        ] {
            let opts = Nearest { metric, ..Nearest::default() };
            let rerank = Rerank { margin: 24, x8: Some(&x8), c8: Some(&c8), search };
            let (got_s, got_i) = k_nearest_reranked(&x, &c, k, opts, rerank).expect("tk CPU k_nearest_reranked");
            assert!(
                matches!(chosen(), Some(Chosen::Kernel { op: "k_nearest_reranked", family: "nearest", .. })),
                "expected TK k_nearest_reranked on CPU for n={n} {search:?}, got {:?}",
                chosen()
            );
            let (want_s, want_i) = crate::ops::nearest::graph_k(&x, &c, k, opts).expect("graph k_nearest");
            super::assert_rel_close(
                &format!("reranked n={n} {metric:?} {search:?}"),
                &cpu_plan_eval(&got_s),
                &cpu_plan_eval(&want_s),
                1e-4,
            );
            assert_eq!(cpu_plan_eval_i32(&got_i), cpu_plan_eval_i32(&want_i));
        }
    });
}

#[test]
fn live_cpu_tk_narrow_k_f16_linear_uses_wide_simd() {
    with_cpu_untuned(|| {
        let x = make_tensor(&det_f32(32 * 16, 601, 0.5), &[32, 16], DType::Float16);
        let w = make_tensor(&det_f32(32 * 16, 607, 0.5), &[32, 16], DType::Float16);
        realize_lowp(&DType::Float16, &[&x, &w]);
        let got = linear(&x, &w, Linear::default()).expect("narrow-K linear");
        assert!(matches!(chosen(), Some(Chosen::Kernel { op: "linear", family: "gemm", .. })), "got {:?}", chosen());
        let want = crate::ops::linear::graph(&x, &w, Linear::default()).expect("graph linear");
        super::assert_rel_close("narrow-K f16 linear", &cpu_plan_eval(&got), &cpu_plan_eval(&want), 2e-2);
    });
}

#[test_case(2; "nearest_gemv path")]
#[test_case(32; "matrix path")]
fn live_cpu_tk_nearest_symbolic_k_one_stays_2d(n: usize) {
    with_cpu_untuned(|| {
        let (m, d) = (64, 32);
        let x = make_tensor(&det_f32(n * d, 613, 0.5), &[n, d], DType::Float32);
        let c = make_tensor(&det_f32(m * d, 617, 0.5), &[m, d], DType::Float32);
        let k_var = Variable::new("k_one", 1, 1).bind(1).expect("bind k=1");
        let opts = Nearest { metric: Metric::SquaredL2, ..Nearest::default() };
        let (got_s, got_i) = k_nearest(&x, &c, k_var.as_sint(), opts).expect("symbolic k=1 k_nearest");
        assert_eq!(got_s.ndim().unwrap(), 2, "score must stay 2D [N, 1], not 3D [N, 1, 1]");
        assert_eq!(got_i.ndim().unwrap(), 2, "index must stay 2D [N, 1], not 3D [N, 1, 1]");
        assert_eq!(got_s.shape().unwrap().to_vec(), [n.into(), k_var.as_sint()]);
        assert_eq!(got_i.shape().unwrap().to_vec(), [n.into(), k_var.as_sint()]);
        let mut plan = Tensor::prepare_batch([&got_s, &got_i]).expect("prepare symbolic k=1");
        plan.execute_with_vars(&[("k_one", 1)]).expect("execute symbolic k=1");
        let (want_s, want_i) = crate::ops::nearest::graph_k(&x, &c, 1, opts).expect("graph k=1");
        let mut s_bytes = vec![0u8; n * 4];
        got_s.buffer().unwrap().copyout(&mut s_bytes).unwrap();
        let got_s_vals: Vec<f32> = s_bytes.as_chunks::<4>().0.iter().copied().map(f32::from_le_bytes).collect();
        let mut i_bytes = vec![0u8; n * 4];
        got_i.buffer().unwrap().copyout(&mut i_bytes).unwrap();
        let got_i_vals: Vec<i32> = i_bytes.as_chunks::<4>().0.iter().copied().map(i32::from_le_bytes).collect();
        super::assert_rel_close("symbolic k=1 scores", &got_s_vals, &cpu_plan_eval(&want_s), 1e-4);
        assert_eq!(got_i_vals, cpu_plan_eval_i32(&want_i));
    });
}

#[test]
fn cpu_tk_nearest_rescore_live_zero_and_unaligned_d() {
    let (n, m, d, cols) = (8, 16, 37, 4);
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
    let params = vec![x.clone(), c.clone(), idx.clone(), vec![-99.0; n * cols]];

    // `live.rows == 0`: must not compute negative `-1` index / OOB read or clobber output.
    let interp_zero = interp::run(&prog, params.clone(), &[("r", 0)]).expect("interp rescore r=0");
    assert!(interp_zero[3].iter().all(|&v| v == -99.0), "r=0 must execute no stores");

    // `live.rows == 5` at non-32-aligned `d = 37`: exact match on interpreter + live CPU.
    let live_r = 5;
    let mut want = vec![0.0f64; live_r * cols];
    for r in 0..live_r {
        for slot in 0..cols {
            let j = idx[r * cols + slot] as usize;
            want[r * cols + slot] = (0..d).map(|k| (x[r * d + k] - c[j * d + k]).powi(2)).sum();
        }
    }
    let interp_five = interp::run(&prog, params.clone(), &[("r", live_r as i64)]).expect("interp rescore r=5");
    super::assert_rel_close("rescore interp d=37", &interp_five[3][..live_r * cols], &want, 1e-4);

    with_cpu_untuned(|| {
        let planner = crate::ops::planner(&DeviceSpec::cpu()).expect("CPU planner");
        let lowering = Lowering::new(&planner.device);
        let dev_zero = super::targets::on_device_with(prog.clone(), &lowering, &params, &[("r", 0)]);
        assert!(dev_zero[3].as_ref().unwrap().iter().all(|&v| v == -99.0), "CPU rescore r=0 OOB/clobber");
        let dev_five = super::targets::on_device_with(prog, &lowering, &params, &[("r", live_r as i64)]);
        super::assert_rel_close("rescore device d=37", &dev_five[3].as_ref().unwrap()[..live_r * cols], &want, 1e-4);
    });
}

#[test_case(35, 1; "k1 argmin ignores NaN")]
#[test_case(35, 8; "k8 register topk ignores NaN")]
#[test_case(48, 16; "k16 seed_direct ignores NaN")]
#[test_case(50, 40; "k40 smem topk ignores NaN")]
fn cpu_tk_select_single_lane_ignores_nan_scores(cols: usize, k: usize) {
    let n = 2;
    let mut scores: Vec<f64> = det_f32(n * cols, 811 + k as u64, 5.0).into_iter().map(f64::from).collect();
    // Inject NaNs at the start of chunk 0, mid-chunk, and tail for every row.
    for r in 0..n {
        for pos in [0, 3, 15, 16, cols - 1] {
            if pos < cols {
                scores[r * cols + pos] = f64::NAN;
            }
        }
    }
    let spec = select_spec(n, cols, k, Metric::NegDot, true);
    let params = vec![scores.clone(), vec![0.0, 1.0], vec![0.0; n * k], vec![0.0; n * k]];
    let prog = nearest_select_for(&spec, true);
    let check = |what: &str, out: &[Vec<f64>]| {
        let (got_s, got_i) = (&out[2], &out[3]);
        for r in 0..n {
            let mut finite: Vec<(f64, usize)> = (0..cols)
                .filter_map(|c| (!scores[r * cols + c].is_nan()).then_some((scores[r * cols + c], c)))
                .collect();
            finite.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
            for slot in 0..k {
                let (ws, wi) = finite.get(slot).copied().unwrap_or((f64::INFINITY, usize::MAX));
                let (gs, gi) = (got_s[r * k + slot], got_i[r * k + slot]);
                let want_i = if wi == usize::MAX { -1.0 } else { wi as f64 };
                assert!(
                    (gs == ws || (gs - ws).abs() <= 1e-5) && gi == want_i,
                    "{what} NaN select cols={cols} k={k} row={r} slot={slot}: got=({gs},{gi}), want=({ws},{want_i})"
                );
            }
        }
    };
    check("interp", &interp::run(&prog, params.clone(), &[]).expect("interp NaN select"));
    with_cpu_untuned(|| {
        let planner = crate::ops::planner(&DeviceSpec::cpu()).expect("CPU planner");
        let dev_out: Vec<Vec<f64>> = super::targets::on_device(prog, &Lowering::new(&planner.device), &params)
            .into_iter()
            .map(|o| o.unwrap_or_default())
            .collect();
        check("device", &dev_out);
    });
}

#[test]
fn live_cpu_tk_nearest_op_ignores_nan_corpus_rows() {
    with_cpu_untuned(|| {
        let (n, m, d) = (2, 33, 32);
        let x_data = det_f32(n * d, 821, 0.5);
        let mut c_data = det_f32(m * d, 823, 0.5);
        // Poison several candidate rows with NaN.
        for bad_row in [0, 5, 16, 32] {
            c_data[bad_row * d] = f32::NAN;
        }
        let x = make_tensor(&x_data, &[n, d], DType::Float32);
        let c = make_tensor(&c_data, &[m, d], DType::Float32);
        let (gs_t, gi_t) = nearest(&x, &c, Nearest { metric: Metric::NegDot, ..Nearest::default() }).expect("nearest");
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
            assert!((gs[r] - ws).abs() <= 1e-4 * ws.abs().max(1.0), "row {r}: got {}, want {ws}", gs[r]);
            assert_eq!(gi[r], wi, "row {r}: valid finite best_idx must not be dropped by NaN rows");
        }
    });
}

#[test]
fn live_cpu_tk_nearest_int8_gemv_depth_guard() {
    with_cpu_untuned(|| {
        let opts = Nearest { metric: Metric::NegDot, ..Nearest::default() };
        // Within INT8_GEMV_MAX_D: takes `Way::Gemv`.
        let x_ok = Tensor::from_slice(vec![1i8; 64]).try_reshape([1isize, 64]).unwrap();
        let c_ok = Tensor::from_slice(vec![1i8; 64]).try_reshape([1isize, 64]).unwrap();
        let _ = nearest(&x_ok, &c_ok, opts).expect("int8 within guard");
        assert!(format!("{:?}", chosen()).contains("Gemv"), "d=64 int8 should use Way::Gemv, got {:?}", chosen());

        // Above INT8_GEMV_MAX_D: must NOT take `Way::Gemv` (avoids i32 dot overflow).
        let over_d = INT8_GEMV_MAX_D + 1;
        let x_over = Tensor::from_slice(vec![1i8; over_d]).try_reshape([1isize, over_d as isize]).unwrap();
        let c_over = Tensor::from_slice(vec![1i8; over_d]).try_reshape([1isize, over_d as isize]).unwrap();
        let _ = nearest(&x_over, &c_over, opts).expect("int8 over guard");
        assert!(
            !format!("{:?}", chosen()).contains("Gemv"),
            "d={} > INT8_GEMV_MAX_D must not choose Way::Gemv, got {:?}",
            over_d,
            chosen()
        );
    });
}

#[test]
fn live_cpu_tk_auto_vs_simd_parity() {
    with_cpu_untuned(|| {
        let Ok(profile) = CpuNodeProfile::probe(0) else {
            return;
        };
        let auto = cpu_planner(&profile);
        let mut simd_profile = profile.clone();
        simd_profile.isa.matrix = CpuMatrixIsa::None;
        let simd = cpu_planner(&simd_profile);

        // 1. GEMM parity (f32 and f16).
        for (dtype, tol) in [(ScalarDType::Float32, 1e-4), (ScalarDType::Float16, 2e-2)] {
            let (m, n, k) = (32, 32, 64);
            let a_cfg = auto.gemm_ranked(1, m, n, k, &Epilogue::DEFAULT)[0];
            let s_cfg = simd.gemm_ranked(1, m, n, k, &Epilogue::DEFAULT)[0];
            let a_spec = super::gemm_spec(m, n, k).admitted(&auto, a_cfg).unwrap();
            let s_spec = super::gemm_spec(m, n, k).admitted(&simd, s_cfg).unwrap();
            let (a_prog, s_prog) = match dtype {
                ScalarDType::Float32 => (gemm::<F32>(&a_spec), gemm::<F32>(&s_spec)),
                ScalarDType::Float16 => (gemm::<F16>(&a_spec), gemm::<F16>(&s_spec)),
                _ => unreachable!(),
            };
            let mut seed = 901u64;
            let params = vec![
                super::rounded(dtype, m * k, &mut seed, |x| x * 0.4),
                super::rounded(dtype, n * k, &mut seed, |x| x * 0.4),
                vec![0.0; m * n],
            ];
            let out_a = super::targets::on_device(a_prog, &a_cfg.lowering(&auto.device), &params)[2].clone().unwrap();
            let out_s = super::targets::on_device(s_prog, &s_cfg.lowering(&simd.device), &params)[2].clone().unwrap();
            super::assert_rel_close(&format!("auto vs simd gemm {dtype:?}"), &out_a, &out_s, tol);
        }

        // 2. Attention parity (f32 causal GQA).
        let (t, tk, nh, nkv, d) = (32, 32, 4, 2, 64);
        let mask = AttnMask { causal: true, ..AttnMask::default() };
        let a_cfg = auto.attention_ranked(nh, t, tk, d, true, false)[0];
        let s_cfg = simd.attention_ranked(nh, t, tk, d, true, false)[0];
        let a_spec = attn_spec(t, tk, nh, nkv, d, mask).admitted(&auto, a_cfg).unwrap();
        let s_spec = attn_spec(t, tk, nh, nkv, d, mask).admitted(&simd, s_cfg).unwrap();
        let mut seed = 919u64;
        let params = vec![
            super::rounded(ScalarDType::Float32, t * nh * d, &mut seed, |x| x * 0.3),
            super::rounded(ScalarDType::Float32, tk * nkv * d, &mut seed, |x| x * 0.3),
            super::rounded(ScalarDType::Float32, tk * nkv * d, &mut seed, |x| x * 0.3),
            vec![0.0; t * nh * d],
        ];
        let out_a = super::targets::on_device(fa_kernel::<F32>(&a_spec), &a_cfg.lowering(&auto.device), &params)[3]
            .clone()
            .unwrap();
        let out_s = super::targets::on_device(fa_kernel::<F32>(&s_spec), &s_cfg.lowering(&simd.device), &params)[3]
            .clone()
            .unwrap();
        super::assert_rel_close("auto vs simd attention f32", &out_a, &out_s, 1e-4);

        // 3. Nearest parity (f32 k=1 NegDot, tiled matrix-core vs tiled SIMD).
        let base_spec = nearest_spec(48, 64, 64, ScalarDType::Float32, Metric::NegDot, 1);
        let a_cfg = auto
            .nearest_ranked(base_spec.problem())
            .iter()
            .copied()
            .find(|c| !c.is_gemv())
            .expect("tiled auto nearest cfg");
        let s_cfg = simd
            .nearest_ranked(base_spec.problem())
            .iter()
            .copied()
            .find(|c| !c.is_gemv())
            .expect("tiled simd nearest cfg");
        let mut seed = 929u64;
        let params = vec![
            super::rounded(ScalarDType::Float32, 48 * 64, &mut seed, |x| x * 0.5),
            super::rounded(ScalarDType::Float32, 64 * 64, &mut seed, |x| x * 0.5),
            vec![0.0; 48],
            vec![0.0; 48],
        ];
        let a_nspec = base_spec.clone().admitted(&auto, a_cfg).unwrap();
        let s_nspec = base_spec.admitted(&simd, s_cfg).unwrap();
        let out_a = super::targets::on_device(nearest_kernel::<F32>(&a_nspec), &a_cfg.lowering(&auto.device), &params);
        let out_s = super::targets::on_device(nearest_kernel::<F32>(&s_nspec), &s_cfg.lowering(&simd.device), &params);
        super::assert_rel_close(
            "auto vs simd nearest f32 scores",
            out_a[2].as_ref().unwrap(),
            out_s[2].as_ref().unwrap(),
            1e-4,
        );
        assert_eq!(out_a[3], out_s[3], "auto vs simd nearest f32 indices");
    });
}

#[test]
fn live_cpu_tk_wall_clock_tuning_times_and_caches() {
    // 1. `tune::run` returns `Some(duration)` on a synchronous CPU ExecutionPlan.
    with_cpu_untuned(|| {
        let x = make_tensor(&det_f32(32 * 32, 937, 0.3), &[32, 32], DType::Float32);
        let w = make_tensor(&det_f32(32 * 32, 941, 0.3), &[32, 32], DType::Float32);
        let y = linear(&x, &w, Linear::default()).expect("tk CPU linear");
        let plan = y.prepare().expect("prepare CPU plan");
        let dur = crate::tune::run(&plan);
        assert!(dur.is_some(), "tune::run must measure wall-clock duration on CPU plans, got None");
    });

    // 2. `tune::scoped(true, ...)` times, picks, and persists a choice in a scratch TuneStore.
    with_cpu(true, || {
        let scratch = super::Scratch::new("cpu-wall-tune");
        let store = crate::tune::TuneStore::at(Some(scratch.to_path_buf()));
        let planner = crate::ops::planner(&DeviceSpec::cpu()).expect("CPU planner");
        let ranked = planner.gemm_ranked(1, 32, 32, 32, &Epilogue::DEFAULT);
        let spec = super::gemm_spec(32, 32, 32);
        let pick1 = crate::ops::tuned::gemm_probe(&store, &planner, DType::Float32, &ranked, spec.clone()).cfg();
        let pick2 = crate::ops::tuned::gemm_probe(&store, &planner, DType::Float32, &ranked, spec).cfg();
        assert_eq!(pick1, pick2, "cached CPU tune choice must be stable");
        let persisted = std::fs::read_dir(&*scratch)
            .expect("read scratch tune dir")
            .filter_map(Result::ok)
            .filter(|e| e.path().extension().is_some_and(|ext| ext == "txt"))
            .any(|e| std::fs::read_to_string(e.path()).unwrap_or_default().contains("choice|"));
        assert!(persisted, "CPU wall-clock tuning must persist a measured choice to the TuneStore");

        // End-to-end op under `tune::scoped(true, ...)` runs cleanly without hanging or failing.
        let x = make_tensor(&det_f32(32 * 32, 947, 0.3), &[32, 32], DType::Float32);
        let w = make_tensor(&det_f32(32 * 32, 953, 0.3), &[32, 32], DType::Float32);
        let y = linear(&x, &w, Linear::default()).expect("tuned CPU linear");
        let want = crate::ops::linear::graph(&x, &w, Linear::default()).expect("graph ref");
        super::assert_rel_close("tuned CPU linear", &cpu_plan_eval(&y), &cpu_plan_eval(&want), 1e-4);
    });
}

#[test]
fn cpu_tk_linear_decode_m1_skips_panel_pack() {
    // Synthetic SME2 planner: decode M=1 ranks unpacked / SIMD ahead of packed;
    // prefill M=256 ranks packed SME2 #1 purely via the analytical cost model.
    let sme = cpu_planner(&sme2_profile());
    let decode_ranked = sme.gemm_ranked(1, 1, 1024, 1024, &Epilogue::DEFAULT);
    assert!(!decode_ranked[0].packed, "decode M=1 must not rank packed #1: {:?}", decode_ranked[0]);
    let prefill_ranked = sme.gemm_ranked(1, 256, 1024, 1024, &Epilogue::DEFAULT);
    assert!(prefill_ranked[0].packed, "prefill M=256 must rank packed #1: {:?}", prefill_ranked[0]);

    with_cpu_untuned(|| {
        let (n, k) = (512, 512);
        let x1 = make_tensor(&det_f32(k, 967, 0.3), &[1, k], DType::Float32);
        let x256 = make_tensor(&det_f32(256 * k, 971, 0.3), &[256, k], DType::Float32);
        let w = make_tensor(&det_f32(n * k, 977, 0.3), &[n, k], DType::Float32);

        // Live CPU `linear`: M=1 never emits `sme_pack_pair`; M=256 does when SME2 chooses `packed: true`.
        let y1 = linear(&x1, &w, Linear::default()).expect("live decode linear M=1");
        assert!(
            !has_call(&y1, "sme_pack_pair") && !has_call(&y1, "simd_pack_pair"),
            "live decode M=1 linear must not emit panel packing"
        );
        super::assert_rel_close(
            "decode linear M=1",
            &cpu_plan_eval(&y1),
            &cpu_plan_eval(&crate::ops::linear::graph(&x1, &w, Linear::default()).unwrap()),
            1e-4,
        );

        let y256 = linear(&x256, &w, Linear::default()).expect("live linear M=256");
        let planner = crate::ops::planner(&DeviceSpec::cpu()).expect("CPU planner");
        let ranked = planner.gemm_ranked(1, 256, n, k, &Epilogue::DEFAULT);
        if let Some(cfg) = ranked.first()
            && cfg.packed
        {
            assert!(
                has_call(&y256, "sme_pack_pair") || has_call(&y256, "simd_pack_pair"),
                "live M=256 linear with packed cfg should emit panel packing"
            );
        }
        super::assert_rel_close(
            "prefill linear M=256",
            &cpu_plan_eval(&y256),
            &cpu_plan_eval(&crate::ops::linear::graph(&x256, &w, Linear::default()).unwrap()),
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
    let sme_cfg = ranked
        .iter()
        .copied()
        .find(|c| c.gemm.core == Core::Warp)
        .expect("conv2d cin=32 kh=2 kw=2 must admit SME2 (Core::Warp) without Shallow rejection");
    assert_eq!(sme_cfg.gemm.tile[2], 32);

    let spec = ConvSpec {
        batch: crate::kernels::Batch::Static(1),
        geom,
        epilogue: Epilogue::DEFAULT,
        split: 1,
        windows: Default::default(),
    }
    .admitted(&sme, sme_cfg.gemm)
    .expect("admitted SME2 conv2d");
    for (tag, prog, needle) in [
        ("f16", conv_kernel::<F16>(&spec), "@llvm.aarch64.sme.mopa.wide.nxv8f16("),
        ("bf16", conv_kernel::<BF16>(&spec), "@llvm.aarch64.sme.mopa.wide.nxv8bf16("),
    ] {
        let ir = lower::render(prog, &sme_cfg.gemm.lowering(&sme.device)).expect("SME2 conv2d lowers");
        assert!(ir.contains(needle), "expected {needle} in SME2 conv2d {tag} cin=32 IR");
    }
}

/// Replace every same-dtype `TileOp::Cast { src, to: Float32 }` in `block` with
/// `TileOp::Relayout { src }` so tests can directly exercise `Relayout::Identity`.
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

#[test]
fn cpu_tk_loop_init_and_relayout_identity_phi_aliasing_soundness() {
    let tile = Shape::new(1, 32);

    // 1. Nested loop-init -> phi aliasing: `init` is defined OUTSIDE the outer
    // loop and has `uses == 1` (the inner loop's `init`). Outer iter 1 and 2
    // must still start from 10.0, yielding 3 * (10 + 1 + 1) = 36.0 (NOT 42.0).
    let nested = Kernel::record("nested_loop_init_alias", |k| {
        k.warps(1);
        let y = k.output::<F32>("y", tile.elems());
        let init = k.fill::<F32>(tile, Const::Float(10.0));
        let one = k.fill::<F32>(tile, Const::Float(1.0));
        let zero = k.zeros::<F32>(tile);
        let [total] = k.loop_(3, [zero], |k, _, [total]| {
            let [inner] = k.loop_(2, [init], |k, _, [acc]| [k.binary(*acc, one, BinaryOp::Add).into()]);
            [k.binary(*total, *inner, BinaryOp::Add).into()]
        });
        let out = k.view(y, 0, [tile.cols, 1], tile, [None, None]);
        k.store(out, *total);
    });

    // 2a. `Relayout::Identity` reading a loop phi (`r_src` is a phi):
    // `saved = Relayout(cur)` must NOT alias `cur`'s phi buffer, or updating
    // `cur = cur + 1` overwrites `saved` before `prev = saved` copies it.
    // After 3 iters from `(cur=1, prev=0)`: `cur = 4.0`, `prev = 3.0`.
    let mut relayout_src_phi = Kernel::record("relayout_id_src_phi", |k| {
        k.warps(1);
        let y_cur = k.output::<F32>("y_cur", tile.elems());
        let y_prev = k.output::<F32>("y_prev", tile.elems());
        let one = k.fill::<F32>(tile, Const::Float(1.0));
        let zero = k.zeros::<F32>(tile);
        let [cur, prev] = k.loop_(3, [one, zero], |k, _, [cur, prev]| {
            let _ = prev;
            let saved = k.cast::<F32, F32>(*cur);
            let next_cur = k.binary(*cur, one, BinaryOp::Add);
            [next_cur.into(), saved.into()]
        });
        let vc = k.view(y_cur, 0, [tile.cols, 1], tile, [None, None]);
        let vp = k.view(y_prev, 0, [tile.cols, 1], tile, [None, None]);
        k.store(vc, *cur);
        k.store(vp, *prev);
    });
    casts_to_relayout(&mut relayout_src_phi.body);

    // 2b. `Relayout::Identity` feeding a loop `init` while `base` stays live:
    // `rel = Relayout(base)` (`uses == 1`) must NOT alias `phi` onto `base`.
    // Loop produces `5 + 2 = 7.0`, while `base` must remain `5.0`.
    let mut relayout_init_phi = Kernel::record("relayout_id_init_phi", |k| {
        k.warps(1);
        let y_loop = k.output::<F32>("y_loop", tile.elems());
        let y_base = k.output::<F32>("y_base", tile.elems());
        let base = k.fill::<F32>(tile, Const::Float(5.0));
        let one = k.fill::<F32>(tile, Const::Float(1.0));
        let rel = k.cast::<F32, F32>(base);
        let [acc] = k.loop_(2, [rel], |k, _, [acc]| [k.binary(*acc, one, BinaryOp::Add).into()]);
        let vl = k.view(y_loop, 0, [tile.cols, 1], tile, [None, None]);
        let vb = k.view(y_base, 0, [tile.cols, 1], tile, [None, None]);
        k.store(vl, *acc);
        k.store(vb, base);
    });
    casts_to_relayout(&mut relayout_init_phi.body);

    let check = |name: &str, prog: Program, wants: Vec<f64>| {
        let params: Vec<Vec<f64>> = wants.iter().map(|_| vec![0.0; tile.elems()]).collect();
        let i_out = interp::run(&prog, params.clone(), &[]).expect("interp aliasing test");
        for (idx, &w) in wants.iter().enumerate() {
            super::assert_abs_close(&format!("{name} interp out[{idx}]"), &i_out[idx], &vec![w; tile.elems()], 1e-6);
        }
        with_cpu_untuned(|| {
            let planner = crate::ops::planner(&DeviceSpec::cpu()).expect("CPU planner");
            let d_out = super::targets::on_device(prog, &Lowering::new(&planner.device), &params);
            for (idx, &w) in wants.iter().enumerate() {
                super::assert_abs_close(
                    &format!("{name} device out[{idx}]"),
                    d_out[idx].as_ref().unwrap(),
                    &vec![w; tile.elems()],
                    1e-6,
                );
            }
        });
    };

    check("nested_loop_init_alias", nested, vec![36.0]);
    check("relayout_id_src_phi", relayout_src_phi, vec![4.0, 3.0]);
    check("relayout_id_init_phi", relayout_init_phi, vec![7.0, 5.0]);
}

/// Analytical ranking & execution verification across the unified CPU
/// capability space (`packed` vs unpacked vs `Core::Wide` SIMD for `linear`,
/// and `Way::Gemv` vs tiled `Way::Matrix` for `nearest`). Runs deterministically
/// under `SVOD_TK_TUNE=0` so parallel `cargo test` runs never suffer wall-clock
/// contention jitter.
#[test]
fn live_cpu_unified_ranking_and_execution() {
    super::traced();
    with_cpu_untuned(|| {
        let planner = crate::ops::planner(&DeviceSpec::cpu()).expect("CPU planner");
        let target = &planner.device.target;
        let has_pack = target.has_panel_pack(Core::Warp);
        let has_matrix = target.has_cpu_matrix();

        let make = |shape: &[usize], dtype: DType| -> Tensor {
            let n: usize = shape.iter().product();
            let vals: Vec<f32> = (0..n).map(|i| ((i % 29) as f32 - 14.0) * 0.05).collect();
            let shape_i: Vec<isize> = shape.iter().map(|&d| d as isize).collect();
            let base = Tensor::from_slice(&vals).try_reshape(&shape_i).expect("tensor");
            if dtype == DType::Float32 { base } else { base.cast(dtype) }
        };
        let pick_cfg = || -> String {
            match crate::ops::chosen() {
                Some(crate::ops::Chosen::Kernel { cfg, .. }) => cfg,
                other => panic!("expected TK kernel, got {other:?}"),
            }
        };

        for dtype in [DType::Float32, DType::Float16] {
            let x = make(&[1, 1024], dtype.clone());
            let w = make(&[1024, 1024], dtype.clone());
            let y = crate::ops::linear(&x, &w, crate::ops::Linear::default()).expect("linear decode");
            let cfg = pick_cfg();
            y.realize().expect("realize linear decode");
            assert!(!cfg.contains("packed: true"), "decode M=1 {dtype:?} should rank unpacked ahead of packed: {cfg}");
        }

        for dtype in [DType::Float32, DType::Float16] {
            let x = make(&[256, 1024], dtype.clone());
            let w = make(&[1024, 1024], dtype.clone());
            let y = crate::ops::linear(&x, &w, crate::ops::Linear::default()).expect("linear prefill");
            let cfg = pick_cfg();
            y.realize().expect("realize linear prefill");
            if has_pack {
                assert!(
                    cfg.contains("core: Warp") && cfg.contains("packed: true"),
                    "prefill M=256 {dtype:?} on SME2 should rank packed Warp first: {cfg}"
                );
            }
        }

        {
            let x = make(&[1, 256], DType::Float32);
            let c = make(&[4096, 256], DType::Float32);
            let (scores, indices) =
                crate::ops::k_nearest(&x, &c, 8usize, crate::ops::Nearest::default()).expect("nearest thin");
            let cfg = pick_cfg();
            Tensor::realize_batch([&scores, &indices]).expect("realize nearest thin");
            assert!(cfg.contains("list: Gemv"), "thin nearest N=1 should rank Way::Gemv first: {cfg}");
        }

        {
            let x = make(&[32, 256], DType::Float32);
            let c = make(&[4096, 256], DType::Float32);
            let (scores, indices) =
                crate::ops::k_nearest(&x, &c, 8usize, crate::ops::Nearest::default()).expect("nearest batched f32");
            let cfg = pick_cfg();
            Tensor::realize_batch([&scores, &indices]).expect("realize nearest batched f32");
            if has_matrix {
                assert!(
                    cfg.contains("core: Warp") && cfg.contains("list: Matrix("),
                    "batched nearest N=32 f32 on SME2 should rank Warp Matrix first: {cfg}"
                );
            }
        }

        {
            let x_raw: Vec<i8> = (0..(32 * 256)).map(|i| ((i % 29) as i8) - 14).collect();
            let c_raw: Vec<i8> = (0..(4096 * 256)).map(|i| (((i * 7) % 29) as i8) - 14).collect();
            let x = Tensor::from_slice(&x_raw).try_reshape([32, 256]).expect("x i8");
            let c = Tensor::from_slice(&c_raw).try_reshape([4096, 256]).expect("c i8");
            let (scores, indices) =
                crate::ops::k_nearest(&x, &c, 8usize, crate::ops::Nearest::default()).expect("nearest batched i8");
            let cfg = pick_cfg();
            Tensor::realize_batch([&scores, &indices]).expect("realize nearest batched i8");
            if has_matrix {
                assert!(
                    cfg.contains("core: Warp") && cfg.contains("list: Matrix("),
                    "batched nearest N=32 i8 on SME2 should rank Warp Matrix first: {cfg}"
                );
            }
        }
    });
}

/// Pure-SIMD large-L3 CPU (e.g. 16-core Zen 4 / Ryzen 7950X with 64 MiB L3 and
/// 10x L3-to-DRAM bandwidth ratio): thin `N=1` nearest must still rank
/// `Way::Gemv` ahead of padded `bq=8` tiled matrix search (regression test for
/// `claim_gemv` zero-smem `reads` and single-query `shared` double-discounting).
#[test]
fn large_l3_pure_simd_cpu_ranks_gemv_for_thin_nearest() {
    let mut profile = synthetic_profile(CpuArchKind::X86_64, 64, 32, 16);
    profile.l2_bytes = 1024 * 1024;
    profile.l3_bytes = 64 * 1024 * 1024;
    profile.isa.native_bf16 = true;
    profile.isa.dotprod_i8 = true;
    let target = Target::for_cpu(&profile);
    let mut costs = crate::probe::cpu_costs(target.cpu_info().expect("cpu info")).costs;
    // Simulate a large-L3 desktop CPU where L3/L2 is ~10x faster than DDR5 DRAM.
    costs.l2_byte = 0.025;
    costs.l2_bytes = 64.0 * 1024.0 * 1024.0;
    costs.global_byte = 0.30;
    costs.ladder[0] = (1024 * 1024, 0.020);
    costs.ladder[1] = (64 * 1024 * 1024, 0.025);
    let planner = Planner::new(Device { target, costs }).expect("planner");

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
    let ranked = planner.nearest_ranked(thin);
    assert!(
        ranked.first().is_some_and(|c| c.is_gemv()),
        "16-core 64 MiB L3 AVX-512 CPU must rank Way::Gemv first for N=1: {:?}",
        ranked.first()
    );
}

/// Live wall-clock tuner verification across the unified CPU capability space
/// (`packed` vs unpacked vs `Core::Wide` SIMD for `linear`, and `Way::Gemv` vs
/// tiled `Way::Matrix` for `nearest`) with no manual mode switches or cutoffs.
#[test]
#[ignore = "live wall-clock CPU tuner verification; run alone with --ignored --nocapture"]
fn live_cpu_unified_tuner_picks_optimal_strategies() {
    super::traced();
    with_cpu(true, || {
        let planner = crate::ops::planner(&DeviceSpec::cpu()).expect("CPU planner");
        let target = &planner.device.target;
        let has_pack = target.has_panel_pack(Core::Warp);
        let has_matrix = target.has_cpu_matrix();

        let make = |shape: &[usize], dtype: DType| -> Tensor {
            let n: usize = shape.iter().product();
            let vals: Vec<f32> = (0..n).map(|i| ((i % 29) as f32 - 14.0) * 0.05).collect();
            let shape_i: Vec<isize> = shape.iter().map(|&d| d as isize).collect();
            let base = Tensor::from_slice(&vals).try_reshape(&shape_i).expect("tensor");
            if dtype == DType::Float32 { base } else { base.cast(dtype) }
        };
        let pick_cfg = || -> String {
            match crate::ops::chosen() {
                Some(crate::ops::Chosen::Kernel { cfg, .. }) => cfg,
                other => panic!("expected TK kernel, got {other:?}"),
            }
        };

        // 1. Linear decode M=1, N=1024, K=1024 (f32, f16) -> unpacked / SIMD (NOT packed).
        for dtype in [DType::Float32, DType::Float16] {
            let x = make(&[1, 1024], dtype.clone());
            let w = make(&[1024, 1024], dtype.clone());
            let y = crate::ops::linear(&x, &w, crate::ops::Linear::default()).expect("linear decode");
            let cfg = pick_cfg();
            y.realize().expect("realize linear decode");
            eprintln!("TUNER linear decode 1x1024x1024 {dtype:?}: {cfg}");
            assert!(!cfg.contains("packed: true"), "decode M=1 {dtype:?} should not pack: {cfg}");
        }

        // 2. Linear prefill M=256, N=1024, K=1024 (f32, f16) -> SME2 packed: true.
        for dtype in [DType::Float32, DType::Float16] {
            let x = make(&[256, 1024], dtype.clone());
            let w = make(&[1024, 1024], dtype.clone());
            let y = crate::ops::linear(&x, &w, crate::ops::Linear::default()).expect("linear prefill");
            let cfg = pick_cfg();
            y.realize().expect("realize linear prefill");
            eprintln!("TUNER linear prefill 256x1024x1024 {dtype:?}: {cfg}");
            if has_pack {
                assert!(
                    cfg.contains("core: Warp") && cfg.contains("packed: true"),
                    "prefill M=256 {dtype:?} on SME2 should pick packed Warp: {cfg}"
                );
            }
        }

        // 3. Nearest thin N=1, M=4096, D=256, k=8 (f32) -> Way::Gemv.
        {
            let x = make(&[1, 256], DType::Float32);
            let c = make(&[4096, 256], DType::Float32);
            let (scores, indices) =
                crate::ops::k_nearest(&x, &c, 8usize, crate::ops::Nearest::default()).expect("nearest thin");
            let cfg = pick_cfg();
            Tensor::realize_batch([&scores, &indices]).expect("realize nearest thin");
            eprintln!("TUNER nearest thin 1x4096x256 k=8 Float32: {cfg}");
            assert!(cfg.contains("list: Gemv"), "thin nearest N=1 should pick Way::Gemv: {cfg}");
        }

        // 4. Nearest batched N=32, M=4096, D=256, k=8 (f32, i8) -> SME2 Way::Matrix.
        {
            let x = make(&[32, 256], DType::Float32);
            let c = make(&[4096, 256], DType::Float32);
            let (scores, indices) =
                crate::ops::k_nearest(&x, &c, 8usize, crate::ops::Nearest::default()).expect("nearest batched f32");
            let cfg = pick_cfg();
            Tensor::realize_batch([&scores, &indices]).expect("realize nearest batched f32");
            eprintln!("TUNER nearest batched 32x4096x256 k=8 Float32: {cfg}");
            if has_matrix {
                assert!(
                    cfg.contains("core: Warp") && cfg.contains("list: Matrix("),
                    "batched nearest N=32 f32 on SME2 should pick Warp Matrix: {cfg}"
                );
            }
        }
        {
            let x_raw: Vec<i8> = (0..(32 * 256)).map(|i| ((i % 29) as i8) - 14).collect();
            let c_raw: Vec<i8> = (0..(4096 * 256)).map(|i| (((i * 7) % 29) as i8) - 14).collect();
            let x = Tensor::from_slice(&x_raw).try_reshape([32, 256]).expect("x i8");
            let c = Tensor::from_slice(&c_raw).try_reshape([4096, 256]).expect("c i8");
            let (scores, indices) =
                crate::ops::k_nearest(&x, &c, 8usize, crate::ops::Nearest::default()).expect("nearest batched i8");
            let cfg = pick_cfg();
            Tensor::realize_batch([&scores, &indices]).expect("realize nearest batched i8");
            eprintln!("TUNER nearest batched 32x4096x256 k=8 Int8: {cfg}");
            if has_matrix {
                assert!(
                    cfg.contains("core: Warp") && cfg.contains("list: Matrix("),
                    "batched nearest N=32 i8 on SME2 should pick Warp Matrix: {cfg}"
                );
            }
        }
    });
}

#[test]
fn cpu_simd_x86_avx512_bf16_and_vnni_asm_and_algebra() {
    // Ryzen 7950X / Zen 4-5 pure-SIMD AVX-512 profile (512-bit, 32 ZMM regs, BF16 + VNNI).
    let profile = synthetic_profile(CpuArchKind::X86_64, 64, 32, 16);
    let planner = cpu_planner(&profile);
    let device = &planner.device;
    let target = &device.target;

    // Verify `single_lane_gemm_tiles` exposes `bk = 32` and `bk = 64` for pure-SIMD.
    let tiles = target.single_lane_gemm_tiles().expect("single_lane_gemm_tiles");
    assert!(tiles.iter().any(|&(_, [_, _, bk])| bk == 32), "pure-SIMD lattice must include bk=32");
    assert!(tiles.iter().any(|&(_, [_, _, bk])| bk == 64), "pure-SIMD lattice must include bk=64");

    // 1. AVX-512 BF16 GEMM (`b_t = true`) -> `vdpbf16ps`.
    let ranked = planner.gemm_ranked(1, 32, 64, 64, &Epilogue::DEFAULT);
    assert!(!ranked.is_empty());
    let spec = super::gemm_spec(32, 64, 64).admitted(&planner, ranked[0]).unwrap();
    let bf16_ir = lower::render(gemm::<BF16>(&spec), &ranked[0].lowering(device)).expect("avx512 bf16 gemm");
    assert!(bf16_ir.contains("@llvm.x86.avx512bf16.dpbf16ps.512("), "missing dpbf16ps intrinsic in IR");
    assert!(bf16_ir.contains("+avx512bf16"), "missing +avx512bf16 target feature");
    if let Some(asm) = clang_asm_check("x86_64-none-unknown-elf", &bf16_ir, "ryzen7950x_avx512_bf16_gemm") {
        assert!(asm.contains("vdpbf16ps"), "expected vdpbf16ps in x86_64 asm");
    }

    // 2. AVX-512 BF16 Attention (exercises BOTH `b_t = true` Q*K^T and `b_t = false` P*V) -> `vdpbf16ps`.
    let fa_ranked = planner.attention_ranked(4, 32, 32, 64, true, false);
    assert!(!fa_ranked.is_empty());
    let fa_spec = attn_spec(32, 32, 4, 4, 64, AttnMask { causal: true, ..AttnMask::default() })
        .admitted(&planner, fa_ranked[0])
        .unwrap();
    let fa_ir = lower::render(fa_kernel::<BF16>(&fa_spec), &fa_ranked[0].lowering(device)).expect("avx512 bf16 attn");
    assert!(fa_ir.contains("@llvm.x86.avx512bf16.dpbf16ps.512("), "missing dpbf16ps in bf16 attention");
    if let Some(asm) = clang_asm_check("x86_64-none-unknown-elf", &fa_ir, "ryzen7950x_avx512_bf16_attn") {
        assert!(asm.contains("vdpbf16ps"), "expected vdpbf16ps in x86_64 attention asm");
    }

    // 3. AVX-512 VNNI Int8 nearest (`b_t = true`) and untransposed Int8 GEMM (`b_t = false`) -> `vpdpbusd`.
    let base_n = nearest_spec(32, 64, 64, ScalarDType::Int8, Metric::NegDot, 1);
    let n_cfg = planner.nearest_ranked(base_n.problem()).iter().copied().find(|c| !c.is_gemv()).expect("tiled i8 cfg");
    let n_spec = base_n.admitted(&planner, n_cfg).unwrap();
    let i8_ir = lower::render(nearest_kernel::<I8>(&n_spec), &n_cfg.lowering(device)).expect("avx512 vnni nearest");
    assert!(i8_ir.contains("@llvm.x86.avx512.vpdpbusd.512("), "missing vpdpbusd intrinsic in nearest IR");
    assert!(i8_ir.contains("+avx512vnni"), "missing +avx512vnni target feature");
    if let Some(asm) = clang_asm_check("x86_64-none-unknown-elf", &i8_ir, "ryzen7950x_avx512_vnni_nearest") {
        assert!(asm.contains("vpdpbusd"), "expected vpdpbusd in x86_64 asm");
        assert!(asm.contains("vpsubd"), "expected vpsubd bias correction in x86_64 asm");
    }

    for b_t in [true, false] {
        let prog = Kernel::record(format!("avx512_vnni_bt_{b_t}"), |k| {
            k.warps(1);
            let a = k.input::<I8>("a", 8 * 16);
            let b = k.input::<I8>("b", 16 * 16);
            let c = k.output::<crate::build::I32>("c", 8 * 16);
            let va = k.view(a, 0, [16, 1], Shape::new(8, 16), [None, None]);
            let vb = k.view(b, 0, [16, 1], Shape::new(16, 16), [None, None]);
            let (ra, rb) = (k.load(va), k.load(vb));
            let acc = k.zeros::<crate::build::I32>(Shape::new(8, 16));
            let out = k.mma::<I8, _, _>(acc, ra, false, rb, b_t);
            let vc = k.view(c, 0, [16, 1], Shape::new(8, 16), [None, None]);
            k.store(vc, *out);
        });
        let ir = lower::standalone(prog, &Lowering::new(device)).unwrap().text(target).unwrap();
        assert!(ir.contains("@llvm.x86.avx512.vpdpbusd.512("), "missing vpdpbusd for b_t={b_t}");
        if let Some(asm) = clang_asm_check("x86_64-none-unknown-elf", &ir, &format!("avx512_vnni_bt_{b_t}")) {
            assert!(asm.contains("vpdpbusd") && asm.contains("vpsubd"), "missing vpdpbusd/vpsubd for b_t={b_t}");
        }
    }

    // 4. Exhaustive exact algebraic verification of signed i8×i8 via unsigned-a `vpdpbusd`:
    // `(a ^ 0x80) * b - 128 * b == a * b` for all 256×256 signed pairs and multi-K sums.
    for a in i8::MIN..=i8::MAX {
        let a_u = ((a as u8) ^ 0x80) as i32;
        assert_eq!(a_u, i32::from(a) + 128);
        for b in i8::MIN..=i8::MAX {
            let b_s = i32::from(b);
            assert_eq!(a_u * b_s - 128 * b_s, i32::from(a) * b_s);
        }
    }
    let mut acc_exact = 123_456i32;
    let mut acc_vnni = 123_456i32;
    let mut b_bias = 0i32;
    for step in 0..1024usize {
        let a = ((step.wrapping_mul(37) % 256) as u8) as i8;
        let b = ((step.wrapping_mul(91) % 256) as u8) as i8;
        acc_exact = acc_exact.wrapping_add(i32::from(a) * i32::from(b));
        acc_vnni = acc_vnni.wrapping_add((((a as u8) ^ 0x80) as i32) * i32::from(b));
        b_bias = b_bias.wrapping_add(128 * i32::from(b));
    }
    assert_eq!(acc_vnni.wrapping_sub(b_bias), acc_exact);
}

#[test]
fn cpu_simd_aarch64_neon_sdot_bfdot_and_sve2_graviton_asm() {
    for (label, simd_bytes) in [("neon_128", 16usize), ("graviton_sve2_256", 32usize)] {
        let mut profile = synthetic_profile(CpuArchKind::AArch64, simd_bytes, 32, 16);
        if simd_bytes == 32 {
            profile.isa.llvm_features = "+sve,+sve2,+dotprod,+bf16".to_string();
        }
        let planner = cpu_planner(&profile);
        let device = &planner.device;
        let target = &device.target;

        // BF16 GEMM + Attention -> `bfdot`.
        let ranked = planner.gemm_ranked(1, 32, 32, 64, &Epilogue::DEFAULT);
        let spec = super::gemm_spec(32, 32, 64).admitted(&planner, ranked[0]).unwrap();
        let bf16_ir = lower::render(gemm::<BF16>(&spec), &ranked[0].lowering(device)).expect("bf16 gemm");
        assert!(bf16_ir.contains("@llvm.aarch64.neon.bfdot.v4f32.v8bf16("), "{label}: missing bfdot intrinsic");
        if let Some(asm) = clang_asm_check("aarch64-none-unknown-elf", &bf16_ir, &format!("{label}_bfdot_gemm")) {
            assert!(asm.contains("bfdot"), "{label}: expected bfdot in aarch64 asm");
        }

        let fa_ranked = planner.attention_ranked(4, 32, 32, 64, true, false);
        let fa_spec = attn_spec(32, 32, 4, 4, 64, AttnMask { causal: true, ..AttnMask::default() })
            .admitted(&planner, fa_ranked[0])
            .unwrap();
        let fa_ir = lower::render(fa_kernel::<BF16>(&fa_spec), &fa_ranked[0].lowering(device)).expect("bf16 attn");
        assert!(fa_ir.contains("@llvm.aarch64.neon.bfdot.v4f32.v8bf16("), "{label}: missing bfdot in attn");
        if let Some(asm) = clang_asm_check("aarch64-none-unknown-elf", &fa_ir, &format!("{label}_bfdot_attn")) {
            assert!(asm.contains("bfdot"), "{label}: expected bfdot in aarch64 attn asm");
        }

        // Int8 nearest (`b_t = true`) + Int8 untransposed GEMM (`b_t = false`) -> `sdot`.
        let base_n = nearest_spec(32, 64, 64, ScalarDType::Int8, Metric::NegDot, 1);
        let n_cfg = planner.nearest_ranked(base_n.problem()).iter().copied().find(|c| !c.is_gemv()).expect("tiled i8");
        let n_spec = base_n.admitted(&planner, n_cfg).unwrap();
        let i8_ir = lower::render(nearest_kernel::<I8>(&n_spec), &n_cfg.lowering(device)).expect("sdot nearest");
        assert!(i8_ir.contains("@llvm.aarch64.neon.sdot.v4i32.v16i8("), "{label}: missing sdot intrinsic");
        if let Some(asm) = clang_asm_check("aarch64-none-unknown-elf", &i8_ir, &format!("{label}_sdot_nearest")) {
            assert!(asm.contains("sdot"), "{label}: expected sdot in aarch64 asm");
        }

        let i8_nt = Kernel::record(format!("{label}_sdot_nt"), |k| {
            k.warps(1);
            let a = k.input::<I8>("a", 8 * 16);
            let b = k.input::<I8>("b", 16 * 16);
            let c = k.output::<crate::build::I32>("c", 8 * 16);
            let va = k.view(a, 0, [16, 1], Shape::new(8, 16), [None, None]);
            let vb = k.view(b, 0, [16, 1], Shape::new(16, 16), [None, None]);
            let (ra, rb) = (k.load(va), k.load(vb));
            let acc = k.zeros::<crate::build::I32>(Shape::new(8, 16));
            let out = k.mma::<I8, _, _>(acc, ra, false, rb, false);
            let vc = k.view(c, 0, [16, 1], Shape::new(8, 16), [None, None]);
            k.store(vc, *out);
        });
        let nt_ir = lower::standalone(i8_nt, &Lowering::new(device)).unwrap().text(target).unwrap();
        assert!(nt_ir.contains("@llvm.aarch64.neon.sdot.v4i32.v16i8("), "{label}: missing sdot for b_t=false");
        if let Some(asm) = clang_asm_check("aarch64-none-unknown-elf", &nt_ir, &format!("{label}_sdot_nt")) {
            assert!(asm.contains("sdot"), "{label}: expected sdot for b_t=false");
        }
    }
}

#[test]
fn live_cpu_neon_sdot_and_bfdot_execution_parity() {
    with_cpu_untuned(|| {
        let Ok(profile) = CpuNodeProfile::probe(0) else {
            return;
        };
        if profile.isa.arch != CpuArchKind::AArch64 || !profile.isa.dotprod_i8 || !profile.isa.native_bf16 {
            return;
        }
        let auto = cpu_planner(&profile);
        let mut simd_profile = profile.clone();
        simd_profile.isa.matrix = CpuMatrixIsa::None;
        let simd = cpu_planner(&simd_profile);

        // 1. Live ARM NEON `sdot` Int8 GEMM parity (both `b_t = true` and `b_t = false`,
        //    including signed boundary values `-128, -1, 0, 1, 127`).
        for b_t in [true, false] {
            let (m, n, k_dim) = (16usize, 16usize, 32usize);
            let prog = Kernel::record(format!("live_neon_sdot_bt_{b_t}"), |k| {
                k.warps(1);
                let a = k.input::<I8>("a", m * k_dim);
                let b = k.input::<I8>("b", n * k_dim);
                let c = k.output::<crate::build::I32>("c", m * n);
                let va = k.view(a, 0, [k_dim, 1], Shape::new(m, k_dim), [None, None]);
                let vb = if b_t {
                    k.view(b, 0, [k_dim, 1], Shape::new(n, k_dim), [None, None])
                } else {
                    k.view(b, 0, [n, 1], Shape::new(k_dim, n), [None, None])
                };
                let (ra, rb) = (k.load(va), k.load(vb));
                let acc = k.zeros::<crate::build::I32>(Shape::new(m, n));
                let out = k.mma::<I8, _, _>(acc, ra, false, rb, b_t);
                let vc = k.view(c, 0, [n, 1], Shape::new(m, n), [None, None]);
                k.store(vc, *out);
            });
            let ir = lower::standalone(prog.clone(), &Lowering::new(&simd.device))
                .unwrap()
                .text(&simd.device.target)
                .unwrap();
            assert!(ir.contains("@llvm.aarch64.neon.sdot.v4i32.v16i8("), "live sdot GEMM b_t={b_t} must emit sdot");

            let edge = [-128i8, -127, -64, -1, 0, 1, 63, 127];
            let a_vals: Vec<f64> = (0..m * k_dim).map(|i| f64::from(edge[(i * 3 + 1) % edge.len()])).collect();
            let b_vals: Vec<f64> = (0..n * k_dim).map(|i| f64::from(edge[(i * 5 + 2) % edge.len()])).collect();
            let mut want = vec![0.0f64; m * n];
            for i in 0..m {
                for j in 0..n {
                    let mut sum = 0i32;
                    for kk in 0..k_dim {
                        let av = a_vals[i * k_dim + kk] as i32;
                        let bv = if b_t { b_vals[j * k_dim + kk] as i32 } else { b_vals[kk * n + j] as i32 };
                        sum += av * bv;
                    }
                    want[i * n + j] = f64::from(sum);
                }
            }
            let params = vec![a_vals, b_vals, vec![0.0; m * n]];
            let got = super::targets::on_device(prog, &Lowering::new(&simd.device), &params)[2].clone().unwrap();
            assert_eq!(got, want, "live ARM NEON sdot GEMM b_t={b_t} must be bit-exact");
        }

        // 2. Live ARM NEON `sdot` Int8 nearest parity against host auto/SME2.
        let base_i8 = nearest_spec(48, 64, 64, ScalarDType::Int8, Metric::NegDot, 1);
        let a_ncfg = auto.nearest_ranked(base_i8.problem()).iter().copied().find(|c| !c.is_gemv()).unwrap();
        let s_ncfg = simd.nearest_ranked(base_i8.problem()).iter().copied().find(|c| !c.is_gemv()).unwrap();
        let a_nspec = base_i8.clone().admitted(&auto, a_ncfg).unwrap();
        let s_nspec = base_i8.admitted(&simd, s_ncfg).unwrap();
        let s_nprog = nearest_kernel::<I8>(&s_nspec);
        let s_nir = lower::render(s_nprog.clone(), &s_ncfg.lowering(&simd.device)).unwrap();
        assert!(s_nir.contains("@llvm.aarch64.neon.sdot.v4i32.v16i8("), "live SIMD i8 nearest must emit sdot");
        let i8_x: Vec<f64> = det_f32(48 * 64, 1009, 25.0).into_iter().map(|v| f64::from(v.round() as i8)).collect();
        let i8_c: Vec<f64> = det_f32(64 * 64, 1013, 25.0).into_iter().map(|v| f64::from(v.round() as i8)).collect();
        let i8_params = vec![i8_x, i8_c, vec![1.0; 48], vec![1.0; 64], vec![0.0; 48], vec![0.0; 48]];
        let out_a =
            super::targets::on_device(nearest_kernel::<I8>(&a_nspec), &a_ncfg.lowering(&auto.device), &i8_params);
        let out_s = super::targets::on_device(s_nprog, &s_ncfg.lowering(&simd.device), &i8_params);
        assert_eq!(out_s[4], out_a[4], "live ARM NEON sdot nearest scores must match SME2 bit-exact");
        assert_eq!(out_s[5], out_a[5], "live ARM NEON sdot nearest indices must match SME2 bit-exact");

        // 3. Live ARM NEON `bfdot` BF16 GEMM parity against host auto/SME2.
        for (m, n, k_dim) in [(32usize, 32usize, 64usize), (29, 48, 64)] {
            let a_cfg = auto.gemm_ranked(1, m, n, k_dim, &Epilogue::DEFAULT)[0];
            let s_cfg = simd.gemm_ranked(1, m, n, k_dim, &Epilogue::DEFAULT)[0];
            let a_spec = super::gemm_spec(m, n, k_dim).admitted(&auto, a_cfg).unwrap();
            let s_spec = super::gemm_spec(m, n, k_dim).admitted(&simd, s_cfg).unwrap();
            let s_prog = gemm::<BF16>(&s_spec);
            let s_ir = lower::render(s_prog.clone(), &s_cfg.lowering(&simd.device)).unwrap();
            assert!(s_ir.contains("@llvm.aarch64.neon.bfdot.v4f32.v8bf16("), "live SIMD bf16 GEMM must emit bfdot");
            let mut seed = 1021u64 + m as u64;
            let params = vec![
                super::rounded(ScalarDType::BFloat16, m * k_dim, &mut seed, |x| x * 0.4),
                super::rounded(ScalarDType::BFloat16, n * k_dim, &mut seed, |x| x * 0.4),
                vec![0.0; m * n],
            ];
            let out_a = super::targets::on_device(gemm::<BF16>(&a_spec), &a_cfg.lowering(&auto.device), &params)[2]
                .clone()
                .unwrap();
            let out_s = super::targets::on_device(s_prog, &s_cfg.lowering(&simd.device), &params)[2].clone().unwrap();
            super::assert_rel_close(&format!("live neon bfdot gemm {m}x{n}x{k_dim}"), &out_s, &out_a, 3e-2);
        }

        // 4. Live ARM NEON `bfdot` BF16 FlashAttention parity (causal + non-causal) AND
        //    vectorized `Bool` compares / `Where` verification on masked causal attention.
        for causal in [false, true] {
            let (t, tk, nh, nkv, d) = (32, 32, 4, 2, 64);
            let mask = AttnMask { causal, ..AttnMask::default() };
            let a_cfg = auto.attention_ranked(nh, t, tk, d, causal, false)[0];
            let s_cfg = simd.attention_ranked(nh, t, tk, d, causal, false)[0];
            let a_spec = attn_spec(t, tk, nh, nkv, d, mask).admitted(&auto, a_cfg).unwrap();
            let s_spec = attn_spec(t, tk, nh, nkv, d, mask).admitted(&simd, s_cfg).unwrap();
            let s_prog = fa_kernel::<BF16>(&s_spec);
            let s_ir = lower::render(s_prog.clone(), &s_cfg.lowering(&simd.device)).unwrap();
            assert!(s_ir.contains("@llvm.aarch64.neon.bfdot.v4f32.v8bf16("), "live bf16 attn must emit bfdot");
            if causal {
                assert!(s_ir.contains("<4 x i1>"), "causal attention must vectorize Bool compares/Where at <4 x i1>");
                assert!(s_ir.contains("select <4 x i1>"), "causal attention must emit vectorized select <4 x i1>");
            }
            let mut seed = 1031u64 + u64::from(causal);
            let params = vec![
                super::rounded(ScalarDType::BFloat16, t * nh * d, &mut seed, |x| x * 0.3),
                super::rounded(ScalarDType::BFloat16, tk * nkv * d, &mut seed, |x| x * 0.3),
                super::rounded(ScalarDType::BFloat16, tk * nkv * d, &mut seed, |x| x * 0.3),
                vec![0.0; t * nh * d],
            ];
            let out_a = super::targets::on_device(fa_kernel::<BF16>(&a_spec), &a_cfg.lowering(&auto.device), &params)
                [3]
            .clone()
            .unwrap();
            let out_s = super::targets::on_device(s_prog, &s_cfg.lowering(&simd.device), &params)[3].clone().unwrap();
            super::assert_rel_close(&format!("live neon bfdot attn causal={causal}"), &out_s, &out_a, 4e-2);
        }
    });
}

#[test]
fn cpu_next_phi_aliasing_soundness_and_vectorized_bool_where() {
    let tile = Shape::new(1, 32);

    // 1. Loop that reads `cur` (phi) AFTER computing `next_cur = cur + 1` to compute
    //    `next_prev = cur + 10`: `next_cur` MUST NOT alias `cur` in place!
    //    Iter 0: cur=1, next_cur=2, next_prev=11
    //    Iter 1: cur=2, next_cur=3, next_prev=12
    //    Iter 2: cur=3, next_cur=4, next_prev=13
    let read_after_next = Kernel::record("phi_read_after_next", |k| {
        k.warps(1);
        let y_cur = k.output::<F32>("y_cur", tile.elems());
        let y_prev = k.output::<F32>("y_prev", tile.elems());
        let one = k.fill::<F32>(tile, Const::Float(1.0));
        let ten = k.fill::<F32>(tile, Const::Float(10.0));
        let zero = k.zeros::<F32>(tile);
        let [cur, prev] = k.loop_(3, [one, zero], |k, _, [cur, prev]| {
            let _ = prev;
            let next_cur = k.binary(*cur, one, BinaryOp::Add);
            let next_prev = k.binary(*cur, ten, BinaryOp::Add);
            [next_cur.into(), next_prev.into()]
        });
        let vc = k.view(y_cur, 0, [tile.cols, 1], tile, [None, None]);
        let vp = k.view(y_prev, 0, [tile.cols, 1], tile, [None, None]);
        k.store(vc, *cur);
        k.store(vp, *prev);
    });

    // 2. Large tile (`regs = 64 >= 32`) vectorized comparison -> `Bool` -> `Where`.
    let big = Shape::new(4, 16);
    let vec_where = Kernel::record("vec_bool_where_64", |k| {
        k.warps(1);
        let x = k.input::<F32>("x", big.elems());
        let y = k.output::<F32>("y", big.elems());
        let vx = k.view(x, 0, [big.cols, 1], big, [None, None]);
        let rx = k.load(vx);
        let thresh = k.fill::<F32>(Shape::new(4, 1), Const::Float(0.0));
        let neg_inf = k.fill::<F32>(big, Const::Float(-99.0));
        let pred = k.compare(rx, thresh, crate::build::CmpOp::Lt);
        let out = k.where_(pred, neg_inf, rx);
        let vy = k.view(y, 0, [big.cols, 1], big, [None, None]);
        k.store(vy, out);
    });

    let planner = cpu_planner(&synthetic_profile(CpuArchKind::AArch64, 16, 32, 4));
    let where_ir = lower::standalone(vec_where.clone(), &Lowering::new(&planner.device))
        .unwrap()
        .text(&planner.device.target)
        .unwrap();
    assert!(where_ir.contains("<4 x i1>"), "regs=64 comparison must vectorize to <4 x i1>:\n{where_ir}");
    assert!(where_ir.contains("select <4 x i1>"), "regs=64 Where must vectorize to select <4 x i1>:\n{where_ir}");

    let i_out = interp::run(&read_after_next, vec![vec![0.0; 32], vec![0.0; 32]], &[]).unwrap();
    super::assert_abs_close("interp cur", &i_out[0], &vec![4.0; 32], 1e-6);
    super::assert_abs_close("interp prev", &i_out[1], &vec![13.0; 32], 1e-6);

    let x_in: Vec<f64> = (0..64).map(|i| (i as f64) - 31.5).collect();
    let w_want: Vec<f64> = x_in.iter().map(|&v| if v < 0.0 { -99.0 } else { v }).collect();
    let wi_out = interp::run(&vec_where, vec![x_in.clone(), vec![0.0; 64]], &[]).unwrap();
    super::assert_abs_close("interp vec_where", &wi_out[1], &w_want, 1e-6);

    with_cpu_untuned(|| {
        let live_planner = crate::ops::planner(&DeviceSpec::cpu()).expect("CPU planner");
        let d_out = super::targets::on_device(
            read_after_next,
            &Lowering::new(&live_planner.device),
            &[vec![0.0; 32], vec![0.0; 32]],
        );
        super::assert_abs_close("device cur", d_out[0].as_ref().unwrap(), &vec![4.0; 32], 1e-6);
        super::assert_abs_close("device prev", d_out[1].as_ref().unwrap(), &vec![13.0; 32], 1e-6);

        let wd_out = super::targets::on_device(vec_where, &Lowering::new(&live_planner.device), &[x_in, vec![0.0; 64]]);
        super::assert_abs_close("device vec_where", wd_out[1].as_ref().unwrap(), &w_want, 1e-6);
    });
}

fn clang_asm_opt(target_triple: &str, opt: &str, ir: &str, name: &str) -> Option<String> {
    let Ok(tc) = svod_runtime::clang::ClangToolchain::discover(None) else { return None };
    let args: Vec<String> = ["-x", "ir", "-S", opt, &format!("--target={target_triple}"), "-", "-o", "-"]
        .into_iter()
        .map(str::to_string)
        .collect();
    match tc.compile_ir(&args, ir, name) {
        Ok(bytes) => {
            assert!(!bytes.is_empty(), "{name}: empty asm for {target_triple}");
            Some(String::from_utf8_lossy(&bytes).into_owned())
        }
        Err(err) => {
            let msg = err.to_string();
            if msg.contains("unable to create target") || msg.contains("no available targets are compatible") {
                eprintln!("skipped {name} ({target_triple}): clang lacks target backend");
                None
            } else {
                panic!("{name} ({target_triple}) IR failed to compile to asm:\n{msg}");
            }
        }
    }
}

/// Extract the assembly basic block containing `mnemonic` (from its preceding
/// label through its closing branch) so tests can assert zero stack spills
/// strictly inside the hot inner K-loop.
fn is_asm_label(line: &str) -> bool {
    let trimmed = line.trim();
    if trimmed.starts_with("# %bb.") || trimmed.starts_with("// %bb.") {
        return true;
    }
    let code = trimmed.split('#').next().unwrap_or("").split("//").next().unwrap_or("").trim();
    !code.is_empty() && code.ends_with(':')
}

fn extract_loop_block<'a>(asm: &'a str, mnemonic: &str) -> &'a str {
    let pos = asm.find(mnemonic).unwrap_or_else(|| panic!("missing {mnemonic} in asm"));
    let start = asm[..pos].rfind('\n').map_or(0, |i| i + 1);
    let block_start = asm[..start]
        .rmatch_indices('\n')
        .find_map(|(idx, _)| {
            let line = asm[idx + 1..].lines().next().unwrap_or("");
            is_asm_label(line).then_some(idx + 1)
        })
        .unwrap_or(0);
    let after = &asm[pos..];
    let block_end = after
        .match_indices('\n')
        .find_map(|(idx, _)| {
            let line = after[idx + 1..].lines().next().unwrap_or("");
            is_asm_label(line).then_some(pos + idx)
        })
        .unwrap_or(asm.len());
    &asm[block_start..block_end]
}

#[test]
fn cpu_simd_packed_gemm_cross_target_asm_zero_spills() {
    // 1. x86_64 Ryzen 7950X3D (AVX-512, 32 ZMM regs, 16 cores, BF16 + VNNI + F32).
    let ryzen = synthetic_profile(CpuArchKind::X86_64, 64, 32, 16);
    let planner = cpu_planner(&ryzen);
    let device = &planner.device;
    let target = &device.target;

    // Decode M=1 skips panel pack; large GEMM 1024^3 ranks packed #1.
    let decode = planner.gemm_ranked(1, 1, 1024, 1024, &Epilogue::DEFAULT);
    assert!(!decode[0].packed, "Ryzen decode M=1 must not rank packed #1: {:?}", decode[0]);
    let large = planner.gemm_ranked(1, 1024, 1024, 1024, &Epilogue::DEFAULT);
    assert!(large[0].packed, "Ryzen 1024^3 must rank packed #1: {:?}", large[0]);

    let cfg_12x32 = gemm_lattice(target)
        .into_iter()
        .find(|c| c.packed && c.tile[0] == 12 && c.tile[1] == 32)
        .expect("AVX-512 packed lattice must include [12, 32, ...] (24 ZMM accumulators)");
    let spec_f = super::gemm_spec(1024, 1024, 1024).admitted(&planner, cfg_12x32).expect("admit [12, 32] packed");
    let spec_i8 =
        GemmSpec { epilogue: Epilogue { out_f32: true, ..Epilogue::DEFAULT }, ..super::gemm_spec(1024, 1024, 1024) }
            .admitted(&planner, cfg_12x32)
            .expect("admit [12, 32] packed i8");

    for (tag, prog, dtype, mnem, forbid) in [
        ("ryzen_packed_bf16_12x32", gemm_packed::<BF16>(&spec_f), ScalarDType::BFloat16, "vdpbf16ps", Some("vpermi2d")),
        ("ryzen_packed_f32_12x32", gemm_packed::<F32>(&spec_f), ScalarDType::Float32, "vfmadd231ps", None),
        ("ryzen_packed_i8_12x32", gemm_packed::<I8>(&spec_i8), ScalarDType::Int8, "vpdpbusd", None),
    ] {
        let ir = lower::render(prog, &cfg_12x32.lowering(device)).expect(tag);
        if let Some(asm) = clang_asm_opt("x86_64-none-unknown-elf", "-O3", &ir, tag) {
            assert!(asm.contains(mnem), "{tag}: missing {mnem} in asm:\n{asm}");
            if let Some(bad) = forbid {
                assert!(!asm.contains(bad), "{tag}: forbidden shuffle {bad} in packed asm:\n{asm}");
            }
            let loop_asm = extract_loop_block(&asm, mnem);
            assert!(
                !loop_asm.contains("(%rsp)"),
                "{tag}: inner K-loop spilled to stack (%rsp)!\n--- INNER LOOP ---\n{loop_asm}"
            );
            assert!(
                loop_asm.matches(mnem).count() >= 24,
                "{tag}: expected >= 24 {mnem} ops per unrolled K-loop body, got {}:\n{loop_asm}",
                loop_asm.matches(mnem).count()
            );
        }
        // Verify the corresponding parallel panel packer compiles cleanly too.
        let pack_spec = if dtype == ScalarDType::Int8 { &spec_i8 } else { &spec_f };
        let pack_raw = crate::ops::pack::pack_dense_pair_raw(pack_spec, dtype, device).expect("pack raw");
        let pack_linear = pack_raw
            .body
            .op()
            .sources()
            .into_iter()
            .find(|u| matches!(u.op(), Op::Linear(..)))
            .expect("pack raw body contains Linear");
        let pack_ir = svod_codegen::llvm::LlvmTextRenderer::new()
            .render(&pack_linear, Some(&pack_raw.name))
            .expect("pack IR")
            .code;
        clang_compile_check("x86_64-none-unknown-elf", &pack_ir, &format!("{tag}_pack"));
    }

    // 2. x86_64 AVX2 (256-bit, 16 YMM regs, 8 cores): packed [12, 8, 8] -> 12 YMM accumulators, zero spills.
    let avx2 = synthetic_profile(CpuArchKind::X86_64, 32, 16, 8);
    let avx2_planner = cpu_planner(&avx2);
    let cfg_avx2 = gemm_lattice(&avx2_planner.device.target)
        .into_iter()
        .find(|c| c.packed && c.tile[0] == 12 && c.tile[1] == 8)
        .expect("AVX2 packed lattice must include [12, 8, ...] (12 YMM accumulators)");
    let spec_avx2 = super::gemm_spec(256, 256, 256).admitted(&avx2_planner, cfg_avx2).unwrap();
    let avx2_ir = lower::render(gemm_packed::<F32>(&spec_avx2), &cfg_avx2.lowering(&avx2_planner.device)).unwrap();
    if let Some(asm) = clang_asm_opt("x86_64-none-unknown-elf", "-O3", &avx2_ir, "avx2_packed_f32_12x8") {
        let fma_mnem = ["vfmadd231ps", "vfmadd213ps", "vfmadd132ps"]
            .into_iter()
            .find(|m| asm.contains(m))
            .unwrap_or_else(|| panic!("avx2 packed f32 missing vfmadd*ps in asm:\n{asm}"));
        let loop_asm = extract_loop_block(&asm, fma_mnem);
        assert!(!loop_asm.contains("(%rsp)"), "avx2 inner K-loop spilled to stack!\n{loop_asm}");
    }

    // 3. AArch64 NEON (128-bit, 32 Q-regs, 10 cores): packed [12, 8, 8] -> 24 Q-reg accumulators, zero spills.
    let neon = synthetic_profile(CpuArchKind::AArch64, 16, 32, 10);
    let neon_planner = cpu_planner(&neon);
    let neon_dev = &neon_planner.device;
    let cfg_neon = gemm_lattice(&neon_dev.target)
        .into_iter()
        .find(|c| c.packed && c.tile[0] == 12 && c.tile[1] == 8)
        .expect("NEON packed lattice must include [12, 8, ...] (24 Q-reg accumulators)");
    let spec_nf = super::gemm_spec(256, 256, 256).admitted(&neon_planner, cfg_neon).unwrap();
    let spec_ni8 =
        GemmSpec { epilogue: Epilogue { out_f32: true, ..Epilogue::DEFAULT }, ..super::gemm_spec(256, 256, 256) }
            .admitted(&neon_planner, cfg_neon)
            .unwrap();
    for (tag, prog, dtype, mnem) in [
        ("neon_packed_bf16_12x8", gemm_packed::<BF16>(&spec_nf), ScalarDType::BFloat16, "bfdot"),
        ("neon_packed_f32_12x8", gemm_packed::<F32>(&spec_nf), ScalarDType::Float32, "fmla"),
        ("neon_packed_i8_12x8", gemm_packed::<I8>(&spec_ni8), ScalarDType::Int8, "sdot"),
    ] {
        let ir = lower::render(prog, &cfg_neon.lowering(neon_dev)).expect(tag);
        if let Some(asm) = clang_asm_opt("aarch64-none-unknown-elf", "-O3", &ir, tag) {
            assert!(asm.contains(mnem), "{tag}: missing {mnem} in aarch64 asm:\n{asm}");
            let loop_asm = extract_loop_block(&asm, mnem);
            assert!(
                !loop_asm.contains("[sp,") && !loop_asm.contains("[sp]"),
                "{tag}: NEON inner K-loop spilled to stack!\n--- INNER LOOP ---\n{loop_asm}"
            );
        }
        let pack_spec = if dtype == ScalarDType::Int8 { &spec_ni8 } else { &spec_nf };
        let pack_raw = crate::ops::pack::pack_dense_pair_raw(pack_spec, dtype, neon_dev).expect("neon pack raw");
        let pack_linear = pack_raw
            .body
            .op()
            .sources()
            .into_iter()
            .find(|u| matches!(u.op(), Op::Linear(..)))
            .expect("neon pack raw body contains Linear");
        let pack_ir = svod_codegen::llvm::LlvmTextRenderer::new()
            .render(&pack_linear, Some(&pack_raw.name))
            .expect("neon pack IR")
            .code;
        clang_compile_check("aarch64-none-unknown-elf", &pack_ir, &format!("{tag}_pack"));
    }
}

#[test]
fn live_cpu_simd_packed_gemm_execution_parity() {
    with_cpu_untuned(|| {
        let Ok(mut profile) = CpuNodeProfile::probe(0) else {
            return;
        };
        // Force pure-SIMD path (`CpuSimd`, no SME/AMX) on live host hardware.
        profile.isa.matrix = CpuMatrixIsa::None;
        let simd = cpu_planner(&profile);
        let dev = &simd.device;
        let cfg = gemm_lattice(&dev.target)
            .into_iter()
            .find(|c| c.packed && c.tile[0] == 12 && c.tile[1] == 8)
            .or_else(|| gemm_lattice(&dev.target).into_iter().find(|c| c.packed))
            .expect("host CPU SIMD must offer a packed GemmCfg");
        let [bm, bn, _] = cfg.tile;

        let run_packed_linear = |x: &Tensor,
                                 w: &Tensor,
                                 m: usize,
                                 n: usize,
                                 k: usize,
                                 epilogue: Epilogue,
                                 bias: Option<&Tensor>,
                                 residual: Option<&Tensor>|
         -> Tensor {
            let halves = if epilogue.gated { 2 } else { 1 };
            let spec = GemmSpec { epilogue, ..super::gemm_spec(m, n, k) }.admitted(&simd, cfg).expect("admit packed");
            let (a_pack, b_pack) =
                crate::ops::pack::pack_dense_pair(cfg.core, x, w, m, n, k, bm, bn, halves, None, dev)
                    .expect("pack_simd_pair");
            assert!(has_call(&a_pack, "simd_pack_pair"), "packed SIMD tensor must invoke simd_pack_pair");
            let out_dtype = if epilogue.out_f32 { DType::Float32 } else { x.dtype() };
            let y = Tensor::empty(&[m, n], out_dtype);
            let prog = match x.dtype().base() {
                ScalarDType::Float32 => gemm_packed::<F32>(&spec),
                ScalarDType::Float16 => gemm_packed::<F16>(&spec),
                ScalarDType::BFloat16 => gemm_packed::<BF16>(&spec),
                ScalarDType::Int8 => gemm_packed::<I8>(&spec),
                other => panic!("unexpected dtype {other:?}"),
            };
            let lowering = cfg.lowering(dev);
            let ins: Vec<&Tensor> =
                [Some(&a_pack), Some(&b_pack), bias, residual, Some(&y)].into_iter().flatten().collect();
            let ranges = vec![None; ins.len()];
            crate::launch::graph_launch_ranged(prog, &lowering, &ins, &ranges).expect("launch gemm_packed")
        };

        // 1. Plain linear across F32, F16, BF16 with aligned and ragged (M, N, K) shapes.
        for (dtype, m, n, k, tol) in [
            (DType::Float32, 48usize, 32usize, 64usize, 1e-4),
            (DType::Float32, 29, 27, 24, 1e-4),
            (DType::Float16, 37, 28, 64, 2e-2),
            (DType::BFloat16, 29, 48, 64, 3e-2),
            (DType::BFloat16, 37, 27, 24, 3e-2),
        ] {
            let x = make_tensor(&det_f32(m * k, 2001 + m as u64, 0.35), &[m, k], dtype.clone());
            let w = make_tensor(&det_f32(n * k, 3001 + n as u64, 0.35), &[n, k], dtype.clone());
            realize_lowp(&dtype, &[&x, &w]);
            let got = cpu_plan_eval(&run_packed_linear(&x, &w, m, n, k, Epilogue::DEFAULT, None, None));
            let want = cpu_plan_eval(&crate::ops::linear::graph(&x, &w, Linear::default()).unwrap());
            super::assert_rel_close(&format!("live packed simd {dtype:?} {m}x{n}x{k}"), &got, &want, tol);
        }

        // 2. Int8 (`sdot` / `vpdpbusd` / fallback) with both `k_rem > 0` (`k=24 -> k_steps=6 -> 4+2`)
        //    and `k_main == 0` (`k=8 -> k_steps=2 -> 0+2`) on ragged M and N.
        for (m, n, k) in [(29usize, 27usize, 24usize), (17, 19, 8)] {
            let edge = [-128i8, -64, -7, -1, 0, 1, 13, 63, 127];
            let xv: Vec<i8> = (0..m * k).map(|i| edge[(i * 3 + 1) % edge.len()]).collect();
            let wv: Vec<i8> = (0..n * k).map(|i| edge[(i * 5 + 2) % edge.len()]).collect();
            let x = Tensor::from_slice(&xv).try_reshape([m, k]).unwrap();
            let w = Tensor::from_slice(&wv).try_reshape([n, k]).unwrap();
            let epilogue = Epilogue { out_f32: true, ..Epilogue::DEFAULT };
            let got = cpu_plan_eval(&run_packed_linear(&x, &w, m, n, k, epilogue, None, None));
            let mut want = vec![0.0f32; m * n];
            for i in 0..m {
                for j in 0..n {
                    let s: i32 = (0..k).map(|kk| i32::from(xv[i * k + kk]) * i32::from(wv[j * k + kk])).sum();
                    want[i * n + j] = s as f32;
                }
            }
            assert_eq!(got, want, "live packed simd i8 {m}x{n}x{k} must be bit-exact");
        }

        // 3. Fused bias + SiLU + scale + residual on ragged F32 and BF16.
        for (dtype, tol) in [(DType::Float32, 1e-4), (DType::BFloat16, 3e-2)] {
            let (m, n, k) = (29usize, 27usize, 64usize);
            let x = make_tensor(&det_f32(m * k, 4001, 0.3), &[m, k], dtype.clone());
            let w = make_tensor(&det_f32(n * k, 4002, 0.3), &[n, k], dtype.clone());
            let bias = make_tensor(&det_f32(n, 4003, 0.2), &[n], dtype.clone());
            let res = make_tensor(&det_f32(m * n, 4004, 0.2), &[m, n], dtype.clone());
            realize_lowp(&dtype, &[&x, &w, &bias, &res]);
            let epilogue = Epilogue {
                bias: true,
                act: Act::Silu,
                gated: false,
                residual: true,
                scale: Some(crate::kernels::gemm::Scale::new(0.5)),
                out_f32: false,
                rope: None,
            };
            let opts = Linear {
                bias: Some(&bias),
                act: Act::Silu,
                gated: false,
                residual: Some(&res),
                scale: Some(0.5),
                rope: None,
                into: None,
            };
            let got = cpu_plan_eval(&run_packed_linear(&x, &w, m, n, k, epilogue, Some(&bias), Some(&res)));
            let want = cpu_plan_eval(&crate::ops::linear::graph(&x, &w, opts).unwrap());
            super::assert_rel_close(&format!("live packed simd fused {dtype:?}"), &got, &want, tol);
        }

        // 4. Gated SwiGLU (`halves_b = 2`) with bias on ragged F32 and BF16.
        for (dtype, tol) in [(DType::Float32, 1e-4), (DType::BFloat16, 3e-2)] {
            let (m, n, k) = (29usize, 27usize, 64usize);
            let x = make_tensor(&det_f32(m * k, 5001, 0.3), &[m, k], dtype.clone());
            let w = make_tensor(&det_f32(2 * n * k, 5002, 0.3), &[2 * n, k], dtype.clone());
            let bias = make_tensor(&det_f32(2 * n, 5003, 0.2), &[2 * n], dtype.clone());
            realize_lowp(&dtype, &[&x, &w, &bias]);
            let epilogue = Epilogue { bias: true, act: Act::Silu, gated: true, ..Epilogue::DEFAULT };
            let opts = Linear { bias: Some(&bias), act: Act::Silu, gated: true, ..Linear::default() };
            let got = cpu_plan_eval(&run_packed_linear(&x, &w, m, n, k, epilogue, Some(&bias), None));
            let want = cpu_plan_eval(&crate::ops::linear::graph(&x, &w, opts).unwrap());
            super::assert_rel_close(&format!("live packed simd swiglu {dtype:?}"), &got, &want, tol);
        }

        // 5. Dynamic `LiveRows::Flat` (multi-batch flattened gather with padded per-batch stride).
        {
            let (b_cap, t_cap, n, k) = (2usize, 16usize, 24usize, 64usize);
            let t_live = 11usize;
            let x_data = det_f32(b_cap * t_cap * k, 6001, 0.3);
            let w_data = det_f32(n * k, 6002, 0.3);
            let x = make_tensor(&x_data, &[b_cap, t_cap, k], DType::Float32);
            let w = make_tensor(&w_data, &[n, k], DType::Float32);
            let _t_var = Variable::new("t_pk", 1, t_cap as i64);
            let x_sym = x.try_shrink([(0, b_cap as isize), (0, t_cap as isize), (0, k as isize)]).unwrap();
            let live_dim = crate::kernels::LiveDim::unit(Var { name: "t_pk".into(), min: 1, max: t_cap as i64 });
            let live = crate::kernels::LiveRows::Flat(crate::kernels::FlatRows {
                batch: crate::kernels::PerBatch::Static(b_cap),
                per_batch: crate::kernels::PerBatch::Dim(live_dim),
                cap_per_batch: t_cap,
            });
            let spec = GemmSpec {
                m: b_cap * t_cap,
                n,
                k,
                batch: crate::kernels::Batch::Static(1),
                live: Some(live.clone()),
                epilogue: Epilogue::DEFAULT,
                windows: Default::default(),
            }
            .admitted(&simd, cfg)
            .expect("admit flat live packed");
            let (a_pack, b_pack) = crate::ops::pack::pack_dense_pair(
                cfg.core,
                &x_sym,
                &w,
                b_cap * t_cap,
                n,
                k,
                bm,
                bn,
                1,
                Some(&live),
                dev,
            )
            .expect("pack flat live");
            let y = Tensor::empty(&[b_cap, t_cap, n], DType::Float32);
            let prog = gemm_packed::<F32>(&spec);
            let out = crate::launch::graph_launch_ranged(
                prog,
                &cfg.lowering(dev),
                &[&a_pack, &b_pack, &y],
                &[None, None, None],
            )
            .expect("launch flat live packed");
            let mut plan = out.prepare().expect("prepare flat live");
            plan.execute_with_vars(&[("t_pk", t_live as i64)]).expect("exec flat live");
            let got = out.to_vec::<f32>().unwrap();
            for b in 0..b_cap {
                for r in 0..t_live {
                    for c in 0..n {
                        let want: f32 = (0..k).map(|kk| x_data[(b * t_cap + r) * k + kk] * w_data[c * k + kk]).sum();
                        let g = got[(b * t_cap + r) * n + c];
                        assert!(
                            (g - want).abs() <= 1e-4 * want.abs().max(1.0),
                            "flat live packed [{b},{r},{c}] = {g}, want {want}"
                        );
                    }
                }
            }
        }
    });
}
