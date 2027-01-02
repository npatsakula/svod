//! Cross-target CPU capability registration, ISA/matrix LLVM IR & clang assembly
//! checks (SME2, Apple AMX, Intel AMX, AVX-512 BF16+VNNI, NEON sdot+bfdot,
//! SVE2), packed SIMD zero-spill assembly checks, and VNNI algebraic invariants.

use test_case::test_case;

use super::super::cpu::*;
use crate::atoms::{AtomEmit, LaneMove};
use crate::build::{BF16, F16, F32};
use crate::kernels::attention::attention as fa_kernel;
use crate::kernels::gemm::{gemm, gemm_packed, pack_pair};
use crate::kernels::nearest::{
    NearestMergeSpec, nearest as nearest_kernel, nearest_merge_for, nearest_select, nearest_select_for,
};
use crate::ops::config::{gemm_lattice, has_kernels};

const X86: &str = "x86_64-none-unknown-elf";
const ARM: &str = "aarch64-none-unknown-elf";

fn render_ir(prog: Program, low: &Lowering) -> String {
    lower::render(prog, low).unwrap()
}

fn assert_hoisted(ir: &str, tag: &str, pro: &str, epi: &str) {
    assert_eq!((ir.matches(pro).count(), ir.matches(epi).count()), (1, 1), "{tag}: hoist `{pro}`/`{epi}` once");
}

fn assert_intel_amx_asm(asm: &str, tag: &str, tdp: &str) {
    assert!(asm.contains(tdp), "{tag}: asm missing {tdp}");
    assert_eq!(asm.matches("ldtilecfg").count(), 1, "{tag}: expected exactly 1 ldtilecfg from X86TileConfig");
    assert!(asm.rfind("ldtilecfg").unwrap() < asm.find(tdp).unwrap(), "{tag}: ldtilecfg not hoisted");
    assert!(asm.find("tilerelease").unwrap() > asm.rfind("tilestored").unwrap(), "{tag}: tilerelease not hoisted");
}

fn check_ir_and_asm(triple: &str, feats: &[&str], ir: &str, ir_needles: &[&str], asm_needles: &[&str], tag: &str) {
    assert_contains_all(ir, ir_needles, tag);
    if let Some(asm) = clang_check(triple, feats, "-S", "-O2", ir, tag) {
        assert_contains_all(&asm, asm_needles, &format!("{tag} asm"));
    }
}

type PackedCase<'a> = (&'a str, ScalarDType, &'a [&'a str], &'a [&'a str], Option<&'a str>);
type PackedCfg<'a> = (&'a str, &'a str, usize, usize, usize);

fn verify_packed_suite(p: &Planner, tgt: PackedCfg<'_>, chk: (&[&str], usize, bool), cases: &[PackedCase<'_>]) {
    let ((triple, pfx, dim, tm, tn), (spills, min_ops, pack), dev) = (tgt, chk, &p.device);
    let cfg = gemm_lattice(&dev.target).into_iter().find(|c| c.packed && c.tile[0] == tm && c.tile[1] == tn).unwrap();
    let sf = gemm_spec(dim, dim, dim).admitted(p, cfg).unwrap();
    let ep = Epilogue { out_f32: true, ..Epilogue::DEFAULT };
    let si = GemmSpec { epilogue: ep, ..gemm_spec(dim, dim, dim) }.admitted(p, cfg).unwrap();
    for &(sfx, dt, feats, mnems, forbid) in cases {
        let tag = format!("{pfx}_{sfx}");
        let (prog, pack_prog) = match dt {
            ScalarDType::BFloat16 => (gemm_packed::<BF16>(&sf), pack_pair::<BF16>(&sf)),
            ScalarDType::Float32 => (gemm_packed::<F32>(&sf), pack_pair::<F32>(&sf)),
            ScalarDType::Int8 => (gemm_packed::<I8>(&si), pack_pair::<I8>(&si)),
            _ => unreachable!(),
        };
        if let Some(asm) = clang_check(triple, feats, "-S", "-O3", &render_ir(prog, &cfg.lowering(dev)), &tag) {
            let m = mnems.iter().copied().find(|m| asm.contains(m)).unwrap_or_else(|| panic!("{tag}: {mnems:?}"));
            assert!(forbid.is_none_or(|bad| !asm.contains(bad)), "{tag}: forbidden shuffle {forbid:?}");
            let lp = extract_loop_block(&asm, m);
            spills.iter().for_each(|&sp| assert!(!lp.contains(sp), "{tag}: spilled ({sp})!\n{lp}"));
            assert!(lp.matches(m).count() >= min_ops, "{tag}: expected >= {min_ops} {m} ops");
        }
        if pack {
            let ir = render_ir(pack_prog, &cfg.lowering(dev));
            clang_check(triple, feats, "-c", "-O2", &ir, &format!("{tag}_pack"));
        }
    }
}

fn verify_simd_dot(
    p: &Planner,
    (triple, prefix, gn): (&str, &str, usize),
    bf: (&[&str], &[&str], &[&str]),
    i8: (&[&str], &[&str], &[&str]),
    b_ts: &[bool],
) {
    let (dev, target) = (&p.device, &p.device.target);
    let g = admit_gemm(p, 32, gn, 64);
    let fa = admit_attn(p, (32, 32, 4, 4, 64), AttnMask { causal: true, ..AttnMask::default() }, false);
    let ns = admit_nearest(p, nearest_spec(32, 64, 64, ScalarDType::Int8, Metric::NegDot, 1), |c| !c.is_gemv());
    let run = |s: &str, ir: String, (feats, ir_n, asm_n): (&[&str], &[&str], &[&str])| {
        check_ir_and_asm(triple, feats, &ir, ir_n, asm_n, &format!("{prefix}_{s}"))
    };
    run("bf16_gemm", render_ir(gemm::<BF16>(&g), &g.cfg().lowering(dev)), bf);
    run("bf16_attn", render_ir(fa_kernel::<BF16>(&fa), &fa.cfg().lowering(dev)), (bf.0, &bf.1[..1], bf.2));
    run("i8_nearest", render_ir(nearest_kernel::<I8>(&ns), &ns.cfg().lowering(dev)), i8);
    for &b_t in b_ts {
        let s = format!("i8_bt_{b_t}");
        let prog = make_i8_gemm_prog(format!("{prefix}_{s}"), 8, 16, 16, b_t);
        run(&s, render_standalone(prog, &Lowering::new(dev), target), (i8.0, &i8.1[..1], i8.2));
    }
}

#[test_case(CpuArchKind::AArch64, (16, 32, 10), (4, 4, 4), (4, 128); "aarch64 128b 32reg")]
#[test_case(CpuArchKind::X86_64, (16, 16, 8), (4, 4, 4), (4, 64); "x86_64 128b 16reg")]
#[test_case(CpuArchKind::X86_64, (32, 16, 8), (4, 8, 4), (8, 128); "x86_64 256b 16reg")]
#[test_case(CpuArchKind::X86_64, (64, 32, 16), (4, 16, 4), (16, 512); "x86_64 512b 32reg")]
#[test_case(CpuArchKind::RiscV64, (32, 32, 8), (4, 8, 4), (8, 256); "riscv64 256b 32reg")]
#[test_case(CpuArchKind::Other, (4, 4, 1), (1, 1, 4), (1, 4); "scalar 32b 4reg")]
fn cpu_target_registers_factual_capabilities_and_lowers(
    arch: CpuArchKind,
    c: (usize, usize, usize),
    mnk: (u32, u32, u32),
    v: (u32, u32),
) {
    let ((sb, regs, cores), (lanes, want_regs)) = (c, v);
    let planner = cpu_planner(&synthetic_profile(arch, sb, regs, cores));
    let (dev, target) = (&planner.device, &planner.device.target);
    assert!(target.is_cpu() && has_kernels(target) && !gemm_lattice(target).is_empty());
    assert_eq!(
        (target.wave, target.lane_move, target.sms, target.occupancy.registers, target.cpu_vec_lanes()),
        (1, LaneMove::None, Some(cores as u32), want_regs, Some(lanes))
    );
    for dt in [ScalarDType::Float32, ScalarDType::Float16, ScalarDType::BFloat16] {
        let a = target.mma(dt, ScalarDType::Float32).unwrap();
        assert_eq!(((a.m, a.n, a.k), &a.emit, a.swappable()), (mnk, &AtomEmit::CpuSimd { vec_lanes: lanes }, false));
    }
    let lowered = lower::standalone(gemm::<F32>(&admit_gemm(&planner, 32, 32, 32)), &Lowering::new(dev)).unwrap();
    let srcs = lowered.linear.op().sources();
    let has_cid = srcs.iter().any(|u| matches!(u.op(), Op::Param(p) if p.arg.name.as_deref() == Some("core_id")));
    assert_eq!(has_cid, cores > 1);
    let ir = lowered.text(target).unwrap();
    assert!(!ir.contains("lidx0") && !ir.contains("gidx0"));
    let fma = if lanes > 1 { format!("@llvm.fmuladd.v{lanes}f32(") } else { "@llvm.fmuladd.f32(".into() };
    assert_contains_all(&ir, &[&fma, "align 64"], &format!("{arch:?}"));
}

#[test]
fn cpu_matrix_arm_sme2_registers_and_lowers_unpacked_and_packed() {
    let planner = cpu_planner(&sme2_profile());
    let (dev, target) = (&planner.device, &planner.device.target);
    assert!(target.has_cpu_matrix() && target.occupancy.acc_file == 1024 && target.sms == Some(10));
    for dt in [ScalarDType::Float32, ScalarDType::Float16, ScalarDType::BFloat16] {
        let a = target.mma(dt, ScalarDType::Float32).unwrap();
        assert!(a.emit == AtomEmit::CpuArmSme { sme2: true, svl_bytes: 64 } && a.reads_smem());
    }
    let (spec, low) = (admit_gemm(&planner, 64, 64, 64), Lowering::new(dev));
    let unpacked = render_standalone(gemm::<F32>(&spec), &low, target);
    assert_contains_all(
        &unpacked,
        &["\"no-builtins\"", "\"aarch64_pstate_sm_body\"", "\"aarch64_new_za\""],
        "SME attrs",
    );
    for s in ["ld1w.horiz", "st1w.vert", "mopa.nxv4f32", "st1w.horiz"] {
        assert!(unpacked.contains(&format!("@llvm.aarch64.sme.{s}")), "unpacked SME: missing {s}");
    }
    let packed_f32 = render_standalone(gemm_packed::<F32>(&spec), &low, target);
    assert_contains_all(&packed_f32, &["@llvm.aarch64.sme.zero(i32 255)", "@llvm.aarch64.sme.mopa.nxv4f32"], "packed");
    assert!(!packed_f32.contains("@llvm.aarch64.sme.st1w.vert") && !packed_f32.contains("alloca ["));
    for (p, s) in [(gemm_packed::<F16>(&spec), "nxv8f16"), (gemm_packed::<BF16>(&spec), "nxv8bf16")] {
        assert!(render_standalone(p, &low, target).contains(&format!("@llvm.aarch64.sme.mopa.wide.{s}")));
    }
}

#[test]
fn cpu_matrix_apple_amx_registers_and_lowers() {
    let planner = cpu_planner(&apple_amx_profile());
    let (dev, target) = (&planner.device, &planner.device.target);
    assert!(target.has_cpu_matrix() && target.occupancy.acc_file == 1024);
    for (in_dt, out_dt, want_k) in [
        (ScalarDType::Float32, ScalarDType::Float32, 16u32),
        (ScalarDType::Float16, ScalarDType::Float32, 32u32),
        (ScalarDType::BFloat16, ScalarDType::Float32, 32u32),
        (ScalarDType::Int8, ScalarDType::Int32, 64u32),
    ] {
        let atom = target.mma(in_dt, out_dt).unwrap();
        assert_eq!((atom.m, atom.n, atom.k, &atom.emit), (16, 16, want_k, &AtomEmit::CpuAppleAmx { version: 2 }));
        assert!(atom.reads_smem());
    }

    let spec = admit_gemm(&planner, 64, 64, 64);
    let i8s = admit_nearest(&planner, nearest_spec(64, 128, 64, ScalarDType::Int8, Metric::NegDot, 1), |c| {
        c.core == Core::Warp
    });
    let (glow, ilow) = (spec.cfg().lowering(dev), i8s.cfg().lowering(dev));
    // f32 -> fma32 (0x00201180) + extrv (0x00201120) + sty (0x00201060) + ldz/stz
    // f16 / bf16 (M2+) -> matfp (0x002012a0) + ldzi/stzi (0x002010c0/0x002010e0) + extrv
    // i8 -> matint (0x00201280) + ldz/stz + extrv
    for (tag, prog, low, needles) in [
        (
            "apple_amx_f32",
            gemm::<F32>(&spec),
            &glow,
            &[
                "0x00201220", "0x00201080", "0x00201120", "0x00201060", "0x00201020", "0x00201000", "0x00201180",
                "0x002010a0", "0x00201221",
            ][..],
        ),
        (
            "apple_amx_f16",
            gemm::<F16>(&spec),
            &glow,
            &[
                "0x00201220", "0x00201120", "0x00201060", "0x00201020", "0x00201000", "0x002012a0", "0x002010e0",
                "0x00201221",
            ][..],
        ),
        (
            "apple_amx_bf16_v2",
            gemm::<BF16>(&spec),
            &glow,
            &[
                "0x00201220", "0x00201120", "0x00201060", "0x00201020", "0x00201000", "0x002012a0", "0x002010e0",
                "0x00201221",
            ][..],
        ),
        (
            "apple_amx_i8",
            nearest_kernel::<I8>(&i8s),
            &ilow,
            &[
                "0x00201220", "0x00201120", "0x00201060", "0x00201020", "0x00201000", "0x00201280", "0x002010a0",
                "0x00201221",
            ][..],
        ),
    ] {
        let ir = render_standalone(prog, low, target);
        assert_contains_all(&ir, needles, tag);
        assert_hoisted(&ir, tag, "0x00201220", "0x00201221");
        assert!(!ir.contains("mov x0,"), "{tag}: should pin operand directly via {{x0}}");
        assert!(ir.find("0x00201020").unwrap() < ir.find("0x00201000").unwrap(), "{tag}: ldy before ldx");
        clang_check(ARM, &[], "-c", "-O2", &ir, tag);
    }

    // Packed full-K Apple AMX panels (`PanelPackKind::Outer { tile: 16, row_bytes: 64, k_step: 1 }`)
    // across f32, f16, bf16 (v2 & M1 v1), and i8 -> i32.
    let pcfg = gemm_lattice(target)
        .into_iter()
        .find(|c| c.packed && c.core == Core::Warp && c.tile[0] == 32 && c.tile[1] == 32)
        .unwrap();
    let pspec = gemm_spec(64, 64, 64).admitted(&planner, pcfg).unwrap();
    let plow = pcfg.lowering(dev);
    for (tag, pack_p, gemm_p, op_word) in [
        ("apple_amx_packed_f32", pack_pair::<F32>(&pspec), gemm_packed::<F32>(&pspec), "0x00201180"),
        ("apple_amx_packed_f16", pack_pair::<F16>(&pspec), gemm_packed::<F16>(&pspec), "0x002012a0"),
        ("apple_amx_packed_bf16_v2", pack_pair::<BF16>(&pspec), gemm_packed::<BF16>(&pspec), "0x002012a0"),
    ] {
        let pk_ir = render_ir(pack_p, &plow);
        assert_hoisted(&pk_ir, &format!("{tag}_pack"), "0x00201220", "0x00201221");
        assert_contains_all(&pk_ir, &["0x00201080", "0x00201120", "0x00201060"], &format!("{tag}_pack"));
        clang_check(ARM, &[], "-c", "-O2", &pk_ir, &format!("{tag}_pack"));

        let gm_ir = render_ir(gemm_p, &plow);
        assert_hoisted(&gm_ir, tag, "0x00201220", "0x00201221");
        assert_contains_all(&gm_ir, &["0x00201020", "0x00201000", op_word], tag);
        clang_check(ARM, &[], "-c", "-O2", &gm_ir, tag);
    }

    // M1 (version 1) bf16 falls back to f32-cast + fma32 rather than emitting M2-only bf16 matfp.
    let m1 = cpu_planner(&matrix_profile(CpuArchKind::AArch64, 16, 8, CpuMatrixIsa::AppleAmx { version: 1 }));
    let m1_spec = admit_gemm(&m1, 64, 64, 64);
    let m1_bf16 = render_standalone(gemm::<BF16>(&m1_spec), &m1_spec.cfg().lowering(&m1.device), &m1.device.target);
    assert!(m1_bf16.contains("0x00201180") && !m1_bf16.contains("0x002012a0"), "M1 bf16 must use fma32");
    clang_check(ARM, &[], "-c", "-O2", &m1_bf16, "apple_amx_bf16_v1");
    let m1_pspec = gemm_spec(64, 64, 64).admitted(&m1, pcfg).unwrap();
    let m1_p_ir = render_ir(gemm_packed::<BF16>(&m1_pspec), &pcfg.lowering(&m1.device));
    assert!(m1_p_ir.contains("0x00201180") && !m1_p_ir.contains("0x002012a0"), "M1 packed bf16 must use fma32");
    clang_check(ARM, &[], "-c", "-O2", &m1_p_ir, "apple_amx_packed_bf16_v1");

    // Attention across f32, f16, bf16 (tests both b_t=true Q@K^T and direct-ldx b_t=false P@V).
    let fa = admit_attn(&planner, (64, 64, 4, 4, 64), AttnMask::default(), true);
    for (tag, prog, op_word) in [
        ("apple_amx_attn_f32", fa_kernel::<F32>(&fa), "0x00201180"),
        ("apple_amx_attn_f16", fa_kernel::<F16>(&fa), "0x002012a0"),
        ("apple_amx_attn_bf16", fa_kernel::<BF16>(&fa), "0x002012a0"),
    ] {
        let fa_ir = render_ir(prog, &fa.cfg().lowering(dev));
        assert_hoisted(&fa_ir, tag, "0x00201220", "0x00201221");
        assert_contains_all(&fa_ir, &[op_word, "<4 x float>"], tag);
        clang_check(ARM, &[], "-c", "-O2", &fa_ir, tag);
    }
}

#[test]
fn live_cpu_apple_amx_native_matfp_matint_extrv_parity() {
    if !cfg!(all(target_arch = "aarch64", target_os = "macos")) {
        return;
    }
    let Ok(host) = CpuNodeProfile::probe(0) else { return };
    // Run on bare-metal Apple Silicon (M1–M3 AppleAmx and M4 ArmSme, which also
    // executes legacy AMX in hardware); skip virtualized macOS CI guests.
    if !matches!(host.isa.matrix, CpuMatrixIsa::AppleAmx { .. } | CpuMatrixIsa::ArmSme { .. }) {
        return;
    }
    let v2 = cpu_planner(&apple_amx_profile());
    let v1 = cpu_planner(&matrix_profile(CpuArchKind::AArch64, 16, 8, CpuMatrixIsa::AppleAmx { version: 1 }));

    with_cpu_untuned(|| {
        // 1. GEMM parity: f32 (fma32 + extrv), f16 (matfp), bf16 v2 (matfp), bf16 v1 (fma32 fallback).
        let spec_v2 = admit_gemm(&v2, 64, 64, 64);
        let low_v2 = spec_v2.cfg().lowering(&v2.device);
        let spec_v1 = admit_gemm(&v1, 64, 64, 64);
        let low_v1 = spec_v1.cfg().lowering(&v1.device);
        let a64: Vec<f64> = det_f32(64 * 64, 17, 0.25).into_iter().map(f64::from).collect();
        let b64: Vec<f64> = det_f32(64 * 64, 37, 0.25).into_iter().map(f64::from).collect();
        for (tag, prog, low, tol) in [
            ("amx_gemm_f32", gemm::<F32>(&spec_v2), &low_v2, 1e-4),
            ("amx_gemm_f16", gemm::<F16>(&spec_v2), &low_v2, 1e-2),
            ("amx_gemm_bf16_v2", gemm::<BF16>(&spec_v2), &low_v2, 5e-2),
            ("amx_gemm_bf16_v1", gemm::<BF16>(&spec_v1), &low_v1, 5e-2),
        ] {
            let params = vec![a64.clone(), b64.clone(), vec![0.0; 64 * 64]];
            let want = interp::run(&prog, params.clone(), &[]).unwrap();
            let got = targets::on_device(prog, low, &params);
            assert_abs_close(tag, got[2].as_ref().unwrap(), &want[2], tol);
        }

        // 2. Causal FlashAttention parity across f32, f16, bf16 (Smem Q@K^T + Reg P @ Smem V direct-ldx).
        let fa = admit_attn(&v2, (64, 64, 2, 2, 64), AttnMask { causal: true, ..AttnMask::default() }, true);
        let fa_low = fa.cfg().lowering(&v2.device);
        let qkv_n = 2 * 64 * 64;
        let q_in: Vec<f64> = det_f32(qkv_n, 41, 0.2).into_iter().map(f64::from).collect();
        let k_in: Vec<f64> = det_f32(qkv_n, 43, 0.2).into_iter().map(f64::from).collect();
        let v_in: Vec<f64> = det_f32(qkv_n, 47, 0.2).into_iter().map(f64::from).collect();
        for (tag, prog, tol) in [
            ("amx_attn_f32", fa_kernel::<F32>(&fa), 2e-4),
            ("amx_attn_f16", fa_kernel::<F16>(&fa), 1e-2),
            ("amx_attn_bf16", fa_kernel::<BF16>(&fa), 5e-2),
        ] {
            let params = vec![q_in.clone(), k_in.clone(), v_in.clone(), vec![0.0; qkv_n]];
            let want = interp::run(&prog, params.clone(), &[]).unwrap();
            let got = targets::on_device(prog, &fa_low, &params);
            assert_abs_close(tag, got[3].as_ref().unwrap(), &want[3], tol);
        }

        // 3. Explicit Place::Reg B (`b_is_reg`) for both `b_t = true` and `b_t = false`,
        //    plus narrow untransposed Smem B (`rn = 1`, exercising `apple_amx_pad_b_rows`),
        //    and exact `i8 -> i32` `matint` across 32x64x128!
        let dev_v2 = Lowering::new(&v2.device);
        let dev_v1 = Lowering::new(&v1.device);
        for b_t in [true, false] {
            // f32 32x32x32 b_is_reg
            let p_f32 = Kernel::record(format!("live_apple_amx_f32_breg_{b_t}"), |k| {
                k.warps(1);
                let (m, n, kk) = (32, 32, 32);
                let (a, b, c) = (k.input::<F32>("a", m * kk), k.input::<F32>("b", n * kk), k.output::<F32>("c", m * n));
                let (bs, bsh) = if b_t { ([kk, 1], Shape::new(n, kk)) } else { ([n, 1], Shape::new(kk, n)) };
                let (va, vb) =
                    (k.view(a, 0, [kk, 1], Shape::new(m, kk), [None, None]), k.view(b, 0, bs, bsh, [None, None]));
                let (ra, rb, acc) = (k.load(va), k.load(vb), k.zeros::<F32>(Shape::new(m, n)));
                let (out, vc) =
                    (k.mma::<F32, _, _>(acc, ra, false, rb, b_t), k.view(c, 0, [n, 1], Shape::new(m, n), [None, None]));
                k.store(vc, *out);
            });
            let params = vec![
                det_f32(32 * 32, 51, 0.25).into_iter().map(f64::from).collect(),
                det_f32(32 * 32, 53, 0.25).into_iter().map(f64::from).collect(),
                vec![0.0; 32 * 32],
            ];
            let want = interp::run(&p_f32, params.clone(), &[]).unwrap();
            let got = targets::on_device(p_f32, &dev_v2, &params);
            assert_abs_close(&format!("apple_amx f32 b_reg b_t={b_t}"), got[2].as_ref().unwrap(), &want[2], 1e-4);

            // f16 & bf16 (v2 + v1) 32x32x64 b_is_reg
            let p_f16 = Kernel::record(format!("live_apple_amx_f16_breg_{b_t}"), |k| {
                k.warps(1);
                let (m, n, kk) = (32, 32, 64);
                let (a, b, c) = (k.input::<F16>("a", m * kk), k.input::<F16>("b", n * kk), k.output::<F32>("c", m * n));
                let (bs, bsh) = if b_t { ([kk, 1], Shape::new(n, kk)) } else { ([n, 1], Shape::new(kk, n)) };
                let (va, vb) =
                    (k.view(a, 0, [kk, 1], Shape::new(m, kk), [None, None]), k.view(b, 0, bs, bsh, [None, None]));
                let (ra, rb, acc) = (k.load(va), k.load(vb), k.zeros::<F32>(Shape::new(m, n)));
                let (out, vc) =
                    (k.mma::<F16, _, _>(acc, ra, false, rb, b_t), k.view(c, 0, [n, 1], Shape::new(m, n), [None, None]));
                k.store(vc, *out);
            });
            let p_bf16 = Kernel::record(format!("live_apple_amx_bf16_breg_{b_t}"), |k| {
                k.warps(1);
                let (m, n, kk) = (32, 32, 64);
                let (a, b, c) =
                    (k.input::<BF16>("a", m * kk), k.input::<BF16>("b", n * kk), k.output::<F32>("c", m * n));
                let (bs, bsh) = if b_t { ([kk, 1], Shape::new(n, kk)) } else { ([n, 1], Shape::new(kk, n)) };
                let (va, vb) =
                    (k.view(a, 0, [kk, 1], Shape::new(m, kk), [None, None]), k.view(b, 0, bs, bsh, [None, None]));
                let (ra, rb, acc) = (k.load(va), k.load(vb), k.zeros::<F32>(Shape::new(m, n)));
                let (out, vc) = (
                    k.mma::<BF16, _, _>(acc, ra, false, rb, b_t),
                    k.view(c, 0, [n, 1], Shape::new(m, n), [None, None]),
                );
                k.store(vc, *out);
            });
            let params16 = vec![
                det_f32(32 * 64, 61, 0.25).into_iter().map(f64::from).collect(),
                det_f32(32 * 64, 67, 0.25).into_iter().map(f64::from).collect(),
                vec![0.0; 32 * 32],
            ];
            let w_f16 = interp::run(&p_f16, params16.clone(), &[]).unwrap();
            let g_f16 = targets::on_device(p_f16, &dev_v2, &params16);
            assert_abs_close(&format!("apple_amx f16 b_reg b_t={b_t}"), g_f16[2].as_ref().unwrap(), &w_f16[2], 1e-2);
            let w_bf16 = interp::run(&p_bf16, params16.clone(), &[]).unwrap();
            let g_bf16_v2 = targets::on_device(p_bf16.clone(), &dev_v2, &params16);
            assert_abs_close(
                &format!("apple_amx bf16 v2 b_reg b_t={b_t}"),
                g_bf16_v2[2].as_ref().unwrap(),
                &w_bf16[2],
                5e-2,
            );
            let g_bf16_v1 = targets::on_device(p_bf16, &dev_v1, &params16);
            assert_abs_close(
                &format!("apple_amx bf16 v1 b_reg b_t={b_t}"),
                g_bf16_v1[2].as_ref().unwrap(),
                &w_bf16[2],
                5e-2,
            );

            // Exact signed i8 -> i32 `matint` 32x64x128 (4 N-tiles + 2 M-tiles + 2 K-blocks!)
            let (mi, ni, ki) = (32, 64, 128);
            let p_i8 = make_i8_gemm_prog(format!("live_apple_amx_i8_breg_{b_t}"), mi, ni, ki, b_t);
            let params_i8 = vec![
                (0..mi * ki).map(|i| (((i * 37 + 13) % 251) as i32 - 125) as f64).collect(),
                (0..ni * ki).map(|i| (((i * 53 + 7) % 251) as i32 - 125) as f64).collect(),
                vec![0.0; mi * ni],
            ];
            let w_i8 = interp::run(&p_i8, params_i8.clone(), &[]).unwrap();
            let g_i8 = targets::on_device(p_i8, &dev_v2, &params_i8);
            assert_abs_close(&format!("apple_amx i8 b_reg b_t={b_t}"), g_i8[2].as_ref().unwrap(), &w_i8[2], 0.0);
        }

        // Narrow untransposed Smem B (`rn = 1`, 16x16x32 f16 and 16x16x64 i8 -> pads via `apple_amx_pad_b_rows`).
        let p_narrow_f16 = Kernel::record("live_apple_amx_narrow_smem_f16", |k| {
            k.warps(1);
            let (a, b, c) = (k.input::<F16>("a", 16 * 32), k.input::<F16>("b", 32 * 16), k.output::<F32>("c", 16 * 16));
            let sa = k.smem::<F16>("sa", 16 * 32);
            let sb = k.smem::<F16>("sb", 32 * 16);
            let (vsa, vsb) =
                (k.smem_view::<F16>(sa, 0, Shape::new(16, 32)), k.smem_view::<F16>(sb, 0, Shape::new(32, 16)));
            let va = k.view(a, 0, [32, 1], Shape::new(16, 32), [None, None]);
            let vb = k.view(b, 0, [16, 1], Shape::new(32, 16), [None, None]);
            let (ra, rb) = (k.load(va), k.load(vb));
            k.store(vsa, ra);
            k.store(vsb, rb);
            let acc = k.zeros::<F32>(Shape::new(16, 16));
            let (out, vc) = (
                k.mma::<F16, _, _>(acc, vsa, false, vsb, false),
                k.view(c, 0, [16, 1], Shape::new(16, 16), [None, None]),
            );
            k.store(vc, *out);
        });
        let p_nf16 = vec![
            det_f32(16 * 32, 71, 0.25).into_iter().map(f64::from).collect(),
            det_f32(32 * 16, 73, 0.25).into_iter().map(f64::from).collect(),
            vec![0.0; 16 * 16],
        ];
        let w_nf16 = interp::run(&p_narrow_f16, p_nf16.clone(), &[]).unwrap();
        let g_nf16 = targets::on_device(p_narrow_f16, &dev_v2, &p_nf16);
        assert_abs_close("apple_amx narrow smem f16", g_nf16[2].as_ref().unwrap(), &w_nf16[2], 1e-2);

        // 4. Full-K pre-packed Apple AMX (`pack_pair` + `gemm_packed`):
        //    [32, 32] & narrow [16, 32], aligned & ragged, across f32, f16, bf16 (v2 & M1 v1), and exact i8 -> i32.
        let run_amx_packed =
            |p: &Planner, tile: [usize; 2], m: usize, n: usize, k: usize, dt: ScalarDType, tol: f64| {
                let cfg = gemm_lattice(&p.device.target)
                    .into_iter()
                    .find(|c| c.packed && c.core == Core::Warp && c.tile[0] == tile[0] && c.tile[1] == tile[1])
                    .unwrap();
                let ep = if dt == ScalarDType::Int8 {
                    Epilogue { out_f32: true, ..Epilogue::DEFAULT }
                } else {
                    Epilogue::DEFAULT
                };
                let spec = GemmSpec { epilogue: ep, ..gemm_spec(m, n, k) }.admitted(p, cfg).unwrap();
                let low = cfg.lowering(&p.device);
                let (bm, bn) = (cfg.tile[0], cfg.tile[1]);
                let (pack_prog, gemm_prog) = match dt {
                    ScalarDType::Float32 => (pack_pair::<F32>(&spec), gemm_packed::<F32>(&spec)),
                    ScalarDType::Float16 => (pack_pair::<F16>(&spec), gemm_packed::<F16>(&spec)),
                    ScalarDType::BFloat16 => (pack_pair::<BF16>(&spec), gemm_packed::<BF16>(&spec)),
                    ScalarDType::Int8 => (pack_pair::<I8>(&spec), gemm_packed::<I8>(&spec)),
                    _ => unreachable!(),
                };
                let (a_in, b_in): (Vec<f64>, Vec<f64>) = if dt == ScalarDType::Int8 {
                    (
                        (0..m * k).map(|i| (((i * 37 + 13) % 251) as i32 - 125) as f64).collect(),
                        (0..n * k).map(|i| (((i * 53 + 7) % 251) as i32 - 125) as f64).collect(),
                    )
                } else {
                    let mut sd = 701u64 + m as u64;
                    (rounded(dt, m * k, &mut sd, |x| x * 0.25), rounded(dt, n * k, &mut sd, |x| x * 0.25))
                };
                let ap_len = m.div_ceil(bm) * bm * k;
                let bp_len = n.div_ceil(bn) * bn * k;
                let pk_params = vec![a_in.clone(), b_in.clone(), vec![0.0; ap_len], vec![0.0; bp_len]];
                let pk_out = targets::on_device(pack_prog, &low, &pk_params);
                let gm_params =
                    vec![pk_out[2].as_ref().unwrap().clone(), pk_out[3].as_ref().unwrap().clone(), vec![0.0; m * n]];
                let got = targets::on_device(gemm_prog, &low, &gm_params);
                let mut want = vec![0.0f64; m * n];
                for i in 0..m {
                    for j in 0..n {
                        want[i * n + j] = (0..k).map(|kk| a_in[i * k + kk] * b_in[j * k + kk]).sum();
                    }
                }
                assert_abs_close(
                    &format!("apple_amx packed {dt:?} tile={tile:?} {m}x{n}x{k}"),
                    got[2].as_ref().unwrap(),
                    &want,
                    tol,
                );
            };
        for (dt, tol) in [(ScalarDType::Float32, 1e-4), (ScalarDType::Float16, 2e-2), (ScalarDType::BFloat16, 5e-2)] {
            run_amx_packed(&v2, [32, 32], 64, 64, 64, dt, tol);
            run_amx_packed(&v2, [16, 32], 50, 44, 64, dt, tol);
        }
        run_amx_packed(&v1, [32, 32], 50, 44, 64, ScalarDType::BFloat16, 5e-2);
        // Packed Apple AMX i8 -> i32 via Tensor + graph_launch (targets::on_device only decodes float/i32 outputs).
        {
            let (m, n, k) = (50usize, 44usize, 128usize);
            let cfg = gemm_lattice(&v2.device.target)
                .into_iter()
                .find(|c| c.packed && c.core == Core::Warp && c.tile[0] == 32 && c.tile[1] == 32)
                .unwrap();
            let ep = Epilogue { out_f32: true, ..Epilogue::DEFAULT };
            let spec = GemmSpec { epilogue: ep, ..gemm_spec(m, n, k) }.admitted(&v2, cfg).unwrap();
            let low = cfg.lowering(&v2.device);
            let xv: Vec<i8> = (0..m * k).map(|i| (((i * 37 + 13) % 251) as i32 - 125) as i8).collect();
            let wv: Vec<i8> = (0..n * k).map(|i| (((i * 53 + 7) % 251) as i32 - 125) as i8).collect();
            let x = Tensor::from_slice(&xv).try_reshape([m, k]).unwrap();
            let w = Tensor::from_slice(&wv).try_reshape([n, k]).unwrap();
            let ap_buf = Tensor::empty(&[m.div_ceil(32) * 32 * k], DType::Int8);
            let bp_buf = Tensor::empty(&[n.div_ceil(32) * 32 * k], DType::Int8);
            let mut pk =
                crate::launch::graph_launch_all(pack_pair::<I8>(&spec), &low, &[&x, &w, &ap_buf, &bp_buf]).unwrap();
            let bp = pk.pop().unwrap();
            let ap = pk.pop().unwrap();
            let y = Tensor::empty(&[m, n], DType::Float32);
            let out = crate::launch::graph_launch_ranged(
                gemm_packed::<I8>(&spec),
                &low,
                &[&ap, &bp, &y],
                &[None, None, None],
            )
            .unwrap();
            out.prepare().unwrap().execute().unwrap();
            let got: Vec<f64> = out.to_vec::<f32>().unwrap().into_iter().map(f64::from).collect();
            let mut want = vec![0.0f64; m * n];
            for i in 0..m {
                for j in 0..n {
                    want[i * n + j] =
                        (0..k).map(|kk| i32::from(xv[i * k + kk]) * i32::from(wv[j * k + kk])).sum::<i32>() as f64;
                }
            }
            assert_abs_close("apple_amx packed i8 50x44x128", &got, &want, 0.0);
        }

        // 5. On M4+ ArmSme hosts, verify outlined SME2 causal FlashAttention parity (non-streaming NEON + SME helper).
        if matches!(host.isa.matrix, CpuMatrixIsa::ArmSme { .. }) {
            let sme = cpu_planner(&host);
            let fa_sme = admit_attn(&sme, (64, 64, 2, 2, 64), AttnMask { causal: true, ..AttnMask::default() }, true);
            let fa_sme_low = fa_sme.cfg().lowering(&sme.device);
            for (tag, prog, tol) in [
                ("sme_outlined_attn_f32", fa_kernel::<F32>(&fa_sme), 2e-4),
                ("sme_outlined_attn_f16", fa_kernel::<F16>(&fa_sme), 1e-2),
                ("sme_outlined_attn_bf16", fa_kernel::<BF16>(&fa_sme), 5e-2),
            ] {
                let params = vec![q_in.clone(), k_in.clone(), v_in.clone(), vec![0.0; qkv_n]];
                let want = interp::run(&prog, params.clone(), &[]).unwrap();
                let got = targets::on_device(prog, &fa_sme_low, &params);
                assert_abs_close(tag, got[3].as_ref().unwrap(), &want[3], tol);
            }
        }
    });
}

#[test]
fn cpu_matrix_intel_amx_registers_and_lowers() {
    let planner = cpu_planner(&intel_amx_profile());
    let (dev, target) = (&planner.device, &planner.device.target);
    assert!(target.has_cpu_matrix() && target.occupancy.acc_file == 1024);
    for (in_dt, out_dt, want) in [
        (ScalarDType::BFloat16, ScalarDType::Float32, AtomEmit::CpuIntelAmx),
        (ScalarDType::Float16, ScalarDType::Float32, AtomEmit::CpuIntelAmx),
        (ScalarDType::Int8, ScalarDType::Int32, AtomEmit::CpuIntelAmx),
        (ScalarDType::Float32, ScalarDType::Float32, AtomEmit::CpuSimd { vec_lanes: 16 }),
    ] {
        assert_eq!(target.mma(in_dt, out_dt).unwrap().emit, want);
    }

    // FP16-only Intel AMX still exposes CpuIntelAmx as `geometry_on(Core::Warp)`.
    let fp16_only =
        matrix_profile(CpuArchKind::X86_64, 64, 16, CpuMatrixIsa::IntelAmx { bf16: false, fp16: true, int8: false });
    assert_eq!(Target::for_cpu(&fp16_only).geometry_on(Core::Warp).unwrap().emit, AtomEmit::CpuIntelAmx);

    let spec = admit_gemm(&planner, 64, 64, 64);
    let i8s = admit_nearest(&planner, nearest_spec(64, 128, 64, ScalarDType::Int8, Metric::NegDot, 1), |c| {
        c.core == Core::Warp
    });
    let (glow, ilow) = (spec.cfg().lowering(dev), i8s.cfg().lowering(dev));
    for (tag, prog, low, feat, tdp) in [
        ("intel_amx_bf16", gemm::<BF16>(&spec), &glow, "+amx-bf16", "tdpbf16ps"),
        ("intel_amx_f16", gemm::<F16>(&spec), &glow, "+amx-fp16", "tdpfp16ps"),
        ("intel_amx_i8", nearest_kernel::<I8>(&i8s), &ilow, "+amx-int8", "tdpbssd"),
    ] {
        let ir = render_standalone(prog, low, target);
        for s in ["tileloadd64.internal", "tilestored64.internal", &format!("{tdp}.internal")] {
            assert!(ir.contains(&format!("@llvm.x86.{s}")), "{tag}: missing {s}");
        }
        // LLVM's X86TileConfig pass synthesizes ldtilecfg/tilerelease automatically.
        assert!(!ir.contains("@llvm.x86.ldtilecfg("), "{tag}: redundant manual ldtilecfg in IR");
        assert!(!ir.contains("@llvm.x86.tilerelease("), "{tag}: redundant manual tilerelease in IR");
        let feats = ["+amx-tile", feat];
        clang_check(X86, &feats, "-c", "-O2", &ir, tag);
        if let Some(asm) = clang_check(X86, &feats, "-S", "-O2", &ir, tag) {
            assert_intel_amx_asm(&asm, tag, tdp);
        }
    }

    // Explicit 2x2 (32x32) Intel AMX micro-tile check (%tmm0..%tmm6 register reuse).
    let r2 = planner.gemm_ranked(1, 128, 128, 64, &Epilogue::DEFAULT);
    let c2 = r2.iter().copied().find(|c| c.core == Core::Warp && c.tile[0] == 32 && c.tile[1] == 32).unwrap();
    let s2 = gemm_spec(128, 128, 64).admitted(&planner, c2).unwrap();
    let ir2 = render_standalone(gemm::<BF16>(&s2), &c2.lowering(dev), target);
    if let Some(asm) = clang_check(X86, &["+amx-tile", "+amx-bf16"], "-S", "-O2", &ir2, "intel_amx_bf16_2x2") {
        assert_contains_all(&asm, &["%tmm0", "%tmm1", "%tmm2", "%tmm3", "%tmm4", "%tmm5", "%tmm6"], "intel_amx_2x2");
        assert_intel_amx_asm(&asm, "intel_amx_2x2", "tdpbf16ps");
    }

    // Intel AMX bf16 attention + explicit `b_is_reg` (`Place::Reg` B operand, 32×32×64, both `b_t`).
    // All Intel AMX CPUs include AVX-512F (`vrndscaleps` for `floor` in inline `exp2`, avoiding libm calls).
    let fa = admit_attn(&planner, (64, 64, 4, 4, 64), AttnMask::default(), true);
    let fa_ir = render_ir(fa_kernel::<BF16>(&fa), &fa.cfg().lowering(dev));
    assert!(fa_ir.contains("@llvm.x86.tdpbf16ps.internal("));
    let fa_feats = ["+avx512f", "+amx-tile", "+amx-bf16"];
    clang_check(X86, &fa_feats, "-c", "-O2", &fa_ir, "intel_amx_attn");
    if let Some(asm) = clang_check(X86, &fa_feats, "-S", "-O2", &fa_ir, "intel_amx_attn") {
        assert_intel_amx_asm(&asm, "intel_amx_attn", "tdpbf16ps");
    }

    for b_t in [true, false] {
        let prog = Kernel::record("intel_amx_b_reg", |k| {
            k.warps(1);
            let (a, b, c) =
                (k.input::<BF16>("a", 32 * 64), k.input::<BF16>("b", 32 * 64), k.output::<F32>("c", 32 * 32));
            let (bs, bsh) = if b_t { ([64, 1], Shape::new(32, 64)) } else { ([32, 1], Shape::new(64, 32)) };
            let (va, vb) =
                (k.view(a, 0, [64, 1], Shape::new(32, 64), [None, None]), k.view(b, 0, bs, bsh, [None, None]));
            let (ra, rb, acc) = (k.load(va), k.load(vb), k.zeros::<F32>(Shape::new(32, 32)));
            let (out, vc) =
                (k.mma::<BF16, _, _>(acc, ra, false, rb, b_t), k.view(c, 0, [32, 1], Shape::new(32, 32), [None, None]));
            k.store(vc, *out);
        });
        let ir = render_standalone(prog, &Lowering::new(dev), target);
        assert!(ir.contains("@llvm.x86.tdpbf16ps.internal("));
        clang_check(X86, &["+amx-tile", "+amx-bf16"], "-c", "-O2", &ir, &format!("intel_amx_b_reg_bt_{b_t}"));
    }
}

#[test]
fn live_cpu_intel_amx_b_reg_and_dtypes_parity() {
    let Ok(profile) = CpuNodeProfile::probe(0) else { return };
    let CpuMatrixIsa::IntelAmx { bf16, fp16, int8 } = profile.isa.matrix else { return };
    with_cpu_untuned(|| {
        let dev = &crate::ops::planner(&DeviceSpec::cpu()).unwrap().device;
        let low = Lowering::new(dev);
        for b_t in [true, false] {
            if bf16 {
                let (m, n, k_dim) = (32, 32, 64);
                let prog = Kernel::record(format!("live_amx_bf16_breg_{b_t}"), |k| {
                    k.warps(1);
                    let (a, b, c) =
                        (k.input::<BF16>("a", m * k_dim), k.input::<BF16>("b", n * k_dim), k.output::<F32>("c", m * n));
                    let (bs, bsh) =
                        if b_t { ([k_dim, 1], Shape::new(n, k_dim)) } else { ([n, 1], Shape::new(k_dim, n)) };
                    let (va, vb) = (
                        k.view(a, 0, [k_dim, 1], Shape::new(m, k_dim), [None, None]),
                        k.view(b, 0, bs, bsh, [None, None]),
                    );
                    let (ra, rb, acc) = (k.load(va), k.load(vb), k.zeros::<F32>(Shape::new(m, n)));
                    let (out, vc) = (
                        k.mma::<BF16, _, _>(acc, ra, false, rb, b_t),
                        k.view(c, 0, [n, 1], Shape::new(m, n), [None, None]),
                    );
                    k.store(vc, *out);
                });
                let a_in: Vec<f64> = det_f32(m * k_dim, 11, 0.25).into_iter().map(f64::from).collect();
                let b_in: Vec<f64> = det_f32(n * k_dim, 29, 0.25).into_iter().map(f64::from).collect();
                let params = vec![a_in, b_in, vec![0.0; m * n]];
                let want = interp::run(&prog, params.clone(), &[]).unwrap();
                let got = targets::on_device(prog, &low, &params);
                assert_abs_close(&format!("amx bf16 b_reg b_t={b_t}"), got[2].as_ref().unwrap(), &want[2], 5e-2);
            }
            if fp16 {
                let (m, n, k_dim) = (32, 32, 64);
                let prog = Kernel::record(format!("live_amx_f16_breg_{b_t}"), |k| {
                    k.warps(1);
                    let (a, b, c) =
                        (k.input::<F16>("a", m * k_dim), k.input::<F16>("b", n * k_dim), k.output::<F32>("c", m * n));
                    let (bs, bsh) =
                        if b_t { ([k_dim, 1], Shape::new(n, k_dim)) } else { ([n, 1], Shape::new(k_dim, n)) };
                    let (va, vb) = (
                        k.view(a, 0, [k_dim, 1], Shape::new(m, k_dim), [None, None]),
                        k.view(b, 0, bs, bsh, [None, None]),
                    );
                    let (ra, rb, acc) = (k.load(va), k.load(vb), k.zeros::<F32>(Shape::new(m, n)));
                    let (out, vc) = (
                        k.mma::<F16, _, _>(acc, ra, false, rb, b_t),
                        k.view(c, 0, [n, 1], Shape::new(m, n), [None, None]),
                    );
                    k.store(vc, *out);
                });
                let a_in: Vec<f64> = det_f32(m * k_dim, 13, 0.25).into_iter().map(f64::from).collect();
                let b_in: Vec<f64> = det_f32(n * k_dim, 31, 0.25).into_iter().map(f64::from).collect();
                let params = vec![a_in, b_in, vec![0.0; m * n]];
                let want = interp::run(&prog, params.clone(), &[]).unwrap();
                let got = targets::on_device(prog, &low, &params);
                assert_abs_close(&format!("amx f16 b_reg b_t={b_t}"), got[2].as_ref().unwrap(), &want[2], 1e-2);
            }
            if int8 {
                let (m, n, k_dim) = (32, 32, 128);
                let prog = make_i8_gemm_prog(format!("live_amx_i8_breg_{b_t}"), m, n, k_dim, b_t);
                let a_in: Vec<f64> = (0..m * k_dim).map(|i| (((i * 37 + 13) % 251) as i32 - 125) as f64).collect();
                let b_in: Vec<f64> = (0..n * k_dim).map(|i| (((i * 53 + 7) % 251) as i32 - 125) as f64).collect();
                let params = vec![a_in, b_in, vec![0.0; m * n]];
                let want = interp::run(&prog, params.clone(), &[]).unwrap();
                let got = targets::on_device(prog, &low, &params);
                assert_abs_close(&format!("amx i8 b_reg b_t={b_t}"), got[2].as_ref().unwrap(), &want[2], 0.0);
            }
        }
    });
}

#[test]
fn cpu_tk_attention_lowers_across_simd_sme_and_amx() {
    let sme = cpu_planner(&sme2_profile());
    for d in [64usize, 128] {
        let mask = AttnMask { causal: true, key_lens: true, ..AttnMask::default() };
        let spec = admit_attn(&sme, (96, 96, 12, 4, d), mask, true);
        let low = spec.cfg().lowering(&sme.device);
        for (tag, prog, needle) in [
            ("f32", fa_kernel::<F32>(&spec), "@llvm.aarch64.sme.mopa.nxv4f32("),
            ("f16", fa_kernel::<F16>(&spec), "@llvm.aarch64.sve.zip1.nxv8f16("),
            ("bf16", fa_kernel::<BF16>(&spec), "@llvm.aarch64.sve.zip1.nxv8bf16("),
        ] {
            let ir = render_ir(prog, &low);
            assert_contains_all(
                &ir,
                &[needle, "define internal void @__svod_sme_mma_", "vscale_range(4,4)", "<4 x float>"],
                &format!("SME {tag} d={d}"),
            );
            let attrs_line = ir.lines().find(|l| l.starts_with("attributes #0")).unwrap();
            assert!(
                !attrs_line.contains("aarch64_pstate_sm_body"),
                "SME {tag} d={d}: outer FlashAttention kernel must stay non-streaming NEON: {attrs_line}"
            );
            assert!(!ir.contains("@llvm.exp2."));
        }
    }
    let simd = cpu_planner(&synthetic_profile(CpuArchKind::AArch64, 16, 32, 8));
    let spec = admit_attn(&simd, (48, 48, 4, 4, 64), AttnMask::default(), false);
    let ir = render_ir(fa_kernel::<F32>(&spec), &Lowering::new(&simd.device));
    assert!(ir.contains("@llvm.fmuladd.v4f32(") && !ir.contains("@llvm.exp2."));
}

#[test]
fn cpu_tk_nearest_and_narrow_k_lower_across_sme_amx_and_simd() {
    let sme = cpu_planner(&sme2_profile());
    assert!(sme.device.target.supports_nearest());
    for (dt, needle) in [
        (ScalarDType::Float32, "@llvm.aarch64.sme.mopa.nxv4f32("),
        (ScalarDType::Float16, "@llvm.aarch64.sme.mopa.wide.nxv8f16("),
        (ScalarDType::Int8, "@llvm.aarch64.sme.smopa.wide.nxv16i8("),
    ] {
        let s = admit_nearest(&sme, nearest_spec(256, 128, 64, dt, Metric::SquaredL2, 1), |c| c.core == Core::Warp);
        let prog = match dt {
            ScalarDType::Float32 => nearest_kernel::<F32>(&s),
            ScalarDType::Float16 => nearest_kernel::<F16>(&s),
            ScalarDType::Int8 => nearest_kernel::<I8>(&s),
            _ => unreachable!(),
        };
        assert!(render_ir(prog, &s.cfg().lowering(&sme.device)).contains(needle));
    }
    let merge = NearestMergeSpec { n: 64, splits: 2, metric: Metric::SquaredL2, k: 8, live: Live::default() };
    let select = select_spec(64, 128, 8, Metric::SquaredL2, true);
    for prog in [nearest_merge_for(&merge, 1), nearest_select(&select), nearest_select_for(&select, true)] {
        render_ir(prog, &Lowering::new(&sme.device));
    }
    // Narrow-K GEMM (K=16 < SME2 16-bit atom k=32) falls back to Core::Wide SIMD.
    let narrow = admit_gemm(&sme, 32, 32, 16);
    assert_eq!(narrow.cfg().core, Core::Wide);
    assert!(render_ir(gemm::<F16>(&narrow), &narrow.cfg().lowering(&sme.device)).contains("@llvm.fmuladd.v4f32("));

    let simd = cpu_planner(&synthetic_profile(CpuArchKind::AArch64, 16, 32, 8));
    for dt in [ScalarDType::Float32, ScalarDType::Int8] {
        let s = admit_nearest(&simd, nearest_spec(64, 128, 64, dt, Metric::NegDot, 1), |_| true);
        let prog = if dt == ScalarDType::Int8 { nearest_kernel::<I8>(&s) } else { nearest_kernel::<F32>(&s) };
        render_ir(prog, &Lowering::new(&simd.device));
    }
}

#[test]
fn cpu_simd_x86_avx512_bf16_and_vnni_asm_and_algebra() {
    let planner = cpu_planner(&synthetic_profile(CpuArchKind::X86_64, 64, 32, 16));
    let tiles = planner.device.target.single_lane_gemm_tiles().unwrap();
    assert!(tiles.iter().any(|&(_, [_, _, bk])| bk == 32) && tiles.iter().any(|&(_, [_, _, bk])| bk == 64));

    let bf = (&["+avx512f", "+avx512bf16"][..], &["@llvm.x86.avx512bf16.dpbf16ps.512("][..], &["vdpbf16ps"][..]);
    let i8 = (&["+avx512f", "+avx512vnni"][..], &["@llvm.x86.avx512.vpdpbusd.512("][..], &["vpdpbusd", "vpsubd"][..]);
    verify_simd_dot(&planner, (X86, "ryzen7950x_avx512", 64), bf, i8, &[true, false]);

    // Exhaustive signed i8xi8 via unsigned-a `vpdpbusd`: `(a ^ 0x80) * b - 128 * b == a * b`.
    for a in i8::MIN..=i8::MAX {
        let a_u = ((a as u8) ^ 0x80) as i32;
        assert_eq!(a_u, i32::from(a) + 128);
        for b in i8::MIN..=i8::MAX {
            assert_eq!(a_u * i32::from(b) - 128 * i32::from(b), i32::from(a) * i32::from(b));
        }
    }
    let (mut exact, mut vnni, mut bias) = (123_456i32, 123_456i32, 0i32);
    for step in 0..1024usize {
        let (a, b) = (((step.wrapping_mul(37) % 256) as u8) as i8, ((step.wrapping_mul(91) % 256) as u8) as i8);
        exact = exact.wrapping_add(i32::from(a) * i32::from(b));
        vnni = vnni.wrapping_add((((a as u8) ^ 0x80) as i32) * i32::from(b));
        bias = bias.wrapping_add(128 * i32::from(b));
    }
    assert_eq!(vnni.wrapping_sub(bias), exact);
}

#[test]
fn cpu_simd_aarch64_neon_sdot_bfdot_and_sve2_graviton_asm() {
    for (label, simd_b, bf_f, i8_f) in [
        ("neon_128", 16usize, &["+bf16"][..], &["+dotprod"][..]),
        ("graviton_sve2_256", 32usize, &["+sve", "+sve2", "+bf16"][..], &["+sve", "+sve2", "+dotprod"][..]),
    ] {
        let p = synthetic_profile(CpuArchKind::AArch64, simd_b, 32, 16);
        let bf = (bf_f, &["@llvm.aarch64.neon.bfdot.v4f32.v8bf16("][..], &["bfdot"][..]);
        let i8 = (i8_f, &["@llvm.aarch64.neon.sdot.v4i32.v16i8("][..], &["sdot"][..]);
        verify_simd_dot(&cpu_planner(&p), (ARM, label, 32), bf, i8, &[false]);
    }
}

#[test]
fn cpu_simd_packed_gemm_cross_target_asm_zero_spills() {
    let ryzen = cpu_planner(&synthetic_profile(CpuArchKind::X86_64, 64, 32, 16));
    assert!(!ryzen.gemm_ranked(1, 1, 1024, 1024, &Epilogue::DEFAULT)[0].packed);
    assert!(ryzen.gemm_ranked(1, 1024, 1024, 1024, &Epilogue::DEFAULT)[0].packed);
    let rc: &[PackedCase<'_>] = &[
        ("bf16_12x32", ScalarDType::BFloat16, &["+avx512f", "+avx512bf16"], &["vdpbf16ps"], Some("vpermi2d")),
        ("f32_12x32", ScalarDType::Float32, &["+avx512f", "+fma"], &["vfmadd231ps"], None),
        ("i8_12x32", ScalarDType::Int8, &["+avx512f", "+avx512vnni"], &["vpdpbusd"], None),
    ];
    verify_packed_suite(&ryzen, (X86, "ryzen_packed", 1024, 12, 32), (&["(%rsp)"], 24, true), rc);
    let avx2 = cpu_planner(&synthetic_profile(CpuArchKind::X86_64, 32, 16, 8));
    let ac: &[PackedCase<'_>] =
        &[("f32_12x8", ScalarDType::Float32, &["+avx2", "+fma"], &["vfmadd231ps", "vfmadd213ps", "vfmadd132ps"], None)];
    verify_packed_suite(&avx2, (X86, "avx2_packed", 256, 12, 8), (&["(%rsp)"], 1, false), ac);
    let neon = cpu_planner(&synthetic_profile(CpuArchKind::AArch64, 16, 32, 10));
    let nc: &[PackedCase<'_>] = &[
        ("bf16_12x8", ScalarDType::BFloat16, &["+bf16"], &["bfdot"], None),
        ("f32_12x8", ScalarDType::Float32, &[], &["fmla"], None),
        ("i8_12x8", ScalarDType::Int8, &["+dotprod"], &["sdot"], None),
    ];
    verify_packed_suite(&neon, (ARM, "neon_packed", 256, 12, 8), (&["[sp,", "[sp]"], 1, true), nc);
}
