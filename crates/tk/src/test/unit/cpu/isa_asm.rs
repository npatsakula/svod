//! Target capability registration, cross-ISA LLVM IR / assembly lowering checks
//! (SME2, Apple AMX, Intel AMX, AVX-512 BF16+VNNI, NEON sdot+bfdot, SVE2),
//! norm/attention/nearest lowering, and pure-Rust VNNI algebraic invariants.

use test_case::test_case;

use super::*;
use crate::atoms::{AtomEmit, LaneMove};
use crate::build::{BF16, F16, F32};
use crate::kernels::attention::attention as fa_kernel;
use crate::kernels::gemm::{gemm, gemm_packed};
use crate::kernels::nearest::{
    NearestMergeSpec, RescoreSpec, nearest as nearest_kernel, nearest_gemv_for, nearest_merge_for, nearest_rescore_for,
    nearest_select,
};
use crate::kernels::rows::{Norm, NormCfg, NormSpec, norm as norm_kernel};
use crate::lower;
use crate::ops::config::{gemm_lattice, has_kernels};

fn assert_hoisted(ir: &str, tag: &str, pro: &str, epi: &str) {
    assert_eq!((ir.matches(pro).count(), ir.matches(epi).count()), (1, 1), "{tag}: hoist `{pro}`/`{epi}` once");
}

fn assert_intel_amx_asm(asm: &str, tag: &str, tdp: &str) {
    assert!(asm.contains(tdp), "{tag}: asm missing {tdp}");
    assert!(asm.rfind("ldtilecfg").unwrap() < asm.find(tdp).unwrap(), "{tag}: ldtilecfg not hoisted");
    assert!(asm.find("tilerelease").unwrap() > asm.rfind("tilestored").unwrap(), "{tag}: tilerelease not hoisted");
}

fn check_ir_and_asm(triple: &str, ir: &str, ir_needles: &[&str], asm_needles: &[&str], tag: &str) {
    assert_contains_all(ir, ir_needles, tag);
    if let Some(asm) = clang_check(triple, "-S", "-O2", ir, tag) {
        assert_contains_all(&asm, asm_needles, &format!("{tag} asm"));
    }
}

fn render_standalone(prog: Program, low: &Lowering, target: &Target) -> String {
    lower::standalone(prog, low).unwrap().text(target).unwrap()
}

#[test_case(CpuArchKind::AArch64, 16, 32, 10, (4, 4, 4), 4, 128; "aarch64 128b 32reg")]
#[test_case(CpuArchKind::X86_64, 16, 16, 8, (4, 4, 4), 4, 64; "x86_64 128b 16reg")]
#[test_case(CpuArchKind::X86_64, 32, 16, 8, (4, 8, 4), 8, 128; "x86_64 256b 16reg")]
#[test_case(CpuArchKind::X86_64, 64, 32, 16, (4, 16, 4), 16, 512; "x86_64 512b 32reg")]
#[test_case(CpuArchKind::RiscV64, 32, 32, 8, (4, 8, 4), 8, 256; "riscv64 256b 32reg")]
#[test_case(CpuArchKind::Other, 4, 4, 1, (1, 1, 4), 1, 4; "scalar 32b 4reg")]
fn cpu_target_registers_factual_capabilities_and_lowers(
    arch: CpuArchKind,
    simd_b: usize,
    regs: usize,
    cores: usize,
    mnk: (u32, u32, u32),
    lanes: u32,
    want_regs: u32,
) {
    let planner = cpu_planner(&synthetic_profile(arch, simd_b, regs, cores));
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
    let has_core_id = lowered
        .linear
        .op()
        .sources()
        .iter()
        .any(|u| matches!(u.op(), Op::Param(p) if p.arg.name.as_deref() == Some("core_id")));
    assert_eq!(has_core_id, cores > 1);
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
    let spec = admit_gemm(&planner, 64, 64, 64);
    let low = Lowering::new(dev);

    let unpacked = render_standalone(gemm::<F32>(&spec), &low, target);
    assert_contains_all(
        &unpacked,
        &[
            "\"no-builtins\"",
            "\"aarch64_pstate_sm_body\"",
            "\"aarch64_new_za\"",
            "@llvm.aarch64.sme.ld1w.horiz",
            "@llvm.aarch64.sme.st1w.vert",
            "@llvm.aarch64.sme.mopa.nxv4f32",
            "@llvm.aarch64.sme.st1w.horiz",
        ],
        "unpacked SME",
    );

    let packed_f32 = render_standalone(gemm_packed::<F32>(&spec), &low, target);
    assert_contains_all(&packed_f32, &["@llvm.aarch64.sme.zero(i32 255)", "@llvm.aarch64.sme.mopa.nxv4f32"], "packed");
    assert!(!packed_f32.contains("@llvm.aarch64.sme.st1w.vert") && !packed_f32.contains("alloca ["));
    for (prog, needle) in [
        (gemm_packed::<F16>(&spec), "@llvm.aarch64.sme.mopa.wide.nxv8f16"),
        (gemm_packed::<BF16>(&spec), "@llvm.aarch64.sme.mopa.wide.nxv8bf16"),
    ] {
        assert!(render_standalone(prog, &low, target).contains(needle));
    }
}

#[test]
fn cpu_matrix_apple_amx_registers_and_lowers() {
    let planner = cpu_planner(&apple_amx_profile());
    let (dev, target) = (&planner.device, &planner.device.target);
    assert!(target.has_cpu_matrix() && target.occupancy.acc_file == 1024);
    let atom = target.mma(ScalarDType::Float32, ScalarDType::Float32).unwrap();
    assert!(atom.emit == AtomEmit::CpuAppleAmx { version: 2 } && atom.reads_smem());

    let spec = admit_gemm(&planner, 64, 64, 64);
    let enc = ["0x00201220", "0x00201080", "0x00201020", "0x00201000", "0x00201180", "0x002010a0", "0x00201221"];
    for (tag, prog) in [
        ("apple_amx_f32", gemm::<F32>(&spec)),
        ("apple_amx_f16", gemm::<F16>(&spec)),
        ("apple_amx_bf16", gemm::<BF16>(&spec)),
    ] {
        let ir = render_standalone(prog, &spec.cfg().lowering(dev), target);
        assert_contains_all(&ir, &enc, tag);
        assert_hoisted(&ir, tag, "0x00201220", "0x00201221");
        assert!(!ir.contains("0x00201180\", \"r,~{x0},~{memory}\"") && !ir.contains("0x00201001"));
        assert!(ir.find("0x00201020").unwrap() < ir.find("0x00201000").unwrap(), "{tag}: ldy before ldx");
        clang_check("aarch64-none-unknown-elf", "-c", "-O2", &ir, tag);
    }

    let fa = admit_attn(&planner, (64, 64, 4, 4, 64), AttnMask::default(), true);
    let fa_ir = lower::render(fa_kernel::<F32>(&fa), &fa.cfg().lowering(dev)).unwrap();
    assert_hoisted(&fa_ir, "apple_amx_attn", "0x00201220", "0x00201221");
    assert_contains_all(&fa_ir, &["0x00201180", "<4 x float>"], "apple_amx_attn");
    clang_check("aarch64-none-unknown-elf", "-c", "-O2", &fa_ir, "apple_amx_attn");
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

    let spec = admit_gemm(&planner, 64, 64, 64);
    let i8_spec = admit_nearest(&planner, nearest_spec(64, 128, 64, ScalarDType::Int8, Metric::NegDot, 1), |c| {
        c.core == Core::Warp
    });
    let (ld, rel, x86) =
        ("call void @llvm.x86.ldtilecfg(", "call void @llvm.x86.tilerelease()", "x86_64-none-unknown-elf");

    for (tag, prog, low, feat, forbid, tdp_ir, tdp_asm) in [
        (
            "intel_amx_bf16",
            gemm::<BF16>(&spec),
            spec.cfg().lowering(dev),
            "+amx-tile,+amx-bf16",
            ["+amx-fp16", "+amx-int8"],
            "@llvm.x86.tdpbf16ps.internal",
            "tdpbf16ps",
        ),
        (
            "intel_amx_f16",
            gemm::<F16>(&spec),
            spec.cfg().lowering(dev),
            "+amx-tile,+amx-fp16",
            ["+amx-bf16", "+amx-int8"],
            "@llvm.x86.tdpfp16ps.internal",
            "tdpfp16ps",
        ),
        (
            "intel_amx_i8",
            nearest_kernel::<I8>(&i8_spec),
            i8_spec.cfg().lowering(dev),
            "+amx-tile,+amx-int8",
            ["+amx-bf16", "+amx-fp16"],
            "@llvm.x86.tdpbssd.internal",
            "tdpbssd",
        ),
    ] {
        let ir = render_standalone(prog, &low, target);
        let feat_attr = format!("\"target-features\"=\"{feat}\"");
        assert_contains_all(
            &ir,
            &[
                &feat_attr,
                "@llvm.x86.ldtilecfg",
                "@llvm.x86.tileloadd64.internal",
                tdp_ir,
                "@llvm.x86.tilestored64.internal",
                "@llvm.x86.tilerelease",
            ],
            tag,
        );
        assert_hoisted(&ir, tag, ld, rel);
        assert!(forbid.iter().all(|bad| !ir.contains(bad)), "{tag} requested unrelated feature");
        clang_check(x86, "-c", "-O2", &ir, tag);
        if let Some(asm) = clang_check(x86, "-S", "-O2", &ir, tag) {
            assert_intel_amx_asm(&asm, tag, tdp_asm);
        }
    }

    // Explicit 2×2 (32×32) Intel AMX micro-tile check (%tmm0..%tmm6 register reuse).
    let cfg_2x2 = planner
        .gemm_ranked(1, 128, 128, 64, &Epilogue::DEFAULT)
        .iter()
        .copied()
        .find(|c| c.core == Core::Warp && c.tile[0] == 32 && c.tile[1] == 32)
        .unwrap();
    let ir_2x2 = render_standalone(
        gemm::<BF16>(&gemm_spec(128, 128, 64).admitted(&planner, cfg_2x2).unwrap()),
        &cfg_2x2.lowering(dev),
        target,
    );
    assert_hoisted(&ir_2x2, "intel_amx_2x2", ld, rel);
    if let Some(asm) = clang_check(x86, "-S", "-O2", &ir_2x2, "intel_amx_bf16_2x2") {
        assert_contains_all(&asm, &["%tmm0", "%tmm1", "%tmm2", "%tmm3", "%tmm4", "%tmm5", "%tmm6"], "intel_amx_2x2");
        assert_intel_amx_asm(&asm, "intel_amx_2x2", "tdpbf16ps");
    }

    // Intel AMX bf16 attention + explicit `b_is_reg` (`Place::Reg` B operand, both `b_t`).
    let fa = admit_attn(&planner, (64, 64, 4, 4, 64), AttnMask::default(), true);
    let fa_ir = lower::render(fa_kernel::<BF16>(&fa), &fa.cfg().lowering(dev)).unwrap();
    assert!(fa_ir.contains("@llvm.x86.tdpbf16ps.internal("));
    assert_hoisted(&fa_ir, "intel_amx_attn", ld, rel);
    clang_check(x86, "-c", "-O2", &fa_ir, "intel_amx_attn");

    for b_t in [true, false] {
        let prog = Kernel::record("intel_amx_b_reg", |k| {
            k.warps(1);
            let (a, b, c) =
                (k.input::<BF16>("a", 16 * 32), k.input::<BF16>("b", 16 * 32), k.output::<F32>("c", 16 * 16));
            let va = k.view(a, 0, [32, 1], Shape::new(16, 32), [None, None]);
            let vb = if b_t {
                k.view(b, 0, [32, 1], Shape::new(16, 32), [None, None])
            } else {
                k.view(b, 0, [16, 1], Shape::new(32, 16), [None, None])
            };
            let (ra, rb, acc) = (k.load(va), k.load(vb), k.zeros::<F32>(Shape::new(16, 16)));
            let out = k.mma::<BF16, _, _>(acc, ra, false, rb, b_t);
            let vc = k.view(c, 0, [16, 1], Shape::new(16, 16), [None, None]);
            k.store(vc, *out);
        });
        let ir = render_standalone(prog, &Lowering::new(dev), target);
        assert!(ir.contains("@llvm.x86.tdpbf16ps.internal("));
        clang_check(x86, "-c", "-O2", &ir, &format!("intel_amx_b_reg_bt_{b_t}"));
    }
}

#[test]
fn cpu_tk_norm_lowers_compact_non_streaming_vector_ir() {
    let planner = cpu_planner(&sme2_profile());
    let (dev, target) = (&planner.device, &planner.device.target);
    let low = Lowering::new(dev);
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
        let lowered = lower::standalone(norm_kernel::<F32>(&spec), &low).unwrap();
        let ir = lowered.text(target).unwrap();
        assert!(!ir.contains("@llvm.aarch64.sme.") && !ir.contains("aarch64_pstate_sm_body"));
        assert!(ir.contains("<4 x float>") && !ir.contains("<16 x float>") && lowered.instructions() < 512);
    }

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
    let gemv = nearest_spec(4, 128, 64, ScalarDType::Float32, Metric::SquaredL2, 8);
    for prog in
        [nearest_select_for(&select, true), nearest_rescore_for(&rescore, 1), nearest_gemv_for::<F32>(&gemv, true)]
    {
        let ir = render_standalone(prog, &low, target);
        assert!(!ir.contains("aarch64_pstate_sm_body") && ir.contains("<4 x float>") && !ir.contains("<16 x float>"));
    }
}

#[test]
fn cpu_tk_attention_lowers_across_simd_sme_and_amx() {
    let sme = cpu_planner(&sme2_profile());
    for d in [64usize, 128] {
        let spec = admit_attn(
            &sme,
            (96, 96, 12, 4, d),
            AttnMask { causal: true, key_lens: true, ..AttnMask::default() },
            true,
        );
        for (tag, prog, needle) in [
            ("f32", fa_kernel::<F32>(&spec), "@llvm.aarch64.sme.mopa.nxv4f32("),
            ("f16", fa_kernel::<F16>(&spec), "@llvm.aarch64.sve.zip1.nxv8f16("),
            ("bf16", fa_kernel::<BF16>(&spec), "@llvm.aarch64.sve.zip1.nxv8bf16("),
        ] {
            let ir = lower::render(prog, &spec.cfg().lowering(&sme.device)).unwrap();
            assert_contains_all(&ir, &[needle, "vscale_range(4,4)"], &format!("SME {tag} d={d}"));
            assert!(!ir.contains("@llvm.exp2."));
        }
    }

    let simd = cpu_planner(&synthetic_profile(CpuArchKind::AArch64, 16, 32, 8));
    let spec = admit_attn(&simd, (48, 48, 4, 4, 64), AttnMask::default(), false);
    let ir = lower::render(fa_kernel::<F32>(&spec), &Lowering::new(&simd.device)).unwrap();
    assert!(ir.contains("@llvm.fmuladd.v4f32(") && !ir.contains("@llvm.exp2."));
}

#[test]
fn cpu_tk_nearest_and_narrow_k_lower_across_sme_amx_and_simd() {
    let sme = cpu_planner(&sme2_profile());
    assert!(sme.device.target.supports_nearest());
    for (dtype, needle) in [
        (ScalarDType::Float32, "@llvm.aarch64.sme.mopa.nxv4f32("),
        (ScalarDType::Float16, "@llvm.aarch64.sme.mopa.wide.nxv8f16("),
        (ScalarDType::Int8, "@llvm.aarch64.sme.smopa.wide.nxv16i8("),
    ] {
        let spec =
            admit_nearest(&sme, nearest_spec(256, 128, 64, dtype, Metric::SquaredL2, 1), |c| c.core == Core::Warp);
        let prog = match dtype {
            ScalarDType::Float32 => nearest_kernel::<F32>(&spec),
            ScalarDType::Float16 => nearest_kernel::<F16>(&spec),
            ScalarDType::Int8 => nearest_kernel::<I8>(&spec),
            _ => unreachable!(),
        };
        assert!(lower::render(prog, &spec.cfg().lowering(&sme.device)).unwrap().contains(needle));
    }

    let merge = NearestMergeSpec { n: 64, splits: 2, metric: Metric::SquaredL2, k: 8, live: Live::default() };
    let select = select_spec(64, 128, 8, Metric::SquaredL2, true);
    for prog in [nearest_merge_for(&merge, 1), nearest_select(&select), nearest_select_for(&select, true)] {
        lower::render(prog, &Lowering::new(&sme.device)).unwrap();
    }

    for (cols, k, first) in
        [(32, 1, true), (35, 8, true), (64, 16, true), (80, 32, true), (80, 48, true), (40, 8, false)]
    {
        let scores: Vec<f64> = det_f32(3 * cols, 701 + k as u64, 5.0).into_iter().map(f64::from).collect();
        check_select_interp_and_cpu(&format!("cols={cols} k={k} first={first}"), &scores, 3, cols, k, first);
    }

    // Narrow-K GEMM (K=16 < SME2 16-bit atom k=32) falls back to Core::Wide SIMD.
    let narrow = admit_gemm(&sme, 32, 32, 16);
    assert_eq!(narrow.cfg().core, Core::Wide);
    assert!(
        lower::render(gemm::<F16>(&narrow), &narrow.cfg().lowering(&sme.device))
            .unwrap()
            .contains("@llvm.fmuladd.v4f32(")
    );

    let simd = cpu_planner(&synthetic_profile(CpuArchKind::AArch64, 16, 32, 8));
    for dt in [ScalarDType::Float32, ScalarDType::Int8] {
        let spec = admit_nearest(&simd, nearest_spec(64, 128, 64, dt, Metric::NegDot, 1), |_| true);
        let prog = if dt == ScalarDType::Int8 { nearest_kernel::<I8>(&spec) } else { nearest_kernel::<F32>(&spec) };
        lower::render(prog, &Lowering::new(&simd.device)).unwrap();
    }
}

/// Shared verifier for BF16 GEMM/attention + Int8 nearest/standalone GEMM dot lowering.
#[allow(clippy::too_many_arguments)]
fn verify_simd_dot_lowering(
    planner: &Planner,
    triple: &str,
    prefix: &str,
    gemm_n: usize,
    bf_ir: &[&str],
    bf_asm: &[&str],
    i8_ir: &[&str],
    i8_asm: &[&str],
    b_ts: &[bool],
) {
    let (dev, target) = (&planner.device, &planner.device.target);
    let g = admit_gemm(planner, 32, gemm_n, 64);
    let fa = admit_attn(planner, (32, 32, 4, 4, 64), AttnMask { causal: true, ..AttnMask::default() }, false);
    let ns = admit_nearest(planner, nearest_spec(32, 64, 64, ScalarDType::Int8, Metric::NegDot, 1), |c| !c.is_gemv());
    check_ir_and_asm(
        triple,
        &lower::render(gemm::<BF16>(&g), &g.cfg().lowering(dev)).unwrap(),
        bf_ir,
        bf_asm,
        &format!("{prefix}_bf16_gemm"),
    );
    check_ir_and_asm(
        triple,
        &lower::render(fa_kernel::<BF16>(&fa), &fa.cfg().lowering(dev)).unwrap(),
        &bf_ir[..1],
        bf_asm,
        &format!("{prefix}_bf16_attn"),
    );
    check_ir_and_asm(
        triple,
        &lower::render(nearest_kernel::<I8>(&ns), &ns.cfg().lowering(dev)).unwrap(),
        i8_ir,
        i8_asm,
        &format!("{prefix}_i8_nearest"),
    );
    for &b_t in b_ts {
        let tag = format!("{prefix}_i8_bt_{b_t}");
        let ir = render_standalone(make_i8_gemm_prog(&tag, 8, 16, 16, b_t), &Lowering::new(dev), target);
        check_ir_and_asm(triple, &ir, &i8_ir[..1], i8_asm, &tag);
    }
}

#[test]
fn cpu_simd_x86_avx512_bf16_and_vnni_asm_and_algebra() {
    let planner = cpu_planner(&synthetic_profile(CpuArchKind::X86_64, 64, 32, 16));
    let tiles = planner.device.target.single_lane_gemm_tiles().unwrap();
    assert!(tiles.iter().any(|&(_, [_, _, bk])| bk == 32) && tiles.iter().any(|&(_, [_, _, bk])| bk == 64));

    verify_simd_dot_lowering(
        &planner,
        "x86_64-none-unknown-elf",
        "ryzen7950x_avx512",
        64,
        &["@llvm.x86.avx512bf16.dpbf16ps.512(", "+avx512bf16"],
        &["vdpbf16ps"],
        &["@llvm.x86.avx512.vpdpbusd.512(", "+avx512vnni"],
        &["vpdpbusd", "vpsubd"],
        &[true, false],
    );

    // Exhaustive signed i8×i8 via unsigned-a `vpdpbusd`: `(a ^ 0x80) * b - 128 * b == a * b`.
    for a in i8::MIN..=i8::MAX {
        let a_u = ((a as u8) ^ 0x80) as i32;
        assert_eq!(a_u, i32::from(a) + 128);
        for b in i8::MIN..=i8::MAX {
            assert_eq!(a_u * i32::from(b) - 128 * i32::from(b), i32::from(a) * i32::from(b));
        }
    }
    let (mut acc_exact, mut acc_vnni, mut b_bias) = (123_456i32, 123_456i32, 0i32);
    for step in 0..1024usize {
        let (a, b) = (((step.wrapping_mul(37) % 256) as u8) as i8, ((step.wrapping_mul(91) % 256) as u8) as i8);
        acc_exact = acc_exact.wrapping_add(i32::from(a) * i32::from(b));
        acc_vnni = acc_vnni.wrapping_add((((a as u8) ^ 0x80) as i32) * i32::from(b));
        b_bias = b_bias.wrapping_add(128 * i32::from(b));
    }
    assert_eq!(acc_vnni.wrapping_sub(b_bias), acc_exact);
}

#[test]
fn cpu_simd_aarch64_neon_sdot_bfdot_and_sve2_graviton_asm() {
    for (label, simd_b) in [("neon_128", 16usize), ("graviton_sve2_256", 32usize)] {
        let mut profile = synthetic_profile(CpuArchKind::AArch64, simd_b, 32, 16);
        if simd_b == 32 {
            profile.isa.llvm_features = "+sve,+sve2,+dotprod,+bf16".to_string();
        }
        verify_simd_dot_lowering(
            &cpu_planner(&profile),
            "aarch64-none-unknown-elf",
            label,
            32,
            &["@llvm.aarch64.neon.bfdot.v4f32.v8bf16("],
            &["bfdot"],
            &["@llvm.aarch64.neon.sdot.v4i32.v16i8("],
            &["sdot"],
            &[false],
        );
    }
}
