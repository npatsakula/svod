//! Cross-target zero-spill assembly checks and live host execution parity for
//! packed CPU SIMD GEMM (`gemm_packed` + `simd_pack_pair`).

use svod_codegen::Renderer;
use svod_tensor::Variable;

use super::*;
use crate::build::{BF16, F16, F32};
use crate::ir::Var;
use crate::kernels::gemm::gemm_packed;
use crate::lower;
use crate::ops::config::gemm_lattice;
use crate::ops::{Act, Linear};

fn assert_pack_compiles(spec: &Admitted<GemmSpec>, dt: ScalarDType, dev: &Device, triple: &str, tag: &str) {
    let raw = crate::ops::pack::pack_dense_pair_raw(spec, dt, dev).unwrap();
    let lin = raw.body.op().sources().into_iter().find(|u| matches!(u.op(), Op::Linear(..))).unwrap();
    let ir = svod_codegen::llvm::LlvmTextRenderer::new().render(&lin, Some(&raw.name)).unwrap().code;
    clang_check(triple, "-c", "-O2", &ir, &format!("{tag}_pack"));
}

fn check_packed_asm(
    triple: &str,
    ir: &str,
    tag: &str,
    mnems: &[&str],
    forbid: Option<&str>,
    spills: &[&str],
    min_ops: usize,
) {
    let Some(asm) = clang_check(triple, "-S", "-O3", ir, tag) else { return };
    let mnem = mnems.iter().copied().find(|m| asm.contains(m)).unwrap_or_else(|| panic!("{tag}: missing {mnems:?}"));
    if let Some(bad) = forbid {
        assert!(!asm.contains(bad), "{tag}: forbidden shuffle {bad}");
    }
    let loop_asm = extract_loop_block(&asm, mnem);
    for &sp in spills {
        assert!(!loop_asm.contains(sp), "{tag}: inner K-loop spilled ({sp})!\n{loop_asm}");
    }
    assert!(loop_asm.matches(mnem).count() >= min_ops, "{tag}: expected >= {min_ops} {mnem} ops");
}

#[allow(clippy::too_many_arguments)]
fn verify_packed_target_suite(
    planner: &Planner,
    triple: &str,
    prefix: &str,
    (dim, tm, tn): (usize, usize, usize),
    spills: &[&str],
    min_ops: usize,
    cases: &[(&str, ScalarDType, &str, Option<&str>)],
) {
    let dev = &planner.device;
    let cfg = gemm_lattice(&dev.target).into_iter().find(|c| c.packed && c.tile[0] == tm && c.tile[1] == tn).unwrap();
    let spec_f = gemm_spec(dim, dim, dim).admitted(planner, cfg).unwrap();
    let spec_i8 = GemmSpec { epilogue: Epilogue { out_f32: true, ..Epilogue::DEFAULT }, ..gemm_spec(dim, dim, dim) }
        .admitted(planner, cfg)
        .unwrap();
    for &(suffix, dt, mnem, forbid) in cases {
        let tag = format!("{prefix}_{suffix}");
        let (prog, pspec) = match dt {
            ScalarDType::BFloat16 => (gemm_packed::<BF16>(&spec_f), &spec_f),
            ScalarDType::Float32 => (gemm_packed::<F32>(&spec_f), &spec_f),
            ScalarDType::Int8 => (gemm_packed::<I8>(&spec_i8), &spec_i8),
            _ => unreachable!(),
        };
        let ir = lower::render(prog, &cfg.lowering(dev)).unwrap();
        check_packed_asm(triple, &ir, &tag, &[mnem], forbid, spills, min_ops);
        assert_pack_compiles(pspec, dt, dev, triple, &tag);
    }
}

#[test]
fn cpu_simd_packed_gemm_cross_target_asm_zero_spills() {
    let (x86, arm) = ("x86_64-none-unknown-elf", "aarch64-none-unknown-elf");

    // 1. x86_64 Ryzen (AVX-512, 32 ZMM regs, 16 cores, BF16 + F32 + VNNI).
    let ryzen = cpu_planner(&synthetic_profile(CpuArchKind::X86_64, 64, 32, 16));
    assert!(!ryzen.gemm_ranked(1, 1, 1024, 1024, &Epilogue::DEFAULT)[0].packed);
    assert!(ryzen.gemm_ranked(1, 1024, 1024, 1024, &Epilogue::DEFAULT)[0].packed);
    verify_packed_target_suite(
        &ryzen,
        x86,
        "ryzen_packed",
        (1024, 12, 32),
        &["(%rsp)"],
        24,
        &[
            ("bf16_12x32", ScalarDType::BFloat16, "vdpbf16ps", Some("vpermi2d")),
            ("f32_12x32", ScalarDType::Float32, "vfmadd231ps", None),
            ("i8_12x32", ScalarDType::Int8, "vpdpbusd", None),
        ],
    );

    // 2. x86_64 AVX2 (256-bit, 16 YMM regs, 8 cores): packed [12, 8, 8], zero spills.
    let avx2 = cpu_planner(&synthetic_profile(CpuArchKind::X86_64, 32, 16, 8));
    let cfg_avx2 =
        gemm_lattice(&avx2.device.target).into_iter().find(|c| c.packed && c.tile[0] == 12 && c.tile[1] == 8).unwrap();
    let avx2_ir = lower::render(
        gemm_packed::<F32>(&gemm_spec(256, 256, 256).admitted(&avx2, cfg_avx2).unwrap()),
        &cfg_avx2.lowering(&avx2.device),
    )
    .unwrap();
    check_packed_asm(
        x86,
        &avx2_ir,
        "avx2_packed_f32_12x8",
        &["vfmadd231ps", "vfmadd213ps", "vfmadd132ps"],
        None,
        &["(%rsp)"],
        1,
    );

    // 3. AArch64 NEON (128-bit, 32 Q-regs, 10 cores): packed [12, 8, 8], zero spills.
    let neon = cpu_planner(&synthetic_profile(CpuArchKind::AArch64, 16, 32, 10));
    verify_packed_target_suite(
        &neon,
        arm,
        "neon_packed",
        (256, 12, 8),
        &["[sp,", "[sp]"],
        1,
        &[
            ("bf16_12x8", ScalarDType::BFloat16, "bfdot", None),
            ("f32_12x8", ScalarDType::Float32, "fmla", None),
            ("i8_12x8", ScalarDType::Int8, "sdot", None),
        ],
    );
}

#[test]
fn live_cpu_simd_packed_gemm_execution_parity() {
    with_cpu_untuned(|| {
        let Some((_, _, simd)) = probe_host_auto_and_simd() else { return };
        let dev = &simd.device;
        let cfg = gemm_lattice(&dev.target)
            .into_iter()
            .find(|c| c.packed && c.tile[0] == 12 && c.tile[1] == 8)
            .or_else(|| gemm_lattice(&dev.target).into_iter().find(|c| c.packed))
            .expect("host CPU SIMD must offer a packed GemmCfg");
        let [bm, bn, _] = cfg.tile;

        let run_packed = |x: &Tensor,
                          w: &Tensor,
                          (m, n, k): (usize, usize, usize),
                          ep: Epilogue,
                          bias: Option<&Tensor>,
                          res: Option<&Tensor>| {
            let spec = GemmSpec { epilogue: ep, ..gemm_spec(m, n, k) }.admitted(&simd, cfg).unwrap();
            let (ap, bp) = crate::ops::pack::pack_dense_pair(
                cfg.core,
                x,
                w,
                m,
                n,
                k,
                bm,
                bn,
                if ep.gated { 2 } else { 1 },
                None,
                dev,
            )
            .unwrap();
            assert!(has_call(&ap, "simd_pack_pair"));
            let y = Tensor::empty(&[m, n], if ep.out_f32 { DType::Float32 } else { x.dtype() });
            let prog = match x.dtype().base() {
                ScalarDType::Float32 => gemm_packed::<F32>(&spec),
                ScalarDType::Float16 => gemm_packed::<F16>(&spec),
                ScalarDType::BFloat16 => gemm_packed::<BF16>(&spec),
                ScalarDType::Int8 => gemm_packed::<I8>(&spec),
                other => panic!("unexpected dtype {other:?}"),
            };
            let ins: Vec<&Tensor> = [Some(&ap), Some(&bp), bias, res, Some(&y)].into_iter().flatten().collect();
            crate::launch::graph_launch_ranged(prog, &cfg.lowering(dev), &ins, &vec![None; ins.len()]).unwrap()
        };
        let check =
            |tag: &str, x: &Tensor, w: &Tensor, sh: (usize, usize, usize), ep: Epilogue, opts: Linear<'_>, tol: f64| {
                assert_tensor_close(
                    tag,
                    &run_packed(x, w, sh, ep, opts.bias, opts.residual),
                    &crate::ops::linear::graph(x, w, opts).unwrap(),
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
            check(&format!("packed {dt:?} {m}x{n}x{k}"), &x, &w, (m, n, k), Epilogue::DEFAULT, Linear::default(), tol);
        }

        // 2. Int8 (`k_rem > 0` at k=24 and `k_main == 0` at k=8) on ragged M and N.
        let edge = [-128i8, -64, -7, -1, 0, 1, 13, 63, 127];
        for (m, n, k) in [(29usize, 27usize, 24usize), (17, 19, 8)] {
            let xv: Vec<i8> = (0..m * k).map(|i| edge[(i * 3 + 1) % edge.len()]).collect();
            let wv: Vec<i8> = (0..n * k).map(|i| edge[(i * 5 + 2) % edge.len()]).collect();
            let (x, w) = (
                Tensor::from_slice(&xv).try_reshape([m, k]).unwrap(),
                Tensor::from_slice(&wv).try_reshape([n, k]).unwrap(),
            );
            let got = cpu_plan_eval(&run_packed(
                &x,
                &w,
                (m, n, k),
                Epilogue { out_f32: true, ..Epilogue::DEFAULT },
                None,
                None,
            ));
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
            let (m, n, k) = (29usize, 27usize, 64usize);
            let (x, w, bias, res) = (
                rand_tensor(&[m, k], 4001, 0.3, dt.clone()),
                rand_tensor(&[n, k], 4002, 0.3, dt.clone()),
                rand_tensor(&[n], 4003, 0.2, dt.clone()),
                rand_tensor(&[m, n], 4004, 0.2, dt.clone()),
            );
            realize_lowp(&dt, &[&x, &w, &bias, &res]);
            let ep = Epilogue {
                bias: true,
                act: Act::Silu,
                residual: true,
                scale: Some(crate::kernels::gemm::Scale::new(0.5)),
                ..Epilogue::DEFAULT
            };
            check(
                &format!("fused {dt:?}"),
                &x,
                &w,
                (m, n, k),
                ep,
                Linear {
                    bias: Some(&bias),
                    act: Act::Silu,
                    residual: Some(&res),
                    scale: Some(0.5),
                    ..Linear::default()
                },
                tol,
            );

            let (x2, w2, b2) = (
                rand_tensor(&[m, k], 5001, 0.3, dt.clone()),
                rand_tensor(&[2 * n, k], 5002, 0.3, dt.clone()),
                rand_tensor(&[2 * n], 5003, 0.2, dt.clone()),
            );
            realize_lowp(&dt, &[&x2, &w2, &b2]);
            let ep2 = Epilogue { bias: true, act: Act::Silu, gated: true, ..Epilogue::DEFAULT };
            check(
                &format!("swiglu {dt:?}"),
                &x2,
                &w2,
                (m, n, k),
                ep2,
                Linear { bias: Some(&b2), act: Act::Silu, gated: true, ..Linear::default() },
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
        let live = crate::kernels::LiveRows::Flat(crate::kernels::FlatRows {
            batch: crate::kernels::PerBatch::Static(b_cap),
            per_batch: crate::kernels::PerBatch::Dim(crate::kernels::LiveDim::unit(Var {
                name: "t_pk".into(),
                min: 1,
                max: t_cap as i64,
            })),
            cap_per_batch: t_cap,
        });
        let spec =
            GemmSpec { live: Some(live.clone()), ..gemm_spec(b_cap * t_cap, n, k) }.admitted(&simd, cfg).unwrap();
        let (ap, bp) =
            crate::ops::pack::pack_dense_pair(cfg.core, &x_sym, &w, b_cap * t_cap, n, k, bm, bn, 1, Some(&live), dev)
                .unwrap();
        let y = Tensor::empty(&[b_cap, t_cap, n], DType::Float32);
        let out = crate::launch::graph_launch_ranged(
            gemm_packed::<F32>(&spec),
            &cfg.lowering(dev),
            &[&ap, &bp, &y],
            &[None, None, None],
        )
        .unwrap();
        out.prepare().unwrap().execute_with_vars(&[("t_pk", t_live as i64)]).unwrap();
        let got = out.to_vec::<f32>().unwrap();
        for b in 0..b_cap {
            for r in 0..t_live {
                for c in 0..n {
                    let want: f32 = (0..k).map(|kk| x_data[(b * t_cap + r) * k + kk] * w_data[c * k + kk]).sum();
                    let g = got[(b * t_cap + r) * n + c];
                    assert!((g - want).abs() <= 1e-4 * want.abs().max(1.0), "flat live [{b},{r},{c}]={g}, want {want}");
                }
            }
        }
    });
}
