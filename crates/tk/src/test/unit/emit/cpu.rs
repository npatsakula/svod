//! CPU emitter invariants: non-streaming vector IR for norms/nearest helpers,
//! loop-init and identity-relayout phi aliasing soundness, and vectorized
//! `Bool`/`Where` lowering.

use super::super::cpu::*;
use crate::build::{CmpOp, F32};
use crate::ir::{BinaryOp, Block, Const, Stmt, TileOp};
use crate::kernels::nearest::{RescoreSpec, nearest_gemv_for, nearest_rescore_for, nearest_select_for};
use crate::kernels::rows::{Norm, NormCfg, NormSpec, norm as norm_kernel};

fn casts_to_relayout(block: &mut Block) {
    for stmt in &mut block.0 {
        match stmt {
            Stmt::Let { op: op @ TileOp::Cast { to: ScalarDType::Float32, .. }, .. } => {
                if let TileOp::Cast { src, .. } = *op {
                    *op = TileOp::Relayout { src };
                }
            }
            Stmt::Loop(l) => casts_to_relayout(&mut l.body),
            Stmt::If { then, otherwise, .. } => (casts_to_relayout(then), casts_to_relayout(otherwise)).0,
            Stmt::Warps { body } => casts_to_relayout(body),
            Stmt::Let { .. } | Stmt::Copy { .. } | Stmt::Sync(_) | Stmt::Pipeline(_) => {}
        }
    }
}

fn check_interp_and_cpu(name: &str, prog: Program, params: Vec<Vec<f64>>, wants: &[(usize, &[f64])]) {
    let i_out = interp::run(&prog, params.clone(), &[]).expect(name);
    wants.iter().for_each(|&(i, w)| assert_abs_close(&format!("{name} interp out[{i}]"), &i_out[i], w, 1e-6));
    with_cpu_untuned(|| {
        let low = Lowering::new(&crate::ops::planner(&DeviceSpec::cpu()).unwrap().device);
        let d_out = targets::on_device(prog, &low, &params);
        wants
            .iter()
            .for_each(|&(i, w)| assert_abs_close(&format!("{name} dev[{i}]"), d_out[i].as_ref().unwrap(), w, 1e-6));
    });
}

#[test]
fn cpu_tk_norm_lowers_compact_non_streaming_vector_ir() {
    let planner = cpu_planner(&sme2_profile());
    let (target, low) = (&planner.device.target, Lowering::new(&planner.device));
    for norm in [Norm::Rms, Norm::Layer] {
        let (batch, live_rows, bias, cfg) = (Batch::Static(2), None, norm == Norm::Layer, NormCfg { br: 1 });
        let spec = NormSpec { norm, rows: 32, d: 768, batch, live_rows, eps: 1e-5, residual: true, bias, cfg };
        let lowered = lower::standalone(norm_kernel::<F32>(&spec), &low).unwrap();
        let ir = lowered.text(target).unwrap();
        assert!(!ir.contains("@llvm.aarch64.sme.") && !ir.contains("aarch64_pstate_sm_body"));
        assert!(ir.contains("<4 x float>") && !ir.contains("<16 x float>") && lowered.instructions() < 512);
    }

    let select = select_spec(64, 128, 8, Metric::SquaredL2, true);
    let (floors, live) = (Floors::default(), Live::default());
    let rescore = RescoreSpec { n: 64, m: 128, d: 64, cols: 16, metric: Metric::SquaredL2, floors, live };
    let gemv = nearest_spec(4, 128, 64, ScalarDType::Float32, Metric::SquaredL2, 8);
    let progs =
        [nearest_select_for(&select, true), nearest_rescore_for(&rescore, 1), nearest_gemv_for::<F32>(&gemv, true)];
    for prog in progs {
        let ir = render_standalone(prog, &low, target);
        assert!(!ir.contains("aarch64_pstate_sm_body") && ir.contains("<4 x float>") && !ir.contains("<16 x float>"));
    }
}

#[test]
fn cpu_tk_loop_init_and_relayout_identity_phi_aliasing_soundness() {
    let (tile, n) = (Shape::new(1, 32), 32);

    let nested = Kernel::record("nested_loop_init_alias", |k| {
        k.warps(1);
        let y = k.output::<F32>("y", n);
        let (init, one, zero) =
            (k.fill::<F32>(tile, Const::Float(10.0)), k.fill::<F32>(tile, Const::Float(1.0)), k.zeros::<F32>(tile));
        let [total] = k.loop_(3, [zero], |k, _, [total]| {
            let [inner] = k.loop_(2, [init], |k, _, [acc]| [k.binary(*acc, one, BinaryOp::Add).into()]);
            [k.binary(*total, *inner, BinaryOp::Add).into()]
        });
        let v = k.view(y, 0, [n, 1], tile, [None, None]);
        k.store(v, *total);
    });

    let mut relayout_src_phi = Kernel::record("relayout_id_src_phi", |k| {
        k.warps(1);
        let (yc, yp) = (k.output::<F32>("y_cur", n), k.output::<F32>("y_prev", n));
        let (one, zero) = (k.fill::<F32>(tile, Const::Float(1.0)), k.zeros::<F32>(tile));
        let [cur, prev] = k.loop_(3, [one, zero], |k, _, [cur, _]| {
            let saved = k.cast::<F32, F32>(*cur);
            [k.binary(*cur, one, BinaryOp::Add).into(), saved.into()]
        });
        let (vc, vp) = (k.view(yc, 0, [n, 1], tile, [None, None]), k.view(yp, 0, [n, 1], tile, [None, None]));
        k.store(vc, *cur);
        k.store(vp, *prev);
    });
    casts_to_relayout(&mut relayout_src_phi.body);

    let mut relayout_init_phi = Kernel::record("relayout_id_init_phi", |k| {
        k.warps(1);
        let (yl, yb) = (k.output::<F32>("y_loop", n), k.output::<F32>("y_base", n));
        let (base, one) = (k.fill::<F32>(tile, Const::Float(5.0)), k.fill::<F32>(tile, Const::Float(1.0)));
        let rel = k.cast::<F32, F32>(base);
        let [acc] = k.loop_(2, [rel], |k, _, [acc]| [k.binary(*acc, one, BinaryOp::Add).into()]);
        let (vl, vb) = (k.view(yl, 0, [n, 1], tile, [None, None]), k.view(yb, 0, [n, 1], tile, [None, None]));
        k.store(vl, *acc);
        k.store(vb, base);
    });
    casts_to_relayout(&mut relayout_init_phi.body);

    let z2 = vec![vec![0.0; n]; 2];
    check_interp_and_cpu("nested_loop_init_alias", nested, vec![vec![0.0; n]], &[(0, &vec![36.0; n])]);
    check_interp_and_cpu(
        "relayout_id_src_phi",
        relayout_src_phi,
        z2.clone(),
        &[(0, &vec![4.0; n]), (1, &vec![3.0; n])],
    );
    check_interp_and_cpu("relayout_id_init_phi", relayout_init_phi, z2, &[(0, &vec![7.0; n]), (1, &vec![5.0; n])]);
}

#[test]
fn cpu_next_phi_aliasing_soundness_and_vectorized_bool_where() {
    let tile = Shape::new(1, 32);
    let read_after_next = Kernel::record("phi_read_after_next", |k| {
        k.warps(1);
        let (yc, yp) = (k.output::<F32>("y_cur", 32), k.output::<F32>("y_prev", 32));
        let (one, ten, zero) =
            (k.fill::<F32>(tile, Const::Float(1.0)), k.fill::<F32>(tile, Const::Float(10.0)), k.zeros::<F32>(tile));
        let [cur, prev] = k.loop_(3, [one, zero], |k, _, [cur, _]| {
            [k.binary(*cur, one, BinaryOp::Add).into(), k.binary(*cur, ten, BinaryOp::Add).into()]
        });
        let (vc, vp) = (k.view(yc, 0, [32, 1], tile, [None, None]), k.view(yp, 0, [32, 1], tile, [None, None]));
        k.store(vc, *cur);
        k.store(vp, *prev);
    });

    let big = Shape::new(4, 16);
    let vec_where = Kernel::record("vec_bool_where_64", |k| {
        k.warps(1);
        let (x, y) = (k.input::<F32>("x", 64), k.output::<F32>("y", 64));
        let vx = k.view(x, 0, [16, 1], big, [None, None]);
        let (rx, th, neg) =
            (k.load(vx), k.fill::<F32>(Shape::new(4, 1), Const::Float(0.0)), k.fill::<F32>(big, Const::Float(-99.0)));
        let pred = k.compare(rx, th, CmpOp::Lt);
        let (out, vy) = (k.where_(pred, neg, rx), k.view(y, 0, [16, 1], big, [None, None]));
        k.store(vy, out);
    });

    let planner = cpu_planner(&synthetic_profile(CpuArchKind::AArch64, 16, 32, 4));
    let ir = render_standalone(vec_where.clone(), &Lowering::new(&planner.device), &planner.device.target);
    assert_contains_all(&ir, &["<4 x i1>", "select <4 x i1>"], "vec_where");

    check_interp_and_cpu(
        "phi_read_after_next",
        read_after_next,
        vec![vec![0.0; 32]; 2],
        &[(0, &vec![4.0; 32]), (1, &vec![13.0; 32])],
    );
    let x_in: Vec<f64> = (0..64).map(|i| (i as f64) - 31.5).collect();
    let w_want: Vec<f64> = x_in.iter().map(|&v| if v < 0.0 { -99.0 } else { v }).collect();
    check_interp_and_cpu("vec_where", vec_where, vec![x_in, vec![0.0; 64]], &[(1, &w_want)]);
}

#[test]
fn cpu_hoist_at_skips_constant_folded_scalars() {
    use crate::build::Sc;

    // A 2×8 tile load with `stride = [16, 1]` indexes the register buffer at
    // constant offset `8` (`Index(reg, Const(8))`) while leaving `Const(8)`
    // unlisted. A later `Scalar::Bin` (`k.block(1) + 8` when `grid[1] == 1`, so
    // `block(1) = Const(0)`) constant-folds to `Const(8)` at emit time and
    // hits `scalar_at`'s `self.hoist(u)` — without skipping `Op::Const` inside
    // `hoist_at`, `Const(8)` is appended to level 0 after `Index(reg, Const(8))`
    // and `UOp::listed_program` fails with `LinearForwardReference`.
    let prog = Kernel::record("hoist_const_after_index", |k| {
        k.grid([Sc::from(2), Sc::from(1), Sc::from(1)]);
        k.warps(1);
        let x = k.input::<F32>("x", 64);
        let y = k.output::<F32>("y", 64);
        let tile = Shape::new(2, 8);
        let vx = k.view(x, 0, [16, 1], tile, [None, None]);
        let r = k.load(vx);
        let folded = k.block(1) + 8;
        let vy = k.view(y, folded, [16, 1], tile, [None, None]);
        k.store(vy, r);
    });
    let mut avx2 = synthetic_profile(CpuArchKind::X86_64, 32, 16, 4);
    (avx2.isa.native_f16, avx2.isa.native_bf16, avx2.isa.dotprod_i8) = (false, false, false);
    let planner = cpu_planner(&avx2);
    let ir = render_standalone(prog, &Lowering::new(&planner.device), &planner.device.target);
    assert!(!ir.is_empty());
}
