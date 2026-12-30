use std::collections::HashSet;
use std::num::NonZeroUsize;

use proptest::prelude::*;
use svod_dtype::DType;
use svod_ir::{ConstValue, SInt, UOp};

use super::planner;
use crate::atoms::{Core, sm86};
use crate::build::Kernel;
use crate::ir::{BinOp, Program, Scalar, ScalarId, Schedule, Var};
use crate::kernels::attention::{AttnMask, AttnSpec, FaCfg};
use crate::kernels::gemm::{GemmCfg, Store, TileOrder};
use crate::kernels::{Batch, LiveDim, launched, live_bound};
use crate::ops::config;
use crate::ops::linear::merge_live_cfgs;
use crate::ops::shape::{self, Extent, Fallback};

fn eval_scalar(prog: &Program, id: ScalarId, live_val: Option<usize>) -> usize {
    match &prog.scalars[id.0 as usize] {
        Scalar::Const(v) => *v as usize,
        Scalar::Var(name) => {
            assert_eq!(name, "n");
            live_val.expect("live_val")
        }
        Scalar::Bin(op, a, b) => {
            let (x, y) = (eval_scalar(prog, *a, live_val), eval_scalar(prog, *b, live_val));
            match op {
                BinOp::Add => x + y,
                BinOp::Mul => x * y,
                BinOp::Div => x / y,
                BinOp::Max => x.max(y),
                BinOp::Min => x.min(y),
                other => panic!("unexpected bin op: {other:?}"),
            }
        }
        other => panic!("unexpected scalar op: {other:?}"),
    }
}

fn arb_gemm_cfg() -> impl Strategy<Value = GemmCfg> {
    let tiles = prop_oneof![
        Just([32, 32, 32]),
        Just([32, 64, 32]),
        Just([64, 32, 32]),
        Just([64, 64, 32]),
        Just([64, 128, 32]),
        Just([128, 64, 32]),
        Just([128, 128, 32]),
    ];
    let warps = prop_oneof![Just([2, 2]), Just([2, 4]), Just([4, 2])];
    let schedules =
        prop_oneof![Just(Schedule::ring(2, true)), Just(Schedule::ring(3, true)), Just(Schedule::ring(4, false)),];
    let stores = prop_oneof![Just(Store::Direct), Just(Store::Staged)];
    (tiles, warps, schedules, stores).prop_map(|(tile, warps, schedule, store)| GemmCfg {
        core: Core::Warp,
        tile,
        warps,
        schedule,
        order: TileOrder::default(),
        tail: None,
        store,
        packed: false,
    })
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(128))]

    #[test]
    fn row_partition_invariants(
        axes in prop::collection::vec((0usize..=64, any::<bool>()), 0..=6)
    ) {
        let dims: Vec<usize> = axes.iter().map(|&(d, _)| d).collect();
        let vars: Vec<bool> = axes.iter().map(|&(_, v)| v).collect();
        let ext = Extent { dims: dims.clone(), vars: vars.clone() };
        match shape::row_partition(&ext) {
            Ok((batches, rows, last, live_axis)) => {
                prop_assert!(!dims.is_empty());
                prop_assert!(!vars[dims.len() - 1], "last axis must be concrete");
                prop_assert_eq!(last, dims[dims.len() - 1]);
                let lead = &dims[..dims.len() - 1];
                let lead_vars = &vars[..dims.len() - 1];
                let lead_prod: usize = lead.iter().product();
                prop_assert_eq!(batches * rows, lead_prod);
                match live_axis {
                    Some((ax, inner)) => {
                        prop_assert!(ax >= 1 && ax < lead.len());
                        prop_assert!(lead_vars[ax]);
                        prop_assert!(lead_vars[ax + 1..].iter().all(|&v| !v));
                        if ax > 1 {
                            prop_assert!(!lead_vars[0]);
                        }
                        let want_batches: usize = lead[..ax].iter().product();
                        let want_inner: usize = lead[ax + 1..].iter().product();
                        prop_assert_eq!(batches, want_batches);
                        prop_assert_eq!(inner, want_inner);
                        prop_assert_eq!(rows, lead[ax] * inner);
                    }
                    None => {
                        prop_assert!(lead_vars.iter().skip(1).all(|&v| !v));
                        if lead_vars.first().copied().unwrap_or(false) {
                            let tail_prod: usize = lead[1..].iter().product();
                            prop_assert_eq!(batches, lead[0]);
                            prop_assert_eq!(rows, tail_prod);
                        } else {
                            prop_assert_eq!(batches, 1);
                            prop_assert_eq!(rows, lead_prod);
                        }
                    }
                }
            }
            Err(Fallback::Shape) => {
                prop_assert!(dims.is_empty());
            }
            Err(Fallback::Symbolic) => {
                prop_assert!(!dims.is_empty());
                let last_sym = vars[dims.len() - 1];
                let lead_vars = &vars[..dims.len() - 1];
                let non_lead: Vec<usize> = (1..lead_vars.len()).filter(|&i| lead_vars[i]).collect();
                let bad_layout = last_sym
                    || non_lead.len() > 1
                    || non_lead.first().is_some_and(|&ax| ax > 1 && lead_vars[0]);
                prop_assert!(bad_layout);
            }
            Err(other) => prop_assert!(false, "unexpected fallback: {other:?}"),
        }
    }

    #[test]
    fn flat_partition_invariants(
        axes in prop::collection::vec((0usize..=64, any::<bool>()), 0..=6)
    ) {
        let dims: Vec<usize> = axes.iter().map(|&(d, _)| d).collect();
        let vars: Vec<bool> = axes.iter().map(|&(_, v)| v).collect();
        let ext = Extent { dims: dims.clone(), vars: vars.clone() };
        let lead_prod: usize = dims[..dims.len().saturating_sub(1)].iter().product();
        match shape::flat_partition(&ext) {
            Ok((rows, last, flat)) => {
                prop_assert!(!dims.is_empty());
                prop_assert_eq!((rows, last), (lead_prod, dims[dims.len() - 1]));
                let lead_vars = &vars[..dims.len() - 1];
                let lead = &dims[..dims.len() - 1];
                match flat {
                    None => prop_assert!(lead_vars.iter().all(|&v| !v)),
                    Some(f) => {
                        prop_assert!(lead_vars.iter().any(|&v| v));
                        prop_assert_eq!(f.batch_capacity.checked_mul(f.cap_per_batch), Some(rows));
                        match f.seq_axis {
                            None => {
                                prop_assert!(f.batch_var);
                                prop_assert!(lead_vars[1..].iter().all(|&v| !v));
                                prop_assert_eq!(f.batch_capacity, lead[0]);
                                prop_assert_eq!(f.cap_per_batch, lead[1..].iter().product::<usize>());
                                prop_assert_eq!(f.inner, 1);
                            }
                            Some(ax) => {
                                prop_assert!(lead_vars[ax]);
                                prop_assert!(lead_vars[ax + 1..].iter().all(|&v| !v));
                                prop_assert_eq!(f.inner, lead[ax + 1..].iter().product::<usize>());
                                prop_assert_eq!(f.cap_per_batch, lead[ax] * f.inner);
                                if ax == 0 {
                                    // A rank-2 `[l, last]`: dim 0 the sequence under one static batch.
                                    prop_assert_eq!(lead.len(), 1);
                                    prop_assert!(!f.batch_var);
                                    prop_assert_eq!(f.batch_capacity, 1);
                                } else {
                                    prop_assert_eq!(f.batch_var, lead_vars[0]);
                                    prop_assert!(ax == 1 || !lead_vars[0]);
                                    prop_assert_eq!(f.batch_capacity, lead[..ax].iter().product::<usize>());
                                }
                            }
                        }
                    }
                }
            }
            Err(Fallback::Shape) => prop_assert!(dims.is_empty()),
            Err(Fallback::Symbolic) => {
                prop_assert!(!dims.is_empty());
                let lead_vars = &vars[..dims.len() - 1];
                let non_lead: Vec<usize> = (1..lead_vars.len()).filter(|&i| lead_vars[i]).collect();
                prop_assert!(
                    vars[dims.len() - 1]
                        || non_lead.len() > 1
                        || non_lead.first().is_some_and(|&ax| ax > 1 && lead_vars[0])
                );
            }
            Err(other) => prop_assert!(false, "unexpected fallback: {other:?}"),
        }
    }

    #[test]
    fn bound_live_dim_and_live_dim_round_trip(
        min in -4i64..=4,
        max in -4i64..=1024,
        bind in any::<bool>(),
        cast_i64 in any::<bool>(),
        factors in prop::collection::vec(0usize..=16, 0..=3),
    ) {
        let mut u = if cast_i64 {
            UOp::variable("s".to_string(), min, max, DType::Int32)
        } else {
            UOp::define_var("s".to_string(), min, max)
        };
        if bind && min <= max {
            u = u.bind(UOp::const_(u.dtype(), ConstValue::Int(min)));
        }
        if cast_i64 {
            u = u.cast(DType::Int64);
        }
        let mut expected_scale = 1usize;
        let mut all_pos = true;
        for &f in &factors {
            if f == 0 {
                all_pos = false;
            }
            expected_scale = expected_scale.saturating_mul(f);
            let k = UOp::const_(u.dtype(), ConstValue::Int(f as i64));
            u = u.mul(&k);
        }
        let dim = SInt::from(u);
        let expect_some = min >= 0
            && max >= 0
            && min <= max
            && all_pos
            && (max as usize).checked_mul(expected_scale).is_some()
            && dim.vmax() == (max as usize).checked_mul(expected_scale);

        let got = shape::bound_live_dim(&dim);
        prop_assert_eq!(
            got.is_some(),
            expect_some,
            "min={} max={} bind={} cast={} factors={:?} vmax={:?}",
            min,
            max,
            bind,
            cast_i64,
            factors,
            dim.vmax()
        );
        if let Some(ld) = got {
            prop_assert_eq!(ld.scale.get(), expected_scale);
            prop_assert_eq!(ld.try_capacity(), dim.vmax());
            prop_assert_eq!(ld.capacity(), dim.vmax().unwrap());
            prop_assert_eq!(format!("{ld:?}") == format!("{:?}", ld.var), ld.scale.get() == 1);
            prop_assert_eq!(ld.scale_by(0), None);
        }
    }

    #[test]
    fn merge_live_cfgs_invariants(
        full in prop::collection::vec(arb_gemm_cfg(), 0..=24),
        short in prop::collection::vec(arb_gemm_cfg(), 0..=24),
    ) {
        let merged = merge_live_cfgs(&full, &short);
        // No duplicates in merged output.
        let mut seen = HashSet::new();
        for c in &merged {
            prop_assert!(seen.insert(*c), "duplicate cfg in merge_live_cfgs: {c:?}");
        }
        // Union completeness.
        let expected: HashSet<GemmCfg> = full.iter().chain(short.iter()).copied().collect();
        prop_assert_eq!(seen, expected);
        // Leading `config::FIRST` distinct tile representatives of `full` are preserved in order.
        let full_head: Vec<GemmCfg> = config::distinct(&config::representatives(&full)).take(config::FIRST).collect();
        let merged_head: Vec<GemmCfg> =
            config::distinct(&config::representatives(&merged)).take(full_head.len()).collect();
        prop_assert_eq!(merged_head, full_head);
    }

    #[test]
    fn launched_and_live_bound_grid_invariants(
        cap in 1usize..=4096,
        tile in prop_oneof![Just(16usize), Just(32), Just(64), Just(128)],
        live_frac in 0.0f64..=1.0,
    ) {
        let live_val = ((cap as f64) * live_frac).round() as usize;
        // Static path: pack `grid = [launched, bound_or_0, has_bound]`.
        let prog_static = Kernel::record("grid_static", |k| {
            let live = None;
            let g = launched(&live, cap, tile);
            let b = live_bound(&live, cap, tile);
            let has_b = usize::from(b.is_some());
            k.grid([g, b.unwrap_or_else(|| 0usize.into()), has_b.into()]);
        });
        prop_assert!(prog_static.vars.is_empty());
        prop_assert_eq!(eval_scalar(&prog_static, prog_static.grid[0], None), cap.div_ceil(tile));
        let has_static_b = eval_scalar(&prog_static, prog_static.grid[2], None) == 1;
        if cap.is_multiple_of(tile) {
            prop_assert!(!has_static_b);
        } else {
            prop_assert!(has_static_b);
            prop_assert_eq!(eval_scalar(&prog_static, prog_static.grid[1], None), cap);
        }

        // Dynamic path: pack `grid = [launched, bound_or_0, has_bound]`.
        let ld = LiveDim::unit(Var { name: "n".into(), min: 0, max: cap as i64 });
        let prog_live = Kernel::record("grid_live", |k| {
            let live = Some(ld.sc(k));
            let g = launched(&live, cap, tile);
            let b = live_bound(&live, cap, tile);
            let has_b = usize::from(b.is_some());
            k.grid([g, b.unwrap_or_else(|| 0usize.into()), has_b.into()]);
        });
        let blocks = eval_scalar(&prog_live, prog_live.grid[0], Some(live_val));
        prop_assert!(blocks >= 1, "launched grid must be >= 1");
        prop_assert!(blocks * tile >= live_val, "grid {}*{} must cover live_val {}", blocks, tile, live_val);
        prop_assert_eq!(eval_scalar(&prog_live, prog_live.grid[2], Some(live_val)), 1);
        prop_assert_eq!(eval_scalar(&prog_live, prog_live.grid[1], Some(live_val)), live_val);
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(64))]

    #[test]
    fn attention_programs_var_bound_invariants(
        scale_q in 1usize..=8,
        scale_k in 1usize..=8,
        var_min in 1i64..=4,
        var_span in 0i64..=28,
        share_var in any::<bool>(),
        splits in 1usize..=2,
        extra_k_idx in 0usize..=4,
    ) {
        let var_max = var_min + var_span;
        let q_var = Var { name: "t".into(), min: var_min, max: var_max };
        let k_var = if share_var {
            q_var.clone()
        } else {
            Var { name: "tk".into(), min: var_min, max: var_max }
        };
        let t = (var_max as usize) * scale_q;
        let tk = (var_max as usize) * scale_k;
        let live_t = LiveDim::scaled(q_var, NonZeroUsize::new(scale_q).unwrap());
        let live_tk = LiveDim::scaled(k_var, NonZeroUsize::new(scale_k).unwrap());
        let bkv = 16;
        let splits = splits.min(tk.div_ceil(bkv).max(1));
        let cfg = FaCfg { splits, ..FaCfg::new(64, bkv, 2) };
        let planner = planner(sm86());
        let spec = AttnSpec {
            batch: Batch::Static(1),
            t,
            tk,
            live_t: Some(live_t.clone()),
            live_tk: Some(live_tk),
            heads: 2,
            kv_heads: 2,
            d: 64,
            mask: AttnMask::default(),
            cache: None,
            packed: false,
            scale: 0.125,
        };
        let Ok(adm) = spec.admitted(&planner, cfg) else {
            return Ok(());
        };
        let alt_k = match extra_k_idx {
            0 => tk,
            1 => (scale_k - 1).max(1),
            2 => scale_k + 1,
            3 => (tk / 2).max(1),
            _ => (tk / 2).max(splits * bkv).min(tk),
        };
        let keys = if alt_k == tk { vec![tk] } else { vec![tk, alt_k] };
        let progs = crate::ops::attention::programs(&adm, &keys, &DType::BFloat16, &planner);
        let want_len = keys.len() + usize::from(splits > 1);
        prop_assert_eq!(progs.len(), want_len);
        // Also test single-key call with `alt_k` alone (including rescaled / non-multiple cases).
        let single = crate::ops::attention::programs(&adm, &[alt_k], &DType::BFloat16, &planner);
        prop_assert_eq!(single.len(), 1 + usize::from(splits > 1));
        for step in progs.iter().chain(single.iter()) {
            let (prog, _) = step.as_tk().expect("tk");
            let mut names = HashSet::new();
            for v in &prog.vars {
                prop_assert!(v.min <= v.max, "empty var range: {v:?}");
                prop_assert!(names.insert(v.name.as_str()), "duplicate var name: {v:?}");
            }
        }
        // When `splits > 1` and a single rescaled key is passed, combine's `live_t` matches `fa`'s `live_t`.
        if splits > 1 {
            let (fa_prog, _) = single[0].as_tk().expect("tk");
            let (comb_prog, _) = single[1].as_tk().expect("tk");
            for cv in &comb_prog.vars {
                if let Some(fv) = fa_prog.vars.iter().find(|v| v.name == cv.name) {
                    prop_assert_eq!(cv, fv, "combine var {:?} disagrees with fa var {:?}", cv, fv);
                }
            }
        }
    }
}
