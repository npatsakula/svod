//! Direct-load thin-batch (`1 <= N <= 32`) score-matrix kernel for single-lane
//! CPUs (`nearest_gemv` / `nearest_gemv_for`).

use super::{NearestSpec, floor_in_units, half_f32, score_from_dot};
use crate::build::*;
use crate::ir::*;

/// Most query rows served by [`nearest_gemv`], the direct-load thin-batch
/// score-matrix kernel for single-lane CPUs.
pub const GEMV_MAX_ROWS: usize = 32;

/// Maximum depth `d` for which `Int8` [`nearest_gemv`] is guaranteed free of
/// `i32` dot / squared-norm accumulator overflow: `(-128)^2 * 131_071 <= i32::MAX`.
pub const INT8_GEMV_MAX_D: usize = 131_071;

/// Direct-load thin-batch (`spec.n <= GEMV_MAX_ROWS`) score-matrix kernel for
/// single-lane CPUs: streams `c` directly from memory in 32-element SIMD
/// vectors without shared-memory staging, computing `scores [n, m]` in the
/// units [`super::nearest_select_for`] compares.
pub fn nearest_gemv<T: MmaIn>(spec: &NearestSpec) -> Program {
    nearest_gemv_for::<T>(spec, false)
}

/// [`nearest_gemv`] with optional inline `c_sq` norm fusion (`inline_c_sq = true`
/// omits the `c_sq` input parameter and accumulates `|c_j|²` in registers while
/// streaming `c` once).
pub fn nearest_gemv_for<T: MmaIn>(spec: &NearestSpec, inline_c_sq: bool) -> Program {
    assert_eq!(T::DTYPE, spec.dtype, "a nearest_gemv kernel runs over its spec's element type");
    Kernel::record("nearest_gemv", |k| gemv_body::<T>(k, spec, inline_c_sq))
}

fn load_1d<'k, E: Elem>(k: &mut Kernel<'k>, p: ParamRef<'k, E, In>, idx: Sc<'k>) -> Regs<'k, E> {
    let v = k.view(p, 0, [1, 1], Shape::new(1, 1), [None, None]);
    let at = k.at(v, idx, 0);
    k.load(at)
}

fn gemv_body<'k, T: MmaIn>(k: &mut Kernel<'k>, spec: &NearestSpec, inline_c_sq: bool) {
    // 32 elements (>= 32 regs) hits `try_cpu_load_regs` & `try_emit_cpu_let`
    // rolled SIMD loops cleanly and equals one full 128 B cache line in f32.
    const DEPTH: usize = 32;
    let NearestSpec { n, m, d, metric, floors, groups, .. } = *spec;
    assert!((1..=GEMV_MAX_ROWS).contains(&n), "nearest_gemv serves 1..={GEMV_MAX_ROWS} rows, got {n}");
    assert!(m >= 1 && d >= 1, "nearest_gemv needs non-empty candidates and depth");

    let compute_c_sq = metric.col_norms() && inline_c_sq;
    let x = k.input::<T>("x", n * d);
    let c = k.input::<T>("c", m * d);
    let scales = (T::DTYPE.bytes() == 1).then(|| (k.input::<F32>("x_scale", n), k.input::<F32>("c_scale", m)));
    let c_sq = (metric.col_norms() && !inline_c_sq).then(|| k.input::<F32>("c_sq", m));
    let x_sq = metric.row_norms().then(|| k.input::<F32>("x_sq", n));
    let row_floor = floors.row.then(|| k.input::<F32>("row_floor", n));
    let col_floor = floors.col.then(|| k.input::<F32>("col_floor", m));
    let grouped = groups.then(|| (k.input::<I32>("row_group", n), k.input::<I32>("col_group", m)));
    let scores = k.output::<F32>("scores", n * m);

    let tile_n = if n <= 4 {
        n
    } else if n.is_multiple_of(4) {
        4
    } else if n.is_multiple_of(3) {
        3
    } else {
        4
    };
    let tile_m = if n <= 2 { 2 } else { 1 };
    let n_panels = n.div_ceil(tile_n);
    k.grid([Sc::from(n_panels), Sc::from(m.div_ceil(tile_m)), Sc::from(1)]);
    k.warps(1);

    let r0 = if n_panels == 1 { Sc::from(0) } else { k.block(0) * tile_n };
    let j0 = k.block(1) * tile_m;
    let one = Shape::new(1, 1);
    let chunk = Shape::new(1, DEPTH);

    let row_r: Vec<Sc<'k>> = (0..tile_n)
        .map(|rr| {
            let r = r0.clone() + rr;
            if n.is_multiple_of(tile_n) { r } else { r.min(n - 1) }
        })
        .collect();
    let cand_j: Vec<Sc<'k>> = (0..tile_m)
        .map(|t| {
            let j = j0.clone() + t;
            if m.is_multiple_of(tile_m) { j } else { j.min(m - 1) }
        })
        .collect();

    let x_scales: Vec<Regs<'k, F32>> =
        scales.map_or_else(Vec::new, |(p, _)| row_r.iter().map(|r| load_1d(k, p, r.clone())).collect());
    let x_sqs: Vec<Regs<'k, F32>> = x_sq.map_or_else(Vec::new, |p| {
        row_r
            .iter()
            .map(|r| {
                let v = load_1d(k, p, r.clone());
                half_f32(k, v)
            })
            .collect()
    });
    let row_floors: Vec<Regs<'k, F32>> = row_floor.map_or_else(Vec::new, |p| {
        row_r
            .iter()
            .map(|r| {
                let v = load_1d(k, p, r.clone());
                floor_in_units(k, v, metric)
            })
            .collect()
    });
    let row_groups: Vec<Regs<'k, I32>> =
        grouped.map_or_else(Vec::new, |(p, _)| row_r.iter().map(|r| load_1d(k, p, r.clone())).collect());

    let n_dot = tile_n * tile_m;
    let accum_slice = |k: &mut Kernel<'k>,
                       x_view: Gmem<'k, T, In>,
                       c_view: Gmem<'k, T, In>,
                       col: Sc<'k>,
                       mut accs: Vec<Regs<'k, T::Acc>>|
     -> Vec<Regs<'k, T::Acc>> {
        let xs: Vec<Regs<'k, T::Acc>> = row_r
            .iter()
            .map(|r| {
                let at = k.at(x_view, r.clone(), col.clone());
                let raw = k.load(at);
                k.cast::<T, T::Acc>(raw)
            })
            .collect();
        for (t, j) in cand_j.iter().enumerate() {
            let at = k.at(c_view, j.clone(), col.clone());
            let raw = k.load(at);
            let cv = k.cast::<T, T::Acc>(raw);
            if compute_c_sq {
                accs[n_dot + t] = k.mul_add(cv, cv, accs[n_dot + t]);
            }
            for (rr, &xv) in xs.iter().enumerate() {
                accs[rr * tile_m + t] = k.mul_add(xv, cv, accs[rr * tile_m + t]);
            }
        }
        accs
    };

    let full_k = d / DEPTH;
    let n_accs = n_dot + if compute_c_sq { tile_m } else { 0 };
    let init: Vec<Regs<'k, T::Acc>> = (0..n_accs).map(|_| k.zeros::<T::Acc>(chunk)).collect();
    let mut accs = if full_k > 0 {
        let x_full = k.view(x, 0, [d, 1], chunk, [None, None]);
        let c_full = k.view(c, 0, [d, 1], chunk, [None, None]);
        k.loop_vec(full_k, init, |k, step, accs| accum_slice(k, x_full, c_full, step * DEPTH, accs))
    } else {
        init
    };
    if !d.is_multiple_of(DEPTH) {
        let x_tail = k.view(x, 0, [d, 1], chunk, [None, Some(Sc::from(d))]);
        let c_tail = k.view(c, 0, [d, 1], chunk, [None, Some(Sc::from(d))]);
        accs = accum_slice(k, x_tail, c_tail, Sc::from(full_k * DEPTH), accs);
    }

    let scores_view = k.view(scores, 0, [m, 1], one, [None, None]);
    let emit_cand = |k: &mut Kernel<'k>, t: usize, j: Sc<'k>| {
        let c_scale_v = scales.map(|(_, p)| load_1d(k, p, j.clone()));
        let c_sq_v = if let Some(p) = c_sq {
            let val = load_1d(k, p, j.clone());
            Some(half_f32(k, val))
        } else if compute_c_sq {
            let sum_acc = k.reduce(accs[n_dot + t], Axis::Row, ReduceOp::Sum);
            let sum_f32 = k.cast::<T::Acc, F32>(sum_acc);
            Some(half_f32(k, sum_f32))
        } else {
            None
        };
        let col_floor_v = col_floor.map(|p| {
            let val = load_1d(k, p, j.clone());
            floor_in_units(k, val, metric)
        });
        let col_group_v = grouped.map(|(_, p)| load_1d(k, p, j.clone()));
        for rr in 0..tile_n {
            let r = r0.clone() + rr;
            let store_row = |k: &mut Kernel<'k>, r_idx: Sc<'k>| {
                let dot_acc = k.reduce(accs[rr * tile_m + t], Axis::Row, ReduceOp::Sum);
                let mut dot = k.cast::<T::Acc, F32>(dot_acc);
                if let Some(cs) = c_scale_v {
                    dot = k.binary(dot, x_scales[rr], BinaryOp::Mul);
                    dot = k.binary(dot, cs, BinaryOp::Mul);
                }
                let same_group = col_group_v.map(|cg| k.compare(row_groups[rr], cg, CmpOp::Eq));
                let s = score_from_dot(
                    k,
                    dot,
                    metric,
                    floors,
                    c_sq_v,
                    x_sqs.get(rr).copied(),
                    col_floor_v,
                    row_floors.get(rr).copied(),
                    same_group,
                );
                let at = k.at(scores_view, r_idx, j.clone());
                k.store(at, s);
            };
            if n.is_multiple_of(tile_n) {
                store_row(k, r);
            } else {
                k.if_(r.clone().lt(n), |k| store_row(k, r), |_| {});
            }
        }
    };

    for t in 0..tile_m {
        let j = j0.clone() + t;
        if m.is_multiple_of(tile_m) {
            emit_cand(k, t, j);
        } else {
            k.if_(j.clone().lt(m), |k| emit_cand(k, t, j), |_| {});
        }
    }
}
