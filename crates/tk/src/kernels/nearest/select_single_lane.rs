//! Single-lane CPU top-k selection from a score matrix (`nearest_select_for(_, true)`).

use super::bitonic::finished;
use super::{LANES, SelectSpec, share_stride};
use crate::build::*;
use crate::ir::*;
use crate::kernels::{bound, launched};

const CHUNK: usize = 16;

/// Minimum of the filtered group-min entries overlapping `[j0, j0 + CHUNK)`.
#[allow(clippy::too_many_arguments)]
fn group_min_for_chunk<'k>(
    k: &mut Kernel<'k>,
    mins: ParamRef<'k, F32, In>,
    mins_groups: usize,
    group: usize,
    row0: &Sc<'k>,
    j0: &Sc<'k>,
    inf1: Regs<'k, F32>,
) -> Regs<'k, F32> {
    let mv = k.view(mins, 0, [mins_groups, 1], Shape::new(1, 1), [None, None]);
    if group.is_multiple_of(CHUNK) {
        let at = k.at(mv, row0.clone(), j0.clone() / group);
        k.load(at)
    } else {
        let g0 = j0.clone() / group;
        let g_count = (j0.clone() + (CHUNK - 1)) / group - g0.clone() + 1;
        k.loop_vec(g_count, vec![inf1], |k, dg, acc| {
            let at = k.at(mv, row0.clone(), g0.clone() + dg);
            let v = k.load(at);
            vec![k.binary(acc[0], v, BinaryOp::Min)]
        })[0]
    }
}

/// Fill unused output slots `[live_k, top)` with `(+∞, -1)` when `k` is a live variable.
fn pad_live_k_tail<'k>(
    k: &mut Kernel<'k>,
    out_sv: Gmem<'k, F32, Out>,
    out_iv: Gmem<'k, I32, Out>,
    row0: &Sc<'k>,
    top: usize,
    live_k: &Sc<'k>,
    inf1: Regs<'k, F32>,
) {
    let neg1_i = k.fill::<I32>(Shape::new(1, 1), Const::Int(-1));
    let _ = k.loop_vec::<F32>(Sc::from(top) - live_k.clone(), vec![], |k, d, _| {
        let p = live_k.clone() + d;
        let sv_at = k.at(out_sv, row0.clone(), p.clone());
        k.store(sv_at, inf1);
        let iv_at = k.at(out_iv, row0.clone(), p);
        k.store(iv_at, neg1_i);
        vec![]
    });
}

pub(super) fn select_body_single_lane<'k>(k: &mut Kernel<'k>, spec: &SelectSpec) {
    let SelectSpec { n, cols, k: top, metric, first, cfg, ref live, wide, filter, shares } = *spec;
    assert!(cfg.fits(top), "{cfg:?} lists {top}");
    assert!(wide.is_power_of_two() && 2 * wide <= cfg.queue.max(2), "{wide} scores a lane a step of {cfg:?}");
    let width = LANES * wide;
    let steps = spec.steps();
    assert!(shares == 1 || (first && (1..=steps).contains(&shares)), "{shares} shares of {steps} steps");

    let scores = k.input::<F32>("scores", n * cols);
    let chunk = k.input::<I32>("chunk", 2);
    let lists = (!first).then(|| (k.input::<F32>("score_in", n * top), k.input::<I32>("index_in", n * top)));
    let groups = spec.groups();
    let filtered = groups.map(|groups| (k.input::<F32>("mins", n * groups), k.input::<F32>("bound", n * top)));
    let parts = if shares > 1 { shares * share_stride(n) } else { n };
    let names = if shares > 1 { ["score_part", "index_part"] } else { ["score", "index"] };
    let score_out = k.output::<F32>(names[0], parts * top);
    let index_out = k.output::<I32>(names[1], parts * top);
    let (base, last) = (k.load_scalar(chunk, 0), k.load_scalar(chunk, 1));
    let rows_live = live.rows(k, n);
    let k_live = live.k(k);

    k.grid([launched(&rows_live, n, 1), Sc::from(shares), Sc::from(1)]);
    k.warps(1);
    let row0 = k.block(0);
    let per = steps.div_ceil(shares);
    let (step0, count) = match shares {
        1 => (Sc::from(0), Sc::from(steps)),
        _ => {
            let step0 = k.block(1) * per;
            (step0.clone(), (Sc::from(steps) - step0).min(per))
        }
    };
    let out_base = if shares > 1 { k.block(1) * (share_stride(n) * top) } else { Sc::from(0) };
    let col0 = step0.clone() * width;
    let col_end = ((step0 + count) * width).min(cols);
    let len = (col_end - col0.clone()).max(0);
    let full = len.clone() / CHUNK;
    let rem = len - full.clone() * CHUNK;

    let one = Shape::new(1, 1);
    let chunk_shape = Shape::new(1, CHUNK);
    let view_chunk = k.view(scores, 0, [cols, 1], chunk_shape, [None, None]);
    let view_scalar = k.view(scores, 0, [cols, 1], one, [None, None]);

    // Pure vectorized 16-wide min + argmin scan for unfiltered `k = 1`.
    if top == 1 && first && filter.is_none() && k_live.is_none() {
        let best_s0 = k.fill::<F32>(chunk_shape, Const::Float(f64::INFINITY));
        let best_i0 = k.fill::<F32>(chunk_shape, Const::Float(-1.0));
        let col_i32 = k.coord(chunk_shape, Axis::Col);
        let col_lanes = k.cast::<I32, F32>(col_i32);
        let [best_s, best_i] = k.loop_(full.clone(), [best_s0, best_i0], |k, step, [best_s, best_i]| {
            let off = col0.clone() + step * CHUNK;
            let at = k.at(view_chunk, row0.clone(), off.clone());
            let s = k.load(at);
            let lt = k.compare(s, *best_s, CmpOp::Lt);
            let base_splat = k.splat::<F32>(chunk_shape, base.clone() + off);
            let idx = k.binary(col_lanes, base_splat, BinaryOp::Add);
            [k.where_(lt, s, *best_s).into(), k.where_(lt, idx, *best_i).into()]
        });
        let low = k.reduce(*best_s, Axis::Row, ReduceOp::Min);
        let at_low = k.compare(*best_s, low, CmpOp::Eq);
        let inf16 = k.fill::<F32>(chunk_shape, Const::Float(f64::INFINITY));
        let cand_i = k.where_(at_low, *best_i, inf16);
        let best_idx = k.reduce(cand_i, Axis::Row, ReduceOp::Min);
        let [low, best_idx] = if !cols.is_multiple_of(CHUNK) {
            let [low, best_idx] = k.loop_(rem, [low, best_idx], |k, t, [low, best_idx]| {
                let col = col0.clone() + full.clone() * CHUNK + t;
                let at = k.at(view_scalar, row0.clone(), col.clone());
                let s = k.load(at);
                let lt = k.compare(s, *low, CmpOp::Lt);
                let idx = k.splat::<F32>(one, base.clone() + col);
                [k.where_(lt, s, *low).into(), k.where_(lt, idx, *best_idx).into()]
            });
            [*low, *best_idx]
        } else {
            [low, best_idx]
        };
        let [low] = match shares {
            1 => k.select_if(last.eq(0), |_| [low], |k| [finished(k, low, metric)]),
            _ => [low],
        };
        let out_sv = k.view(score_out, out_base.clone(), [1, 1], one, [None, None]);
        let out_iv = k.view(index_out, out_base, [1, 1], one, [None, None]);
        let sv_at = k.at(out_sv, row0.clone(), 0);
        k.store(sv_at, low);
        let best_i32 = k.cast::<F32, I32>(best_idx);
        let iv_at = k.at(out_iv, row0, 0);
        k.store(iv_at, best_i32);
        return;
    }

    // Register-resident SIMD unsorted top-k for `top <= 32` (`1` or `2` tiles
    // of `Shape::new(1, 16)`): keeps all `k` scores & indices in SIMD
    // registers (zero `Smem` traffic, zero serial insertion chain), replaces the
    // running worst lane in O(1) vector ops on hits, and extracts the sorted
    // `live_k` list once at the end.
    if top <= 32 {
        let blocks = top.div_ceil(CHUNK);
        let live_k = k_live.clone().unwrap_or_else(|| Sc::from(top));
        let last_slot = live_k.clone() - 1;
        let inf1 = k.fill::<F32>(one, Const::Float(f64::INFINITY));
        let inf16 = k.fill::<F32>(chunk_shape, Const::Float(f64::INFINITY));
        let ninf16 = k.fill::<F32>(chunk_shape, Const::Float(f64::NEG_INFINITY));
        let neg1_16 = k.fill::<F32>(chunk_shape, Const::Float(-1.0));
        let zero16 = k.zeros::<F32>(chunk_shape);
        let col_i32 = k.coord(chunk_shape, Axis::Col);
        let col_f32: Vec<Regs<'k, F32>> = (0..blocks)
            .map(|b| {
                let base_b = k.fill::<I32>(chunk_shape, Const::Int((b * CHUNK) as i64));
                let c = k.binary(col_i32, base_b, BinaryOp::Add);
                k.cast::<I32, F32>(c)
            })
            .collect();
        let active: Vec<Regs<'k, Bool>> = (0..blocks)
            .map(|b| {
                let left = k.splat::<I32>(chunk_shape, live_k.clone() - b * CHUNK);
                k.compare(col_i32, left, CmpOp::Lt)
            })
            .collect();
        let splat16 = |k: &mut Kernel<'k>, scalar: Regs<'k, F32>| k.binary(scalar, zero16, BinaryOp::Add);

        // Initialize `list_s[0..blocks]` and `list_i[0..blocks]`. When
        // starting fresh on an unfiltered whole row with `cols >= top` and
        // `top` aligned to `CHUNK`, seed the list directly from `scores[0..top]`
        // and begin scanning at column `top`, skipping `top` initial inserts.
        let seed_direct =
            first && filter.is_none() && k_live.is_none() && shares == 1 && cols >= top && top.is_multiple_of(CHUNK);
        let (scan_col0, scan_full, scan_rem) = if seed_direct {
            let left = cols - top;
            (Sc::from(top), Sc::from(left / CHUNK), Sc::from(left % CHUNK))
        } else {
            (col0.clone(), full.clone(), rem.clone())
        };
        let (list_s0, list_i0): (Vec<Regs<'k, F32>>, Vec<Regs<'k, F32>>) = if seed_direct {
            let base_splat = k.splat::<F32>(chunk_shape, base.clone());
            let mut ss = Vec::with_capacity(blocks);
            let mut ii = Vec::with_capacity(blocks);
            for (b, &col_b) in col_f32.iter().enumerate() {
                let at = k.at(view_chunk, row0.clone(), b * CHUNK);
                let s = k.load(at);
                let finite = k.compare(s, inf16, CmpOp::Lt);
                let idx = k.binary(col_b, base_splat, BinaryOp::Add);
                // Sanitize `+∞` and `NaN` alike to `+∞` so `NaN` cannot stick in `list_s0`.
                ss.push(k.where_(finite, s, inf16));
                ii.push(k.where_(finite, idx, neg1_16));
            }
            (ss, ii)
        } else if first {
            ((0..blocks).map(|_| inf16).collect(), (0..blocks).map(|_| neg1_16).collect())
        } else {
            let (sin, iin) = lists.expect("the lists to carry");
            let sv = k.view(sin, 0, [top, 1], chunk_shape, [None, bound(top, CHUNK)]);
            let iv = k.view(iin, 0, [top, 1], chunk_shape, [None, bound(top, CHUNK)]);
            let mut ss = Vec::with_capacity(blocks);
            let mut ii = Vec::with_capacity(blocks);
            for (b, &act_b) in active.iter().enumerate() {
                let sv_at = k.at(sv, row0.clone(), b * CHUNK);
                let s = k.load(sv_at);
                let iv_at = k.at(iv, row0.clone(), b * CHUNK);
                let raw_i = k.load(iv_at);
                let i = k.cast::<I32, F32>(raw_i);
                ss.push(k.where_(act_b, s, inf16));
                ii.push(k.where_(act_b, i, neg1_16));
            }
            (ss, ii)
        };

        let bounded = filtered.map(|(mins, bound_in)| {
            let bv = k.view(bound_in, 0, [top, 1], one, [None, None]);
            let bv_at = k.at(bv, row0.clone(), last_slot.clone());
            let bound_val = k.load(bv_at);
            (mins, bound_val)
        });
        let mins_groups = groups.unwrap_or(0);
        let group = filter.unwrap_or(CHUNK);

        // Recompute `(tau, tau_i, worst_col)` across the `blocks` active lanes.
        let all_active = k_live.is_none() && top.is_multiple_of(CHUNK);
        let worst_of = |k: &mut Kernel<'k>, ss: &[Regs<'k, F32>], ii: &[Regs<'k, F32>]| -> [Regs<'k, F32>; 3] {
            let mut tau: Option<Regs<'k, F32>> = None;
            for b in 0..blocks {
                let vals = if all_active { ss[b] } else { k.where_(active[b], ss[b], ninf16) };
                let m = k.reduce(vals, Axis::Row, ReduceOp::Max);
                tau = Some(tau.map_or(m, |cur| k.binary(cur, m, BinaryOp::Max)));
            }
            let tau = tau.expect("at least one block");
            let mut at_tau = Vec::with_capacity(blocks);
            let mut tau_i: Option<Regs<'k, F32>> = None;
            for b in 0..blocks {
                let eq = k.compare(ss[b], tau, CmpOp::Eq);
                let hit = if all_active { eq } else { k.binary(active[b], eq, BinaryOp::And) };
                at_tau.push(hit);
                let masked = k.where_(hit, ii[b], ninf16);
                let m = k.reduce(masked, Axis::Row, ReduceOp::Max);
                tau_i = Some(tau_i.map_or(m, |cur| k.binary(cur, m, BinaryOp::Max)));
            }
            let tau_i = tau_i.expect("at least one block");
            let mut worst_col: Option<Regs<'k, F32>> = None;
            for b in 0..blocks {
                let eq_i = k.compare(ii[b], tau_i, CmpOp::Eq);
                let is_w = k.binary(at_tau[b], eq_i, BinaryOp::And);
                let masked = k.where_(is_w, col_f32[b], inf16);
                let m = k.reduce(masked, Axis::Row, ReduceOp::Min);
                worst_col = Some(worst_col.map_or(m, |cur| k.binary(cur, m, BinaryOp::Min)));
            }
            [tau, tau_i, worst_col.expect("at least one block")]
        };

        let pack_state = |ss: &[Regs<'k, F32>], ii: &[Regs<'k, F32>], w: [Regs<'k, F32>; 3]| -> Vec<Regs<'k, F32>> {
            ss.iter().chain(ii).copied().chain(w).collect()
        };

        // When `first == true`, columns are scanned in strictly increasing
        // index order so an equal score never beats an existing slot's index.
        let beats =
            |k: &mut Kernel<'k>, v: Regs<'k, F32>, idx: Regs<'k, F32>, tau: Regs<'k, F32>, tau_i: Regs<'k, F32>| {
                let mut pred = if first {
                    k.compare(v, tau, CmpOp::Lt)
                } else {
                    let lt = k.compare(v, tau, CmpOp::Lt);
                    let eq = k.compare(v, tau, CmpOp::Eq);
                    let earlier = k.compare(idx, tau_i, CmpOp::Lt);
                    let eq_earlier = k.binary(eq, earlier, BinaryOp::And);
                    k.binary(lt, eq_earlier, BinaryOp::Or)
                };
                if let Some((_, bound_val)) = bounded {
                    let within = k.compare(v, bound_val, CmpOp::Le);
                    pred = k.binary(pred, within, BinaryOp::And);
                }
                pred
            };

        let replace_worst =
            |k: &mut Kernel<'k>, v: Regs<'k, F32>, idx: Regs<'k, F32>, st: &[Regs<'k, F32>]| -> Vec<Regs<'k, F32>> {
                let worst_col = st[2 * blocks + 2];
                let v16 = splat16(k, v);
                let i16 = splat16(k, idx);
                let mut next_s = Vec::with_capacity(blocks);
                let mut next_i = Vec::with_capacity(blocks);
                for b in 0..blocks {
                    let at_w = k.compare(col_f32[b], worst_col, CmpOp::Eq);
                    next_s.push(k.where_(at_w, v16, st[b]));
                    next_i.push(k.where_(at_w, i16, st[blocks + b]));
                }
                let next_w = worst_of(k, &next_s, &next_i);
                pack_state(&next_s, &next_i, next_w)
            };

        // State layout: `[ss[0..blocks], ii[0..blocks], tau, tau_i, worst_col]`
        let offer_scalar = |k: &mut Kernel<'k>, v: Regs<'k, F32>, idx: Regs<'k, F32>, st: Vec<Regs<'k, F32>>| {
            let (tau, tau_i) = (st[2 * blocks], st[2 * blocks + 1]);
            let take = beats(k, v, idx, tau, tau_i);
            let kept = st.clone();
            k.if_any(take, |k| replace_worst(k, v, idx, &st), kept)
        };

        let scan_chunk = |k: &mut Kernel<'k>, j0: Sc<'k>, st: Vec<Regs<'k, F32>>| {
            let (tau, tau_i) = (st[2 * blocks], st[2 * blocks + 1]);
            let at = k.at(view_chunk, row0.clone(), j0.clone());
            let s = k.load(at);
            let low = k.reduce(s, Axis::Row, ReduceOp::Min);
            let first_idx = k.splat::<F32>(one, base.clone() + j0.clone());
            let near = beats(k, low, first_idx, tau, tau_i);
            let kept = st.clone();
            k.if_any(
                near,
                |k| {
                    // Extract the minimum element of `cur_s` (`1×16` in
                    // registers), insert it into `(ss, ii)`, and mask its lane
                    // to `+∞`. Most hit chunks have only 1 hit, so we extract
                    // the 1st immediately and skip the `15`-step loop whenever
                    // the remaining 15 elements cannot beat `tau`.
                    let extract_one = |k: &mut Kernel<'k>,
                                       cur_s: Regs<'k, F32>,
                                       cur_low: Regs<'k, F32>,
                                       st: Vec<Regs<'k, F32>>| {
                        let at_low = k.compare(cur_s, cur_low, CmpOp::Eq);
                        let cand_c = k.where_(at_low, col_f32[0], inf16);
                        let c_min = k.reduce(cand_c, Axis::Row, ReduceOp::Min);
                        let idx = k.binary(c_min, first_idx, BinaryOp::Add);
                        // When `first`, `near` already guarantees `cur_low < tau`
                        // and `cur_low <= bound_val`, so replace directly.
                        let next_st =
                            if first { replace_worst(k, cur_low, idx, &st) } else { offer_scalar(k, cur_low, idx, st) };
                        let taken = k.compare(col_f32[0], c_min, CmpOp::Eq);
                        let next_s = k.where_(taken, inf16, cur_s);
                        let next_low = k.reduce(next_s, Axis::Row, ReduceOp::Min);
                        (next_s, next_low, next_st)
                    };
                    let (s1, low2, st1) = extract_one(k, s, low, st);
                    let (tau2, tau_i2) = (st1[2 * blocks], st1[2 * blocks + 1]);
                    let more = beats(k, low2, first_idx, tau2, tau_i2);
                    let kept1 = st1.clone();
                    k.if_any(
                        more,
                        |k| {
                            let mut init_m = st1;
                            init_m.push(s1);
                            init_m.push(low2);
                            let out_m = k.loop_vec(CHUNK - 1, init_m, |k, _, state| {
                                let n_st = state.len() - 2;
                                let (st_cur, cur_s, low_c) = (&state[..n_st], state[n_st], state[n_st + 1]);
                                let (tau_c, tau_ic) = (st_cur[2 * blocks], st_cur[2 * blocks + 1]);
                                let go = beats(k, low_c, first_idx, tau_c, tau_ic);
                                let kept_m = state.clone();
                                k.if_any(
                                    go,
                                    |k| {
                                        let (next_s, next_low, mut next_st) =
                                            extract_one(k, cur_s, low_c, st_cur.to_vec());
                                        next_st.push(next_s);
                                        next_st.push(next_low);
                                        next_st
                                    },
                                    kept_m,
                                )
                            });
                            out_m[..out_m.len() - 2].to_vec()
                        },
                        kept1,
                    )
                },
                kept,
            )
        };

        let init_w = worst_of(k, &list_s0, &list_i0);
        let init = pack_state(&list_s0, &list_i0, init_w);
        let mut carried = k.loop_vec(scan_full.clone(), init, |k, chunk_idx, st| {
            let j0 = scan_col0.clone() + chunk_idx * CHUNK;
            if let Some((mins, bound_val)) = bounded {
                let group_low = group_min_for_chunk(k, mins, mins_groups, group, &row0, &j0, inf1);
                let reads = k.compare(group_low, bound_val, CmpOp::Le);
                let kept = st.clone();
                k.if_any(reads, |k| scan_chunk(k, j0.clone(), st), kept)
            } else {
                scan_chunk(k, j0, st)
            }
        });

        if !cols.is_multiple_of(CHUNK) {
            carried = k.loop_vec(scan_rem, carried, |k, t, st| {
                let col = scan_col0.clone() + scan_full.clone() * CHUNK + t;
                let at = k.at(view_scalar, row0.clone(), col.clone());
                let v = k.load(at);
                let idx = k.splat::<F32>(one, base.clone() + col);
                offer_scalar(k, v, idx, st)
            });
        }

        // Extract `live_k` elements in ascending `(score, index)` order once.
        let out_sv = k.view(score_out, out_base.clone(), [top, 1], one, [None, None]);
        let out_iv = k.view(index_out, out_base, [top, 1], one, [None, None]);
        let extract_init: Vec<Regs<'k, F32>> = carried[..2 * blocks].to_vec();
        let _ = k.loop_vec(live_k.clone(), extract_init, |k, p, st| {
            let (ss, ii) = st.split_at(blocks);
            let mut min_s: Option<Regs<'k, F32>> = None;
            for b in 0..blocks {
                let vals = if all_active { ss[b] } else { k.where_(active[b], ss[b], inf16) };
                let m = k.reduce(vals, Axis::Row, ReduceOp::Min);
                min_s = Some(min_s.map_or(m, |cur| k.binary(cur, m, BinaryOp::Min)));
            }
            let min_s = min_s.expect("at least one block");
            let mut at_min = Vec::with_capacity(blocks);
            let mut min_i: Option<Regs<'k, F32>> = None;
            for b in 0..blocks {
                let eq = k.compare(ss[b], min_s, CmpOp::Eq);
                let hit = if all_active { eq } else { k.binary(active[b], eq, BinaryOp::And) };
                at_min.push(hit);
                let masked = k.where_(hit, ii[b], inf16);
                let m = k.reduce(masked, Axis::Row, ReduceOp::Min);
                min_i = Some(min_i.map_or(m, |cur| k.binary(cur, m, BinaryOp::Min)));
            }
            let min_i = min_i.expect("at least one block");
            let mut min_col: Option<Regs<'k, F32>> = None;
            for b in 0..blocks {
                let eq_i = k.compare(ii[b], min_i, CmpOp::Eq);
                let is_m = k.binary(at_min[b], eq_i, BinaryOp::And);
                let masked = k.where_(is_m, col_f32[b], inf16);
                let m = k.reduce(masked, Axis::Row, ReduceOp::Min);
                min_col = Some(min_col.map_or(m, |cur| k.binary(cur, m, BinaryOp::Min)));
            }
            let min_col = min_col.expect("at least one block");
            let [stored_s] = match shares {
                1 => k.select_if(last.clone().eq(0), |_| [min_s], |k| [finished(k, min_s, metric)]),
                _ => [min_s],
            };
            let stored_i = k.cast::<F32, I32>(min_i);
            let sv_at = k.at(out_sv, row0.clone(), p.clone());
            k.store(sv_at, stored_s);
            let iv_at = k.at(out_iv, row0.clone(), p);
            k.store(iv_at, stored_i);
            let mut next_s = Vec::with_capacity(blocks);
            let mut next_i = Vec::with_capacity(blocks);
            for b in 0..blocks {
                let taken = k.compare(col_f32[b], min_col, CmpOp::Eq);
                next_s.push(k.where_(taken, inf16, ss[b]));
                next_i.push(k.where_(taken, neg1_16, ii[b]));
            }
            next_s.into_iter().chain(next_i).collect()
        });
        if k_live.is_some() {
            pad_live_k_tail(k, out_sv, out_iv, &row0, top, &live_k, inf1);
        }
        return;
    }

    // General single-lane top-k selection (`top > 32`): keeps the row's sorted
    // `live_k` list in L1d scratch (`Smem`), skips 16-wide chunks whose SIMD
    // minimum cannot beat `(tau, tau_i)`, and inserts hits via a single
    // branchless pass.
    let list_s = k.smem::<F32>("list_s", top);
    let list_i = k.smem::<F32>("list_i", top);
    let live_k = k_live.clone().unwrap_or_else(|| Sc::from(top));
    let last_slot = live_k.clone() - 1;

    k.each_warp(|k| {
        let read_s = |k: &mut Kernel<'k>, p: Sc<'k>| {
            let v = k.smem_view(list_s, p, one);
            k.load(v)
        };
        let write_s = |k: &mut Kernel<'k>, p: Sc<'k>, val: Regs<'k, F32>| {
            let v = k.smem_view(list_s, p, one);
            k.store(v, val);
        };
        let read_i = |k: &mut Kernel<'k>, p: Sc<'k>| {
            let v = k.smem_view(list_i, p, one);
            k.load(v)
        };
        let write_i = |k: &mut Kernel<'k>, p: Sc<'k>, val: Regs<'k, F32>| {
            let v = k.smem_view(list_i, p, one);
            k.store(v, val);
        };

        let inf1 = k.fill::<F32>(one, Const::Float(f64::INFINITY));
        let neg1 = k.fill::<F32>(one, Const::Float(-1.0));
        if first {
            let _ = k.loop_vec::<F32>(live_k.clone(), vec![], |k, p, _| {
                write_s(k, p.clone(), inf1);
                write_i(k, p, neg1);
                vec![]
            });
        } else {
            let (sin, iin) = lists.expect("the lists to carry");
            let sv = k.view(sin, 0, [top, 1], one, [None, None]);
            let iv = k.view(iin, 0, [top, 1], one, [None, None]);
            let _ = k.loop_vec::<F32>(live_k.clone(), vec![], |k, p, _| {
                let sv_at = k.at(sv, row0.clone(), p.clone());
                let s = k.load(sv_at);
                let iv_at = k.at(iv, row0.clone(), p.clone());
                let raw_i = k.load(iv_at);
                let i = k.cast::<I32, F32>(raw_i);
                write_s(k, p.clone(), s);
                write_i(k, p, i);
                vec![]
            });
        }

        let bounded = filtered.map(|(mins, bound_in)| {
            let bv = k.view(bound_in, 0, [top, 1], one, [None, None]);
            let bv_at = k.at(bv, row0.clone(), last_slot.clone());
            let bound_val = k.load(bv_at);
            (mins, bound_val)
        });
        let mins_groups = groups.unwrap_or(0);
        let group = filter.unwrap_or(CHUNK);

        let offer_scalar =
            |k: &mut Kernel<'k>, v: Regs<'k, F32>, idx: Regs<'k, F32>, tau: Regs<'k, F32>, tau_i: Regs<'k, F32>| {
                let lt = k.compare(v, tau, CmpOp::Lt);
                let eq = k.compare(v, tau, CmpOp::Eq);
                let earlier = k.compare(idx, tau_i, CmpOp::Lt);
                let eq_earlier = k.binary(eq, earlier, BinaryOp::And);
                let mut take = k.binary(lt, eq_earlier, BinaryOp::Or);
                if let Some((_, bound_val)) = bounded {
                    let within = k.compare(v, bound_val, CmpOp::Le);
                    take = k.binary(take, within, BinaryOp::And);
                }
                k.if_any(
                    take,
                    |k| {
                        let _ = k.loop_vec(live_k.clone(), vec![v, idx], |k, p, carried| {
                            let (cur_s, cur_i) = (carried[0], carried[1]);
                            let slot_s = read_s(k, p.clone());
                            let slot_i = read_i(k, p.clone());
                            let lt = k.compare(cur_s, slot_s, CmpOp::Lt);
                            let eq = k.compare(cur_s, slot_s, CmpOp::Eq);
                            let earlier = k.compare(cur_i, slot_i, CmpOp::Lt);
                            let eq_earlier = k.binary(eq, earlier, BinaryOp::And);
                            let ahead = k.binary(lt, eq_earlier, BinaryOp::Or);
                            let new_s = k.where_(ahead, cur_s, slot_s);
                            let new_i = k.where_(ahead, cur_i, slot_i);
                            write_s(k, p.clone(), new_s);
                            write_i(k, p, new_i);
                            let carry_s = k.where_(ahead, slot_s, cur_s);
                            let carry_i = k.where_(ahead, slot_i, cur_i);
                            vec![carry_s, carry_i]
                        });
                        let next_s = read_s(k, last_slot.clone());
                        let next_i = read_i(k, last_slot.clone());
                        vec![next_s, next_i]
                    },
                    vec![tau, tau_i],
                )
            };

        let scan_chunk = |k: &mut Kernel<'k>, j0: Sc<'k>, carried: Vec<Regs<'k, F32>>| {
            let (tau, tau_i) = (carried[0], carried[1]);
            let at = k.at(view_chunk, row0.clone(), j0.clone());
            let s = k.load(at);
            let low = k.reduce(s, Axis::Row, ReduceOp::Min);
            let lt = k.compare(low, tau, CmpOp::Lt);
            let eq = k.compare(low, tau, CmpOp::Eq);
            let first_idx = k.splat::<F32>(one, base.clone() + j0.clone());
            let earlier = k.compare(first_idx, tau_i, CmpOp::Lt);
            let eq_earlier = k.binary(eq, earlier, BinaryOp::And);
            let mut near = k.binary(lt, eq_earlier, BinaryOp::Or);
            if let Some((_, bound_val)) = bounded {
                let within = k.compare(low, bound_val, CmpOp::Le);
                near = k.binary(near, within, BinaryOp::And);
            }
            k.if_any(
                near,
                |k| {
                    k.loop_vec(CHUNK, vec![tau, tau_i], |k, c, st| {
                        let col = j0.clone() + c;
                        let at = k.at(view_scalar, row0.clone(), col.clone());
                        let v = k.load(at);
                        let idx = k.splat::<F32>(one, base.clone() + col);
                        offer_scalar(k, v, idx, st[0], st[1])
                    })
                },
                carried,
            )
        };

        let tau0 = read_s(k, last_slot.clone());
        let tau_i0 = read_i(k, last_slot.clone());
        let carried = k.loop_vec(full.clone(), vec![tau0, tau_i0], |k, chunk_idx, carried| {
            let j0 = col0.clone() + chunk_idx * CHUNK;
            if let Some((mins, bound_val)) = bounded {
                let group_low = group_min_for_chunk(k, mins, mins_groups, group, &row0, &j0, inf1);
                let reads = k.compare(group_low, bound_val, CmpOp::Le);
                let kept = carried.clone();
                k.if_any(reads, |k| scan_chunk(k, j0.clone(), carried), kept)
            } else {
                scan_chunk(k, j0, carried)
            }
        });

        if !cols.is_multiple_of(CHUNK) {
            let _ = k.loop_vec(rem, carried, |k, t, st| {
                let col = col0.clone() + full.clone() * CHUNK + t;
                let at = k.at(view_scalar, row0.clone(), col.clone());
                let v = k.load(at);
                let idx = k.splat::<F32>(one, base.clone() + col);
                offer_scalar(k, v, idx, st[0], st[1])
            });
        }

        let out_sv = k.view(score_out, out_base.clone(), [top, 1], one, [None, None]);
        let out_iv = k.view(index_out, out_base, [top, 1], one, [None, None]);
        let _ = k.loop_vec::<F32>(live_k.clone(), vec![], |k, p, _| {
            let s = read_s(k, p.clone());
            let [s] = match shares {
                1 => k.select_if(last.clone().eq(0), |_| [s], |k| [finished(k, s, metric)]),
                _ => [s],
            };
            let raw_i = read_i(k, p.clone());
            let i = k.cast::<F32, I32>(raw_i);
            let sv_at = k.at(out_sv, row0.clone(), p.clone());
            k.store(sv_at, s);
            let iv_at = k.at(out_iv, row0.clone(), p);
            k.store(iv_at, i);
            vec![]
        });
        if k_live.is_some() {
            pad_live_k_tail(k, out_sv, out_iv, &row0, top, &live_k, inf1);
        }
    });
}
