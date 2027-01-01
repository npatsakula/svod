//! Single-lane CPU top-k selection from a score matrix (`nearest_select_for(_, true)`).

use super::bitonic::{before, finished};
use super::{LANES, SelectSpec, share_stride};
use crate::build::*;
use crate::ir::*;
use crate::kernels::{bound, launched};

const CHUNK: usize = 16;

/// Whether `(v, idx)` strictly precedes `(tau, tau_i)` (respecting optional
/// upper `bound_val` and the `first` shortcut where columns arrive in strictly
/// increasing index order).
fn beats<'k>(
    k: &mut Kernel<'k>,
    cand: [Regs<'k, F32>; 2],
    thresh: [Regs<'k, F32>; 2],
    first_only: bool,
    bound_val: Option<Regs<'k, F32>>,
) -> Regs<'k, Bool> {
    let mut pred = if first_only { k.compare(cand[0], thresh[0], CmpOp::Lt) } else { before(k, cand, thresh) };
    if let Some(bv) = bound_val {
        let within = k.compare(cand[0], bv, CmpOp::Le);
        pred = k.binary(pred, within, BinaryOp::And);
    }
    pred
}

/// Find the tie-broken `(ext_score, ext_index, ext_col)` across `blocks`
/// register tiles of `Shape::new(1, CHUNK)` under `op` (`ReduceOp::Max` for
/// the current worst slot, `ReduceOp::Min` for final sorted extraction).
#[allow(clippy::too_many_arguments)]
fn extremum_across_blocks<'k>(
    k: &mut Kernel<'k>,
    ss: &[Regs<'k, F32>],
    ii: &[Regs<'k, F32>],
    col_f32: &[Regs<'k, F32>],
    active: &[Regs<'k, Bool>],
    all_active: bool,
    op: ReduceOp,
) -> [Regs<'k, F32>; 3] {
    let chunk_shape = Shape::new(1, CHUNK);
    let pad =
        k.fill::<F32>(chunk_shape, Const::Float(if op == ReduceOp::Max { f64::NEG_INFINITY } else { f64::INFINITY }));
    let inf16 = k.fill::<F32>(chunk_shape, Const::Float(f64::INFINITY));
    let combine = if op == ReduceOp::Max { BinaryOp::Max } else { BinaryOp::Min };
    let blocks = ss.len();

    let mut ext_s: Option<Regs<'k, F32>> = None;
    for b in 0..blocks {
        let vals = if all_active { ss[b] } else { k.where_(active[b], ss[b], pad) };
        let m = k.reduce(vals, Axis::Row, op);
        ext_s = Some(ext_s.map_or(m, |cur| k.binary(cur, m, combine)));
    }
    let ext_s = ext_s.expect("at least one block");

    let mut at_ext = Vec::with_capacity(blocks);
    let mut ext_i: Option<Regs<'k, F32>> = None;
    for b in 0..blocks {
        let eq = k.compare(ss[b], ext_s, CmpOp::Eq);
        let hit = if all_active { eq } else { k.binary(active[b], eq, BinaryOp::And) };
        at_ext.push(hit);
        let masked = k.where_(hit, ii[b], pad);
        let m = k.reduce(masked, Axis::Row, op);
        ext_i = Some(ext_i.map_or(m, |cur| k.binary(cur, m, combine)));
    }
    let ext_i = ext_i.expect("at least one block");

    let mut ext_col: Option<Regs<'k, F32>> = None;
    for b in 0..blocks {
        let eq_i = k.compare(ii[b], ext_i, CmpOp::Eq);
        let is_e = k.binary(at_ext[b], eq_i, BinaryOp::And);
        let masked = k.where_(is_e, col_f32[b], inf16);
        let m = k.reduce(masked, Axis::Row, ReduceOp::Min);
        ext_col = Some(ext_col.map_or(m, |cur| k.binary(cur, m, BinaryOp::Min)));
    }
    [ext_s, ext_i, ext_col.expect("at least one block")]
}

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

/// Shared chunk-filter + scalar-remainder scan driver for both register-resident
/// (`top <= 32`) and `Smem`-resident (`top > 32`) top-k selection.
#[allow(clippy::too_many_arguments)]
fn drive_chunked_scan<'k>(
    k: &mut Kernel<'k>,
    row0: &Sc<'k>,
    base: &Sc<'k>,
    scan_col0: &Sc<'k>,
    scan_full: &Sc<'k>,
    scan_rem: &Sc<'k>,
    cols_aligned: bool,
    view_scalar: Gmem<'k, F32, In>,
    bounded: Option<(ParamRef<'k, F32, In>, Regs<'k, F32>)>,
    mins_groups: usize,
    group: usize,
    inf1: Regs<'k, F32>,
    init: Vec<Regs<'k, F32>>,
    scan_chunk: impl Fn(&mut Kernel<'k>, Sc<'k>, Vec<Regs<'k, F32>>) -> Vec<Regs<'k, F32>>,
    offer_scalar: impl Fn(&mut Kernel<'k>, Regs<'k, F32>, Regs<'k, F32>, Vec<Regs<'k, F32>>) -> Vec<Regs<'k, F32>>,
) -> Vec<Regs<'k, F32>> {
    let mut carried = k.loop_vec(scan_full.clone(), init, |k, chunk_idx, st| {
        let j0 = scan_col0.clone() + chunk_idx * CHUNK;
        if let Some((mins, bound_val)) = bounded {
            let group_low = group_min_for_chunk(k, mins, mins_groups, group, row0, &j0, inf1);
            let reads = k.compare(group_low, bound_val, CmpOp::Le);
            let kept = st.clone();
            k.if_any(reads, |k| scan_chunk(k, j0.clone(), st), kept)
        } else {
            scan_chunk(k, j0, st)
        }
    });
    if !cols_aligned {
        carried = k.loop_vec(scan_rem.clone(), carried, |k, t, st| {
            let col = scan_col0.clone() + scan_full.clone() * CHUNK + t;
            let at = k.at(view_scalar, row0.clone(), col.clone());
            let v = k.load(at);
            let idx = k.splat::<F32>(Shape::new(1, 1), base.clone() + col);
            offer_scalar(k, v, idx, st)
        });
    }
    carried
}

/// Write one finalized `(score, index)` pair to `(out_sv, out_iv)` at `(row0, slot)`.
#[allow(clippy::too_many_arguments)]
fn store_slot<'k>(
    k: &mut Kernel<'k>,
    out_sv: Gmem<'k, F32, Out>,
    out_iv: Gmem<'k, I32, Out>,
    row0: &Sc<'k>,
    slot: Sc<'k>,
    score: Regs<'k, F32>,
    idx_f32: Regs<'k, F32>,
    shares: usize,
    last: &Sc<'k>,
    metric: crate::ops::Metric,
) {
    let [stored_s] = match shares {
        1 => k.select_if(last.clone().eq(0), |_| [score], |k| [finished(k, score, metric)]),
        _ => [score],
    };
    let stored_i = k.cast::<F32, I32>(idx_f32);
    let sv_at = k.at(out_sv, row0.clone(), slot.clone());
    k.store(sv_at, stored_s);
    let iv_at = k.at(out_iv, row0.clone(), slot);
    k.store(iv_at, stored_i);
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

/// Typed view over the flat `Vec<Regs<F32>>` loop-carry used by `top <= 32`
/// register-resident selection: `[scores[0..blocks], indices[0..blocks], tau, tau_i, worst_col]`.
struct RegStateView<'a, 'k> {
    blocks: usize,
    raw: &'a [Regs<'k, F32>],
}

impl<'a, 'k> RegStateView<'a, 'k> {
    fn of(blocks: usize, raw: &'a [Regs<'k, F32>]) -> Self {
        Self { blocks, raw }
    }
    fn scores(&self) -> &[Regs<'k, F32>] {
        &self.raw[..self.blocks]
    }
    fn indices(&self) -> &[Regs<'k, F32>] {
        &self.raw[self.blocks..2 * self.blocks]
    }
    fn thresh(&self) -> [Regs<'k, F32>; 2] {
        [self.raw[2 * self.blocks], self.raw[2 * self.blocks + 1]]
    }
    fn worst_col(&self) -> Regs<'k, F32> {
        self.raw[2 * self.blocks + 2]
    }
    fn pack(ss: &[Regs<'k, F32>], ii: &[Regs<'k, F32>], w: [Regs<'k, F32>; 3]) -> Vec<Regs<'k, F32>> {
        ss.iter().chain(ii).copied().chain(w).collect()
    }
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
    let filtered = groups.map(|g| (k.input::<F32>("mins", n * g), k.input::<F32>("bound", n * top)));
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
    let out_sv = k.view(score_out, out_base.clone(), [top, 1], one, [None, None]);
    let out_iv = k.view(index_out, out_base, [top, 1], one, [None, None]);

    // Path 1: pure vectorized 16-wide min + argmin scan for unfiltered `k = 1`.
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
        let [low, best_idx] = k.argmin_lane(*best_s, *best_i);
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
        store_slot(k, out_sv, out_iv, &row0, Sc::from(0), low, best_idx, shares, &last, metric);
        return;
    }

    let live_k = k_live.clone().unwrap_or_else(|| Sc::from(top));
    let last_slot = live_k.clone() - 1;
    let inf1 = k.fill::<F32>(one, Const::Float(f64::INFINITY));
    let bounded = filtered.map(|(mins, bound_in)| {
        let bv = k.view(bound_in, 0, [top, 1], one, [None, None]);
        let bv_at = k.at(bv, row0.clone(), last_slot.clone());
        (mins, k.load(bv_at))
    });
    let bound_val = bounded.map(|(_, b)| b);
    let mins_groups = groups.unwrap_or(0);
    let group = filter.unwrap_or(CHUNK);

    // Path 2: register-resident SIMD unsorted top-k for `top <= 32`.
    if top <= 32 {
        let blocks = top.div_ceil(CHUNK);
        let inf16 = k.fill::<F32>(chunk_shape, Const::Float(f64::INFINITY));
        let neg1_16 = k.fill::<F32>(chunk_shape, Const::Float(-1.0));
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
        let all_active = k_live.is_none() && top.is_multiple_of(CHUNK);

        let seed_direct =
            first && filter.is_none() && k_live.is_none() && shares == 1 && cols >= top && top.is_multiple_of(CHUNK);
        let (scan_col0, scan_full, scan_rem) = if seed_direct {
            let left = cols - top;
            (Sc::from(top), Sc::from(left / CHUNK), Sc::from(left % CHUNK))
        } else {
            (col0, full, rem)
        };
        let (list_s0, list_i0): (Vec<Regs<'k, F32>>, Vec<Regs<'k, F32>>) = if seed_direct {
            let base_splat = k.splat::<F32>(chunk_shape, base.clone());
            col_f32
                .iter()
                .enumerate()
                .map(|(b, &col_b)| {
                    let at = k.at(view_chunk, row0.clone(), b * CHUNK);
                    let s = k.load(at);
                    let finite = k.compare(s, inf16, CmpOp::Lt);
                    let idx = k.binary(col_b, base_splat, BinaryOp::Add);
                    (k.where_(finite, s, inf16), k.where_(finite, idx, neg1_16))
                })
                .unzip()
        } else if first {
            (vec![inf16; blocks], vec![neg1_16; blocks])
        } else {
            let (sin, iin) = lists.expect("the lists to carry");
            let sv = k.view(sin, 0, [top, 1], chunk_shape, [None, bound(top, CHUNK)]);
            let iv = k.view(iin, 0, [top, 1], chunk_shape, [None, bound(top, CHUNK)]);
            active
                .iter()
                .enumerate()
                .map(|(b, &act_b)| {
                    let sv_at = k.at(sv, row0.clone(), b * CHUNK);
                    let s = k.load(sv_at);
                    let iv_at = k.at(iv, row0.clone(), b * CHUNK);
                    let raw_i = k.load(iv_at);
                    let i = k.cast::<I32, F32>(raw_i);
                    (k.where_(act_b, s, inf16), k.where_(act_b, i, neg1_16))
                })
                .unzip()
        };

        let replace_worst = |k: &mut Kernel<'k>, v: Regs<'k, F32>, idx: Regs<'k, F32>, raw: &[Regs<'k, F32>]| {
            let st = RegStateView::of(blocks, raw);
            let worst_col = st.worst_col();
            let v16 = k.splat_reg(v, chunk_shape);
            let i16 = k.splat_reg(idx, chunk_shape);
            let (next_s, next_i): (Vec<_>, Vec<_>) = (0..blocks)
                .map(|b| {
                    let at_w = k.compare(col_f32[b], worst_col, CmpOp::Eq);
                    (k.where_(at_w, v16, st.scores()[b]), k.where_(at_w, i16, st.indices()[b]))
                })
                .unzip();
            let next_w = extremum_across_blocks(k, &next_s, &next_i, &col_f32, &active, all_active, ReduceOp::Max);
            RegStateView::pack(&next_s, &next_i, next_w)
        };

        let offer_scalar = |k: &mut Kernel<'k>, v: Regs<'k, F32>, idx: Regs<'k, F32>, raw: Vec<Regs<'k, F32>>| {
            let thresh = RegStateView::of(blocks, &raw).thresh();
            let take = beats(k, [v, idx], thresh, first, bound_val);
            let kept = raw.clone();
            k.if_any(take, |k| replace_worst(k, v, idx, &raw), kept)
        };

        let scan_chunk = |k: &mut Kernel<'k>, j0: Sc<'k>, raw: Vec<Regs<'k, F32>>| {
            let thresh = RegStateView::of(blocks, &raw).thresh();
            let at = k.at(view_chunk, row0.clone(), j0.clone());
            let s = k.load(at);
            let low = k.reduce(s, Axis::Row, ReduceOp::Min);
            let first_idx = k.splat::<F32>(one, base.clone() + j0);
            let near = beats(k, [low, first_idx], thresh, first, bound_val);
            let kept = raw.clone();
            k.if_any(
                near,
                |k| {
                    let extract_one =
                        |k: &mut Kernel<'k>, cur_s: Regs<'k, F32>, cur_low: Regs<'k, F32>, raw: Vec<Regs<'k, F32>>| {
                            let at_low = k.compare(cur_s, cur_low, CmpOp::Eq);
                            let masked = k.where_(at_low, col_f32[0], inf16);
                            let c_min = k.reduce(masked, Axis::Row, ReduceOp::Min);
                            let idx = k.binary(c_min, first_idx, BinaryOp::Add);
                            let next_st = if first {
                                replace_worst(k, cur_low, idx, &raw)
                            } else {
                                offer_scalar(k, cur_low, idx, raw)
                            };
                            let taken = k.compare(col_f32[0], c_min, CmpOp::Eq);
                            let next_s = k.where_(taken, inf16, cur_s);
                            let next_low = k.reduce(next_s, Axis::Row, ReduceOp::Min);
                            (next_s, next_low, next_st)
                        };
                    let (s1, low2, st1) = extract_one(k, s, low, raw);
                    let more = beats(k, [low2, first_idx], RegStateView::of(blocks, &st1).thresh(), first, bound_val);
                    let kept1 = st1.clone();
                    k.if_any(
                        more,
                        |k| {
                            let mut init_m = st1;
                            init_m.extend([s1, low2]);
                            let out_m = k.loop_vec(CHUNK - 1, init_m, |k, _, state| {
                                let n_st = state.len() - 2;
                                let (st_cur, cur_s, low_c) = (&state[..n_st], state[n_st], state[n_st + 1]);
                                let go = beats(
                                    k,
                                    [low_c, first_idx],
                                    RegStateView::of(blocks, st_cur).thresh(),
                                    first,
                                    bound_val,
                                );
                                let kept_m = state.clone();
                                k.if_any(
                                    go,
                                    |k| {
                                        let (ns, nl, mut nst) = extract_one(k, cur_s, low_c, st_cur.to_vec());
                                        nst.extend([ns, nl]);
                                        nst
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

        let init_w = extremum_across_blocks(k, &list_s0, &list_i0, &col_f32, &active, all_active, ReduceOp::Max);
        let carried = drive_chunked_scan(
            k,
            &row0,
            &base,
            &scan_col0,
            &scan_full,
            &scan_rem,
            cols.is_multiple_of(CHUNK),
            view_scalar,
            bounded,
            mins_groups,
            group,
            inf1,
            RegStateView::pack(&list_s0, &list_i0, init_w),
            scan_chunk,
            offer_scalar,
        );

        let _ = k.loop_vec(live_k.clone(), carried[..2 * blocks].to_vec(), |k, p, st| {
            let (ss, ii) = st.split_at(blocks);
            let [min_s, min_i, min_col] =
                extremum_across_blocks(k, ss, ii, &col_f32, &active, all_active, ReduceOp::Min);
            store_slot(k, out_sv, out_iv, &row0, p, min_s, min_i, shares, &last, metric);
            let (next_s, next_i): (Vec<_>, Vec<_>) = (0..blocks)
                .map(|b| {
                    let taken = k.compare(col_f32[b], min_col, CmpOp::Eq);
                    (k.where_(taken, inf16, ss[b]), k.where_(taken, neg1_16, ii[b]))
                })
                .unzip();
            next_s.into_iter().chain(next_i).collect()
        });
        if k_live.is_some() {
            pad_live_k_tail(k, out_sv, out_iv, &row0, top, &live_k, inf1);
        }
        return;
    }

    // Path 3: `Smem`-resident sorted insertion-pass top-k for `top > 32`.
    let list_s = k.smem::<F32>("list_s", top);
    let list_i = k.smem::<F32>("list_i", top);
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
                let i_f32 = k.cast::<I32, F32>(raw_i);
                write_s(k, p.clone(), s);
                write_i(k, p, i_f32);
                vec![]
            });
        }

        let offer_scalar = |k: &mut Kernel<'k>, v: Regs<'k, F32>, idx: Regs<'k, F32>, st: Vec<Regs<'k, F32>>| {
            let (tau, tau_i) = (st[0], st[1]);
            let take = beats(k, [v, idx], [tau, tau_i], false, bound_val);
            k.if_any(
                take,
                |k| {
                    let _ = k.loop_vec(live_k.clone(), vec![v, idx], |k, p, carried| {
                        let (cur_s, cur_i) = (carried[0], carried[1]);
                        let (slot_s, slot_i) = (read_s(k, p.clone()), read_i(k, p.clone()));
                        let ahead = before(k, [cur_s, cur_i], [slot_s, slot_i]);
                        let (new_s, new_i) = (k.where_(ahead, cur_s, slot_s), k.where_(ahead, cur_i, slot_i));
                        write_s(k, p.clone(), new_s);
                        write_i(k, p, new_i);
                        vec![k.where_(ahead, slot_s, cur_s), k.where_(ahead, slot_i, cur_i)]
                    });
                    vec![read_s(k, last_slot.clone()), read_i(k, last_slot.clone())]
                },
                st,
            )
        };

        let scan_chunk = |k: &mut Kernel<'k>, j0: Sc<'k>, carried: Vec<Regs<'k, F32>>| {
            let (tau, tau_i) = (carried[0], carried[1]);
            let at = k.at(view_chunk, row0.clone(), j0.clone());
            let s = k.load(at);
            let low = k.reduce(s, Axis::Row, ReduceOp::Min);
            let first_idx = k.splat::<F32>(one, base.clone() + j0.clone());
            let near = beats(k, [low, first_idx], [tau, tau_i], false, bound_val);
            k.if_any(
                near,
                |k| {
                    k.loop_vec(CHUNK, vec![tau, tau_i], |k, c, st| {
                        let col = j0.clone() + c;
                        let at = k.at(view_scalar, row0.clone(), col.clone());
                        let v = k.load(at);
                        let idx = k.splat::<F32>(one, base.clone() + col);
                        offer_scalar(k, v, idx, st)
                    })
                },
                carried,
            )
        };

        let init = vec![read_s(k, last_slot.clone()), read_i(k, last_slot.clone())];
        let _ = drive_chunked_scan(
            k,
            &row0,
            &base,
            &col0,
            &full,
            &rem,
            cols.is_multiple_of(CHUNK),
            view_scalar,
            bounded,
            mins_groups,
            group,
            inf1,
            init,
            scan_chunk,
            offer_scalar,
        );

        let _ = k.loop_vec::<F32>(live_k.clone(), vec![], |k, p, _| {
            let (s, raw_i) = (read_s(k, p.clone()), read_i(k, p.clone()));
            store_slot(k, out_sv, out_iv, &row0, p, s, raw_i, shares, &last, metric);
            vec![]
        });
        if k_live.is_some() {
            pad_live_k_tail(k, out_sv, out_iv, &row0, top, &live_k, inf1);
        }
    });
}
