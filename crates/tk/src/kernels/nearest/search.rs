//! Main matrix-core nearest-neighbour search kernel (`nearest`).

use super::bitonic::{Seq, element, empty_seq, finished, flat, merged, pairs, pushed, queued_into};
use super::{
    LaneQueue, MAX_CANDIDATES, MINS_RUN, NearestCfg, NearestSpec, floor_in_units, half_f32, score_from_dot,
    share_stride,
};
use crate::build::*;
use crate::ir::*;
use crate::kernels::gemm::mainloop;
use crate::kernels::{Admitted, bound, launched};

/// For every row `i` of `x`, the least score over the candidates `c` (over
/// `j` with `row_group[i] ≠ col_group[j]` under groups) and the smallest
/// candidate index scoring it: the row's minimum, then the least column
/// where a score equals it. A row with no admissible candidate scores `+∞`
/// at index −1. Parameters in order, each where the spec takes it: `x`, `c`,
/// over 8-bit rows `x_scale [n]` and `c_scale [m]` (f32), then (`c_sq`,
/// `x_sq` the squared norms in f32, the floors f32, the groups i32), then
/// `score [n]` f32 and `index [n]` i32. Split (`cfg.splits > 1`), grid y
/// takes an even share of the candidate tiles and the outputs are
/// `score_part` and `index_part`, [`share_stride`] apart: each share's
/// least in the units the scores are compared in and its first index, which
/// [`super::nearest_merge`] folds; the blocks in flight walk the query blocks
/// over every share in [`NearestCfg::order`], as the GEMM's tiles, so they
/// read the same query and candidate lines.
///
/// With `k > 1` a row keeps its `k` least scores (`score [n, k]`, `index
/// [n, k]`, row-major), ascending, an equal score at the smaller index, the
/// slots past its admissible candidates `+∞` at −1: a sorted list carried
/// in registers as `[bq, w]` pairs ([`LaneQueue`]: their columns spread
/// over the lanes holding the same rows,
/// [`crate::layouts::TileLayout::spread_row`]), in front of which each lane
/// queues the scores of its own columns below its row's `k`-th. A trip some
/// row of the warp has a score below its `k`-th in ([`Kernel::if_any`])
/// deals its scores out `w` a row at a time ([`TileOp::Deal`], a renaming
/// of registers), a deal some row has one below the `k`-th in pushing them
/// onto the lanes' queues; a deal some lane's full queue would take another
/// of stops the pass, the warp sorts every queue (a bitonic network,
/// [`TileOp::Flip`] across the lanes) and merges them into its rows' lists,
/// takes the new `k`-th, and deals again from there. Split, share `s` leaves
/// row `i`'s list at `(s·`[`share_stride`]` + i)·k`, in the units the
/// scores are compared in, for [`super::nearest_merge`].
///
/// [Queued](super::Way::Queued), the register list is a queue of the scores
/// below the row's `k`-th, and the list proper is the outputs' (`+∞` at −1
/// to start; split, its share's): once some row's could not take another
/// lanes' queue whole the warp merges every row's into it, run by run of the
/// queue's length (the lower half of a bitonic merge of the run and the
/// carried queue stored, the upper half carried on), and takes the new
/// `k`-th.
/// As a [score matrix](super::Way::Matrix) the outputs are `scores [n, m]`, each pair's
/// score in the units compared, and [filtered](super::SelectCfg::filter) `mins
/// [n, ⌈m / bkv⌉]`, each row's least of every trip's candidates.
///
/// Over 8-bit integer rows (`T` = [`I8`]) each product is the i32 dot of the
/// rows as held times `x_scale [n]` and `c_scale [m]` (f32), each row's
/// value a unit of its integers: the dot of the rows they stand for, which
/// the norms (of those rows, given as ever) and floors then score.
///
/// The L2 family's scores are compared halved (`c_sq/2 − x·c`, plus `x_sq/2`,
/// against halved floors; [`super::Metric::L2`] against its floors clamped at zero
/// and squared, its square root taken once per row), which orders them as
/// the metric's own.
pub fn nearest<T: MmaIn>(spec: &Admitted<NearestSpec>) -> Program {
    assert_eq!(T::DTYPE, spec.dtype, "a nearest kernel runs over its spec's element type");
    Kernel::record("nearest", |k| nearest_body::<T>(k, spec))
}

fn nearest_body<'k, T: MmaIn>(k: &mut Kernel<'k>, spec: &Admitted<NearestSpec>) {
    let NearestSpec { n, m, d, metric, floors, groups, k: top, ref live, .. } = **spec;
    let cfg = spec.cfg();
    let NearestCfg { bq, bkv, splits, .. } = cfg;
    let tiles = m.div_ceil(bkv);
    assert!(m <= MAX_CANDIDATES, "{m} candidates pass the f32 index's {MAX_CANDIDATES}");
    assert!(top >= 1, "a row keeps a score at least");
    assert!((1..=tiles).contains(&splits), "{splits} splits of {tiles} candidate tiles");
    // A fill zeroes the 16-byte chunks past an overhanging chunk's depth.
    let chunk = 16 / T::DTYPE.bytes();
    assert!(cfg.bk.is_none() || d.is_multiple_of(chunk), "a streamed depth {d} of whole 16-byte chunks");
    assert!(live.k.is_none() || top > 1, "a live list of more than one score");
    assert!(live.rows.is_none() || live.from() == 0 || cfg.select().is_some(), "a panel of a score matrix");
    let (held_rows, from) = (live.held(n), live.from());
    let x = k.input::<T>("x", held_rows * d);
    let c = k.input::<T>("c", m * d);
    let scales = (T::DTYPE.bytes() == 1).then(|| (k.input::<F32>("x_scale", held_rows), k.input::<F32>("c_scale", m)));
    let c_sq = metric.col_norms().then(|| k.input::<F32>("c_sq", m));
    let x_sq = metric.row_norms().then(|| k.input::<F32>("x_sq", held_rows));
    let row_floor = floors.row.then(|| k.input::<F32>("row_floor", held_rows));
    let col_floor = floors.col.then(|| k.input::<F32>("col_floor", m));
    let grouped = groups.then(|| (k.input::<I32>("row_group", held_rows), k.input::<I32>("col_group", m)));
    let split = splits > 1;
    let matrix = cfg.select().is_some();
    let (score, index) = if split { ("score_part", "index_part") } else { ("score", "index") };
    let parts = top * if split { splits * share_stride(n) } else { n };
    // A score matrix is written once; a list is held in its outputs and read back.
    let score_matrix = matrix.then(|| k.output::<F32>("scores", n * m));
    let lists = (!matrix).then(|| (k.inout::<F32>(score, parts), k.inout::<I32>(index, parts)));
    let mins = cfg.select().is_some_and(|s| s.filter).then(|| k.output::<F32>("mins", n * tiles));
    let rows_live = live.rows(k, n);
    let k_live = live.k(k);
    // The rows a block's views hold: those of the capacity even where the
    // rows are live, the blocks past the live ones never launched and the
    // live rows' last block reading and writing rows past them that the
    // buffers hold, which an output's shape leaves out.
    let rb = bound(n, bq);
    let blocks = launched(&rows_live, n, bq);
    k.grid([blocks.clone(), Sc::from(splits), Sc::from(1)]);
    k.warps(cfg.warps());
    let c_s = cfg.bk.is_none().then(|| k.ring::<T>("c_s", bkv * d, cfg.schedule));

    // The query block, and split, the first candidate tile of its share and
    // how many it takes.
    let (q_block, share) = match split {
        true => {
            let (q_block, part) = cfg.order().tile(k, blocks.clone(), splits);
            let first = part.clone() * tiles / splits;
            let count = (part.clone() + 1) * tiles / splits - first.clone();
            (q_block, Some((part, first, count)))
        }
        false => (k.block(0), None),
    };
    let first = share.as_ref().map(|(_, first, _)| first.clone());
    let count = share.as_ref().map_or(Sc::from(tiles), |(_, _, count)| count.clone());
    let tile_start = |step: Sc<'k>| match &first {
        Some(first) => (first.clone() + step) * bkv,
        None => step * bkv,
    };
    let q_off = q_block * bq;
    let shape = Shape::new(bq, bkv);
    let rows = Shape::new(bq, 1);
    // The block's rows of an `[n]` parameter (of the one at `base` of
    // several), `rows` of them, and a trip's columns of an `[m]` one.
    fn row_view<'k, E: Elem, A: Access>(
        k: &mut Kernel<'k>,
        p: ParamRef<'k, E, A>,
        base: Sc<'k>,
        rows: Option<Sc<'k>>,
        bq: usize,
        q_off: Sc<'k>,
    ) -> Gmem<'k, E, A> {
        let v = k.view(p, base, [1, 1], Shape::new(bq, 1), [rows, None]);
        k.at(v, q_off, 0)
    }
    fn col_view<'k, E: Elem, A: Access>(
        k: &mut Kernel<'k>,
        p: ParamRef<'k, E, A>,
        m: usize,
        bkv: usize,
        start: Sc<'k>,
    ) -> Gmem<'k, E, A> {
        let v = k.view(p, 0, [0, 1], Shape::new(1, bkv), [None, bound(m, bkv)]);
        k.at(v, 0, start)
    }
    let depth = cfg.bk.unwrap_or(d);
    let x_view = k.view(x, from * d, [d, 1], Shape::new(bq, depth), [rb.clone(), bound(d, depth)]);
    let x_view = k.at(x_view, q_off.clone(), 0);
    let q_r = cfg.bk.is_none().then(|| k.load(x_view));
    let x_sq = x_sq.map(|p| {
        let v = row_view(k, p, Sc::from(from), rb.clone(), bq, q_off.clone());
        let x_sq = k.load(v);
        half_f32(k, x_sq)
    });
    let x_scale = scales.map(|(p, _)| {
        let v = row_view(k, p, Sc::from(from), rb.clone(), bq, q_off.clone());
        k.load(v)
    });
    let row_floor = row_floor.map(|p| {
        let v = row_view(k, p, Sc::from(from), rb.clone(), bq, q_off.clone());
        let f = k.load(v);
        floor_in_units(k, f, metric)
    });
    let row_group = grouped.map(|(p, _)| {
        let v = row_view(k, p, Sc::from(from), rb.clone(), bq, q_off.clone());
        k.load(v)
    });
    let c_view = k.view(c, 0, [d, 1], Shape::new(bkv, depth), [bound(m, bkv), bound(d, depth)]);
    let inf = |k: &mut Kernel<'k>| k.fill::<F32>(shape, Const::Float(f64::INFINITY));
    // The scores of the candidate tile at `start` from its products `dot`.
    let scores = |k: &mut Kernel<'k>, dot: Regs<'k, F32>, start: Sc<'k>| {
        let dot = match (x_scale, scales) {
            (Some(x_scale), Some((_, c_scale))) => {
                let v = col_view(k, c_scale, m, bkv, start.clone());
                let c_scale = k.load(v);
                let dot = k.binary(dot, x_scale, BinaryOp::Mul);
                k.binary(dot, c_scale, BinaryOp::Mul)
            }
            _ => dot,
        };
        let c_sq_half = c_sq.map(|p| {
            let v = col_view(k, p, m, bkv, start.clone());
            let c_sq = k.load(v);
            half_f32(k, c_sq)
        });
        let col_floor_v = col_floor.map(|p| {
            let v = col_view(k, p, m, bkv, start.clone());
            let f = k.load(v);
            floor_in_units(k, f, metric)
        });
        let same_group = match (row_group, grouped) {
            (Some(row_group), Some((_, col_group))) => {
                let v = col_view(k, col_group, m, bkv, start.clone());
                let col_group = k.load(v);
                // Against a full-shape zero: the predicate takes the tile's shape.
                let zero = k.zeros::<I32>(shape);
                let row_group = k.binary(row_group, zero, BinaryOp::Add);
                Some(k.compare(row_group, col_group, CmpOp::Eq))
            }
            _ => None,
        };
        let mut s = score_from_dot(k, dot, metric, floors, c_sq_half, x_sq, col_floor_v, row_floor, same_group);
        // The last trip's columns past `m` read the clamped last row.
        if !m.is_multiple_of(bkv) {
            let partial = Sc::from(m).lt(start.clone() + bkv);
            [s] = k.select_if(
                partial,
                |k| {
                    let col = k.coord(shape, Axis::Col);
                    let left = k.splat::<I32>(shape, Sc::from(m) - start.clone());
                    let inside = k.compare(col, left, CmpOp::Lt);
                    let past = inf(k);
                    [k.where_(inside, s, past)]
                },
                |_| [s],
            );
        }
        s
    };
    // The candidate tile at `start`'s products `dot` folded into the row's
    // carried least score and its first index.
    let fold = |k: &mut Kernel<'k>, dot: Regs<'k, F32>, start: Sc<'k>, best: Regs<'k, F32>, index: Regs<'k, F32>| {
        let s = scores(k, dot, start.clone());
        let low = k.reduce(s, Axis::Row, ReduceOp::Min);
        let first = |k: &mut Kernel<'k>| {
            // The columns in f32 (exact below 2^24, as the carried index):
            // a float minimum folds its negations into the lane moves an
            // integer one pays for.
            let at_low = k.compare(s, low, CmpOp::Eq);
            let col = k.coord(shape, Axis::Col);
            let col = k.cast::<I32, F32>(col);
            let none = inf(k);
            let cols = k.where_(at_low, col, none);
            let first = k.reduce(cols, Axis::Row, ReduceOp::Min);
            let start = k.splat::<F32>(rows, start);
            [k.binary(first, start, BinaryOp::Add)]
        };
        // Strictly lower: an earlier trip's equal score keeps its smaller
        // index. A row's least falls ever more rarely as the trips pass, so
        // resident the warps none of whose rows a trip lowers skip finding
        // where it is. Streamed, a tile folds once per depth pipeline, and
        // the branch costs the registers and the overlap of the next tile's
        // fill it would save (enough to spill a streamed tile).
        match cfg.bk {
            None => {
                let lower = k.compare(low, best, CmpOp::Lt);
                let [index] = k.where_any(lower, first, [index]);
                [k.where_(lower, low, best), index]
            }
            Some(_) => {
                let [first] = first(k);
                let lower = k.compare(low, best, CmpOp::Lt);
                [k.where_(lower, low, best), k.where_(lower, first, index)]
            }
        }
    };

    // A row's list (`k > 1`): `[score, index]` pairs of `[bq, w]` tiles,
    // its sequence's element `t·w + c` at column `c` of pair `t`, ascending,
    // `+∞` at −1 past the candidates it holds (see [`Seq<'k>`]); in front of it
    // a queue of `depth` pairs, column `c` of each a queue a lane holds of
    // the scores it is dealt below the row's `k`-th, unsorted.
    let LaneQueue { width: w, depth: slots, .. } = cfg.lane_queue();
    let (w, slots) = (w.get(), slots.get());
    let lane = Shape::new(bq, w);
    // The slots the register list holds: the list's (its bound's where it
    // is live) in a power of two of whole pairs; queued, the queue's.
    let held = cfg.list_slots(top);
    let pairs_held = held / w;
    // The list's runs of `held` slots in the outputs (queued), and the
    // slots a row's list holds there: its bound's even where it is live,
    // the slots past the live ones its last run reads masked, those it
    // writes left out of an output's shape.
    let kb = bound(top, held);
    // A row's list in the outputs: row-major, split, in the share's own
    // `[stride, k]` region.
    let list_base = share.as_ref().map_or(Sc::from(0), |(part, ..)| part.clone() * (share_stride(n) * top));
    let pair_view = |k: &mut Kernel<'k>, c: Sc<'k>, t: usize| {
        let v = k.view(lists.expect("the lists").0, list_base.clone(), [top, 1], lane, [rb.clone(), kb.clone()]);
        k.at(v, q_off.clone(), c * held + t * w)
    };
    let index_view = |k: &mut Kernel<'k>, c: Sc<'k>, t: usize| {
        let v = k.view(lists.expect("the lists").1, list_base.clone(), [top, 1], lane, [rb.clone(), kb.clone()]);
        k.at(v, q_off.clone(), c * held + t * w)
    };
    let runs = top.div_ceil(held);
    let tail = top - (runs - 1) * held;
    let (run_count, last_run, live_tail) = match &k_live {
        None => (Sc::from(runs), Sc::from(runs - 1), None),
        Some(live) => {
            let runs = (live.clone() + (held - 1)) / held;
            (runs.clone(), runs.clone() - 1, Some(live.clone() - (runs - 1) * held))
        }
    };
    // The last run's slots, the live list's where it varies.
    let tail_len = || live_tail.clone().unwrap_or(Sc::from(tail));
    // The register list's `k`-th slot (the live length's where it varies).
    let kth_slot = k_live.clone().map_or(Sc::from(top - 1), |live| live - 1);

    // The queue (sorted ascending) merged into the rest of the list held
    // in the outputs (in the units the scores are compared in; `last`: the
    // metric's own, the list complete): run by run of `held` slots, each the
    // lower half of merging it with the queue's carry, which the upper half
    // goes on as. Returns the list's `k`-th score and index (the vote's),
    // unless `last`.
    let flush = |k: &mut Kernel<'k>, queue: Seq<'k>, last: bool| {
        let unset = [f64::INFINITY, -1.0].map(|e| k.fill::<F32>(rows, Const::Float(e)));
        let init = flat(&queue).chain(if last { vec![] } else { unset.to_vec() }).collect();
        let out = k.loop_vec(run_count.clone(), init, |k, c, carried| {
            let mut run: Seq<'k> = (0..pairs_held)
                .map(|t| {
                    let v = pair_view(k, c.clone(), t);
                    let v = k.load(v);
                    let i = index_view(k, c.clone(), t);
                    let i = k.load(i);
                    [v, k.cast::<I32, F32>(i)]
                })
                .collect();
            let ends = c.clone().eq(last_run.clone());
            if tail < held || live_tail.is_some() {
                let masked = k.select_if_vec(
                    ends.clone(),
                    |k| {
                        let col = k.coord(lane, Axis::Col);
                        let empty = empty_seq(k, lane, 1)[0];
                        let mut out = vec![];
                        for (t, pair) in run.iter().enumerate() {
                            let width = k.splat::<I32>(lane, tail_len() - t * w);
                            let inside = k.compare(col, width, CmpOp::Lt);
                            out.extend([0, 1].map(|j| k.where_(inside, pair[j], empty[j])));
                        }
                        out
                    },
                    |_| flat(&run).collect(),
                );
                run = pairs(&masked);
            }
            let (lo, hi) = merged(k, &run, &pairs(&carried[..2 * pairs_held]));
            for (t, [s, i]) in lo.iter().enumerate() {
                // A share's list stays in the units the merge compares.
                let stored = if last && !split { finished(k, *s, metric) } else { *s };
                let v = pair_view(k, c.clone(), t);
                k.store(v, stored);
                let i = k.cast::<F32, I32>(*i);
                let v = index_view(k, c.clone(), t);
                k.store(v, i);
            }
            if last {
                return flat(&hi).collect();
            }
            let kth = k.select_if(
                ends,
                |k| element(k, &lo, tail_len() - 1),
                |_| [carried[2 * pairs_held], carried[2 * pairs_held + 1]],
            );
            flat(&hi).chain(kth).collect()
        });
        (!last).then(|| [out[2 * pairs_held], out[2 * pairs_held + 1]])
    };

    // The carried state of a list: the register list, the lanes' queue,
    // and the vote's `k`-th score and index (queued: the outputs' list's).
    let state = |v: &[Regs<'k, F32>]| {
        let (list, rest) = v.split_at(2 * pairs_held);
        let (queue, kth) = rest.split_at(2 * slots);
        (pairs(list), pairs(queue), [kth[0], kth[1]])
    };
    let packed = |list: &Seq<'k>, queue: &Seq<'k>, kth: [Regs<'k, F32>; 2]| -> Vec<Regs<'k, F32>> {
        flat(list).chain(flat(queue)).chain(kth).collect()
    };
    // The lanes' queue merged into the register list, the vote's `k`-th
    // taken from it; queued, into the queue held in registers, which a
    // warp merges into the outputs once some row's could not take another
    // lanes' queue whole.
    let merge = |k: &mut Kernel<'k>, carried: &[Regs<'k, F32>]| -> Vec<Regs<'k, F32>> {
        let (list, queue, kth) = state(carried);
        let list = queued_into(k, list, queue);
        let fresh = empty_seq(k, lane, slots);
        if cfg.queue().is_none() {
            let kth = element(k, &list, kth_slot.clone());
            return packed(&list, &fresh, kth);
        }
        let room = held - (slots * w).min(held);
        let filled = element(k, &list, Sc::from(room))[1];
        let unset = k.fill::<F32>(rows, Const::Float(-1.0));
        let full = k.compare(unset, filled, CmpOp::Lt);
        let kept = packed(&list, &fresh, kth);
        k.if_any(
            full,
            |k| {
                let kth = flush(k, list.clone(), false).expect("a vote");
                packed(&empty_seq(k, lane, pairs_held), &fresh, kth)
            },
            kept,
        )
    };
    // A trip's scores are dealt out a pair of `[bq, w]` tiles at a time.
    let deals = bkv / w;
    let width = 2 * pairs_held + 2 * slots + 2;
    // A round of the trip's scores `s` not yet offered (`rest`, one tile a
    // deal, those offered `+∞`), after the carried list, queues and `k`-th
    // in `st`: each lane takes the least of its own (the smallest column
    // among equal ones) where it is at most the row's `k`-th, pushed onto its
    // queue if it orders before the `k`-th, and marks it offered. Some lane
    // whose queue is full taking one, the warp merges the queues first.
    // Returns the state with the rest and, last, each lane's least of it.
    let round = |k: &mut Kernel<'k>, st: &[Regs<'k, F32>], s: Regs<'k, F32>, start: &Sc<'k>| -> Vec<Regs<'k, F32>> {
        let (rest, low) = (&st[width..width + deals], st[width + deals]);
        let kth = st[width - 2];
        let taking = k.compare(low, kth, CmpOp::Le);
        let unset = k.fill::<F32>(lane, Const::Float(-1.0));
        let full = k.compare(unset, st[2 * pairs_held + 2 * slots - 1], CmpOp::Lt);
        let blocked = k.binary(taking, full, BinaryOp::And);
        let st = k.if_any(blocked, |k| merge(k, &st[..width]), st[..width].to_vec());
        let (list, queue, [kth, kth_i]) = state(&st);
        let cols: Vec<Regs<'k, F32>> = (0..deals)
            .map(|j| {
                let col = k.deal_col(s, w, j);
                k.cast::<I32, F32>(col)
            })
            .collect();
        let none = k.fill::<F32>(lane, Const::Float(f64::INFINITY));
        // The least's column: the smallest of those scoring it.
        let at = rest.iter().zip(&cols).fold(none, |at, (&v, &col)| {
            let here = k.compare(v, low, CmpOp::Eq);
            let col = k.where_(here, col, none);
            k.binary(at, col, BinaryOp::Min)
        });
        let origin = k.splat::<F32>(lane, start.clone());
        let index = k.binary(at, origin, BinaryOp::Add);
        // Below the `k`-th, or tying it at a smaller index.
        let lower = k.compare(low, kth, CmpOp::Lt);
        let tie = k.compare(low, kth, CmpOp::Eq);
        let earlier = k.compare(index, kth_i, CmpOp::Lt);
        let tie = k.binary(tie, earlier, BinaryOp::And);
        let ins = k.binary(lower, tie, BinaryOp::Or);
        let queue = pushed(k, &queue, ins, [low, index]);
        let rest: Vec<Regs<'k, F32>> = rest
            .iter()
            .zip(&cols)
            .map(|(&v, &col)| {
                let taken = k.compare(col, at, CmpOp::Eq);
                k.where_(taken, none, v)
            })
            .collect();
        let low = rest.iter().skip(1).fold(rest[0], |low, &v| k.binary(low, v, BinaryOp::Min));
        packed(&list, &queue, [kth, kth_i]).into_iter().chain(rest).chain([low]).collect()
    };
    // Whether some lane has a score it is still to offer, at most its row's
    // `k`-th, in the state a round leaves.
    let pending = |k: &mut Kernel<'k>, st: &[Regs<'k, F32>]| k.compare(st[width + deals], st[width - 2], CmpOp::Le);
    // The tile's scores offered to the row's carried list: where some row of
    // the warp has a score at most its `k`-th, round after round each lane
    // offers the least of its own not yet offered, until none is left at most
    // its row's `k`-th; a round pushes one a lane at most, so `deals` rounds
    // offer them all.
    let fold_list = |k: &mut Kernel<'k>, dot: Regs<'k, F32>, start: Sc<'k>, carried: Vec<Regs<'k, F32>>| {
        let s = scores(k, dot, start.clone());
        let low = k.reduce(s, Axis::Row, ReduceOp::Min);
        let kth = carried[width - 2];
        let near = k.compare(low, kth, CmpOp::Le);
        k.if_any(
            near,
            |k| {
                let rest: Vec<Regs<'k, F32>> = (0..deals).map(|j| k.deal(s, w, j)).collect();
                let low = rest.iter().skip(1).fold(rest[0], |low, &v| k.binary(low, v, BinaryOp::Min));
                let st: Vec<Regs<'k, F32>> = carried.iter().copied().chain(rest).chain([low]).collect();
                let st = round(k, &st, s, &start);
                let more = pending(k, &st);
                let st = k.if_any(
                    more,
                    |k| {
                        k.loop_vec(deals - 1, st.clone(), |k, _, st| {
                            let more = pending(k, &st);
                            k.if_any(more, |k| round(k, &st, s, &start), st.clone())
                        })
                    },
                    st.clone(),
                );
                st[..width].to_vec()
            },
            carried.clone(),
        )
    };

    // A trip's deals, from the first not yet taken: none past one a lane's
    // full queue cannot take, the queues merged after it, then again from
    // it; each pass deals at least `slots` past a merge.
    let passes = deals.div_ceil(slots) + 1;
    // [Passes](LaneQueue::passes): the tile's scores offered to the row's
    // carried list: while some row of the warp has a score below its
    // `k`-th, each deal's below it pushed
    // onto its lane's queue (equal scores taken too, the vote's slot's index
    // deciding which order before it). A pass stops at a deal some lane's
    // full queue would take another of, merges, and the next starts there.
    let fold_passes = |k: &mut Kernel<'k>, dot: Regs<'k, F32>, start: Sc<'k>, carried: Vec<Regs<'k, F32>>| {
        let s = scores(k, dot, start.clone());
        let low = k.reduce(s, Axis::Row, ReduceOp::Min);
        let kth = carried[carried.len() - 2];
        let near = k.compare(low, kth, CmpOp::Le);
        // The trip's deals from where `from` says (a row's first deal to take,
        // `deals` for none) up to one some lane's full queue would take
        // another of, the state's queue pushed onto: the state with the deal
        // a pass stopped at (else `deals`) and whether it stopped. A first
        // pass takes the rows with a score below their `k`-th whole.
        let (at_from, at_stop) = (2 * pairs_held + 2 * slots + 2, 2 * pairs_held + 2 * slots + 3);
        let pass = |k: &mut Kernel<'k>, carried: &[Regs<'k, F32>], from: Option<Regs<'k, F32>>| -> Vec<Regs<'k, F32>> {
            let (list, queue, [kth, kth_i]) = state(carried);
            let origin = k.splat::<F32>(lane, start.clone());
            let (half, end) = (k.fill::<F32>(rows, Const::Float(0.5)), k.fill::<F32>(rows, Const::Float(deals as f64)));
            // A deal changes the queue alone, where the pass stopped and that it did.
            let (q_from, q_stop) = (2 * slots, 2 * slots + 1);
            let mut q: Vec<Regs<'k, F32>> = flat(&queue).chain([end, k.zeros::<F32>(rows)]).collect();
            for j in 0..deals {
                let queue = pairs(&q[..q_from]);
                let v = k.deal(s, w, j);
                let at = k.fill::<F32>(rows, Const::Float(j as f64));
                let running = k.compare(q[q_stop], half, CmpOp::Lt);
                let go = match from {
                    Some(from) => {
                        let due = k.compare(from, at, CmpOp::Le);
                        k.binary(due, running, BinaryOp::And)
                    }
                    None if j == 0 => near,
                    None => k.binary(near, running, BinaryOp::And),
                };
                let below = k.compare(v, kth, CmpOp::Le);
                let hit = k.binary(below, go, BinaryOp::And);
                q = k.if_any(
                    hit,
                    |k| {
                        let col = k.deal_col(s, w, j);
                        let col = k.cast::<I32, F32>(col);
                        let index = k.binary(col, origin, BinaryOp::Add);
                        // Below the `k`-th, or tying it at a smaller index.
                        let lower = k.compare(v, kth, CmpOp::Lt);
                        let earlier = k.compare(index, kth_i, CmpOp::Lt);
                        let first = k.binary(lower, earlier, BinaryOp::Or);
                        let ins = k.binary(first, hit, BinaryOp::And);
                        let unset = k.fill::<F32>(lane, Const::Float(-1.0));
                        let full = k.compare(unset, queue[slots - 1][1], CmpOp::Lt);
                        let blocked = k.binary(ins, full, BinaryOp::And);
                        let mut stopped = q.clone();
                        stopped[q_from] = at;
                        stopped[q_stop] = k.fill::<F32>(rows, Const::Float(1.0));
                        let queue = pushed(k, &queue, ins, [v, index]);
                        let taken = flat(&queue).chain([q[q_from], q[q_stop]]).collect();
                        k.if_any(blocked, |_| stopped, taken)
                    },
                    q.clone(),
                );
            }
            packed(&list, &pairs(&q[..q_from]), [kth, kth_i]).into_iter().chain([q[q_from], q[q_stop]]).collect()
        };
        // The queues merged once a pass stopped, then the deals again from
        // where it did.
        let merged_from = |k: &mut Kernel<'k>, st: Vec<Regs<'k, F32>>| -> Vec<Regs<'k, F32>> {
            let half = k.fill::<F32>(rows, Const::Float(0.5));
            let halted = k.compare(half, st[at_stop], CmpOp::Lt);
            k.if_any(
                halted,
                |k| merge(k, &st[..at_from]).into_iter().chain([st[at_from], st[at_stop]]).collect(),
                st.clone(),
            )
        };
        k.if_any(
            near,
            |k| {
                let first = pass(k, &carried, None);
                let half = k.fill::<F32>(rows, Const::Float(0.5));
                let halted = k.compare(half, first[at_stop], CmpOp::Lt);
                let out = k.if_any(
                    halted,
                    |k| {
                        let st = merged_from(k, first.clone());
                        k.loop_vec(passes - 1, st, |k, _, st| {
                            let end = k.fill::<F32>(rows, Const::Float(deals as f64));
                            let pending = k.compare(st[at_from], end, CmpOp::Lt);
                            k.if_any(
                                pending,
                                |k| {
                                    let next = pass(k, &st[..at_from], Some(st[at_from]));
                                    merged_from(k, next)
                                },
                                st.clone(),
                            )
                        })
                    },
                    first.clone(),
                );
                out[..at_from].to_vec()
            },
            carried.clone(),
        )
    };

    let mut init = vec![];
    if !matrix && top == 1 {
        init = vec![k.fill::<F32>(rows, Const::Float(f64::INFINITY)), k.fill::<F32>(rows, Const::Float(-1.0))];
    }
    if top > 1 && !matrix {
        let list = empty_seq(k, lane, pairs_held);
        let queue = empty_seq(k, lane, slots);
        let kth = [f64::INFINITY, -1.0].map(|e| k.fill::<F32>(rows, Const::Float(e)));
        init = packed(&list, &queue, kth);
    }
    // A filtered score matrix's trips' leasts, a run of [`MINS_RUN`] held to
    // be stored at once.
    let run = Shape::new(bq, MINS_RUN);
    if mins.is_some() {
        init = vec![k.fill::<F32>(run, Const::Float(f64::INFINITY))];
    }
    // Queued, the block's lists start empty in the outputs, held as the
    // queue is: a lane reads back the slots it writes.
    if cfg.queue().is_some() {
        let [score0, index0] = empty_seq(k, lane, 1)[0];
        let index0 = k.cast::<F32, I32>(index0);
        k.loop_vec::<F32>(run_count.clone(), vec![], |k, c, _| {
            for t in 0..pairs_held {
                let v = pair_view(k, c.clone(), t);
                k.store(v, score0);
                let v = index_view(k, c.clone(), t);
                k.store(v, index0);
            }
            vec![]
        });
    }
    let trips = count.clone();
    // A score matrix's trip stores its scores and each row's least of them.
    let folded =
        |k: &mut Kernel<'k>, dot: Regs<'k, F32>, start: Sc<'k>, carried: Vec<Regs<'k, F32>>| match (matrix, top) {
            (true, _) => {
                let s = scores(k, dot, start.clone());
                let v = k.view(score_matrix.expect("a score matrix"), 0, [m, 1], shape, [rb.clone(), bound(m, bkv)]);
                let v = k.at(v, q_off.clone(), start.clone());
                k.store(v, s);
                let Some(mins) = mins else { return vec![] };
                // The trip's place in the share's runs: each run stored whole
                // once its last trip (or the share's) is in, past the share's
                // trips left out.
                let low = k.reduce(s, Axis::Row, ReduceOp::Min);
                let (from, count) = (first.clone().unwrap_or(Sc::from(0)), trips.clone());
                let trip = start / bkv - from.clone();
                let slot = trip.clone() % MINS_RUN;
                let col = k.coord(run, Axis::Col);
                let at = k.splat::<I32>(run, slot.clone());
                let here = k.compare(col, at, CmpOp::Eq);
                let held = k.where_(here, low, carried[0]);
                let full = slot.clone().eq(MINS_RUN - 1).or(trip.clone().eq(count.clone() - 1));
                k.if_(
                    full,
                    |k| {
                        let v = k.view(mins, 0, [tiles, 1], run, [rb.clone(), Some(from.clone() + count.clone())]);
                        let v = k.at(v, q_off.clone(), from.clone() + trip - slot);
                        k.store(v, held);
                    },
                    |_| {},
                );
                vec![held]
            }
            (false, 1) => fold(k, dot, start, carried[0], carried[1]).to_vec(),
            (false, _) if cfg.lane_queue().passes => fold_passes(k, dot, start, carried),
            (false, _) => fold_list(k, dot, start, carried),
        };
    let carried = match (q_r, c_s) {
        (Some(q_r), Some(c_s)) => k.pipeline_vec(
            count,
            c_s,
            init,
            |k, step, slot| {
                let c_g = k.at(c_view, tile_start(step), 0);
                let c_t = k.slot(c_s, &slot, Shape::new(bkv, d));
                k.stage(c_t, c_g, CopyMode::Async);
            },
            |k, step, slot, carried| {
                let start = tile_start(step);
                let c_t = k.slot(c_s, &slot, Shape::new(bkv, d));
                let zero = k.zeros::<T::Acc>(shape);
                let dot = k.mma(zero, q_r, false, c_t, true);
                let dot = T::widened(k, dot);
                folded(k, dot, start, carried)
            },
        ),
        _ => k.loop_vec(count, init, |k, step, carried| {
            let start = tile_start(step);
            let c_g = k.at(c_view, start.clone(), 0);
            let x_chunk = |k: &mut Kernel<'k>, _: Sc<'k>, col: Sc<'k>| k.at(x_view, 0, col);
            let chunks = d.div_ceil(depth);
            let ([dot], _) = mainloop(k, Shape::new(bq, depth), &x_chunk, [c_g], chunks, cfg.schedule, depth, None, 1);
            let dot = T::widened(k, dot);
            folded(k, dot, start, carried)
        }),
    };
    if matrix {
        return;
    }
    if top == 1 {
        // A share's partial results, a row's least in the units the merge
        // compares (split), else in the metric's.
        let [best, index] = carried[..] else { unreachable!("a score and an index") };
        let (best, at) = match &share {
            Some((part, ..)) => (best, part.clone() * share_stride(n)),
            None => (finished(k, best, metric), Sc::from(0)),
        };
        let v = row_view(k, lists.expect("the lists").0, at.clone(), rb.clone(), bq, q_off.clone());
        k.store(v, best);
        let index = k.cast::<F32, I32>(index);
        let v = row_view(k, lists.expect("the lists").1, at, rb, bq, q_off);
        k.store(v, index);
        return;
    }
    // What the lanes still queue merged in.
    let (list, queue, _) = state(&carried);
    let list = queued_into(k, list, queue);
    if cfg.queue().is_some() {
        flush(k, list, true);
        return;
    }
    // A row's list at `j` of its `top`, in the metric's units; split, in
    // its share's region in the units the merge compares.
    for (t, [s, i]) in list.into_iter().take(top.div_ceil(w)).enumerate() {
        let s = if split { s } else { finished(k, s, metric) };
        let v =
            k.view(lists.expect("the lists").0, list_base.clone(), [top, 1], lane, [rb.clone(), Some(Sc::from(top))]);
        let v = k.at(v, q_off.clone(), t * w);
        k.store(v, s);
        let i = k.cast::<F32, I32>(i);
        let index = lists.expect("the lists").1;
        let v = k.view(index, list_base.clone(), [top, 1], lane, [rb.clone(), Some(Sc::from(top))]);
        let v = k.at(v, q_off.clone(), t * w);
        k.store(v, i);
    }
}
