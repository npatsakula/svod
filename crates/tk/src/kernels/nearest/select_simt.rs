//! SIMT multi-warp top-k selection from a score matrix (`nearest_select`).

use super::bitonic::{ListRuns, finished, insert, queued_into};
use super::{LANES, SelectSpec, select_runs, share_stride};
use crate::build::*;
use crate::ir::*;
use crate::kernels::{bound, launched};

pub(super) fn select_body<'k>(k: &mut Kernel<'k>, spec: &SelectSpec) {
    let SelectSpec { n, cols, k: top, metric, first, cfg, ref live, wide, filter, shares } = *spec;
    assert!(cfg.fits(top), "{cfg:?} lists {top}");
    let (rows, depth, runs) = (cfg.warps as usize, cfg.queue, select_runs(top));
    // A step reads `wide` scores a lane, as many as its queue takes at once.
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
    // The rows and slots of the capacity, as `nearest`'s live views.
    let (rb, kb) = (bound(n, rows), bound(top, LANES));
    k.grid([launched(&rows_live, n, rows), Sc::from(shares), Sc::from(1)]);
    k.warps(cfg.warps);
    let row0 = k.block(0) * rows;
    // The share's first step and how many it takes.
    let per = steps.div_ceil(shares);
    let (step0, count) = match shares {
        1 => (Sc::from(0), Sc::from(steps)),
        _ => {
            let step0 = k.block(1) * per;
            (step0.clone(), (Sc::from(steps) - step0).min(per))
        }
    };
    let out_base = if shares > 1 { k.block(1) * (share_stride(n) * top) } else { Sc::from(0) };
    let lane = Shape::new(rows, LANES);
    let empty = |k: &mut Kernel<'k>| [Const::Float(f64::INFINITY), Const::Float(-1.0)].map(|e| k.fill::<F32>(lane, e));
    let list_runs = ListRuns { top, lane, row0: row0.clone(), bounds: [rb.clone(), kb.clone()] };
    let held = top.div_ceil(LANES);
    // The list's `top`-th score (the live length's where it varies: each
    // run's slot of it, if any, the most of them).
    let kth = |k: &mut Kernel<'k>, list: &[[Regs<'k, F32>; 2]]| {
        let col = k.coord(lane, Axis::Col);
        let Some(live) = &k_live else {
            let at = k.fill::<I32>(lane, Const::Int(((top - 1) % LANES) as i64));
            let here = k.compare(col, at, CmpOp::Eq);
            let none = k.fill::<F32>(lane, Const::Float(f64::NEG_INFINITY));
            let v = k.where_(here, list[(top - 1) / LANES][0], none);
            return k.reduce(v, Axis::Row, ReduceOp::Max);
        };
        let none = k.fill::<F32>(lane, Const::Float(f64::NEG_INFINITY));
        let mut kth = None;
        for (t, run) in list.iter().take(held).enumerate() {
            let at = k.splat::<I32>(lane, live.clone() - (t * LANES + 1));
            let here = k.compare(col, at, CmpOp::Eq);
            let v = k.where_(here, run[0], none);
            let v = k.reduce(v, Axis::Row, ReduceOp::Max);
            kth = Some(kth.map_or(v, |kth| k.binary(kth, v, BinaryOp::Max)));
        }
        kth.expect("a run")
    };
    let loaded = |k: &mut Kernel<'k>| {
        (0..runs)
            .flat_map(|t| {
                list_runs
                    .loaded(k, lists.expect("the lists to carry"), Sc::from(0), t, &k_live)
                    .unwrap_or_else(|| empty(k))
            })
            .collect::<Vec<_>>()
    };
    let list = if first { (0..runs).flat_map(|_| empty(k)).collect() } else { loaded(k) };
    let list: Vec<[Regs<'k, F32>; 2]> = list.chunks(2).map(|p| [p[0], p[1]]).collect();
    let tau = kth(k, &list);
    let queue: Vec<[Regs<'k, F32>; 2]> = (0..depth).map(|_| empty(k)).collect();

    // The queues merged into the list ([`queued_into`]), the list's `top`-th
    // back, and the queues empty again.
    let merge = |k: &mut Kernel<'k>, list: Vec<[Regs<'k, F32>; 2]>, queue: Vec<[Regs<'k, F32>; 2]>| {
        let list = queued_into(k, list, queue);
        let tau = kth(k, &list);
        let queue = (0..depth).map(|_| empty(k));
        list.into_iter().chain(queue).flatten().chain([tau]).collect::<Vec<_>>()
    };
    let split = |v: Vec<Regs<'k, F32>>| {
        let pairs: Vec<[Regs<'k, F32>; 2]> = v[..v.len() - 1].chunks(2).map(|p| [p[0], p[1]]).collect();
        let (list, queue) = pairs.split_at(runs);
        (list.to_vec(), queue.to_vec(), v[v.len() - 1])
    };
    let init: Vec<Regs<'k, F32>> = list.iter().chain(&queue).flatten().copied().chain([tau]).collect();
    // A step past the share's last merges what is still queued.
    let wide_lane = Shape::new(rows, width);
    let view = k.view(scores, 0, [cols, 1], wide_lane, [rb.clone(), bound(cols, width)]);
    // Filtered, each row's bound, and a step's groups' least.
    let column = Shape::new(rows, 1);
    let bounded = filtered.map(|(mins, bound_in)| {
        let v = k.view(bound_in, 0, [top, 1], column, [rb.clone(), None]);
        let slot = k_live.clone().map_or(Sc::from(top - 1), |live| live - 1);
        let v = k.at(v, row0.clone(), slot);
        (mins, k.load(v))
    });
    let group = filter.unwrap_or(LANES);
    let (spanned, groups) = ((width / group).max(1), groups.unwrap_or(0));
    // A row's least of the groups a step spans, one column of them at a time
    // (each its row's own), past the last group none.
    let least = |k: &mut Kernel<'k>, mins: ParamRef<'k, F32, In>, step: Sc<'k>| {
        let at = if group <= width { step * (width / group) } else { step / (group / width) };
        let v = k.view(mins, 0, [groups, 1], column, [rb.clone(), Some(Sc::from(groups))]);
        let lows: Vec<Regs<'k, F32>> = (0..spanned)
            .map(|g| {
                let v = k.at(v, row0.clone(), at.clone() + g);
                k.load(v)
            })
            .collect();
        lows.iter().skip(1).fold(lows[0], |low, &v| k.binary(low, v, BinaryOp::Min))
    };
    // A step's scores, `+∞` past `cols`.
    let scored = |k: &mut Kernel<'k>, step: Sc<'k>| {
        let at = k.at(view, row0.clone(), step.clone() * width);
        let s = k.load(at);
        if cols.is_multiple_of(width) {
            return s;
        }
        // The last step's columns past `cols` read zero.
        let col = k.coord(wide_lane, Axis::Col);
        let left = k.splat::<I32>(wide_lane, Sc::from(cols) - step * width);
        let inside = k.compare(col, left, CmpOp::Lt);
        let past = k.fill::<F32>(wide_lane, Const::Float(f64::INFINITY));
        k.where_(inside, s, past)
    };
    let carried = k.loop_vec(count.clone() + 1, init, |k, local, carried| {
        let step = step0.clone() + local.clone();
        let (list, queue, tau) = split(carried.clone());
        let none = k.fill::<F32>(wide_lane, Const::Float(f64::INFINITY));
        let [s] = k.select_if(
            local.clone().lt(count.clone()),
            |k| {
                if let Some((mins, bound)) = bounded {
                    // A row reads a step where its least is at most its bound,
                    // read by the warps of some row reading, `+∞` in the others.
                    let low = least(k, mins, step.clone());
                    let low = {
                        let zero = k.zeros::<F32>(wide_lane);
                        k.binary(low, zero, BinaryOp::Add)
                    };
                    let reads = k.compare(low, bound, CmpOp::Le);
                    return k.where_any(reads, |k| [scored(k, step.clone())], [none]);
                }
                [scored(k, step.clone())]
            },
            |_| [none],
        );
        // The step's scores a lane holds, one tile each, and their indices.
        let dealt: Vec<Regs<'k, F32>> = (0..wide).map(|j| k.deal(s, LANES, j)).collect();
        let indices: Vec<Regs<'k, F32>> = (0..wide)
            .map(|j| {
                let col = k.deal_col(s, LANES, j);
                let col = k.cast::<I32, F32>(col);
                let origin = k.splat::<F32>(lane, step.clone() * width + base.clone());
                k.binary(col, origin, BinaryOp::Add)
            })
            .collect();
        let none = k.fill::<F32>(lane, Const::Float(f64::INFINITY));
        let end = {
            let at = k.splat::<I32>(lane, local);
            let past = k.splat::<I32>(lane, count.clone());
            k.compare(at, past, CmpOp::Eq)
        };
        // Below the row's `k`-th, and filtered, at most its bound.
        let lower = |k: &mut Kernel<'k>, v: Regs<'k, F32>, tau: Regs<'k, F32>| {
            let lower = k.compare(v, tau, CmpOp::Lt);
            let Some((_, bound)) = bounded else { return lower };
            let within = k.compare(v, bound, CmpOp::Le);
            k.binary(lower, within, BinaryOp::And)
        };
        let least = dealt.iter().skip(1).fold(dealt[0], |a, &v| k.binary(a, v, BinaryOp::Min));
        let taking = lower(k, least, tau);
        let queued = k.compare(queue[0][0], none, CmpOp::Lt);
        let pending = k.binary(end, queued, BinaryOp::And);
        let busy = k.binary(taking, pending, BinaryOp::Or);
        k.if_any(
            busy,
            |k| {
                // A lane taking a score without room for the step's merges
                // the queues first; so does the step past the last.
                let crowded = k.compare(queue[depth - wide][0], none, CmpOp::Lt);
                let crowded = k.binary(crowded, taking, BinaryOp::And);
                let crowded = k.binary(crowded, pending, BinaryOp::Or);
                let kept: Vec<Regs<'k, F32>> = list.iter().chain(&queue).flatten().copied().chain([tau]).collect();
                let carried = k.if_any(crowded, |k| merge(k, list.clone(), queue.clone()), kept);
                let (list, queue, tau) = split(carried);
                let mut slots: Vec<Regs<'k, F32>> =
                    queue.iter().map(|q| q[0]).chain(queue.iter().map(|q| q[1])).collect();
                for (&v, &index) in dealt.iter().zip(&indices) {
                    let taken = lower(k, v, tau);
                    let v = k.where_(taken, v, none);
                    slots = insert(k, &slots, v, index);
                }
                let queue = (0..depth).map(|j| [slots[j], slots[depth + j]]);
                list.into_iter().chain(queue).flatten().chain([tau]).collect()
            },
            carried,
        )
    });
    let (list, ..) = split(carried);
    for (t, [s, i]) in list.into_iter().take(held).enumerate() {
        // A share's lists stay in the units the merge compares.
        let [s] = match shares {
            1 => k.select_if(last.clone().eq(0), |_| [s], |k| [finished(k, s, metric)]),
            _ => [s],
        };
        let sv = list_runs.run(k, score_out, out_base.clone(), t);
        let iv = list_runs.run(k, index_out, out_base.clone(), t);
        k.store(sv, s);
        let i = k.cast::<F32, I32>(i);
        k.store(iv, i);
    }
}
