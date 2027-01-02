//! Split-candidate merge kernels (`nearest_merge` and `nearest_merge_for`).

use super::bitonic::{ListRuns, Seq, before, empty_seq, finished, flat, network, pairs};
use super::{LANES, Live, MERGE_ROWS, Metric, select_runs, share_stride};
use crate::build::*;
use crate::ir::*;
use crate::kernels::{bound, launched};

/// The partial results of [`super::nearest`] split `splits` ways over `n` rows,
/// folded under `metric`.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct NearestMergeSpec {
    pub n: usize,
    pub splits: usize,
    pub metric: Metric,
    /// The scores a row's list holds (its bound where the list is live).
    pub k: usize,
    /// The rows and the list length a launch binds, where they vary: a
    /// share's slots past the live length are passed over.
    pub live: Live,
}

/// Search bound: the warps a merge block of lists folds over, a warp's rows
/// each — one pick the lattice does not search.
pub(crate) const LIST_WARPS: u32 = 4;

/// Parameters in order: `score_part` f32 and `index_part` i32, `splits`
/// shares [`share_stride`] apart as a split [`super::nearest`] leaves them, then
/// `score [n]` f32 and `index [n]` i32: each row's least over the shares, in
/// the metric's units, and the index of the first share scoring it (its
/// candidates come before the later shares'), so the smallest index; `+∞`
/// at −1 where no share has a candidate.
///
/// With `k > 1` the shares' lists, row `i` of share `s` at
/// `(s·`[`share_stride`]` + i)·k`, are merged into `score [n, k]` and
/// `index [n, k]` as [`super::nearest`] leaves them unsplit: ascending in `(score,
/// index)`, so an equal score at the smaller index, `+∞` at −1 past the
/// admissible candidates. A warp holds a row's running list in runs of
/// [`LANES`] slots, a register a lane each (as [`super::nearest_select`]), and
/// merges each share's list into it by the lower half of a bitonic merge:
/// the share's runs reversed against the list's, the earlier of each pair
/// kept, then the list's bitonic order.
pub fn nearest_merge(spec: &NearestMergeSpec) -> Program {
    nearest_merge_for(spec, LIST_WARPS)
}

/// [`nearest_merge`] with an explicit warp count for `k > 1` list merges
/// (e.g. `1` on single-lane targets, [`LIST_WARPS`] on multi-warp GPUs).
pub fn nearest_merge_for(spec: &NearestMergeSpec, warps: u32) -> Program {
    if spec.k > 1 {
        return merge_lists(spec, warps);
    }
    Kernel::record("nearest_merge", |k| merge_body(k, spec))
}

fn merge_body<'k>(k: &mut Kernel<'k>, spec: &NearestMergeSpec) {
    let NearestMergeSpec { n, splits, metric, ref live, .. } = *spec;
    let stride = share_stride(n);
    let score_part = k.input::<F32>("score_part", splits * stride);
    let index_part = k.input::<I32>("index_part", splits * stride);
    let score = k.output::<F32>("score", n);
    let index = k.output::<I32>("index", n);
    let live = live.rows(k, n);
    k.grid([launched(&live, n, MERGE_ROWS), Sc::from(1), Sc::from(1)]);
    k.warps(1);
    let row0 = k.block(0) * MERGE_ROWS;
    let shape = Shape::new(1, MERGE_ROWS);
    let n = bound(n, MERGE_ROWS);
    // The block's rows of the `[n]` parameter at `base`, `n` of them.
    fn rows<'k, E: Elem, A: Access>(
        k: &mut Kernel<'k>,
        p: ParamRef<'k, E, A>,
        n: &Option<Sc<'k>>,
        row0: Sc<'k>,
        base: Sc<'k>,
    ) -> Gmem<'k, E, A> {
        let v = k.view(p, base, [0, 1], Shape::new(1, MERGE_ROWS), [None, n.clone()]);
        k.at(v, 0, row0)
    }
    let best0 = k.fill::<F32>(shape, Const::Float(f64::INFINITY));
    let index0 = k.fill::<F32>(shape, Const::Float(-1.0));
    let [best, at] = k.loop_(splits, [best0, index0], |k, part, [best, at]| {
        let v = rows(k, score_part, &n, row0.clone(), part.clone() * stride);
        let s = k.load(v);
        let v = rows(k, index_part, &n, row0.clone(), part * stride);
        let i = k.load(v);
        // Exact in f32 below `MAX_CANDIDATES`, as the kernel's index.
        let i = k.cast::<I32, F32>(i);
        let lower = k.compare(s, *best, CmpOp::Lt);
        [k.where_(lower, s, *best).into(), k.where_(lower, i, *at).into()]
    });
    let best = finished(k, *best, metric);
    let v = rows(k, score, &n, row0.clone(), Sc::from(0));
    k.store(v, best);
    let at = k.cast::<F32, I32>(*at);
    let v = rows(k, index, &n, row0, Sc::from(0));
    k.store(v, at);
}

/// [`nearest_merge`] of `k > 1` scores a row.
fn merge_lists(spec: &NearestMergeSpec, warps: u32) -> Program {
    Kernel::record("nearest_merge", |k| merge_lists_body(k, spec, warps))
}

fn merge_lists_body<'k>(k: &mut Kernel<'k>, spec: &NearestMergeSpec, warps: u32) {
    let NearestMergeSpec { n, splits, metric, k: top, ref live } = *spec;
    let (rows, runs) = (warps as usize, select_runs(top));
    let stride = share_stride(n);
    let score_part = k.input::<F32>("score_part", splits * stride * top);
    let index_part = k.input::<I32>("index_part", splits * stride * top);
    let score = k.output::<F32>("score", n * top);
    let index = k.output::<I32>("index", n * top);
    let rows_live = live.rows(k, n);
    let k_live = live.k(k);
    // The rows and slots of the capacity, as `nearest`'s live views.
    let (rb, kb) = (bound(n, rows), bound(top, LANES));
    k.grid([launched(&rows_live, n, rows), Sc::from(1), Sc::from(1)]);
    k.warps(warps);
    let row0 = k.block(0) * rows;
    let lane = Shape::new(rows, LANES);
    let list_runs = ListRuns { top, lane, row0: row0.clone(), bounds: [rb.clone(), kb.clone()] };
    // Run `t` of share `s`'s lists, its slots past the list (the live
    // length) empty; `None` where none is.
    let loaded = |k: &mut Kernel<'k>, s: Sc<'k>, t: usize| {
        list_runs.loaded(k, (score_part, index_part), s * (stride * top), t, &k_live)
    };
    // The first share's lists as they are, every later one merged in.
    let first: Seq<'k> =
        (0..runs).map(|t| loaded(k, Sc::from(0), t).unwrap_or_else(|| empty_seq(k, lane, 1)[0])).collect();
    let list = k.loop_vec(splits - 1, flat(&first).collect(), |k, s, list| {
        let list = pairs(&list);
        let mut lo: Seq<'k> = (0..runs)
            .map(|t| {
                let Some(other) = loaded(k, s.clone() + 1, runs - 1 - t) else { return list[t] };
                let rev = other.map(|v| k.flip(v, Axis::Col, LANES as u32 - 1));
                let first = before(k, list[t], rev);
                [0, 1].map(|j| k.where_(first, list[t][j], rev[j]))
            })
            .collect();
        network(k, &mut lo, [runs * LANES]);
        flat(&lo).collect()
    });
    for (t, [s, i]) in pairs(&list).into_iter().take(top.div_ceil(LANES)).enumerate() {
        let s = finished(k, s, metric);
        let v = list_runs.run(k, score, Sc::from(0), t);
        k.store(v, s);
        let i = k.cast::<F32, I32>(i);
        let v = list_runs.run(k, index, Sc::from(0), t);
        k.store(v, i);
    }
}
