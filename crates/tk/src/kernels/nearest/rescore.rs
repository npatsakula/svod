//! Exact f32 rescoring kernel (`nearest_rescore` and `nearest_rescore_for`).

use super::{Floors, Live, Metric};
use crate::build::*;
use crate::ir::*;

/// Search bound: the candidates [`nearest_rescore`] scores per block, a
/// warp's share of them rows of its tile — one pick the lattice does not
/// search.
const RESCORE_PAIRS: usize = 64;
/// The depth a [`nearest_rescore`] trip reads of each pair's rows on SIMT
/// targets: 64 f32, two 128-byte lines a row.
const RESCORE_DEPTH: usize = 64;
/// The depth a single-lane [`nearest_rescore`] trip reads: 32 f32 (128 B = one
/// cache line, `>= 32` regs so `try_cpu_load_regs` emits vector loads).
const RESCORE_CPU_DEPTH: usize = 32;
/// Search bound: the warps of a [`nearest_rescore`] block — one pick the
/// lattice does not search.
pub(crate) const RESCORE_WARPS: u32 = 4;

/// Each row's candidates scored again from rows of any precision ([`nearest_rescore`]).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct RescoreSpec {
    pub n: usize,
    pub m: usize,
    pub d: usize,
    /// Candidates a row holds.
    pub cols: usize,
    pub metric: Metric,
    pub floors: Floors,
    /// The rows a launch binds, where they vary (`n` their bound).
    pub live: Live,
}

/// Every candidate `index [n, cols]` (i32, −1 for none) of the rows of `x
/// [n, d]` scored against its row of `c [m, d]` in f32 as the graph scores
/// a pair: `|x|² + |c|² − 2·x·c` ([`Metric::SquaredL2`]; less `|x|²`,
/// shifted; its root clamped at zero, [`Metric::L2`]) or `−x·c`, each sum
/// over the depth in f32, above the floors (`row_floor [n]`, `col_floor
/// [m]`, the L2 family's clamped at zero and squared), `+∞` for none:
/// `scores [n, cols]`. Parameters `x`, `c`, `index`, the floors present,
/// then `scores`. A block scores [`RESCORE_PAIRS`] consecutive pairs, each
/// a row of a tile whose columns stream its two rows a line at a time, both
/// rows gathered (every pair of a row reads its query row again, from the
/// cache).
pub fn nearest_rescore(spec: &RescoreSpec) -> Program {
    nearest_rescore_for(spec, RESCORE_WARPS)
}

/// [`nearest_rescore`] with an explicit warp count (e.g. `1` on single-lane
/// targets, [`RESCORE_WARPS`] on multi-warp GPUs).
pub fn nearest_rescore_for(spec: &RescoreSpec, warps: u32) -> Program {
    Kernel::record("nearest_rescore", |k| rescore_body(k, spec, warps))
}

fn rescore_body<'k>(k: &mut Kernel<'k>, spec: &RescoreSpec, warps: u32) {
    let RescoreSpec { n, m, d, cols, metric, floors, ref live } = *spec;
    let (pairs, depth) = if warps == 1 { (1, RESCORE_CPU_DEPTH) } else { (RESCORE_PAIRS, RESCORE_DEPTH) };
    let held = live.held(n);
    let x = k.input::<F32>("x", held * d);
    let c = k.input::<F32>("c", m * d);
    let index = k.input::<I32>("index", held * cols);
    let row_floor = floors.row.then(|| k.input::<F32>("row_floor", held));
    let col_floor = floors.col.then(|| k.input::<F32>("col_floor", m));
    let scores = k.output::<F32>("scores", held * cols);
    // The pairs a launch scores: every candidate of its rows.
    let total = live.rows(k, n).map_or(Sc::from(n * cols), |rows| rows * cols);
    k.grid([((total.clone() + (pairs - 1)) / pairs).max(1), Sc::from(1), Sc::from(1)]);
    k.warps(warps);

    let emit_body = |k: &mut Kernel<'k>| {
        let p0 = k.block(0) * pairs;
        // Clamp to `>= 0` so even a dynamic `total == 0` never computes `-1`.
        let pair = (p0.clone() + k.row()).min((total.clone() - 1).max(0));
        let candidate = k.load_scalar(index, pair.clone());
        let valid = Sc::from(-1).lt(candidate.clone());
        let shape = Shape::new(pairs, depth);
        let zero = k.zeros::<F32>(shape);
        let need_cc = metric.col_norms();
        let need_xx = metric.row_norms();
        let mut init = vec![zero];
        if need_cc {
            init.push(zero);
        }
        if need_xx {
            init.push(zero);
        }
        let accum = |k: &mut Kernel<'k>, g: Regs<'k, F32>, q: Regs<'k, F32>, accs: &[Regs<'k, F32>]| {
            let mut next = Vec::with_capacity(accs.len());
            next.push(k.mul_add(g, q, accs[0]));
            let mut idx = 1;
            if need_cc {
                next.push(k.mul_add(g, g, accs[idx]));
                idx += 1;
            }
            if need_xx {
                next.push(k.mul_add(q, q, accs[idx]));
            }
            next
        };
        let c_row_off = candidate.clone().max(0) * d;
        let x_row_off = pair.clone() / cols * d;
        let full_steps = d / depth;
        // Split the `d` loop into an unbounded vectorized main loop plus an
        // optional ragged tail so non-`depth`-aligned `d` does not scalarize
        // the entire depth reduction.
        let mut accs = if full_steps > 0 {
            let c_full = k.gather(c, 0, c_row_off.clone(), Some(valid.clone()), shape, None);
            let x_full = k.gather(x, 0, x_row_off.clone(), None, shape, None);
            k.loop_vec(full_steps, init, |k, step, accs| {
                let at = step * depth;
                let cv = k.at(c_full, 0, at.clone());
                let g = k.load(cv);
                let xv = k.at(x_full, 0, at);
                let q = k.load(xv);
                accum(k, g, q, &accs)
            })
        } else {
            init
        };
        if !d.is_multiple_of(depth) {
            let tail_at = full_steps * depth;
            let c_tail = k.gather(c, 0, c_row_off, Some(valid), shape, Some(Sc::from(d)));
            let x_tail = k.gather(x, 0, x_row_off, None, shape, Some(Sc::from(d)));
            let cv = k.at(c_tail, 0, tail_at);
            let g = k.load(cv);
            let xv = k.at(x_tail, 0, tail_at);
            let q = k.load(xv);
            accs = accum(k, g, q, &accs);
        }

        let xc = k.reduce(accs[0], Axis::Row, ReduceOp::Sum);
        let column = Shape::new(pairs, 1);
        let mut s = match metric {
            Metric::NegDot => k.unary(xc, UnaryOp::Neg),
            Metric::ShiftedL2 => {
                let cc = k.reduce(accs[1], Axis::Row, ReduceOp::Sum);
                let two = k.fill::<F32>(column, Const::Float(2.0));
                let dot2 = k.binary(xc, two, BinaryOp::Mul);
                k.binary(cc, dot2, BinaryOp::Sub)
            }
            Metric::SquaredL2 | Metric::L2 => {
                let cc = k.reduce(accs[1], Axis::Row, ReduceOp::Sum);
                let xx = k.reduce(accs[2], Axis::Row, ReduceOp::Sum);
                let two = k.fill::<F32>(column, Const::Float(2.0));
                let dot2 = k.binary(xc, two, BinaryOp::Mul);
                let s = k.binary(cc, dot2, BinaryOp::Sub);
                k.binary(s, xx, BinaryOp::Add)
            }
        };
        let floor = |k: &mut Kernel<'k>, f: Regs<'k, F32>| match metric {
            Metric::L2 => {
                let zero = k.zeros::<F32>(column);
                let f = k.binary(f, zero, BinaryOp::Max);
                k.binary(f, f, BinaryOp::Mul)
            }
            _ => f,
        };
        if let Some(p) = col_floor {
            let v = k.gather(p, 0, candidate.max(0), None, column, None);
            let f = k.load(v);
            let f = floor(k, f);
            s = k.binary(s, f, BinaryOp::Max);
        }
        if let Some(p) = row_floor {
            let v = k.gather(p, 0, pair / cols, None, column, None);
            let f = k.load(v);
            let f = floor(k, f);
            s = k.binary(s, f, BinaryOp::Max);
        }
        if metric == Metric::L2 {
            let zero = k.zeros::<F32>(column);
            s = k.binary(s, zero, BinaryOp::Max);
            s = k.unary(s, UnaryOp::Sqrt);
        }
        // The pairs' candidates as stored: −1 scores `+∞`.
        let rows = Some(total.clone());
        let v = k.view(index, 0, [1, 1], column, [rows.clone(), None]);
        let v = k.at(v, p0.clone(), 0);
        let at = k.load(v);
        let none = k.fill::<I32>(column, Const::Int(-1));
        let some = k.compare(none, at, CmpOp::Lt);
        let inf = k.fill::<F32>(column, Const::Float(f64::INFINITY));
        let s = k.where_(some, s, inf);
        let out = k.view(scores, 0, [1, 1], column, [rows, None]);
        let out = k.at(out, p0, 0);
        k.store(out, s);
    };

    // Guard loads and stores when `live.rows` can bind to 0 (`total == 0`).
    if live.rows.is_some() || n * cols == 0 {
        k.if_(Sc::from(0).lt(total.clone()), emit_body, |_| {});
    } else {
        emit_body(k);
    }
}
