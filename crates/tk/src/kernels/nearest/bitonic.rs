//! Bitonic sorting/merging networks, register queue helpers, and list-run I/O
//! shared across `nearest`, `nearest_select`, and `nearest_merge`.

use crate::build::*;
use crate::ir::*;

use super::{LANES, Metric};

/// `[score, index]` pairs of `[rows, w]` tiles holding a sequence a row,
/// its element `t·w + c` at column `c` of pair `t`.
pub(super) type Seq<'k> = Vec<[Regs<'k, F32>; 2]>;

/// `len` pairs of `shape` holding nothing: `+∞` at −1.
pub(super) fn empty_seq<'k>(k: &mut Kernel<'k>, shape: Shape, len: usize) -> Seq<'k> {
    (0..len).map(|_| [f64::INFINITY, -1.0].map(|e| k.fill::<F32>(shape, Const::Float(e)))).collect()
}

/// A kernel's runs of [`LANES`] list slots: where they sit in a `[top, 1]`
/// parameter (the block's rows at `row0`, over `lane`, within `bounds`).
#[derive(Clone)]
pub(super) struct ListRuns<'k> {
    pub(super) top: usize,
    pub(super) lane: Shape,
    pub(super) row0: Sc<'k>,
    pub(super) bounds: [Option<Sc<'k>>; 2],
}

impl<'k> ListRuns<'k> {
    /// Run `t` of the list `p` holds from `base`: its view.
    pub(super) fn run<E: Elem, A: Access>(
        &self,
        k: &mut Kernel<'k>,
        p: ParamRef<'k, E, A>,
        base: Sc<'k>,
        t: usize,
    ) -> Gmem<'k, E, A> {
        let v = k.view(p, base, [self.top, 1], self.lane, self.bounds.clone());
        k.at(v, self.row0.clone(), t * LANES)
    }

    /// Run `t` of the lists `score` and `index` hold from `base`, loaded:
    /// the index cast to the score's type, its slots past `top` — or past
    /// the live length `k`'s, where it varies — empty; `None` where the run
    /// is past `top` itself.
    pub(super) fn loaded(
        &self,
        k: &mut Kernel<'k>,
        (score, index): (ParamRef<'k, F32, In>, ParamRef<'k, I32, In>),
        base: Sc<'k>,
        t: usize,
        k_live: &Option<Sc<'k>>,
    ) -> Option<[Regs<'k, F32>; 2]> {
        if t * LANES >= self.top {
            return None;
        }
        let s = self.run(k, score, base.clone(), t);
        let s = k.load(s);
        let i = self.run(k, index, base, t);
        let i = k.load(i);
        let mut pair = [s, k.cast::<I32, F32>(i)];
        if (t + 1) * LANES > self.top || k_live.is_some() {
            let col = k.coord(self.lane, Axis::Col);
            let width = match k_live {
                None => k.fill::<I32>(self.lane, Const::Int((self.top - t * LANES) as i64)),
                Some(live) => k.splat::<I32>(self.lane, live.clone() - t * LANES),
            };
            let inside = k.compare(col, width, CmpOp::Lt);
            let empty = [f64::INFINITY, -1.0].map(|e| k.fill::<F32>(self.lane, Const::Float(e)));
            pair = [0, 1].map(|j| k.where_(inside, pair[j], empty[j]));
        }
        Some(pair)
    }
}

/// A sequence's tiles in order.
pub(super) fn flat<'a, 'k>(seq: &'a [[Regs<'k, F32>; 2]]) -> impl Iterator<Item = Regs<'k, F32>> + 'a {
    seq.iter().flatten().copied()
}

/// [`flat`]'s tiles as pairs again.
pub(super) fn pairs<'k>(tiles: &[Regs<'k, F32>]) -> Seq<'k> {
    tiles.chunks(2).map(|p| [p[0], p[1]]).collect()
}

/// The value of `sc` where it is arithmetic over constants.
fn constant<'k>(sc: &Sc<'k>) -> Option<i64> {
    match &sc.0 {
        Term::Const(v) => Some(*v),
        Term::Bin(op, a, b) => {
            let (a, b) = (constant(a)?, constant(b)?);
            match op {
                BinOp::Add => Some(a + b),
                BinOp::Sub => Some(a - b),
                BinOp::Mul => Some(a * b),
                _ => None,
            }
        }
        Term::Id(..) => None,
    }
}

/// Element `p` of `seq`, its score and index as row vectors: a constant
/// `p`'s column of its pair, else the column of each pair `p` may be in.
pub(super) fn element<'k>(k: &mut Kernel<'k>, seq: &[[Regs<'k, F32>; 2]], p: Sc<'k>) -> [Regs<'k, F32>; 2] {
    let shape = k.shape(seq[0][0]);
    let w = shape.cols;
    let col = k.coord(shape, Axis::Col);
    let none = k.fill::<F32>(shape, Const::Float(f64::NEG_INFINITY));
    let most = |k: &mut Kernel<'k>, pair: [Regs<'k, F32>; 2], at: Regs<'k, I32>| {
        let here = k.compare(col, at, CmpOp::Eq);
        pair.map(|v| k.where_(here, v, none))
    };
    let held = match constant(&p) {
        Some(p) => {
            let at = k.fill::<I32>(shape, Const::Int(p % w as i64));
            most(k, seq[p as usize / w], at)
        }
        None => {
            let mut held: Option<[Regs<'k, F32>; 2]> = None;
            for (t, &pair) in seq.iter().enumerate() {
                let at = k.splat::<I32>(shape, p.clone() - t * w);
                let v = most(k, pair, at);
                held = Some(held.map_or(v, |h| [0, 1].map(|j| k.binary(h[j], v[j], BinaryOp::Max))));
            }
            held.expect("a pair")
        }
    };
    held.map(|v| k.reduce(v, Axis::Row, ReduceOp::Max))
}

/// `list` (a row's `k` least scores ascending, then their indices) with the
/// score `v` at index `i` offered: in before the first score above it, the
/// rest moved one slot on and the last dropped; past the last, unchanged.
/// An equal score keeps its slot ahead of `v`: every offer comes from a
/// later candidate than the list holds, or from its trip's scores in the
/// order of their indices.
pub(super) fn insert<'k>(
    k: &mut Kernel<'k>,
    list: &[Regs<'k, F32>],
    v: Regs<'k, F32>,
    i: Regs<'k, F32>,
) -> Vec<Regs<'k, F32>> {
    let (scores, indices) = list.split_at(list.len() / 2);
    let below: Vec<Regs<'k, Bool>> = scores.iter().map(|&s| k.compare(v, s, CmpOp::Lt)).collect();
    let slots = |k: &mut Kernel<'k>, held: &[Regs<'k, F32>], new: Regs<'k, F32>| {
        (0..held.len())
            .map(|p| {
                let here = k.where_(below[p], new, held[p]);
                if p == 0 { here } else { k.where_(below[p - 1], held[p - 1], here) }
            })
            .collect::<Vec<_>>()
    };
    let scores = slots(k, scores, v);
    scores.into_iter().chain(slots(k, indices, i)).collect()
}

/// Whether each element of `a` orders before `b`'s, both `[score, index]`:
/// a lower score, or an equal one at a smaller index.
pub(super) fn before<'k>(
    k: &mut Kernel<'k>,
    [a, ai]: [Regs<'k, F32>; 2],
    [b, bi]: [Regs<'k, F32>; 2],
) -> Regs<'k, Bool> {
    let lower = k.compare(a, b, CmpOp::Lt);
    let tie = k.compare(a, b, CmpOp::Eq);
    let first = k.compare(ai, bi, CmpOp::Lt);
    let tie = k.binary(tie, first, BinaryOp::And);
    k.binary(lower, tie, BinaryOp::Or)
}

/// Whether bit `d` (a power of two) of each element of `col` is set.
fn bit<'k>(k: &mut Kernel<'k>, col: Regs<'k, I32>, d: usize) -> Regs<'k, Bool> {
    let shape = k.shape(col);
    let [step, pair, one, two] = [d, 2 * d, 1, 2].map(|v| k.fill::<I32>(shape, Const::Int(v as i64)));
    let (high, wide) = (k.binary(col, step, BinaryOp::Div), k.binary(col, pair, BinaryOp::Div));
    let wide = k.binary(wide, two, BinaryOp::Mul);
    let bit = k.binary(high, wide, BinaryOp::Sub);
    k.compare(bit, one, CmpOp::Eq)
}

/// A bitonic network over `seq`, tiles of `[score, index]` holding element
/// `t·w + c` of a sequence at column `c` of tile `t` (`w` their columns, a
/// power of two, as many tiles): for each block size of `sizes`, every
/// element and its partner at each distance from half the block down
/// ordered, [`before`] first in a block whose index has that size's bit
/// clear, last in the others. Sizes doubling from 2 sort the sequence; the
/// whole length alone puts a bitonic sequence in order.
pub(super) fn network<'k>(k: &mut Kernel<'k>, seq: &mut [[Regs<'k, F32>; 2]], sizes: impl IntoIterator<Item = usize>) {
    let shape = k.shape(seq[0][0]);
    let w = shape.cols;
    assert!(w.is_power_of_two() && seq.len().is_power_of_two(), "a sequence of {} runs of {w}", seq.len());
    let col = k.coord(shape, Axis::Col);
    for size in sizes {
        let mut d = size / 2;
        while d > 0 {
            if d >= w {
                // Whole tiles apart: each pair ordered once.
                let apart = d / w;
                for t in (0..seq.len()).filter(|t| t & apart == 0) {
                    let (a, b) = (seq[t], seq[t | apart]);
                    let first = before(k, a, b);
                    let lo = [0, 1].map(|j| k.where_(first, a[j], b[j]));
                    let hi = [0, 1].map(|j| k.where_(first, b[j], a[j]));
                    let up = (t * w) & size == 0;
                    (seq[t], seq[t | apart]) = if up { (lo, hi) } else { (hi, lo) };
                }
            } else {
                for (t, x) in seq.iter_mut().enumerate() {
                    // Each tile's own: one predicate of a stage shared by
                    // many tiles may stay an alloca, which the AMD backend
                    // can promote to LDS.
                    let upper = bit(k, col, d);
                    // An element keeps the later of its pair where its bit
                    // `d` is set in an ascending block, clear in another.
                    let keep_last = match size >= w {
                        true if (t * w) & size == 0 => upper,
                        true => k.unary(upper, UnaryOp::Not),
                        false => {
                            let down = bit(k, col, size);
                            k.compare(upper, down, CmpOp::Ne)
                        }
                    };
                    let partner = x.map(|v| k.flip(v, Axis::Col, d as u32));
                    let ahead = before(k, partner, *x);
                    let take = k.compare(ahead, keep_last, CmpOp::Ne);
                    *x = [0, 1].map(|j| k.where_(take, partner[j], x[j]));
                }
            }
            d /= 2;
        }
    }
}

/// `queue` with `v` pushed onto its front where `ins`, each pair there
/// moving one on, the last dropped (a full queue takes none).
pub(super) fn pushed<'k>(
    k: &mut Kernel<'k>,
    queue: &[[Regs<'k, F32>; 2]],
    ins: Regs<'k, Bool>,
    v: [Regs<'k, F32>; 2],
) -> Seq<'k> {
    (0..queue.len())
        .map(|t| {
            let from = if t == 0 { v } else { queue[t - 1] };
            [0, 1].map(|j| k.where_(ins, from[j], queue[t][j]))
        })
        .collect()
}

/// `list` (ascending) with the least of `queue` (unsorted) merged in, as
/// many as it holds: the queue sorted, its least reversed against the
/// list's last slots and the earlier of each pair kept, then the list's
/// bitonic order.
pub(super) fn queued_into<'k>(k: &mut Kernel<'k>, mut list: Seq<'k>, mut queue: Seq<'k>) -> Seq<'k> {
    let w = k.shape(list[0][0]).cols;
    let sizes = (1..=(queue.len() * w).ilog2()).map(|b| 1 << b);
    network(k, &mut queue, sizes);
    for (t, q) in queue.iter().take(list.len()).enumerate() {
        let at = list.len() - 1 - t;
        let rev = q.map(|v| k.flip(v, Axis::Col, w as u32 - 1));
        let first = before(k, list[at], rev);
        list[at] = [0, 1].map(|j| k.where_(first, list[at][j], rev[j]));
    }
    let len = list.len() * w;
    network(k, &mut list, [len]);
    list
}

/// The lower and upper halves of two ascending sequences of as many pairs
/// merged, each ascending: `b` reversed, every pair across the two ordered
/// (the lower half holding the least half), then each half's bitonic order.
pub(super) fn merged<'k>(k: &mut Kernel<'k>, a: &[[Regs<'k, F32>; 2]], b: &[[Regs<'k, F32>; 2]]) -> (Seq<'k>, Seq<'k>) {
    let w = k.shape(a[0][0]).cols;
    let (mut lo, mut hi) = (vec![], vec![]);
    for (x, y) in a.iter().zip(b.iter().rev()) {
        let rev = y.map(|v| k.flip(v, Axis::Col, w as u32 - 1));
        let first = before(k, *x, rev);
        lo.push([0, 1].map(|j| k.where_(first, x[j], rev[j])));
        hi.push([0, 1].map(|j| k.where_(first, rev[j], x[j])));
    }
    let len = a.len() * w;
    network(k, &mut lo, [len]);
    network(k, &mut hi, [len]);
    (lo, hi)
}

/// A row's least in the metric's own units, from the units it was compared
/// in: the L2 family's doubled, [`Metric::L2`]'s square root taken.
pub(super) fn finished<'k>(k: &mut Kernel<'k>, best: Regs<'k, F32>, metric: Metric) -> Regs<'k, F32> {
    let best = if metric == Metric::NegDot {
        best
    } else {
        let two = k.fill::<F32>(k.shape(best), Const::Float(2.0));
        k.binary(best, two, BinaryOp::Mul)
    };
    if metric == Metric::L2 { k.unary(best, UnaryOp::Sqrt) } else { best }
}
