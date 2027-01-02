//! Barriers from effects, placed before the schedule templates expand: a
//! shared tile written since the last barrier is fenced before it is read or
//! overwritten, a tile read since then is fenced before it is overwritten, and
//! a tile an asynchronous copy is filling is landed (its group committed and
//! waited for) and fenced before either. A [`Pipeline`] is one statement
//! here: its template lands and fences the ring around every consume, so the
//! pass fences only where the ring meets the code around the pipeline and
//! what a consume body does with other tiles. Every commit and wait the
//! templates do not emit is this pass's own. On the laid program,
//! [`proxy_fences`] says which products the generic proxy's writes reach.

use std::collections::{HashMap, HashSet};

use snafu::ensure;

use super::{DivergentBarrierSnafu, Result};
use crate::ir::*;

#[derive(Clone, Default)]
struct State {
    /// Allocations written since the last barrier.
    dirty: HashSet<SmemId>,
    /// Allocations read since the last barrier.
    read: HashSet<SmemId>,
    /// Allocations an asynchronous copy is filling, not yet landed.
    pending: HashSet<SmemId>,
}

/// What must come before an access, weakest first.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Need {
    Nothing,
    /// A barrier: another thread's write or read of the tile is ordered first.
    Fence,
    /// Commit, wait for every group, then a barrier.
    Land,
}

impl State {
    fn merge(&mut self, other: &State) {
        self.dirty.extend(other.dirty.iter().copied());
        self.read.extend(other.read.iter().copied());
        self.pending.extend(other.pending.iter().copied());
    }

    fn need(&self, alloc: Option<SmemId>, writes: bool) -> Need {
        match alloc {
            Some(a) if self.pending.contains(&a) => Need::Land,
            Some(a) if self.dirty.contains(&a) || (writes && self.read.contains(&a)) => Need::Fence,
            _ => Need::Nothing,
        }
    }

    /// Emit what `need` asks for into `out`, the barrier over `scope`. A
    /// barrier orders threads but lands no copy, so only the wait clears
    /// `pending`. Under a branch some of the block's warps skip
    /// (`divergent`), a block barrier would wait for them forever.
    fn meet(&mut self, need: Need, scope: Scope, divergent: bool, out: &mut Vec<Stmt>) -> Result<()> {
        if need == Need::Land {
            out.extend([Stmt::Sync(AuthoredSync::CommitAsync), Stmt::Sync(AuthoredSync::WaitAsync { pending: 0 })]);
            self.pending.clear();
        }
        if need >= Need::Fence {
            ensure!(!divergent || scope == Scope::Warp, DivergentBarrierSnafu { what: "a shared tile's fence" });
            out.push(Stmt::Sync(AuthoredSync::Barrier { scope }));
            self.fenced();
        }
        Ok(())
    }

    fn any(&self) -> bool {
        !(self.dirty.is_empty() && self.read.is_empty() && self.pending.is_empty())
    }

    fn fenced(&mut self) {
        self.dirty.clear();
        self.read.clear();
    }
}

pub fn insert_barriers(prog: &mut Program) -> Result<()> {
    let body = std::mem::take(&mut prog.body);
    let (body, _) = walk(prog, body, State::default(), Scope::Block, false)?;
    prog.body = body;
    Ok(())
}

fn alloc(prog: &Program, v: ValId) -> Option<SmemId> {
    match prog.value(v).place {
        Place::Smem { alloc, .. } => Some(alloc),
        _ => None,
    }
}

/// The shared allocations `block` copies into; of a pipeline, its produce
/// bodies'.
fn written(prog: &Program, block: &Block, into: &mut HashSet<SmemId>) {
    for stmt in &block.0 {
        match stmt {
            Stmt::Copy { dst, .. } => into.extend(alloc(prog, *dst)),
            Stmt::Pipeline(p) => written(prog, &p.produce.body, into),
            nested => nested.blocks().for_each(|b| written(prog, b, into)),
        }
    }
}

/// The shared allocations `block` copies out of.
fn read(prog: &Program, block: &Block, into: &mut HashSet<SmemId>) {
    into.extend(block.walk().filter_map(|(_, s)| match s {
        Stmt::Copy { src, .. } => alloc(prog, *src),
        _ => None,
    }));
}

/// Rewrite `block` under the incoming `state`, its barriers over `scope`,
/// `divergent` under a branch on the warp; returns it with the state at its end.
fn walk(prog: &Program, block: Block, mut state: State, scope: Scope, divergent: bool) -> Result<(Block, State)> {
    let mut out = Vec::with_capacity(block.0.len());
    for stmt in block.0 {
        let stmt = match stmt {
            Stmt::Copy { dst, src, mode, scope: own } => {
                assert_eq!(own, scope, "a copy's scope is its enclosing statement's");
                let (wr, rd) = (alloc(prog, dst), alloc(prog, src));
                state.meet(state.need(rd, false).max(state.need(wr, true)), scope, divergent, &mut out)?;
                if let Some(a) = wr {
                    match mode {
                        CopyMode::Async | CopyMode::Bulk { .. } => state.pending.insert(a),
                        CopyMode::Sync | CopyMode::Staged | CopyMode::Pack(_) => state.dirty.insert(a),
                    };
                }
                state.read.extend(rd);
                Stmt::Copy { dst, src, mode, scope: own }
            }
            Stmt::Sync(sync) => {
                match sync {
                    AuthoredSync::Barrier { scope: on } => {
                        ensure!(!divergent || on == Scope::Warp, DivergentBarrierSnafu { what: "a barrier" });
                        state.fenced();
                    }
                    AuthoredSync::CommitAsync | AuthoredSync::WaitAsync { .. } => {
                        unreachable!("async groups are the templates' and this pass's own")
                    }
                    // A proxy fence orders a thread's own writes for the
                    // async proxy and synchronizes no threads: nothing is
                    // fenced, so the barrier a copy after it meets lands
                    // between the two, in every thread.
                    AuthoredSync::ProxyFence => {}
                }
                Stmt::Sync(sync)
            }
            Stmt::Loop(mut l) => {
                // The body's end state flows back to its start, and the state
                // before the loop flows past it: it may run no trip.
                let before = state.clone();
                let (_, back) = walk(prog, l.body.clone(), state.clone(), scope, divergent)?;
                state.merge(&back);
                let (body, end) = walk(prog, std::mem::take(&mut l.body), state, scope, divergent)?;
                l.body = body;
                state = end;
                state.merge(&before);
                Stmt::Loop(l)
            }
            Stmt::Pipeline(mut p) => {
                // The produce bodies overwrite the ring from the first step,
                // and copies still filling elsewhere are landed here rather
                // than left to the template's group count.
                let mut ring = HashSet::new();
                written(prog, &p.produce.body, &mut ring);
                let need = ring.iter().map(|&a| state.need(Some(a), true)).max().unwrap_or(Need::Nothing);
                let landing = if state.pending.is_empty() { Need::Nothing } else { Need::Land };
                state.meet(need.max(landing), scope, divergent, &mut out)?;
                // Landed copies are fenced by the template's barrier before
                // the first consume, as is every later consume's start, but
                // an async copy a consume issues is still pending at the next.
                let (_, back) = walk(prog, p.consume.body.clone(), State::default(), scope, divergent)?;
                let start = State { pending: back.pending, ..State::default() };
                let (body, mut end) = walk(prog, std::mem::take(&mut p.consume.body), start, scope, divergent)?;
                p.consume.body = body;
                // No barrier follows the last consume: its effects and its
                // ring reads stay open. With no step, the state passes through.
                end.read.extend(ring);
                state.merge(&end);
                Stmt::Pipeline(p)
            }
            Stmt::If { pred, then, otherwise, results } => {
                let divergent = divergent || (scope == Scope::Block && prog.varies_by_warp(pred));
                let (then, s1) = walk(prog, then, state.clone(), scope, divergent)?;
                let (otherwise, s2) = walk(prog, otherwise, state, scope, divergent)?;
                state = s1;
                state.merge(&s2);
                Stmt::If { pred, then, otherwise, results }
            }
            // The warps part on a clean slate (the block's open effects are
            // fenced first, for every warp), fence their own effects among
            // their own lanes, and what any of them wrote or read is the
            // block's open effect afterwards, a copy still in flight its
            // pending one.
            Stmt::Warps { body } => {
                let open = if state.pending.is_empty() { Need::Fence } else { Need::Land };
                if state.any() {
                    state.meet(open, scope, divergent, &mut out)?;
                }
                let (body, end) = walk(prog, body, State::default(), Scope::Warp, divergent)?;
                let mut touched = HashSet::new();
                written(prog, &body, &mut touched);
                read(prog, &body, &mut touched);
                state.dirty.extend(touched);
                state.pending.extend(end.pending);
                Stmt::Warps { body }
            }
            other => other,
        };
        out.push(stmt);
    }
    Ok((Block(out), state))
}

/// The products of a laid program that read shared memory the generic proxy
/// wrote last: a product on the warpgroup core reads through the async proxy,
/// past a proxy fence. Each allocation's last writer is followed in program
/// order — a bulk copy's the async proxy's, every other write the generic
/// proxy's — as [`insert_barriers`] follows effects: a loop's end flows back
/// to its start and a branch's arms merge, so the epilogue's store of a tile
/// into a ring slot fences no product that ran before it.
pub fn proxy_fences(prog: &Program<Laid>) -> HashSet<ValId> {
    let mut fenced = HashSet::new();
    writers(prog, prog.body.clone(), HashMap::new(), &mut fenced);
    fenced
}

/// Through `block` under `last`, each product noting itself in `fenced` when
/// an arm marked an operand's allocation generic (`true`); the writers at its
/// end.
fn writers(
    prog: &Program<Laid>,
    block: Block<Laid>,
    mut last: HashMap<SmemId, bool>,
    fenced: &mut HashSet<ValId>,
) -> HashMap<SmemId, bool> {
    let alloc = |v: ValId| match prog.value(v).place {
        Place::Smem { alloc, .. } => Some(alloc),
        _ => None,
    };
    // What either arm wrote last: generic where any arm did.
    let join = |a: &mut HashMap<SmemId, bool>, b: HashMap<SmemId, bool>| {
        for (s, generic) in b {
            *a.entry(s).or_insert(false) |= generic;
        }
    };
    for stmt in block.0 {
        match stmt {
            Stmt::Let { dst, op: TileOp::Mma { a, b, .. } } => {
                if [a, b].into_iter().filter_map(alloc).any(|s| last.get(&s) == Some(&true)) {
                    fenced.insert(dst);
                }
            }
            Stmt::Copy { dst, mode, .. } => {
                if let Some(s) = alloc(dst) {
                    last.insert(s, !matches!(mode, CopyMode::Bulk { .. }));
                }
            }
            Stmt::If { then, otherwise, .. } => {
                let mut arms = writers(prog, then, last.clone(), fenced);
                join(&mut arms, writers(prog, otherwise, last, fenced));
                last = arms;
            }
            Stmt::Loop(l) => {
                // As [`insert_barriers`]: the body's end flows back to its
                // start, and the state before the loop flows past it.
                let before = last.clone();
                let back = writers(prog, l.body.clone(), last.clone(), fenced);
                join(&mut last, back);
                last = writers(prog, l.body, last, fenced);
                join(&mut last, before);
            }
            Stmt::Warps { body } => {
                let end = writers(prog, body, last.clone(), fenced);
                join(&mut last, end);
            }
            Stmt::Pipeline(never) => match never {},
            // A product's accumulators and every other value are registers; a
            // sync orders threads, not proxies.
            Stmt::Let { .. } | Stmt::Sync(_) => {}
        }
    }
    last
}
