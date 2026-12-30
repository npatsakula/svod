//! Nearest-candidate configs: the query block, candidate block, depth and
//! list lattice, the model constants its pair epilogue and list machinery
//! price with, and what a problem costs on a planner, split and whole.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use svod_dtype::ScalarDType;

use crate::atoms::{Core, Fill, Target};
use crate::ir::{Axis, Orient, Schedule, Shape};
use crate::kernels::attention::WARP_ROWS;
use crate::kernels::nearest::{
    Floors, GEMV_MAX_ROWS, INT8_GEMV_MAX_D, LANES, LaneQueue, Metric, NearestCfg, Pow2, SelectCfg, Way, scratch,
    select_runs,
};
use crate::layouts::{TileLayout, WarpGrid, chunked, fills_in_chunks};

use super::attention::{FA_STAGES, QUERY_BLOCKS};
use super::cost::{Claim, Family, Feasible, Kept, Kind, Ops, PAIR_OPS, Planner, STEP, Spread, Steps, Stream, cached};
use super::gemm::DEPTHS;
use super::search::{Rejected, ShapeRejected, TargetRejected, Tiled, fired, sorted};

impl NearestCfg {
    /// The depth a trip's product spans: the whole `d` resident, else a chunk.
    fn depth(&self, d: usize) -> usize {
        self.bk.unwrap_or(d)
    }

    /// The rows of each operand tile a trip fills: the candidates, and
    /// streamed the query rows too.
    fn filled(&self) -> impl Iterator<Item = usize> {
        [Some(self.bkv), self.bk.map(|_| self.bq)].into_iter().flatten()
    }

    /// Whether the config lowers on `target` at depth `d` over operands of
    /// `dtype`: the atom's M is [`WARP_ROWS`], a warp owns whole atom rows of
    /// queries and the block whole warps, the product tiles the atoms, and
    /// each operand fills in whole 16-byte chunks per thread
    /// ([`fills_in_chunks`]); a streamed depth is whole 16-byte chunks too,
    /// which an overhanging chunk's fill zeroes past it.
    pub(crate) fn fits(&self, target: &Target, d: usize, dtype: ScalarDType) -> bool {
        if self.is_gemv() {
            let gemv_core = if target.geometry_on_dtype(Core::Wide, dtype).is_some() { Core::Wide } else { Core::Warp };
            return target.is_single_lane()
                && self.core == gemv_core
                && self.splits == 1
                && self.bq == 1
                && self.bkv == 1
                && self.warp_rows == 1
                && self.bk.is_none()
                && self.lanes.is_none()
                && target.fill.runs(self.schedule)
                && target.geometry_on_dtype(gemv_core, dtype).is_some()
                && (dtype != ScalarDType::Int8 || d <= INT8_GEMV_MAX_D);
        }
        let Some(atom) = target.geometry_on_dtype(self.core, dtype) else { return false };
        let (bq, bkv, rows, depth) = (self.bq, self.bkv, self.warp_rows, self.depth(d));
        let threads = self.warps() as usize * target.wave as usize;
        let chunk = 16 / dtype.bytes();
        let fills = self.filled().all(|rows| fills_in_chunks(Shape::new(rows, depth), dtype.bytes(), threads));
        if target.is_single_lane() {
            return rows == bq
                && bq > 0
                && bq.is_multiple_of(atom.m as usize)
                && bkv > 0
                && bkv.is_multiple_of(atom.n as usize)
                && depth.is_multiple_of(atom.k as usize)
                && d.is_multiple_of(if self.bk.is_some() { chunk } else { atom.k as usize })
                && fills
                && target.fill.runs(self.schedule);
        }
        atom.m as usize == WARP_ROWS
            && rows.is_multiple_of(WARP_ROWS)
            && rows > 0
            && bq.is_multiple_of(rows)
            && bq > 0
            && bkv.is_multiple_of(atom.n as usize)
            && depth.is_multiple_of(atom.k as usize)
            && d.is_multiple_of(if self.bk.is_some() { chunk } else { atom.k as usize })
            && fills
            && target.fill.runs(self.schedule)
    }

    /// The registers a lane holds at depth `d`, from the layouts the lowering
    /// assigns: the query fragments, live across the candidate loop (a
    /// chunk's, streamed); a trip's candidate fragments and its f32 scores
    /// (streamed, its accumulators) beside the tile the argmin selects the
    /// columns in; the staged chunks where the fill goes through registers.
    /// Addressing and the row vectors are not counted, but for the `k`
    /// least scores and indices a row's list holds past one.
    pub(crate) fn registers(&self, target: &Target, d: usize, k: usize, dtype: ScalarDType) -> Option<u32> {
        if self.is_gemv() {
            return Some(32);
        }
        let [operands, scores] = self.lane_parts(target, d, dtype)?;
        Some(operands + 2 * scores + self.list_registers(target, d, k, dtype)?)
    }

    /// The registers [`NearestProblem::admit`] holds against the lane's budget:
    /// [`Self::registers`], or streamed, the depth pipeline's alone (its
    /// fragments, accumulators and staged chunks). A streamed tile folds
    /// once its pipeline has drained, its fragments dead, and whether the
    /// columns it selects fit beside the scores is the compiler's call,
    /// which the tuner's admission checks (the layout count over-counts a
    /// streamed tile). A list of `k > 1` scores is live across the pipeline,
    /// and the scores beside it across the deals, so a list counts it all
    /// either way.
    pub(crate) fn held(&self, target: &Target, d: usize, k: usize, dtype: ScalarDType) -> Option<u32> {
        let [operands, scores] = self.lane_parts(target, d, dtype)?;
        let listed = k > 1 && self.select().is_none();
        let scores = if self.bk.is_some() && !listed { scores } else { 2 * scores };
        Some(operands + scores + self.list_registers(target, d, k, dtype)?)
    }

    /// A lane's registers of a list of `k > 1` scores and indices a row
    /// ([`LaneQueue`]): its pairs of `[bq, w]` tiles
    /// [spread](TileLayout::spread_row) from the products' row minimum
    /// under the issue a row spreads over fewer lanes ([`Self::scores_layout`]),
    /// the lanes' queue's pairs, and the row vectors the vote and the passes
    /// carry; none at `k = 1`, whose least and index the scores' count
    /// covers; a merge's network holds half as many tiles again beside them.
    /// [Queued](Way::Queued), the queue's pairs and the
    /// [`FLUSH_TILES`] its merge into the outputs holds beside them. A
    /// register-staged ring unrolled over its slots holds a list's pairs and
    /// the staged chunks once more.
    fn list_registers(&self, target: &Target, d: usize, k: usize, dtype: ScalarDType) -> Option<u32> {
        if k == 1 || self.select().is_some() {
            return Some(0);
        }
        let LaneQueue { width, depth, passes } = self.lane_queue();
        let (width, depth) = (width.get(), depth.get());
        let row = self.scores_layout(target, d, dtype)?.row_vector();
        let tile = TileLayout::spread_row(&row, width as u32).regs();
        let pairs = (self.list_slots(k) / width) as u32;
        let flush = if self.queue().is_some() { FLUSH_TILES * pairs } else { 0 };
        // Rounds hold the trip's deals not yet offered across them.
        let rest = if passes { 0 } else { (self.bkv / width) as u32 };
        let tiles = 2 * pairs + 2 * depth as u32 + flush + pairs + rest;
        let unrolled = match target.fill {
            Fill::Staged if self.unroll() => 2 * pairs * tile + self.lane_parts(target, d, dtype)?[0] / 2,
            _ => 0,
        };
        Some(tiles * tile + 4 * row.regs() + unrolled)
    }

    /// The layout of the products' scores under the issue spreading a row
    /// over the fewest lanes ([`crate::atoms::MmaAtom::narrow`]), the one
    /// the lowering issues a product whose scores are dealt (RDNA swapped:
    /// a row a lane of 16, its 16 others holding the row's other half;
    /// CUDA's `m16n8k16`: two rows a lane, a quad's lanes each holding a
    /// quarter).
    fn scores_layout(&self, target: &Target, d: usize, dtype: ScalarDType) -> Option<TileLayout> {
        let grid = WarpGrid { rows: self.warps(), cols: 1 };
        Some(target.geometry_on_dtype(self.core, dtype)?.narrow(grid, self.bq, self.bkv, self.depth(d)).ok()?.1.c)
    }

    /// The lanes the products spread a row of the scores over
    /// ([`Self::scores_layout`]): the narrowest lane queues a deal renames
    /// registers into.
    pub(crate) fn sharing(&self, target: &Target, d: usize, dtype: ScalarDType) -> Option<usize> {
        Some(1 << self.scores_layout(target, d, dtype)?.row_fold_masks().len())
    }

    /// A lane's 32-bit operand registers (the fragments and the staged
    /// chunks, `dtype`'s elements packed) and its f32 scores', as
    /// [`Self::registers`] counts them.
    fn lane_parts(&self, target: &Target, d: usize, dtype: ScalarDType) -> Option<[u32; 2]> {
        let (warps, depth) = (self.warps(), self.depth(d));
        let grid = WarpGrid { rows: warps, cols: 1 };
        let qk =
            target.geometry_on_dtype(self.core, dtype)?.issue(Orient::Direct, grid, self.bq, self.bkv, depth).ok()?;
        let bytes = dtype.bytes();
        let half = |regs: u32| regs.div_ceil(4 / bytes as u32);
        let staged = |rows| chunked(Shape::new(rows, depth), bytes, warps, target.wave, Axis::Col).map(|l| l.regs());
        let fill = match target.fill {
            Fill::CpAsync | Fill::Direct => 0,
            Fill::Staged => half(self.filled().map(staged).sum::<Option<u32>>()?),
        };
        Some([half(qk.a.regs()) + half(qk.b.regs()) + fill, qk.c.regs()])
    }
}

/// Model: what groups add to a pair: a compare and a select.
pub(crate) const GROUPS_PAIR: f64 = 2.0;
/// Model: a score-matrix pair's work as elementary operations: its score,
/// without the row's least, and its store's issue — three score elements'
/// worth (a pair bundle and a half again).
pub(crate) const MATRIX_OPS: f64 = 15.0;
/// Model: a deal's least an element ([`crate::kernels::nearest::nearest`]
/// with `k > 1`): the minimum a lane's scores enter a trip's rounds with.
const DEAL_ELEM: f64 = 1.0;
/// Model: a vote a lane, the lane's or of its elements and the branch.
const DEAL_LANE: f64 = 2.0;
/// Model: a pass's vote an element ([`LaneQueue::passes`]): its compare
/// against the row's `k`-th and the pass's test.
const PASS_ELEM: f64 = 2.0;
/// Model: a pushed deal's work an element but for its queue: its index and
/// order against the `k`-th, the full queue's test.
const HIT_ELEM: f64 = 1.3;
/// Search bound: the fewest deals a trip a list is also ranked passing
/// over ([`LaneQueue::passes`]): rounds hold every deal of a trip.
const PASS_DEALS: usize = 8;
/// Model: a round's work a dealt element: the column of its lane's least
/// (a compare, a select and a minimum), its removal (a compare and a
/// select) and the next least (a minimum), at half their count. The counts
/// the code issues are twice these and the pushed deal's and the round's
/// fixed work more again; the halves are fitted, and pricing the full
/// recount flips the model to configs the device runs far behind.
const ROUND_ELEM: f64 = 3.0;
/// Model: a push's work an element a queue slot: its selects.
const PUSH_ELEM: f64 = 1.3;
/// Model: a merge's work a row's slot a stage, its lanes sharing it.
const LIST_SLOT: f64 = 1.0;

/// Model (static): the listing's guarded bodies a deal, in instructions a
/// warp's code holds — the round form's per-deal slope of the emitted
/// program's VALU count (counted by [`crate::rank::counted`] over emitted
/// programs, differencing `bkv`, `k`, the queue depth and a queued list
/// out; see [`NearestProblem::listing_static`]).
const ROUND_DEAL_I: f64 = 46.0;
/// Model (static): the pass form's bodies a deal (it carries each deal's
/// vote and branch the round form keeps in its loop).
const PASS_DEAL_I: f64 = 60.0;
/// Model (static): the list's merge network, an instruction a slot a stage.
const LIST_STAGE_I: f64 = 12.0;
/// Model (static): the lanes' queues' sort, an instruction a unit of
/// `q·log2(q)·(log2(q)+1)/2` over the `q` a lane queue holds beside its
/// row's list.
const QUEUE_STAGE_I: f64 = 22.0;
/// Model (static): a queued list's flush into the outputs, an instruction
/// a slot of the queue held in registers.
const FLUSH_SLOT_I: f64 = 175.0;
/// Model (static): the listing's fixed code a warp: the state, the `k`-th,
/// the pending test, the round's fixed body.
const LISTING_FIXED_I: f64 = 450.0;
/// Search bound: the scores a lane queues of a row before the warp merges
/// the queues into the lists.
const LANE_DEPTHS: [Pow2; 2] = [Pow2::of(2), Pow2::of(4)];
/// Search bound: the deals a trip's scores are dealt in: each is a branch
/// of the trip's code, twice over (the first pass and the later ones);
/// past it a trip's program outgrows the graph rewrite's depth.
const MOST_DEALS: usize = 16;
/// Search bound: the most scores a row's register list keeps; a longer list
/// is held in the outputs, a register queue merged into it
/// ([`Way::Queued`]), or listed from a score matrix ([`Way::Matrix`]).
pub(crate) const REGISTER_K: usize = 64;
/// Search bound: the shortest list ranked queued and through a score matrix
/// as well.
const LONG_FROM: usize = 33;
/// Search bound: the queues of a list held in the outputs.
const QUEUES: [Pow2; 2] = [Pow2::of(16), Pow2::of(32)];
/// Model: the tiles a merge into the outputs holds a pair of the queue
/// beside it: a run of the list and the carry, each scores and indices.
const FLUSH_TILES: u32 = 4;
/// Model: a merge step's work a slot: the partner's score and index, the
/// order (three compares, two logic operations), the side's test and two
/// selects.
const MERGE_SLOT: f64 = 8.0;
/// Model: the share of a queue a warp's rows hold on average when its
/// first row fills it, and the warp merges them all.
const QUEUE_FILLED: f64 = 0.6;
/// Model: a listed score's scan in [`crate::kernels::nearest::nearest_select`]:
/// its load, its compare against the row's `k`-th and the vote.
const SCAN_SCORE: f64 = 3.0;
/// Model: a filtered listing's step passed over: its trips' least loaded,
/// compared and voted on.
const SKIP_STEP: f64 = 4.0;
/// Model: a queue insert's work a slot a lane holds: a compare and four
/// selects.
const INSERT_SLOT: f64 = 5.0;
/// Model: the share of the queues a row's lanes hold on average when the
/// first fills its own.
const SELECT_FILLED: f64 = 0.5;
/// Search bound: the scores a lane of [`crate::kernels::nearest::nearest_select`]
/// queues.
const SELECT_QUEUES: [usize; 4] = [2, 4, 8, 16];
/// Model: the bytes a store moves at least, a cache line.
const LINE: usize = 128;
/// Model: the bytes a scattered store moves, a sector.
const SECTOR: usize = 32;
/// Search bound: the product tiles a score matrix's listing is ranked with:
/// enough that a few spilling large tiles still leave one admitted.
const MATRIX_TILES: usize = 6;
/// Search bound: the rows a select block lists.
const SELECT_WARPS: u32 = 4;
/// Search bound: the trips a filtered listing takes per score of a row's
/// list at least, so the scores it reads (about `k` trips' worth) are at
/// most a quarter of a row's.
const FILTER_GROUPS: usize = 4;

/// Search bound: the longest list a streamed split shares as a least's
/// rereads do ([`Planner::nearest_split`]): past it every share fills a long
/// list again.
const REREAD_K: usize = 32;
/// Search bound: the fewest candidate tiles a share of a split nearest
/// block walks ([`Planner::nearest_split`]).
const SPLIT_TILES: usize = 4;

/// The largest power of two not past `n` (zero for zero).
fn prev_power_of_two(n: usize) -> usize {
    if n == 0 { 0 } else { 1 << n.ilog2() }
}

/// Search bound: a nearest block's candidates a trip.
const CANDIDATE_BLOCKS: [usize; 4] = [16, 32, 64, 128];
/// Search bound: the query rows a warp owns.
const NEAREST_WARP_ROWS: [usize; 2] = [WARP_ROWS, 2 * WARP_ROWS];
/// Search bound: a register-staged nearest ring's slots, the GEMM's: one
/// slot can run faster than two.
const NEAREST_STAGED: [usize; 2] = [2, 1];
/// Search bound: a nearest block's warps at most.
const NEAREST_WARPS: usize = 8;
/// Search bound: the depth chunks a streamed nearest block's trip spans, the
/// GEMM's, and none: the rows resident.
const NEAREST_DEPTHS: [Option<usize>; 4] = [None, Some(DEPTHS[0]), Some(DEPTHS[1]), Some(DEPTHS[2])];

/// A nearest-candidate problem: `n` query rows against `m` candidates at
/// depth `d`, their elements of `dtype` (16-bit floats, or 8-bit integers
/// scaled per row), scored by `metric` above `floors`, under groups or not,
/// each row keeping its `k` least scores.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct NearestProblem {
    pub n: usize,
    pub m: usize,
    pub d: usize,
    pub dtype: ScalarDType,
    pub metric: Metric,
    pub floors: Floors,
    pub groups: bool,
    pub k: usize,
}

impl NearestProblem {
    /// What `cfg` costs here, as [`GemmProblem::admit`](super::GemmProblem::admit): [`Planner::price`] of
    /// its [`Claim`](super::cost::Claim). A candidate trip pays every wave's
    /// read of the candidate tile, its fill (every block reads every
    /// candidate: the blocks in flight share the lines), the product's steps
    /// and every pair's epilogue (a pair bundle, plus the epilogue's unit
    /// for each further operation and [`GROUPS_PAIR`] under groups), which
    /// at a small depth outweighs the product. Left out past the lane's
    /// register budget: the queries stay resident.
    ///
    /// Streamed, a candidate tile takes `⌈d / bk⌉` trips of the GEMM's K
    /// pipeline, each reading and filling both operands' chunks: the block's
    /// own query rows again for every candidate tile (the blocks in flight
    /// share the candidate chunk only), its pairs' epilogue shared out over
    /// them, and the ring, which prefetches within a tile only, starting
    /// empty at every tile: a memory latency a round of blocks waits
    /// unhidden ([`Costs::latency`](crate::atoms::Costs::latency)). Its step is at least two matrix-core
    /// depths where the depth allows one, as the GEMM's.
    ///
    /// A list of `k > 1` scores a row adds its deals, pushes and merges
    /// ([`Self::listing`]), its lane queues at least as wide as the lanes a
    /// row spreads over ([`NearestCfg::sharing`]) and, queued, at most half
    /// the register queue; past [`REGISTER_K`] a register list is left out.
    /// Through a score matrix, a pair costs [`MATRIX_OPS`] and its store,
    /// and the listing kernel's [`Self::select_spreads`] is added.
    pub fn admit(&self, planner: &Planner, cfg: &NearestCfg) -> Result<(f64, u32), Rejected> {
        planner.admit(self, cfg)
    }

    /// Whether `cfg` keeps `k` scores a row at depth `d` of `dtype` on `target`,
    /// whatever the rows and candidates: a list a register list holds
    /// ([`NearestCfg::lists`]), a config that lowers ([`NearestCfg::fits`]),
    /// fits the shared memory and the lane's register budget, lane queues
    /// within the search's bounds (as wide as the lanes a row spreads over, a
    /// trip in few deals, a register queue at least twice the lanes'); the
    /// registers it holds by the layout count.
    pub(crate) fn feasible(
        cfg: &NearestCfg,
        target: &Target,
        &(d, dtype, k): &(usize, ScalarDType, usize),
    ) -> Result<u32, TargetRejected> {
        if cfg.is_gemv() {
            return if cfg.fits(target, d, dtype) { Ok(32) } else { Err(TargetRejected::Lowers) };
        }
        if cfg.queue().is_none() && cfg.select().is_none() && k > REGISTER_K {
            return Err(TargetRejected::TopK { k, most: REGISTER_K });
        }
        if cfg.lists(k).is_err() || !cfg.fits(target, d, dtype) || target.geometry_on_dtype(cfg.core, dtype).is_none() {
            return Err(TargetRejected::Lowers);
        }
        let smem = cfg.smem_bytes(d, dtype);
        let need = if target.is_single_lane() && cfg.bk.is_none() { smem + cfg.bq * d * dtype.bytes() } else { smem };
        if need > target.smem_bytes {
            return Err(TargetRejected::Smem { need, have: target.smem_bytes });
        }
        let regs = cfg.registers(target, d, k, dtype).ok_or(TargetRejected::Layout)?;
        if !target.is_single_lane() {
            let held = cfg.held(target, d, k, dtype).ok_or(TargetRejected::Layout)?;
            if held > target.lane_budget(cfg.warps()) {
                return Err(TargetRejected::Registers { need: held, have: target.lane_budget(cfg.warps()) });
            }
        }
        if k > 1 && cfg.select().is_none() {
            let lanes = cfg.lane_queue();
            let sharing = cfg.sharing(target, d, dtype).ok_or(TargetRejected::Layout)?;
            let (width, queued) = (lanes.width.get(), lanes.width.get() * lanes.depth.get());
            if width < sharing || cfg.bkv / width > MOST_DEALS || cfg.queue().is_some_and(|q| 2 * queued > q) {
                return Err(TargetRejected::Lowers);
            }
        }
        Ok(regs)
    }

    /// The config's [claim](super::cost::Claim) on this shape: a step at
    /// least two matrix-core depths where the depth allows one and no deeper
    /// than it, then its resources, the split shares the config asks
    /// counted whole. A wave's independent accumulators are its atom rows
    /// times the trip's atom columns.
    pub(crate) fn claim(&self, planner: &Planner, cfg: &NearestCfg, regs: u32) -> Result<Claim, Rejected> {
        let target = &planner.device.target;
        if cfg.is_gemv() {
            if !(1..=GEMV_MAX_ROWS).contains(&self.n)
                || cfg.splits != 1
                || (self.dtype == ScalarDType::Int8 && self.d > INT8_GEMV_MAX_D)
            {
                return Err(ShapeRejected::Divides.into());
            }
            let most = scratch(target.memory_bytes);
            let need = self.n.saturating_mul(self.m);
            if need > most {
                return Err(ShapeRejected::Partials { need, most }.into());
            }
            return Ok(self.claim_gemv(planner, cfg, regs));
        }
        let (bq, bkv, d, k) = (cfg.bq, cfg.bkv, self.d, self.k);
        let dtype = self.dtype;
        let atom = target.geometry_on_dtype(cfg.core, dtype).ok_or(Rejected::Target(TargetRejected::Lowers))?;
        let elem = dtype.bytes();
        if cfg.bk.is_some_and(|bk| bk < 2 * atom.k as usize && d.is_multiple_of(2 * atom.k as usize)) {
            return Err(ShapeRejected::Shallow.into());
        }
        if cfg.bk.is_some_and(|bk| bk > d) {
            return Err(ShapeRejected::Divides.into());
        }
        let smem = cfg.smem_bytes(d, dtype);
        let waves = cfg.warps() as usize;
        let atoms = (cfg.warp_rows / atom.m as usize) * (bkv / atom.n as usize);
        let Floors { row, col } = self.floors;
        let clamp = self.metric == Metric::L2 && !(row || col);
        // 8-bit products are widened and scaled by both rows' scales.
        let scaled = if elem == 1 { 3 } else { 0 };
        let companions = [self.metric.row_norms(), row, col, clamp].into_iter().filter(|&on| on).count() + scaled;
        // Split, every query block's candidate tiles in shares, a block each.
        let splits = cfg.splits;
        let (blocks, tiles, stages) =
            (self.n.div_ceil(bq) * splits, self.m.div_ceil(bkv).div_ceil(splits), cfg.stages());
        let share = NearestProblem { m: self.m.min(tiles * bkv), ..*self };
        let depth = cfg.bk.unwrap_or(d);
        let chunks = d.div_ceil(depth);
        // The rows a trip fills and every wave reads: the candidates, and
        // streamed the block's queries (a wave's own rows of them).
        let (filled, read) = match cfg.bk {
            None => (bkv, waves * bkv),
            Some(_) => (bq + bkv, waves * (cfg.warp_rows + bkv)),
        };
        let tile = filled * depth * elem;
        let steps = if target.is_single_lane() {
            (bq * bkv * depth) as f64 / STEP as f64
        } else {
            (bq * bkv * depth).div_ceil(STEP) as f64
        };
        let trips = tiles * chunks;
        let unique = ((self.n + self.m) * d * elem) as f64;
        let flight = planner.sms().min(blocks).max(1);
        // The query blocks and shares the blocks in flight read: split, a
        // group of query blocks walks every share ([`NearestCfg::order`]).
        let (queries, shares) = match splits {
            1 => (flight, 1),
            _ => {
                let group = cfg.order().group(self.n.div_ceil(bq));
                (flight.min(group), flight.div_ceil(group).min(splits))
            }
        };
        let distinct = queries * (filled - bkv) + shares * bkv;
        let shared = if target.is_single_lane() && self.n <= bq {
            // Single query block split across candidate shares: every share
            // reads disjoint candidate rows of `c` and only shares the small
            // query tile (already accounted for in `reread`). Avoid double-
            // discounting `c`'s unique DRAM bytes on large-L3 CPUs.
            0.0
        } else {
            1.0 - distinct as f64 / (flight * filled) as f64
        };
        // A trip stores its f32 scores, a row's at least a line; filtered,
        // each row's least of the trip too, a sector a row.
        let stores = match cfg.select() {
            Some(s) => {
                let mut bytes = (bq * (bkv * 4).max(LINE)) as f64 / chunks as f64;
                if s.filter {
                    bytes += (bq * SECTOR) as f64 / chunks as f64;
                }
                bytes
            }
            None => 0.0,
        };
        // A trip's pair epilogue: the bundle over the chunk's share of a
        // tile's pairs, and every further operation each of them carries.
        let pairs = (bq * bkv) as f64 / chunks as f64;
        let matrix_ops = match cfg.select() {
            Some(s) if target.is_single_lane() => {
                if s.filter {
                    3.0
                } else {
                    2.0
                }
            }
            _ => MATRIX_OPS,
        };
        let mut ops = match cfg.select().is_some() {
            true => Ops::of(Kind::Scan, pairs * matrix_ops),
            false => Ops::of(Kind::Pair, pairs * PAIR_OPS),
        }
        .add(Kind::Pair, pairs * (companions as f64 + if self.groups { GROUPS_PAIR } else { 0.0 }));
        if k > 1 && cfg.select().is_none() {
            let lanes = cfg.lane_queue();
            ops = ops.plus(share.listing(cfg, lanes, target.wave).scaled(waves as f64 / (tiles * chunks) as f64));
        }
        let contention = target.streaming_vec_contention(cfg.core, &planner.device.costs);
        if contention > 1.0 {
            match cfg.select() {
                // Unfiltered score matrices only emit a straight-line vector
                // epilogue (like GEMM), avoiding in-streaming reductions.
                Some(s) if !s.filter => {}
                // Filtered score matrices run an in-streaming `reduce(Min)`
                // plus `MINS_RUN` select per trip, paying streaming contention.
                Some(_) => ops = ops.add(Kind::Pair, pairs * PAIR_OPS * contention),
                None => ops = ops.scaled(contention),
            }
        }
        // A streamed tile's ring starts empty at every tile: a memory
        // latency a round of blocks waits unhidden.
        let waits = match cfg.bk {
            None => 0.0,
            Some(_) => {
                let rounds = blocks.div_ceil(planner.sms()).div_ceil(planner.resident(smem, regs, waves).max(1));
                (tiles * rounds) as f64
            }
        };
        let mut sections = [Spread::default(); 2];
        if let Some(select) = &cfg.select() {
            sections = self.select_spreads(select, bkv, target.is_single_lane());
        } else if splits > 1 {
            sections[0] = self.merge_spread(splits);
        }
        Ok(Claim {
            blocks,
            smem,
            regs,
            waves,
            atoms,
            steps: match (cfg.core, elem) {
                (Core::Wide, _) => Steps::Wide(steps),
                (_, 1) => Steps::I8(steps),
                _ => Steps::F16(steps),
            },
            trips,
            reads: (read * depth * elem) as f64,
            ops,
            fill: Stream { bytes: tile as f64, unique, shared, ..Stream::default() },
            side: Stream::default(),
            stores,
            out: 0.0,
            ring: stages,
            ahead: stages.saturating_sub(1),
            unroll: cfg.unroll(),
            waits,
            sections,
        })
    }

    /// Resource claim for the direct-load thin-batch CPU GEMV path
    /// ([`Way::Gemv`]): exact SIMD dot work with zero `bq` padding and zero
    /// Smem staging, streaming `c` rows across `n_panels` query panels plus
    /// writing `scores [n, m]` and listing via single-lane `nearest_select`.
    fn claim_gemv(&self, planner: &Planner, cfg: &NearestCfg, regs: u32) -> Claim {
        let (n, m, d) = (self.n, self.m, self.d);
        let elem = self.dtype.bytes();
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
        let m_tiles = m.div_ceil(tile_m);
        let sms = planner.sms().max(1);
        let chunks = sms.min(m_tiles).max(1);
        let blocks = n_panels * chunks;
        let cands_per_block = m as f64 / chunks as f64;
        let rows_per_panel = n as f64 / n_panels as f64;
        let steps = (rows_per_panel * cands_per_block * d as f64) / STEP as f64;
        let Floors { row, col } = self.floors;
        let clamp = self.metric == Metric::L2 && !(row || col);
        let scaled = if elem == 1 { 3 } else { 0 };
        let companions = [self.metric.row_norms(), row, col, clamp].into_iter().filter(|&on| on).count() + scaled;
        let pairs = rows_per_panel * cands_per_block;
        let ops = Ops::of(Kind::Scan, pairs * 2.0)
            .add(Kind::Pair, pairs * (companions as f64 + if self.groups { GROUPS_PAIR } else { 0.0 }));
        let unique = ((n + m) * d * elem) as f64;
        let shared = 1.0 - 1.0 / n_panels as f64;
        let select = SelectCfg { warps: 1, queue: 1, filter: false };
        let sections = self.select_spreads(&select, 1, true);
        Claim {
            blocks,
            smem: 0,
            regs,
            waves: 1,
            atoms: (tile_n * tile_m).max(1),
            steps: match (cfg.core, elem) {
                (Core::Wide, _) => Steps::Wide(steps),
                (_, 1) => Steps::I8(steps),
                _ => Steps::F16(steps),
            },
            trips: 1,
            reads: 0.0,
            ops,
            fill: Stream { bytes: cands_per_block * (d * elem) as f64, unique, shared, ..Stream::default() },
            side: Stream::default(),
            stores: pairs * 4.0,
            out: 0.0,
            ring: 1,
            ahead: 0,
            unroll: false,
            waits: 0.0,
            sections,
        }
    }

    /// What [`crate::kernels::nearest::nearest_merge`] folds of `splits`
    /// shares of this problem, as a [section](super::cost::Spread): each
    /// row's shares read once from DRAM, a row's least compares once a
    /// share and a list merges every later share by a bitonic merge's lower
    /// half over its runs of [`LANES`], and a share's loads wait on the
    /// share before them.
    fn merge_spread(&self, splits: usize) -> Spread {
        let slots = if self.k == 1 { 1.0 } else { (select_runs(self.k) * LANES) as f64 };
        Spread {
            rows: self.n as f64,
            ops: Ops::of(Kind::Merge, (splits - 1) as f64 * slots * (slots.log2() + 1.0) * MERGE_SLOT),
            bytes: ((splits + 1) * self.k * 8) as f64,
            waits: splits as f64,
        }
    }

    /// What [`crate::kernels::nearest::nearest_select`] lists of this
    /// problem's score matrix under `select` (`bkv` candidates a trip), as
    /// its [sections](super::cost::Spread): the scan of every score a row,
    /// or [filtered](SelectCfg::filter), of the trips' leasts first (the
    /// bound's listing), then of about `k` trips' scores a row (a step of
    /// [`LANES`] reads both of two shorter trips), every other step passed
    /// over at [`SKIP_STEP`].
    fn select_spreads(&self, select: &SelectCfg, bkv: usize, single_lane: bool) -> [Spread; 2] {
        if !select.filter {
            return [self.scan_spread(select, self.m, 0, single_lane), Spread::default()];
        }
        let groups = self.m.div_ceil(bkv);
        let read = (self.k * bkv.max(LANES)).min(self.m);
        let skipped = (self.m - read).div_ceil(LANES);
        [
            NearestProblem { m: groups, ..*self }.scan_spread(select, groups, 0, single_lane),
            self.scan_spread(select, read, skipped, single_lane),
        ]
    }

    /// [`Self::select_spreads`] reading `read` scores a row and passing over
    /// `skipped` steps. A row's work is a step a [`LANES`] of its scores, a
    /// queue insert a step some lane of it offers in (every step while the
    /// list fills, then the `j`-th with chance `k / j`), and a merge each
    /// time its lanes queue [`SELECT_FILLED`] of what they hold: the queues'
    /// bitonic sort and the list's bitonic merge, one exchange a slot a
    /// stage.
    fn scan_spread(&self, select: &SelectCfg, read: usize, skipped: usize, single_lane: bool) -> Spread {
        if single_lane {
            let offers = if self.k == 1 { 0.0 } else { NearestProblem { m: read, ..*self }.offers() };
            let insert_ops = offers * self.k as f64 * INSERT_SLOT;
            return Spread {
                rows: self.n as f64,
                ops: Ops::of(Kind::Scan, read as f64 * SCAN_SCORE + skipped as f64 * SKIP_STEP + insert_ops),
                bytes: (read * 4) as f64,
                waits: 0.0,
            };
        }
        let (k, queued) = (self.k as f64, (LANES * select.queue) as f64);
        let steps = read.div_ceil(LANES) as f64;
        let busy = steps.min(k * (1.0 + (steps / k).max(1.0).ln()));
        let width = (select_runs(self.k) * LANES) as f64;
        let depth = queued.log2();
        let merge = queued * depth * (depth + 1.0) / 2.0 + width * width.log2();
        let offers = NearestProblem { m: read, ..*self }.offers();
        let merges = offers / (queued * SELECT_FILLED) + 1.0;
        Spread {
            rows: self.n as f64,
            ops: Ops::of(
                Kind::Scan,
                steps * LANES as f64 * SCAN_SCORE + skipped as f64 * SKIP_STEP + busy * queued * INSERT_SLOT,
            )
            .add(Kind::Merge, merges * merge * MERGE_SLOT),
            bytes: (read * 4) as f64,
            waits: 0.0,
        }
    }

    /// The scores of trip `t` of `cfg` below a row's `k`-th as a stream in
    /// random order offers them: `λ = k·ln((t+1)/t)` (every one of them
    /// while the list fills).
    fn lowered(&self, cfg: &NearestCfg, t: usize) -> f64 {
        match t * cfg.bkv < self.k {
            true => cfg.bkv.min(self.k) as f64,
            false => self.k as f64 * ((t + 1) as f64 / t as f64).ln(),
        }
    }

    /// A warp's list work over a block's candidates under `lanes`, as
    /// operation counts by kind: each trip some row of the warp has a score
    /// below its `k`-th in (`warp_rows` rows' [`Self::lowered`]) takes each
    /// lane's least of its deals ([`DEAL_ELEM`] an element), then rounds of a
    /// push a lane, as many as the most of the trip's scores any lane takes
    /// (a Poisson count's maximum over the warp's queues, one at least,
    /// every deal at most): [`ROUND_ELEM`] a dealt element, [`PUSH_ELEM`] a
    /// queue slot, a vote; then the merges, one each time some queue of the
    /// warp takes a score past its depth (`N` pushes into `Q` queues fill
    /// one past `t` from about `N = (Q^t·(t+1)!)^(1/(t+1))`) and one at the
    /// end: the queues' bitonic sort and the merge into the list held in
    /// registers, one exchange a slot a stage ([`LIST_SLOT`]). Queued, the
    /// merges of that list into the outputs too, one each time the warp's
    /// lists take a [`QUEUE_FILLED`] share of the room they leave the lanes'
    /// queues.
    pub(crate) fn listing(&self, cfg: &NearestCfg, lanes: LaneQueue, wave: u32) -> Ops {
        let LaneQueue { width, depth, passes } = lanes;
        let (width, depth) = (width.get(), depth.get());
        let (rows, tiles, wave) = (cfg.warp_rows as f64, self.m.div_ceil(cfg.bkv), f64::from(wave));
        let deals = (cfg.bkv / width) as f64;
        let (elems, t) = (rows * width as f64, depth as f64);
        let trip = |i: usize| {
            let hits = rows * self.lowered(cfg, i);
            let entered = 1.0 - (-hits).exp();
            if passes {
                // A vote on every deal of a trip some row enters, and a push
                // on each deal some row is dealt one below its `k`-th in.
                let dealt = deals * (1.0 - (-hits / deals).exp());
                return entered * deals * (elems * PASS_ELEM + wave * DEAL_LANE)
                    + dealt * (elems * (HIT_ELEM + t * PUSH_ELEM) + wave * DEAL_LANE);
            }
            let lambda = hits / elems;
            let rounds = (1.0 + lambda + (2.0 * lambda * elems.ln()).sqrt()).min(deals);
            let round = deals * elems * ROUND_ELEM + elems * t * PUSH_ELEM + wave * DEAL_LANE;
            entered * (deals * elems * DEAL_ELEM + wave * DEAL_LANE + rounds * round)
        };
        let walk: f64 = (0..tiles).map(trip).sum();
        let fact: f64 = (1..=depth + 1).map(|i| i as f64).product();
        let per_merge = (elems.powf(t) * fact).powf(1.0 / (t + 1.0));
        let (held, queued) = (cfg.list_slots(self.k) as f64, (width * depth) as f64);
        let sort = queued * queued.log2() * (queued.log2() + 1.0) / 2.0;
        let merge = rows * (sort + held * (held.log2() + 1.0)) * LIST_SLOT;
        let mut ops = Ops::of(Kind::Deal, walk).add(Kind::Merge, (rows * self.offers() / per_merge + 1.0) * merge);
        if let Some(q) = cfg.queue() {
            let stages = 1.0 + 2.0 * (q as f64).log2();
            let flush = (self.k.div_ceil(q) * q) as f64 * rows * stages * MERGE_SLOT;
            ops = ops.add(Kind::Merge, (self.offers() / ((held - queued) * QUEUE_FILLED) + 1.0) * flush);
        }
        ops
    }

    /// The listing's static program, in instructions a warp's code holds
    /// under `cfg` (a list of `k > 1` in registers, its lane queues set):
    /// the guarded bodies each deal (the round form's, or the pass form's
    /// dearer ones), the list's merge network a slot a stage
    /// ([`LIST_STAGE_I`]), the queues' sort ([`QUEUE_STAGE_I`]), a queued
    /// list's flush a slot ([`FLUSH_SLOT_I`]), and the fixed state work
    /// ([`LISTING_FIXED_I`]). What the claim diff holds a program to (within
    /// [`crate::rank::HOLDS_STATIC`]).
    ///
    /// They are not priced: the executed work [`Self::listing`] gates is per
    /// *element* (a body's instructions are mostly lane-local plumbing — the
    /// state, the `k`-th, the index — beside its elementwise chain over the
    /// deal's columns), and pricing the counted weights degrades the measured
    /// order. The decomposition pins the structure — the stage laws
    /// [`Self::listing`] already prices — and the fitted units stand as the
    /// calibration of issue efficiency they are declared to be.
    pub(crate) fn listing_static(&self, cfg: &NearestCfg) -> f64 {
        let LaneQueue { width, depth, passes } = cfg.lane_queue();
        let (width, depth) = (width.get(), depth.get());
        let deals = (cfg.bkv / width) as f64;
        let held = cfg.list_slots(self.k) as f64;
        let queued = (width * depth) as f64;
        let stages = |slots: f64| slots * (slots.log2() + 1.0);
        let sort = queued * queued.log2() * (queued.log2() + 1.0) / 2.0;
        (if passes { PASS_DEAL_I } else { ROUND_DEAL_I }) * deals
            + LIST_STAGE_I * stages(held)
            + QUEUE_STAGE_I * sort
            + cfg.queue().map_or(0.0, |q| FLUSH_SLOT_I * q as f64)
            + LISTING_FIXED_I
    }

    /// The scores a row offers its list over the candidates in random order:
    /// all of the first `k`, then the `t`-th with chance `k / t`.
    fn offers(&self) -> f64 {
        let (k, m) = (self.k as f64, self.m as f64);
        if m <= k { m } else { k * (1.0 + (m / k).ln()) }
    }

    /// Every config the ranking spans on `target`: every query block of up
    /// to [`NEAREST_WARPS`] warps owning one or two atom rows each, every
    /// candidate block, the rows resident or streamed at every depth chunk,
    /// every ring depth and unrolling.
    pub fn lattice(&self, target: &Target) -> Vec<NearestCfg> {
        self.span(target, &self.lists(target))
    }

    /// The list forms the lattice spans: a list in registers up to their
    /// most ([`REGISTER_K`]); a long one ([`LONG_FROM`] on) queued into the
    /// outputs and listed from a score matrix as well, the listings
    /// [filtered](SelectCfg::filter) where a row's trips are many to its
    /// list's slots ([`FILTER_GROUPS`]).
    fn lists(&self, target: &Target) -> Vec<Way> {
        if target.is_single_lane() {
            if self.k == 1 {
                return vec![Way::Registers, Way::Matrix(SelectCfg { warps: 1, queue: 1, filter: false }), Way::Gemv];
            }
            let registers = (self.k <= 16).then_some(Way::Registers);
            let filters =
                [false, true].into_iter().filter(|&f| !f || self.m >= FILTER_GROUPS * self.k * CANDIDATE_BLOCKS[0]);
            let selects = filters
                .map(|filter| SelectCfg { warps: 1, queue: 1, filter })
                .filter(|s| s.fits(self.k))
                .map(Way::Matrix);
            return registers.into_iter().chain(selects).chain([Way::Gemv]).collect();
        }
        let registers = (self.k <= REGISTER_K).then_some(Way::Registers);
        let long = self.k >= LONG_FROM;
        let queued = QUEUES.into_iter().filter(|&q| long && q.get() < self.k).map(Way::Queued);
        let filters =
            [false, true].into_iter().filter(|&f| !f || self.m >= FILTER_GROUPS * self.k * CANDIDATE_BLOCKS[0]);
        let selects =
            filters.flat_map(|filter| SELECT_QUEUES.map(|queue| SelectCfg { warps: SELECT_WARPS, queue, filter }));
        let selects = selects.filter(|s| long && s.fits(self.k)).map(Way::Matrix);
        registers.into_iter().chain(queued).chain(selects).collect()
    }

    /// Single-lane CPU lattice: `warps = 1` (`warp_rows = bq`), one-slot direct
    /// staging, `(bq, bkv, bk)` tiles sized to each available core's `dtype`
    /// atom (`Core::Warp` and, where present, `Core::Wide`), plus the
    /// direct-load thin-batch [`Way::Gemv`] candidate.
    fn single_lane_span(&self, target: &Target, lists: &[Way]) -> Vec<NearestCfg> {
        let chunk = 16 / self.dtype.bytes();
        let mut out = vec![];
        if lists.contains(&Way::Gemv) {
            let gemv_core =
                if target.geometry_on_dtype(Core::Wide, self.dtype).is_some() { Core::Wide } else { Core::Warp };
            if target.geometry_on_dtype(gemv_core, self.dtype).is_some()
                && (self.dtype != ScalarDType::Int8 || self.d <= INT8_GEMV_MAX_D)
            {
                out.push(NearestCfg {
                    bq: 1,
                    bkv: 1,
                    schedule: Schedule::ring(1, false),
                    warp_rows: 1,
                    bk: None,
                    splits: 1,
                    list: Way::Gemv,
                    lanes: None,
                    core: gemv_core,
                });
            }
        }
        for core in [Core::Warp, Core::Wide] {
            let Some(atom) = target.geometry_on_dtype(core, self.dtype) else { continue };
            let (am, an, ak) = (atom.m as usize, atom.n as usize, atom.k as usize);
            let bqs: Vec<usize> =
                if atom.reads_smem() { vec![am, 2 * am] } else { vec![(2 * am).max(4), (4 * am).max(8)] };
            let min_bkv = 16usize.next_multiple_of(an);
            let bkvs = [min_bkv, 2 * min_bkv, 4 * min_bkv];
            let mut bks: Vec<Option<usize>> = vec![None];
            for cand in [ak, 2 * ak, 4 * ak, 16, 32, 64, 128, 256] {
                if cand >= chunk && cand.is_multiple_of(ak) && cand.is_multiple_of(chunk) && !bks.contains(&Some(cand))
                {
                    bks.push(Some(cand));
                }
            }
            for &bq in &bqs {
                for bkv in bkvs {
                    for &bk in &bks {
                        for &list in lists {
                            if matches!(list, Way::Gemv) {
                                continue;
                            }
                            let cfg = NearestCfg {
                                schedule: Schedule::ring(1, false),
                                warp_rows: bq,
                                bk,
                                list,
                                core,
                                ..NearestCfg::new(bq, bkv, 1)
                            };
                            if self.k == 1 || matches!(list, Way::Matrix(_)) {
                                out.push(cfg);
                                continue;
                            }
                            if bq > am.max(16) || bkv > 32 {
                                continue;
                            }
                            let Some(sharing) = cfg.sharing(target, self.d, self.dtype) else { continue };
                            let width = sharing.max(4).min(bkv);
                            if let Some(width) = Pow2::new(width) {
                                let lanes = Some(LaneQueue { width, depth: LANE_DEPTHS[0], passes: false });
                                out.push(NearestCfg { lanes, ..cfg });
                            }
                        }
                    }
                }
            }
        }
        out
    }

    /// The tiles, depth chunks and pipelines the lattice spans each list
    /// form of [`Self::lists`] over: the body of [`Self::lattice`], handed
    /// the list forms to span (the bounds' fire-log prices what they cut
    /// over the same tiles).
    fn span(&self, target: &Target, lists: &[Way]) -> Vec<NearestCfg> {
        if target.is_single_lane() {
            return self.single_lane_span(target, lists);
        }
        let stages: &[usize] = if target.fill == Fill::CpAsync { &FA_STAGES } else { &NEAREST_STAGED };
        let mut out = vec![];
        for bq in QUERY_BLOCKS {
            for warp_rows in NEAREST_WARP_ROWS.into_iter().filter(|&r| bq.is_multiple_of(r)) {
                if bq / warp_rows > NEAREST_WARPS {
                    continue;
                }
                for bkv in CANDIDATE_BLOCKS {
                    // An 8-bit chunk as many bytes deep as a 16-bit one.
                    for bk in NEAREST_DEPTHS.map(|bk| bk.map(|bk| bk * 2 / self.dtype.bytes())) {
                        for &stages in stages {
                            for unroll in [false, true] {
                                for &list in lists {
                                    let cfg = NearestCfg::new(bq, bkv, stages);
                                    let schedule = Schedule::ring(stages, unroll);
                                    let cfg = NearestCfg { schedule, warp_rows, bk, list, ..cfg };
                                    if self.k == 1 || matches!(list, Way::Matrix(_)) {
                                        out.push(cfg);
                                        continue;
                                    }
                                    // Lane queues as wide as the lanes a row spreads over or
                                    // twice, dealing a trip's scores in at most `MOST_DEALS`.
                                    let Some(sharing) = cfg.sharing(target, self.d, self.dtype) else { continue };
                                    let narrowest = sharing.max(bkv / MOST_DEALS).max(2);
                                    let widths = [narrowest, 2 * narrowest].into_iter().filter(|&w| w <= bkv);
                                    for width in widths.filter_map(Pow2::new) {
                                        for depth in LANE_DEPTHS {
                                            let ways = [false, true]
                                                .into_iter()
                                                .filter(|&p| !p || bkv / width.get() >= PASS_DEALS);
                                            for passes in ways {
                                                let lanes = Some(LaneQueue { width, depth, passes });
                                                out.push(NearestCfg { lanes, ..cfg });
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        out
    }

    /// The [`lattice`](Self::lattice)'s configs that run this problem on the
    /// planner's target, cheapest first, then by fewer registers. A list of
    /// `k > 1` is priced at its [split](Planner::nearest_split) where that
    /// is cheaper, as the tuner times it.
    pub(crate) fn ranked(&self, planner: &Planner) -> Vec<NearestCfg> {
        let feasible = planner.feasible(self);
        let count = feasible.len();
        // A split shares a tile's feasibility: its claim prices it.
        let split = |f: &Feasible<NearestCfg>, whole: f64| {
            let splits = planner.nearest_split(self, &f.cfg).filter(|_| self.k > 1);
            let split = splits.and_then(|splits| {
                planner.price_of(self, &Feasible { cfg: NearestCfg { splits, ..f.cfg }, regs: f.regs })
            });
            split.map_or(whole, |(ns, _)| ns.min(whole))
        };
        let mut admitted: Vec<(f64, u32, NearestCfg)> = feasible
            .iter()
            .filter_map(|f| planner.price_of(self, f).map(|(cost, regs)| (split(f, cost), regs, f.cfg)))
            .collect();
        // A score matrix's listing costs alike whatever its product's tile:
        // the cheapest few products a listing.
        admitted.sort_by(|a, b| a.0.total_cmp(&b.0));
        let gather = tracing::enabled!(target: crate::ops::PLAN, tracing::Level::DEBUG);
        let mut matrix = Vec::new();
        let mut products: HashMap<SelectCfg, HashSet<NearestCfg>> = HashMap::new();
        admitted.retain(|&(ns, _, c)| {
            let Some(select) = c.select() else { return true };
            let tiles = products.entry(select).or_default();
            if tiles.len() < MATRIX_TILES {
                tiles.insert(c.tile());
            }
            let keep = tiles.contains(&c.tile());
            if !keep && gather {
                matrix.push(ns);
            }
            keep
        });
        let ranked = sorted(self, admitted, count);
        if gather && let Some(&(kept, ..)) = ranked.first() {
            fired("MATRIX_TILES", &matrix, kept);
            self.cut(planner, kept);
        }
        ranked.into_iter().map(|(_, _, c)| c).collect()
    }

    /// The fire-log of the bounds that cut whole variant families out of
    /// the lattice, `kept` the ranking's best: what [`LONG_FROM`],
    /// [`FILTER_GROUPS`] and [`PASS_DEALS`] cut, priced by admitting the cut
    /// candidates over the tiles [`Self::span`] walks. [`REGISTER_K`] and
    /// [`MOST_DEALS`] also reject in [`Self::admit`], so what they cut
    /// cannot be priced by it; only run with the plan log's debug level on.
    fn cut(&self, planner: &Planner, kept: f64) {
        let target = &planner.device.target;
        let price = |forms: Vec<Way>| {
            self.span(target, &forms)
                .into_iter()
                .filter_map(|c| self.admit(planner, &c).ok().map(|(ns, _)| ns))
                .collect::<Vec<_>>()
        };
        // The queued and score-matrix forms under LONG_FROM.
        let select_warps = if target.is_single_lane() { 1 } else { SELECT_WARPS };
        if self.k < LONG_FROM {
            let queued = QUEUES.into_iter().filter(|&q| q.get() < self.k).map(Way::Queued);
            let selects = SELECT_QUEUES
                .into_iter()
                .map(|queue| SelectCfg { warps: select_warps, queue, filter: false })
                .filter(|s| s.fits(self.k))
                .map(Way::Matrix);
            fired("LONG_FROM", &price(queued.chain(selects).collect()), kept);
        }
        // The filtered listings under FILTER_GROUPS' trip count; where
        // LONG_FROM already cut every form, they are its cut, not this one's.
        if self.k >= LONG_FROM && self.m < FILTER_GROUPS * self.k * CANDIDATE_BLOCKS[0] {
            let filtered = SELECT_QUEUES
                .into_iter()
                .map(|queue| SelectCfg { warps: select_warps, queue, filter: true })
                .filter(|s| s.fits(self.k))
                .map(Way::Matrix)
                .collect();
            fired("FILTER_GROUPS", &price(filtered), kept);
        }
        // The pass variant of every dealt config PASS_DEALS skipped.
        let passes: Vec<f64> = self
            .lattice(target)
            .into_iter()
            .filter_map(|c| {
                let lanes = c.lanes.filter(|l| !l.passes && c.bkv / l.width.get() < PASS_DEALS)?;
                let twin = NearestCfg { lanes: Some(LaneQueue { passes: true, ..lanes }), ..c };
                self.admit(planner, &twin).ok().map(|(ns, _)| ns)
            })
            .collect();
        fired("PASS_DEALS", &passes, kept);
    }
}

impl Family for NearestProblem {
    type Cfg = NearestCfg;
    /// The depth, the element type and the scores a row keeps.
    type Static = (usize, ScalarDType, usize);

    fn statics(&self) -> Self::Static {
        (self.d, self.dtype, self.k)
    }

    fn lattice(&self, target: &Target) -> Vec<NearestCfg> {
        NearestProblem::lattice(self, target)
    }

    fn feasible(cfg: &NearestCfg, target: &Target, statics: &Self::Static) -> Result<u32, TargetRejected> {
        NearestProblem::feasible(cfg, target, statics)
    }

    fn kept(planner: &Planner) -> &Kept<Self::Static, NearestCfg> {
        &planner.nearest_feasible
    }

    fn claim(&self, planner: &Planner, cfg: &NearestCfg, regs: u32) -> Result<Claim, Rejected> {
        NearestProblem::claim(self, planner, cfg, regs)
    }
}

impl Planner {
    /// Every config of the nearest-candidate problem `p`, the cheapest first.
    pub(crate) fn nearest_ranked(&self, p: NearestProblem) -> Arc<[NearestCfg]> {
        if p.n * p.m * p.d * p.k == 0 {
            return Arc::new([]);
        }
        cached(&self.nearest, p, || p.ranked(self))
    }

    /// The candidates of `admitted` (the shortlist of
    /// [`Self::nearest_ranked`] for `p`): each split its
    /// [`Self::nearest_split`] ways where it splits,
    /// else whole, and the first whole as well, so a shape no split serves
    /// is timed (timing every tile both ways would double the tuning for
    /// little).
    pub(crate) fn nearest_splits(&self, p: &NearestProblem, admitted: &[NearestCfg]) -> Vec<NearestCfg> {
        let split = |c: &NearestCfg| self.nearest_split(p, c).map(|splits| NearestCfg { splits, ..*c });
        let whole = |i: usize, c: &NearestCfg, split: bool| (!split || i == 0).then_some(*c);
        admitted.iter().enumerate().flat_map(|(i, c)| [split(c), whole(i, c, split(c).is_some())]).flatten().collect()
    }

    /// The shares a query block of `cfg` splits the candidates of `p` into, if
    /// any: a power of two, each share [`SPLIT_TILES`] candidate tiles at
    /// least for each score a row keeps (every share fills its list again),
    /// enough that the blocks in flight (every SM's resident ones) span the
    /// query blocks they walk at once. Streamed, those are a group
    /// of the config's raster ([`NearestCfg::order`]), so the blocks share their
    /// query and candidate lines as a GEMM's grouped tiles do: whole, a
    /// block's own query rows fall out of the cache between its candidate
    /// tiles.
    /// Resident, a block reads its rows once and only a grid of fewer blocks
    /// than SMs splits, a block an SM.
    ///
    /// A score matrix splits as a least does, each share storing its own
    /// scores, where its query blocks are fewer than the SMs. A list of `k >
    /// 1` (in registers or queued) splits as the model prices cheapest
    /// ([`NearestProblem::admit`]: a few query blocks over many candidates leave SMs
    /// idle, against every share's list filled again and the merge of the
    /// shares), streamed up to [`REREAD_K`] at
    /// least as the rereads split, which the model does not see.
    pub(crate) fn nearest_split(&self, p: &NearestProblem, cfg: &NearestCfg) -> Option<usize> {
        if cfg.is_gemv() {
            return None;
        }
        let (target, d) = (&self.device.target, p.d);
        let blocks = p.n.div_ceil(cfg.bq);
        // A score matrix splits only to fill SMs its query blocks leave
        // idle: split over many rows, its larger tiles spill.
        if cfg.select().is_some() && blocks >= self.sms() {
            return None;
        }
        let (flight, rows) = match cfg.bk {
            Some(_) => {
                let regs = cfg.registers(target, d, p.k, p.dtype)?;
                let resident = self.resident(cfg.smem_bytes(d, p.dtype), regs, cfg.warps() as usize);
                (self.sms() * resident.max(1), cfg.order().group(blocks))
            }
            None => (self.sms(), blocks),
        };
        // A score matrix's shares store their own scores: none fills a list.
        let per = if cfg.select().is_some() { 1 } else { p.k };
        let most = prev_power_of_two(p.m.div_ceil(cfg.bkv) / (SPLIT_TILES * per));
        let fill = flight.div_ceil(rows).next_power_of_two().min(most);
        if per == 1 || most < 2 {
            return (fill > 1).then_some(fill);
        }
        let cost = |splits| p.admit(self, &NearestCfg { splits, ..*cfg }).ok().map(|(ns, _)| ns);
        let priced = (0..=most.ilog2()).map(|b| 1 << b).filter_map(|s| cost(s).map(|ns| (ns, s)));
        let priced = priced.min_by(|a, b| a.0.total_cmp(&b.0)).map_or(1, |(_, s)| s);
        let splits = if cfg.bk.is_some() && p.k <= REREAD_K { fill.max(priced) } else { priced };
        if tracing::enabled!(target: crate::ops::PLAN, tracing::Level::DEBUG)
            && let Some(kept) = cost(splits)
        {
            // SPLIT_TILES keeps every share `SPLIT_TILES` candidate tiles at
            // least: the counts past `most`, against the count kept.
            let past: Vec<f64> =
                (most.ilog2() + 1..=p.m.div_ceil(cfg.bkv).ilog2()).flat_map(|b| cost(1 << b)).collect();
            fired("SPLIT_TILES", &past, kept);
            // REREAD_K: the fill the rereads would share the bound held
            // back for a longer list.
            if cfg.bk.is_some()
                && p.k > REREAD_K
                && fill > priced
                && let Some(ns) = cost(fill)
            {
                fired("REREAD_K", &[ns], kept);
            }
        }
        (splits > 1).then_some(splits)
    }

    /// The depth a nearest kernel over `dtype` runs `d` at: a multiple of
    /// its matrix core's depth and 16-byte fill chunks, the columns past `d`
    /// zero.
    pub fn nearest_depth(&self, d: usize, dtype: ScalarDType) -> Option<usize> {
        let align = (self.device.target.geometry_of(dtype)?.k as usize).max(16 / dtype.bytes());
        Some(d.next_multiple_of(align))
    }
}
