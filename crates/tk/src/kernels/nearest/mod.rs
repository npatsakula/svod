//! Each query row's cheapest candidate: one `x·cᵀ` product per candidate
//! tile on the matrix core, its scores folded into a carried running minimum
//! and its candidate index rather than a softmax. The query rows stay
//! resident in registers while candidate tiles stream through a shared ring,
//! or, at a depth the registers cannot hold, both stream along the depth
//! through the GEMM's K pipeline once per candidate tile. The candidates may
//! split over several blocks per query block, each leaving a partial least
//! and index (or list) that [`nearest_merge`] folds. A row's `k` least are a list in
//! registers fed by its lanes' queues, or past what they hold a register
//! queue merged into the rest held in the outputs; or the kernel stores the
//! scores as a matrix, block by block, whose rows [`nearest_select`] lists a
//! warp each.

mod bitonic;
mod gemv;
mod merge;
mod rescore;
mod search;
mod select_simt;
mod select_single_lane;

use svod_dtype::ScalarDType;

use super::attention::WARP_ROWS;
use super::gemm::TileOrder;
use super::{Admits, Admitted, Spec};
use crate::build::*;
use crate::ir::*;
use crate::ops::config::{NearestProblem, Planner, Rejected};

pub use self::gemv::{GEMV_MAX_ROWS, INT8_GEMV_MAX_D, nearest_gemv, nearest_gemv_for};
pub(crate) use self::merge::LIST_WARPS;
pub use self::merge::{NearestMergeSpec, nearest_merge, nearest_merge_for};
pub(crate) use self::rescore::RESCORE_WARPS;
pub use self::rescore::{RescoreSpec, nearest_rescore, nearest_rescore_for};
pub use self::search::nearest;

/// The tune store keys by this text.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct NearestCfg {
    /// Query rows per block.
    pub bq: usize,
    /// Candidates per trip.
    pub bkv: usize,
    /// The ring over the candidate tiles.
    pub schedule: Schedule,
    /// Query rows a warp owns: [`WARP_ROWS`] or a multiple, every candidate
    /// fragment read from the ring feeding that many rows.
    pub warp_rows: usize,
    /// The depth a trip streams of the query rows and of the candidates
    /// alike, a candidate tile's product accumulated over `⌈d / bk⌉` trips;
    /// `None`: the rows stay resident and a trip streams candidates whole.
    pub bk: Option<usize>,
    /// The blocks a query block's candidate tiles split over, each folding
    /// an even share of them into a partial least and index; 1: one block
    /// folds them all.
    pub splits: usize,
    /// Where a row's `k` least are kept.
    pub list: Way,
    /// How the lanes queue a row's candidates in front of its list (`k > 1`
    /// listed by the kernel itself); `None` at `k = 1`.
    pub lanes: Option<LaneQueue>,
    /// Matrix core executing the inner product (`Core::Warp` by default;
    /// `Core::Wide` lets single-lane CPUs pick per-core SIMD over a shared
    /// streaming matrix engine).
    pub core: crate::atoms::Core,
}

/// Where a row's `k` least scores are kept.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Way {
    /// All `k` in a register list.
    #[default]
    Registers,
    /// A register list of this many (below `k`), merged into the rest of
    /// the `k` held in the outputs whenever some row of the warp fills its
    /// own.
    Queued(Pow2),
    /// The scores stored as a matrix ([`nearest`] over a block of the
    /// candidates), whose rows [`nearest_select`] lists under this config.
    Matrix(SelectCfg),
    /// Direct-load thin-batch CPU score matrix ([`nearest_gemv`]) listed by
    /// single-lane [`nearest_select_for`], avoiding tile padding and Smem staging.
    Gemv,
}

/// A power of two, held as its exponent.
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Pow2(u8);

impl Pow2 {
    /// `v` where it is a power of two.
    pub const fn new(v: usize) -> Option<Self> {
        if v.is_power_of_two() { Some(Self(v.trailing_zeros() as u8)) } else { None }
    }

    /// `v`, which is a power of two.
    pub const fn of(v: usize) -> Self {
        Self::new(v).expect("a power of two")
    }

    pub const fn get(self) -> usize {
        1 << self.0
    }
}

impl std::fmt::Debug for Pow2 {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.get().fmt(f)
    }
}

/// A row's queues in front of its list: each lane holding a row deals out
/// its columns of a trip's scores a register at a time and queues those
/// below the row's `k`-th, `depth` deep, until some lane's queue is full and
/// the warp merges every queue into its rows' lists.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct LaneQueue {
    /// A row's queues side by side, the columns a deal takes of a row: a
    /// multiple of the lanes a product spreads a row over, so a deal renames
    /// registers.
    pub width: Pow2,
    /// The scores a queue holds.
    pub depth: Pow2,
    /// A trip's scores offered a deal at a time in passes, each stopping
    /// at a deal some full queue would take another of; else in rounds of
    /// each lane's least not yet offered. Rounds vote less, but hold a
    /// trip's deals as they go, so they hold more registers than passes.
    pub passes: bool,
}

impl LaneQueue {
    /// As wide as the lanes CUDA's and RDNA's swapped products spread a row
    /// over, or more: what a list config without its own takes.
    pub const PORTABLE: Self = Self { width: Pow2::of(4), depth: Pow2::of(2), passes: false };
}

/// The list configs [`nearest`] cannot build, whatever the target: the
/// planner leaves them out as ones that do not lower
/// ([`crate::ops::config::TargetRejected::Lowers`]), so no
/// [`Admitted`] spec carries one.
#[derive(Clone, Copy, Debug, PartialEq, Eq, snafu::Snafu)]
pub enum Invalid {
    #[snafu(display("a queue of {queue:?} below a list of {k}: from 2"))]
    Queue { queue: Pow2, k: usize },
    #[snafu(display("{select:?} lists {k}: a lane's queue, a power of two, fits the list's runs of {LANES}"))]
    Select { select: SelectCfg, k: usize },
    #[snafu(display("lane queues {lanes:?} dealing {bkv} candidates: wider than a column, dealing them whole"))]
    Lanes { lanes: LaneQueue, bkv: usize },
}

impl NearestCfg {
    /// Whether [`nearest`] keeps `k` scores a row under this config: a
    /// queue is from 2 below `k`, a score matrix's listing fits `k`
    /// ([`SelectCfg::fits`]), and a list's lane queues are past one wide,
    /// dealing a trip's candidates whole.
    pub fn lists(&self, k: usize) -> Result<(), Invalid> {
        match self.list {
            Way::Queued(queue) if !(2..k).contains(&queue.get()) => return Err(Invalid::Queue { queue, k }),
            Way::Matrix(select) if select.fits(k) => return Ok(()),
            Way::Matrix(select) => return Err(Invalid::Select { select, k }),
            Way::Gemv => return Ok(()),
            Way::Registers | Way::Queued(_) => {}
        }
        let lanes = self.lane_queue();
        let width = lanes.width.get();
        let dealt = width > 1 && self.bkv.is_multiple_of(width);
        if k > 1 && !dealt {
            return Err(Invalid::Lanes { lanes, bkv: self.bkv });
        }
        Ok(())
    }

    /// The raster a split kernel's blocks walk its query blocks (rows) and
    /// shares (columns) in: the GEMM's default, which no lattice searches.
    pub const fn order(&self) -> TileOrder {
        TileOrder::DEFAULT
    }

    pub const fn new(bq: usize, bkv: usize, stages: usize) -> Self {
        Self {
            bq,
            bkv,
            schedule: Schedule::ring(stages, false),
            warp_rows: WARP_ROWS,
            bk: None,
            splits: 1,
            list: Way::Registers,
            lanes: None,
            core: crate::atoms::Core::Warp,
        }
    }

    /// The lowering configured for this config's matrix core.
    pub fn lowering(&self, device: &crate::atoms::Device) -> crate::lower::Lowering {
        crate::lower::Lowering { core: self.core, ..crate::lower::Lowering::new(device) }
    }

    /// Rows and candidates both streamed `bk` deep a trip.
    pub const fn streamed(bq: usize, bkv: usize, bk: usize, stages: usize) -> Self {
        Self { bk: Some(bk), ..Self::new(bq, bkv, stages) }
    }

    pub fn warps(&self) -> u32 {
        (self.bq / self.warp_rows) as u32
    }

    pub fn stages(&self) -> usize {
        self.schedule.stages()
    }

    pub fn unroll(&self) -> bool {
        self.schedule.unroll()
    }

    /// The queue a queued list holds in registers.
    pub fn queue(&self) -> Option<usize> {
        match self.list {
            Way::Queued(q) => Some(q.get()),
            _ => None,
        }
    }

    /// How a score matrix's rows are listed, where the scores are one.
    pub fn select(&self) -> Option<SelectCfg> {
        match self.list {
            Way::Matrix(s) => Some(s),
            _ => None,
        }
    }

    /// Whether this config uses the direct-load thin-batch CPU GEMV path
    /// ([`Way::Gemv`]).
    pub fn is_gemv(&self) -> bool {
        matches!(self.list, Way::Gemv)
    }

    /// The lane queues a list takes ([`LaneQueue::PORTABLE`] unless set).
    pub fn lane_queue(&self) -> LaneQueue {
        self.lanes.unwrap_or(LaneQueue::PORTABLE)
    }

    /// The slots of a list of `k` a row holds in registers: queued, the
    /// queue's, else the list's in whole pairs of the lane queues' width, a
    /// power of two.
    pub fn list_slots(&self, k: usize) -> usize {
        self.queue().unwrap_or(k.next_power_of_two().max(self.lane_queue().width.get()))
    }

    /// Static shared memory in bytes of operands of `dtype` at depth `d`:
    /// the candidate ring, or streamed, the ring of both operands' chunks
    /// (zero for direct-load [`Way::Gemv`]).
    pub fn smem_bytes(&self, d: usize, dtype: ScalarDType) -> usize {
        if self.is_gemv() {
            return 0;
        }
        let bytes = dtype.bytes();
        match self.bk {
            None => self.stages() * self.bkv * d * bytes,
            Some(bk) => self.stages() * (self.bq + self.bkv) * bk * bytes,
        }
    }
}

/// What a pair `(i, j)` scores before its floors.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Metric {
    /// `|x_i − c_j|²`, as `|x_i|² + |c_j|² − 2·x_i·c_j` (a rounding may
    /// leave it a little under zero).
    #[default]
    SquaredL2,
    /// `|c_j|² − 2·x_i·c_j`: the squared distance less the row's own
    /// `|x_i|²`, which orders a row's candidates alike (an assignment).
    ShiftedL2,
    /// `|x_i − c_j|`, the squared distance clamped at zero.
    L2,
    /// `−x_i·c_j`: the largest inner product is the least score.
    NegDot,
}

impl Metric {
    /// Whether the candidates' squared norms are an input.
    pub fn col_norms(self) -> bool {
        self != Metric::NegDot
    }

    /// Whether the rows' squared norms are an input.
    pub fn row_norms(self) -> bool {
        matches!(self, Metric::SquaredL2 | Metric::L2)
    }
}

/// Lower bounds on the scores: `score = max(metric, row_floor[i],
/// col_floor[j])`, either side optional.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Floors {
    /// An `[n]` f32 floor per row.
    pub row: bool,
    /// An `[m]` f32 floor per candidate.
    pub col: bool,
}

/// The rows of `x [n, d]` against the candidates `c [m, d]`, `d` a multiple
/// of the matrix core's depth (zero columns pad it exactly); a streamed
/// config's last chunk may overhang it. A kernel runs it under a config
/// admitted for it ([`NearestSpec::admitted`]).
#[derive(Clone, Debug, PartialEq)]
pub struct NearestSpec {
    pub n: usize,
    pub m: usize,
    pub d: usize,
    /// The element type of `x` and `c`, the kernel's: 16-bit floats or
    /// 8-bit integers.
    pub dtype: ScalarDType,
    pub metric: Metric,
    pub floors: Floors,
    /// `[n]` and `[m]` i32 group ids: a pair of equal ids is skipped (a
    /// self-join under groups skips `j = i` with them).
    pub groups: bool,
    /// The least scores a row keeps, ascending; 1: its least alone.
    pub k: usize,
    /// The rows and the list length a launch binds, where they vary: `n`
    /// and `k` are then their bounds.
    pub live: Live,
}

impl Spec for NearestSpec {
    type Cfg = NearestCfg;
}

impl Admits for NearestSpec {
    type Problem = NearestProblem;

    fn problem(&self) -> NearestProblem {
        let NearestSpec { n, m, d, dtype, metric, floors, groups, k, .. } = *self;
        NearestProblem { n, m, d, dtype, metric, floors, groups, k }
    }
}

impl NearestSpec {
    /// `cfg` [admitted](Admitted) for this search on `planner`, or why it is
    /// not.
    pub fn admitted(self, planner: &Planner, cfg: NearestCfg) -> Result<Admitted<'_, Self>, Rejected> {
        self.admit(planner, cfg)
    }
}

/// What a launch binds by name where a dim varies: a symbolic dim's bound
/// variable, its spec's dim then the variable's bound (or a panel of it).
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct Live {
    /// The query rows and the first one a launch takes: it launches the
    /// blocks of those past it, at most its spec's `n`, one where the
    /// variable ends before it; the per-row inputs hold the variable's bound
    /// from row 0.
    pub rows: Option<(Var, usize)>,
    /// The scores a row keeps, its bound past 1: a list held for the bound,
    /// voting on and ending at the live length.
    pub k: Option<Var>,
}

impl Live {
    /// The rows the per-row inputs hold, a launch taking at most `n`.
    pub(super) fn held(&self, n: usize) -> usize {
        self.rows.as_ref().map_or(n, |(v, _)| v.max as usize)
    }

    /// The first row of the per-row inputs a launch takes.
    pub(super) fn from(&self) -> usize {
        self.rows.as_ref().map_or(0, |(_, from)| *from)
    }

    /// The rows a launch of at most `n` takes, where they vary.
    pub(super) fn rows<'k>(&self, k: &mut Kernel<'k>, n: usize) -> Option<Sc<'k>> {
        let (v, from) = self.rows.as_ref()?;
        let mut rows = k.var(v.name.clone(), v.min, v.max);
        if *from > 0 {
            rows = (rows - *from).max(0);
        }
        if (v.max as usize).saturating_sub(*from) > n {
            rows = rows.min(n);
        }
        Some(rows)
    }

    /// The scores a row keeps, where they vary.
    pub(super) fn k<'k>(&self, k: &mut Kernel<'k>) -> Option<Sc<'k>> {
        self.k.as_ref().map(|v| k.var(v.name.clone(), v.min, v.max))
    }
}

/// The most candidates a kernel ranks: the running index is held in f32,
/// exact below 2^24.
pub(crate) const MAX_CANDIDATES: usize = 1 << 24;

/// How [`nearest_select`] lists a score matrix's rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SelectCfg {
    /// Rows a block lists, a warp each.
    pub warps: u32,
    /// The scores a lane queues below its row's `k`-th before the warp
    /// merges its lanes' queues into the row's list.
    pub queue: usize,
    /// The scores [filtered](SelectSpec::filter) by the `k`-th least of
    /// their trips' leasts, which the score matrix's [`nearest`] stores
    /// beside them.
    pub filter: bool,
}

impl SelectCfg {
    /// The scores a lane reads a step on a target of `wave` lanes:
    /// [`SELECT_WIDE`] at most, half its queue, so a merge leaves room for
    /// several steps; one where a wave holds more than a row's [`LANES`].
    pub fn wide(&self, wave: u32) -> usize {
        match wave as usize > LANES {
            true => 1,
            false => SELECT_WIDE.min(self.queue / 2).max(1),
        }
    }

    /// Whether it lists `k` scores a row: a lane's queue (a power of two)
    /// fits the list's runs of [`LANES`].
    pub fn fits(&self, k: usize) -> bool {
        self.queue.is_power_of_two() && self.queue <= select_runs(k) && self.warps.is_power_of_two()
    }
}

/// The trips whose leasts a filtered score matrix stores at once: 8 a
/// row, one 32-byte sector.
pub(super) const MINS_RUN: usize = 8;

/// The scores a lane of [`nearest_select`] reads a step at most, one vector
/// load.
const SELECT_WIDE: usize = 4;

/// Search bound: the most scores a block of a score matrix holds where the
/// device's memory is not known (1 GiB of them).
pub(crate) const SCRATCH: usize = 1 << 28;

/// Search bound: the share of device memory a block of a score matrix takes
/// at most.
const SCRATCH_SHARE: u64 = 8;

/// The most scores a block of a score matrix holds on a device of `memory`
/// bytes: an eighth of it, else [`SCRATCH`].
pub fn scratch(memory: Option<u64>) -> usize {
    memory.map_or(SCRATCH, |bytes| usize::try_from(bytes / SCRATCH_SHARE / 4).unwrap_or(usize::MAX))
}

/// The rows and candidates of each block a score matrix of `n` rows by `m`
/// candidates (tiles of `cfg`, `k` scores a row) is computed and listed
/// in, a block holding `scratch` scores at most: whole rows of candidates
/// where it holds them, else as many candidates as it holds of every row, at
/// least `8·k` (each block reads and writes a list a row), and then as many
/// rows as it holds of them.
pub(crate) fn select_blocks(n: usize, m: usize, k: usize, cfg: &NearestCfg, scratch: usize) -> (usize, usize) {
    let cols = m.min((scratch / n).max(8 * k).next_multiple_of(cfg.bkv));
    let rows = n.min((scratch / cols).max(cfg.bq) / cfg.bq * cfg.bq);
    (rows, cols)
}

/// A warp's lanes, which a row's list spreads over in [`nearest_select`], a
/// run of the list a register of each.
pub const LANES: usize = 32;

/// The runs of [`LANES`] slots a list of `k` is held in: `k` up to a power
/// of two.
pub(crate) fn select_runs(k: usize) -> usize {
    k.next_power_of_two().max(LANES) / LANES
}

/// A block of a score matrix listed into its rows' lists.
#[derive(Clone, Debug, PartialEq)]
pub struct SelectSpec {
    pub n: usize,
    /// Scores a row holds.
    pub cols: usize,
    pub k: usize,
    pub metric: Metric,
    /// The lists start empty, else from the inputs `score_in` and
    /// `index_in` (in the units the scores are compared in).
    pub first: bool,
    pub cfg: SelectCfg,
    /// The rows and the list length a launch binds, where they vary (its
    /// inputs and outputs the panel's own).
    pub live: Live,
    /// The scores a lane reads a step ([`SelectCfg::wide`]).
    pub wide: usize,
    /// The candidates of a group whose least the inputs hold, where a step
    /// of [`LANES`] scores none of whose groups' least is at most a row's
    /// bound is passed over unread.
    pub filter: Option<usize>,
    /// The blocks a row's steps split over, each listing an even share of
    /// them into lists [`nearest_merge`] folds; 1: one block lists them
    /// all.
    pub shares: usize,
}

impl SelectSpec {
    /// The steps a row's scores take.
    pub fn steps(&self) -> usize {
        self.cols.div_ceil(LANES * self.wide)
    }

    /// The groups of [`Self::filter`]'s width a row's scores fall in.
    pub fn groups(&self) -> Option<usize> {
        self.filter.map(|g| self.cols.div_ceil(g))
    }
}

/// Each row's `k` least of `scores [n, cols]` (as a score-matrix
/// [`nearest`] leaves them, compared units, `+∞` for pairs skipped) and,
/// unless `first`, the lists `score_in [n, k]` and `index_in [n, k]` hold,
/// with their indices, into `score` and `index`: ascending, an equal score at the smaller index,
/// `+∞` at −1 past the admissible candidates. `chunk [2]` (i32) is the
/// first column's candidate index and whether the lists are left in the
/// metric's units (else in the units compared). A warp
/// lists a row, holding its list in registers, runs of [`LANES`] slots a
/// lane each; a lane queues the scores below the row's `k`-th of its
/// column, and whenever some lane fills its queue the warp sorts them all
/// and merges them into the list (a bitonic merge of the list and the
/// queues reversed).
///
/// [Filtered](SelectSpec::filter), the inputs go on with `mins [n, groups]`,
/// each row's least of every `g` columns (a score-matrix [`nearest`]'s
/// trips'), and `bound [n, k]`, lists whose `k`-th score (the live
/// length's) bounds the row's `k`-th from above: only a score at most it is
/// offered, and a step none of whose groups' least is at most it is passed
/// over unread (whatever the list's `k`-th, so which steps a row reads is
/// its own). The `k` least of the groups'
/// leasts are `k` candidates, so their `k`-th is such a bound, and each of
/// a row's `k` least lies in a group whose least is at most it.
///
/// [Shared](SelectSpec::shares) (the lists starting empty), grid y takes an
/// even share of a row's steps, and the outputs are `score_part` and
/// `index_part`, [`share_stride`] apart: each share's lists in the units
/// compared, for [`nearest_merge`].
pub fn nearest_select(spec: &SelectSpec) -> Program {
    nearest_select_for(spec, false)
}

/// [`nearest_select`] with an explicit single-lane CPU fast path (`single_lane
/// = true`): keeps the row's sorted `k` list in registers (`k <= 32`) or L1d
/// stack memory (`Smem`), scans scores in 16-wide SIMD chunks with a threshold
/// pre-filter, and uses a pure vectorized argmin scan at `k = 1`.
pub fn nearest_select_for(spec: &SelectSpec, single_lane: bool) -> Program {
    if single_lane {
        return Kernel::record("nearest_select", |k| select_single_lane::select_body_single_lane(k, spec));
    }
    Kernel::record("nearest_select", |k| select_simt::select_body(k, spec))
}

/// Search bound: the rows a `k = 1` merge block folds, one warp's, and the
/// stride a split's shares land at — one pick the lattice does not search.
pub(super) const MERGE_ROWS: usize = 256;

/// The elements one share's partial results of `n` rows span: whole merge
/// blocks, so every share starts where the merge's vector loads may (a
/// misaligned one faults on CUDA).
pub(crate) fn share_stride(n: usize) -> usize {
    n.next_multiple_of(MERGE_ROWS)
}

/// `0.5 * v` in `v`'s tile shape.
pub(super) fn half_f32<'k>(k: &mut Kernel<'k>, v: Regs<'k, F32>) -> Regs<'k, F32> {
    let h = k.fill::<F32>(k.shape(v), Const::Float(0.5));
    k.binary(v, h, BinaryOp::Mul)
}

/// Convert a score floor into the halved units compared by `nearest` / `nearest_gemv`.
pub(super) fn floor_in_units<'k>(k: &mut Kernel<'k>, f: Regs<'k, F32>, metric: Metric) -> Regs<'k, F32> {
    match metric {
        Metric::NegDot => f,
        Metric::SquaredL2 | Metric::ShiftedL2 => half_f32(k, f),
        Metric::L2 => {
            let zero = k.zeros::<F32>(k.shape(f));
            let f = k.binary(f, zero, BinaryOp::Max);
            let f = k.binary(f, f, BinaryOp::Mul);
            half_f32(k, f)
        }
    }
}

/// Shared pair-scoring epilogue turning an inner product `dot` into a score in
/// the compared units (halved for L2 metrics), applying optional norms, floors,
/// non-negative L2 clamping, and group exclusion (`+∞` when `same_group` holds).
#[allow(clippy::too_many_arguments)]
pub(super) fn score_from_dot<'k>(
    k: &mut Kernel<'k>,
    dot: Regs<'k, F32>,
    metric: Metric,
    floors: Floors,
    c_sq_half: Option<Regs<'k, F32>>,
    x_sq_half: Option<Regs<'k, F32>>,
    col_floor: Option<Regs<'k, F32>>,
    row_floor: Option<Regs<'k, F32>>,
    same_group: Option<Regs<'k, Bool>>,
) -> Regs<'k, F32> {
    let shape = k.shape(dot);
    let mut s = match c_sq_half {
        Some(csq) => k.binary(csq, dot, BinaryOp::Sub),
        None => k.unary(dot, UnaryOp::Neg),
    };
    if let Some(xsq) = x_sq_half {
        s = k.binary(s, xsq, BinaryOp::Add);
    }
    if let Some(cf) = col_floor {
        s = k.binary(s, cf, BinaryOp::Max);
    }
    if let Some(rf) = row_floor {
        s = k.binary(s, rf, BinaryOp::Max);
    }
    // A floor clamps the distance already.
    if metric == Metric::L2 && floors == Floors::default() {
        let zero = k.zeros::<F32>(shape);
        s = k.binary(s, zero, BinaryOp::Max);
    }
    if let Some(same) = same_group {
        let skipped = k.fill::<F32>(shape, Const::Float(f64::INFINITY));
        s = k.where_(same, skipped, s);
    }
    s
}
