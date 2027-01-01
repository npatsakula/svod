//! `c = scale·act(a·bᵀ + bias) + residual` (or `scale·act(gate)·up` for a
//! gated weight) as a K-streaming block pipeline with the epilogue on the f32
//! accumulator.

use std::fmt;
use std::num::NonZeroUsize;

use super::{
    Act, Admits, Admitted, Batch, FlatRows, LiveRows, PerBatch, Spec, Window, Windows, affine, batch_offset, bound,
    konst, launched, live_bound, load_f32,
};
use crate::atoms::{Core, Device, PanelPackKind};
use crate::build::*;
use crate::ir::*;
use crate::lower::Lowering;
use crate::lower::emit::cpu::simd::simd_pack_k_step;
use crate::ops::config::{GemmProblem, Planner, Rejected, ShapeRejected};

/// What runs on the accumulator before the single rounding at the store.
#[derive(Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct Epilogue {
    /// A `[n]` (`[2n]` gated) bias parameter.
    pub bias: bool,
    pub act: Act,
    /// The weight is `[2n, k]`, gate rows over up rows; the output is
    /// `act(gate)·up` (SwiGLU with `Silu`, GeGLU with `Gelu`).
    pub gated: bool,
    /// A `[m, n]` residual parameter added last.
    pub residual: bool,
    /// Multiplies the activated (gated) value, before the residual add.
    pub scale: Option<Scale>,
    /// The output (and residual) is f32: the accumulator is stored unrounded.
    pub out_f32: bool,
    /// Rotates the output's first heads after the bias, alone in an epilogue.
    pub rope: Option<Rope>,
}

impl Epilogue {
    pub const DEFAULT: Self =
        Self { bias: false, act: Act::None, gated: false, residual: false, scale: None, out_f32: false, rope: None };
}

/// A rotary embedding of the output's first `heads` heads of `head_dim`
/// columns by `[seq, head_dim / 2]` (or `[batch, seq, head_dim / 2]` when
/// `per_batch`) cos and sin tables, output row `m` at position `m % seq`: a
/// head's halves turn together as `apply_rotary_emb` turns split halves,
/// `x₁·cos − x₂·sin` and `x₂·cos + x₁·sin`. The columns after them (a fused
/// projection's values) are stored as they are.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct Rope {
    pub heads: usize,
    pub head_dim: usize,
    pub seq: usize,
    pub per_batch: bool,
    /// Each turned head is RMS-normalized over `head_dim` under this `eps`
    /// and a `[heads·head_dim]` weight before the turn (a `norm` parameter
    /// after the tables).
    pub norm: Option<Scale>,
}

/// The tune store keys by this text: a turn without a norm or per-batch tables
/// reads as before them.
impl fmt::Debug for Rope {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut s = f.debug_struct("Rope");
        s.field("heads", &self.heads).field("head_dim", &self.head_dim).field("seq", &self.seq);
        if self.per_batch {
            s.field("per_batch", &true);
        }
        if let Some(eps) = self.norm {
            s.field("norm", &eps);
        }
        s.finish()
    }
}

/// A [`Rope`] with its cos and sin tables and its norm's weight.
type Turn<'k, T> = (Rope, ParamRef<'k, T, In>, ParamRef<'k, T, In>, Option<ParamRef<'k, T, In>>);

/// The tune store keys by this text: the fields at their default (no scale,
/// a 16-bit output, no rope) are left out.
impl fmt::Debug for Epilogue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut s = f.debug_struct("Epilogue");
        s.field("bias", &self.bias).field("act", &self.act).field("gated", &self.gated);
        s.field("residual", &self.residual);
        if let Some(scale) = self.scale {
            s.field("scale", &scale);
        }
        if self.out_f32 {
            s.field("out_f32", &true);
        }
        if let Some(rope) = self.rope {
            s.field("rope", &rope);
        }
        s.finish()
    }
}

/// An f32 output scale (or a norm's `eps`), compared and hashed by its bits.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct Scale(u32);

impl Scale {
    pub const fn new(value: f32) -> Self {
        Self(value.to_bits())
    }

    pub fn get(self) -> f32 {
        f32::from_bits(self.0)
    }
}

impl fmt::Debug for Scale {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.get().fmt(f)
    }
}

/// How a block's output tile reaches global memory.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Store {
    /// From the accumulators' layout, a product's short runs each a store.
    #[default]
    Direct,
    /// Through the operand ring, dead once the reduction ends, and back in
    /// the natural layout: whole 16-byte stores ([`GemmCfg::stages_output`]).
    Staged,
    /// Through the ring alike, and from it in bulk ([`Kernel::flush`]) where
    /// the tile lies within the output; a tile across its edge is `Staged`.
    Bulk,
}

/// The tune store keys by this text ([`Schedule`]'s included, the
/// [`TileOrder`] and the [`Store`] only off their defaults).
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct GemmCfg {
    /// `[bm, bn, bk]`.
    pub tile: [usize; 3],
    /// `[rows, cols]` of the warp grid over the output tile.
    pub warps: [u32; 2],
    pub core: Core,
    /// The ring: one crew over `depth` slots, or the two warp rows as crews
    /// a cluster apart over one slot, the operands k-sliced a product deep.
    pub schedule: Schedule,
    /// The raster the blocks walk the output tiles in: the planner plans
    /// [`TileOrder::DEFAULT`], a config may carry another.
    pub order: TileOrder,
    /// The last, partial wave of tiles split along K ([`TailPlan`]); every
    /// tile data-parallel where `None`.
    pub tail: Option<TailSplit>,
    pub store: Store,
    /// Pre-pack `(A, B)` into target-native panel buffers before contracting
    /// (`[pack_sme_pair, gemm_packed]`), competing in the tuner against
    /// unpacked `gemm` and SIMD candidates.
    pub packed: bool,
}

/// The raster prints only off [`TileOrder::DEFAULT`], the tail split only
/// where there is one, the store only where staged, and `packed` only when
/// enabled, so a ranking's text names them only where a config differs.
impl fmt::Debug for GemmCfg {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut s = f.debug_struct("GemmCfg");
        s.field("tile", &self.tile).field("warps", &self.warps).field("core", &self.core);
        s.field("schedule", &self.schedule);
        if self.order != TileOrder::DEFAULT {
            s.field("order", &self.order);
        }
        if let Some(tail) = self.tail {
            s.field("tail", &tail);
        }
        if self.store != Store::Direct {
            s.field("store", &self.store);
        }
        if self.packed {
            s.field("packed", &true);
        }
        s.finish()
    }
}

/// How a GEMM's last, partial wave of output tiles runs: each of its tiles
/// over `split` blocks, a share of the reduction each ([`TailPlan`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TailSplit {
    split: usize,
}

impl TailSplit {
    /// A tail split over `split` blocks a tile; `None` below two.
    pub const fn new(split: usize) -> Option<Self> {
        if split >= 2 { Some(Self { split }) } else { None }
    }

    pub const fn split(self) -> usize {
        self.split
    }
}

/// The raster blocks walk the output tiles in: groups of `rows` tile rows,
/// a group's blocks down its rows a column at a time, so the blocks in
/// flight share their B tiles (a GEMM's weight, a split nearest kernel's
/// candidate shares) and a group's A rows stay in the cache while it sweeps
/// the columns. One row is row-major; the grid's rows or more,
/// column-major.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TileOrder {
    rows: NonZeroUsize,
}

impl TileOrder {
    /// Groups of eight tile rows: the raster every planned GEMM and every
    /// nearest kernel walks; another is a config's own (a hand-made code's).
    pub const DEFAULT: Self = Self::new(NonZeroUsize::new(8).unwrap());

    /// The tallest group, a column-major walk of any grid of fewer tile
    /// rows: a taller one (a hand-made code's) is clamped to it, so a
    /// group's span of tiles (`rows · gn`) stays far inside the scalars'
    /// range.
    pub const MOST_ROWS: usize = 1 << 15;

    /// Groups of `rows` tile rows, at most [`Self::MOST_ROWS`].
    pub const fn new(rows: NonZeroUsize) -> Self {
        if rows.get() > Self::MOST_ROWS {
            Self { rows: NonZeroUsize::new(Self::MOST_ROWS).unwrap() }
        } else {
            Self { rows }
        }
    }

    /// Groups of `rows` tile rows; `None` for none.
    pub const fn grouped(rows: usize) -> Option<Self> {
        match NonZeroUsize::new(rows) {
            Some(rows) => Some(Self::new(rows)),
            None => None,
        }
    }

    pub const fn rows(self) -> usize {
        self.rows.get()
    }

    /// The rows a group spans in a grid of `gm` tile rows.
    pub fn group(self, gm: usize) -> usize {
        self.rows().min(gm)
    }

    /// The `(row, col)` tile of this block in a grid of `gm × gn` tiles
    /// (grid x and y), walking groups of [`Self::rows`] tile rows.
    pub(crate) fn tile<'k>(self, k: &mut Kernel<'k>, gm: impl Into<Sc<'k>>, gn: usize) -> (Sc<'k>, Sc<'k>) {
        let gm = gm.into();
        let id = k.block(0) + k.block(1) * gm.clone();
        self.walk(id, gm, gn)
    }

    /// The `(row, col)` tile the walk of a `gm × gn` grid reaches `id`th.
    pub(crate) fn walk<'k>(self, id: Sc<'k>, gm: Sc<'k>, gn: usize) -> (Sc<'k>, Sc<'k>) {
        let group = self.rows();
        let first_m = id.clone() / (group * gn) * group;
        let rows = (gm - first_m.clone()).min(group);
        let within = id % (group * gn);
        (first_m + within.clone() % rows.clone(), within / rows)
    }
}

/// A run of a raster's walk: `count` output tiles from the walk's `first`th,
/// a block each down grid x.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Run {
    first: usize,
    count: NonZeroUsize,
}

impl Run {
    /// `None` for no tiles.
    pub const fn new(first: usize, count: usize) -> Option<Self> {
        match NonZeroUsize::new(count) {
            Some(count) => Some(Self { first, count }),
            None => None,
        }
    }

    pub const fn first(self) -> usize {
        self.first
    }

    pub const fn count(self) -> usize {
        self.count.get()
    }

    /// The walk's indices the run covers.
    pub fn range(self) -> std::ops::Range<usize> {
        self.first..self.first + self.count()
    }
}

/// The output tiles a GEMM launch covers.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Tiles {
    /// Every tile, a block each over grid x and y.
    Grid,
    /// A run of the raster's walk.
    Run(Run),
}

impl Tiles {
    /// Grid x and y over a `gm × gn` grid of tiles.
    pub(crate) fn grid<'k>(self, gm: impl Into<Sc<'k>>, gn: usize) -> [Sc<'k>; 2] {
        match self {
            Tiles::Grid => [gm.into(), Sc::from(gn)],
            Tiles::Run(run) => [Sc::from(run.count()), Sc::from(1)],
        }
    }

    /// The `(row, col)` tile of this block under `order`.
    pub(crate) fn tile<'k>(
        self,
        k: &mut Kernel<'k>,
        order: TileOrder,
        gm: impl Into<Sc<'k>>,
        gn: usize,
    ) -> (Sc<'k>, Sc<'k>) {
        let gm = gm.into();
        match self {
            Tiles::Grid => order.tile(k, gm, gn),
            Tiles::Run(run) => {
                let id = k.block(0) + run.first;
                order.walk(id, gm, gn)
            }
        }
    }
}

/// A GEMM of a single batch whose tiles take more than a wave of the blocks
/// a device runs at once, in whole waves data-parallel and the rest — the
/// last, partial wave — each tile over `split` blocks a share of the
/// reduction long: the waves' GEMM, the tail's f32 partials
/// (`[split, tail tiles, bm, bn]`, a tile's elements row-major) and their
/// [`split_merge`] under the epilogue, three launches over runs of one
/// raster's walk. Fewer tiles than a wave split whole.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TailPlan {
    /// The whole waves' tiles, from the walk's first; `None` short of a wave.
    pub waves: Option<Run>,
    /// The rest of the walk.
    pub tail: Run,
    pub split: usize,
}

impl TailPlan {
    /// The plan of `tiles` tiles on a device running `wave` blocks at once,
    /// the tail `split`; `None` where whole waves leave no tail.
    pub fn new(tiles: usize, wave: usize, split: TailSplit) -> Option<Self> {
        let full = tiles / wave.max(1) * wave.max(1);
        let tail = Run::new(full, tiles - full)?;
        Some(Self { waves: Run::new(0, full), tail, split: split.split() })
    }

    /// The plan whose every tile splits: a whole-problem split-K over the
    /// same launches.
    #[cfg(test)]
    pub(crate) fn whole(tiles: usize, split: usize) -> Option<Self> {
        Some(Self { waves: None, tail: Run::new(0, tiles)?, split })
    }
}

impl Default for TileOrder {
    fn default() -> Self {
        Self::DEFAULT
    }
}

impl GemmCfg {
    pub fn lowering(&self, device: &Device) -> Lowering {
        Lowering { core: self.core, ..Lowering::new(device) }
    }

    pub fn stages(&self) -> usize {
        self.schedule.stages()
    }

    pub fn unroll(&self) -> bool {
        self.schedule.unroll()
    }

    pub fn crews(&self) -> u32 {
        self.schedule.crews()
    }

    /// The k-slices each operand of a slot is held as, one after another:
    /// under two crews one matrix-core step deep, so a slice is a plain view
    /// and a product's fragments are one cluster's reads; else the slot whole.
    pub fn slices(&self) -> usize {
        self.schedule.kslice().map_or(1, |k| self.tile[2] / k)
    }

    /// Whether the tile carries an [`Epilogue::rope`] of `head_dim` heads:
    /// the block's columns and each warp's hold whole heads, so a lane holds
    /// both halves of its heads and the turn moves no data between lanes.
    pub fn turns(&self, head_dim: usize) -> bool {
        let bn = self.tile[1];
        let warp_cols = bn / self.warps[1] as usize;
        (head_dim / 2).is_power_of_two() && bn.is_multiple_of(head_dim) && warp_cols.is_multiple_of(head_dim)
    }

    /// Whether the tile carries `rope`: [`Self::turns`] its heads, a normed
    /// head's row within one warp (its sum of squares crosses none).
    pub fn carries(&self, rope: &Rope) -> bool {
        self.turns(rope.head_dim) && (rope.norm.is_none() || self.warps[1] == 1)
    }

    /// Whether the ring's larger operand allocation, over elements of
    /// `bytes` bytes, holds the output tile whatever its type (f32 the
    /// widest), so the tile may be [`Store::Staged`] through it.
    pub fn stages_output(&self, bytes: usize) -> bool {
        let [bm, bn, bk] = self.tile;
        self.stages() * bm.max(bn) * bk * bytes >= bm * bn * F32::DTYPE.bytes()
    }

    /// Static shared memory of the operand ring over elements of `bytes`
    /// bytes: what [`mainloop`] allocates, a slot of the A tile and of
    /// each B tile (two gated) per stage.
    pub fn smem_bytes(&self, gated: bool, bytes: usize) -> usize {
        let [bm, bn, bk] = self.tile;
        // A ring filled in bulk holds its slots' barriers, an aligned kilobyte.
        let barriers = if matches!(self.schedule, Schedule::Bulk { .. }) { 1024 } else { 0 };
        self.stages() * (bm + bn * if gated { 2 } else { 1 }) * bk * bytes + barriers
    }
}

/// `m` rows at capacity, `batch` batches of them: a static GEMM's (`live`
/// `None`, every batch launched over grid z), or whose live rows a launch
/// binds ([`LiveRows`]) while the buffers stay at capacity stride: a batch's
/// ([`LiveRows::PerBatch`], the batch on grid z), or every batch's flattened
/// ([`LiveRows::Flat`]: a single static batch of `m = batches · cap_per_batch`
/// rows, each tile's rows taken from the batches' padded `[batch,
/// cap_per_batch]` layout). A kernel runs it under a config admitted for it
/// ([`GemmSpec::admitted`]), which refuses live rows that do not hold
/// together ([`ShapeRejected::Live`]).
#[derive(Clone, Debug, PartialEq)]
pub struct GemmSpec {
    pub m: usize,
    pub n: usize,
    pub k: usize,
    pub batch: Batch,
    pub live: Option<LiveRows>,
    pub epilogue: Epilogue,
    pub windows: Windows,
}

impl Spec for GemmSpec {
    type Cfg = GemmCfg;
}

impl Admits for GemmSpec {
    type Problem = GemmProblem;

    fn problem(&self) -> GemmProblem {
        GemmProblem::new(self.batch.capacity().max(1), self.m, self.n, self.k, &self.epilogue)
    }

    /// The planner's claim, and first that the live rows are a kernel's:
    /// `m` their capacity; a flattened partition besides a single static
    /// batch of whole batches (a per-batch count within the capacity) over
    /// no bulk fill or store and no tail split.
    fn admit(self, planner: &Planner, cfg: GemmCfg) -> Result<Admitted<'_, Self>, Rejected> {
        if cfg.packed
            && (self.batch != Batch::Static(1)
                || self.windows.a.is_some()
                || self.windows.c.is_some()
                || self.epilogue.rope.is_some())
        {
            return Err(ShapeRejected::Live.into());
        }
        if let Some(live) = &self.live {
            let held = match live {
                LiveRows::PerBatch(ld) => ld.capacity() == self.m,
                LiveRows::Flat(flat) => {
                    let per_batch = match &flat.per_batch {
                        PerBatch::Static(n) => *n == flat.cap_per_batch,
                        PerBatch::Dim(ld) => ld.capacity() <= flat.cap_per_batch,
                    };
                    let whole = flat.batch.capacity().checked_mul(flat.cap_per_batch) == Some(self.m);
                    let plain = !matches!(cfg.schedule, Schedule::Bulk { .. })
                        && cfg.store != Store::Bulk
                        && cfg.tail.is_none();
                    per_batch && whole && plain && self.batch == Batch::Static(1)
                }
            };
            if !held {
                return Err(ShapeRejected::Live.into());
            }
        }
        planner.claim_of(&self.problem(), &cfg).map(|_| Admitted::mint(self, cfg, Some(&planner.device)))
    }
}

impl GemmSpec {
    /// `cfg` [admitted](Admitted) for this GEMM on `planner`, or why it is not.
    pub fn admitted(self, planner: &Planner, cfg: GemmCfg) -> Result<Admitted<'_, Self>, Rejected> {
        self.admit(planner, cfg)
    }
}

/// Parameters in order: `a [batch·m, k]`, `b [n, k]` (`[2n, k]` gated),
/// `bias` if any, `residual [batch·m, n]` if any, the `cos` and `sin`
/// tables of a [`Rope`], `c [batch·m, n]`. Rows past `m` and weight rows
/// past `n` are clamped reads whose results are never stored; `k` must be a
/// multiple of `bk`. Live rows ([`GemmSpec::live`]) cut the rows a launch
/// reads and stores at their count; a flattened partition's are plain views
/// where a batch's whole capacity is live, gathered from the batches' padded
/// rows otherwise, past the live rows reading zero and never stored either
/// way. Over 8-bit integers the i32 accumulator is widened to
/// f32 for the epilogue, which stores f32 (`out_f32`): exact while the sums
/// stay below 2^24.
pub fn gemm<T: MmaIn>(spec: &Admitted<GemmSpec>) -> Program {
    gemm_over::<T>(spec, Tiles::Grid, 1)
}

/// Pre-pack `(a [m, k], b [halves * n, k])` into target-native panel buffers
/// (`a_pack [gm_cap * bm * k]`, `b_pack [halves * gn * bn * k]`) in a single
/// parallel dispatch matching [`gemm_packed`].
pub fn pack_pair<T: MmaIn>(spec: &Admitted<GemmSpec>) -> Program {
    Kernel::record("pack_pair", |k| build_pack_pair::<T>(k, spec))
}

fn partition_loop<'k, T: Elem>(
    k: &mut Kernel<'k>,
    tid: &Sc<'k>,
    total: Sc<'k>,
    threads: usize,
    body: impl FnOnce(&mut Kernel<'k>, Sc<'k>),
) {
    if threads <= 1 {
        k.loop_vec::<T>(total, vec![], |k, task, _| {
            body(k, task);
            vec![]
        });
    } else {
        let base = total.clone() / threads;
        let rem = total % threads;
        let start = tid.clone() * base.clone() + tid.clone().min(rem.clone());
        let count = base + tid.clone().lt(rem);
        k.loop_vec::<T>(count, vec![], |k, i, _| {
            body(k, start + i);
            vec![]
        });
    }
}

fn build_pack_pair<'k, T: MmaIn>(k: &mut Kernel<'k>, spec: &Admitted<GemmSpec>) {
    let GemmSpec { m, n, k: kk, ref live, epilogue, .. } = **spec;
    let cfg = spec.cfg();
    let [bm, bn, _] = cfg.tile;
    let halves = if epilogue.gated { 2 } else { 1 };
    let target = &spec.device().target;
    let kind =
        target.panel_pack(cfg.core, T::DTYPE, T::Acc::DTYPE).expect("packed GemmCfg requires a panel-packing target");
    let gm_cap = m.div_ceil(bm);
    let gn = n.div_ceil(bn);
    let sms = target.sms.unwrap_or(1).max(1) as usize;
    let threads = match kind {
        PanelPackKind::ArmSme { .. } => target.cpu_info().map_or(sms, |i| i.matrix_concurrency().max(1)),
        PanelPackKind::CpuSimd { .. } => sms,
    };

    let a = k.input::<T>("a", m * kk);
    let b = k.input::<T>("b", halves * n * kk);
    let a_pack = k.output::<T>("a_pack", gm_cap * bm * kk);
    let b_pack = k.output::<T>("b_pack", halves * gn * bn * kk);
    k.grid([Sc::from(threads), Sc::from(1), Sc::from(1)]);
    k.warps(1);

    let tid = k.block(0);
    let live_sc = live.as_ref().map(|live| live.sc(k));
    let gm = launched(&live_sc, m, bm);
    let a_bound = live_bound(&live_sc, m, bm);
    let flat_gather = live.as_ref().and_then(LiveRows::flat).filter(|f| !f.unbroken());
    let b_bound = bound(n, bn);

    let a_src = |k: &mut Kernel<'k>, row0: Sc<'k>, col0: Sc<'k>, cols: usize| -> Gmem<'k, T> {
        match flat_gather {
            Some(f) => {
                let flat = FlatMap::new(k, f, row0);
                let v = k.gather(a, 0, flat.offset(kk), Some(flat.valid), Shape::new(bm, cols), None);
                k.at(v, 0, col0)
            }
            None => {
                let v = k.view(a, 0, [kk, 1], Shape::new(bm, cols), [a_bound.clone(), None]);
                k.at(v, row0, col0)
            }
        }
    };
    let b_src = |k: &mut Kernel<'k>, half: Sc<'k>, row0: Sc<'k>, col0: Sc<'k>, cols: usize| -> Gmem<'k, T> {
        let base = if halves > 1 { half * (n * kk) } else { Sc::from(0) };
        let v = k.view(b, base, [kk, 1], Shape::new(bn, cols), [b_bound.clone(), None]);
        k.at(v, row0, col0)
    };
    let split_b = |task: Sc<'k>, k_blocks: usize| -> (Sc<'k>, Sc<'k>, Sc<'k>, Sc<'k>) {
        let (half, rem) =
            if halves > 1 { (task.clone() / (gn * k_blocks), task % (gn * k_blocks)) } else { (Sc::from(0), task) };
        let (pb, kb) = if k_blocks > 1 { (rem.clone() / k_blocks, rem % k_blocks) } else { (rem, Sc::from(0)) };
        let panel_idx = if halves > 1 { half.clone() * gn + pb.clone() } else { pb.clone() };
        (half, pb, kb, panel_idx)
    };

    match kind {
        PanelPackKind::ArmSme { svl_bytes } => {
            let tile = (svl_bytes / 4) as usize;
            let k_per_step = 4 / T::DTYPE.bytes();
            let k_steps = kk / k_per_step;
            let k_blocks = k_steps / tile;
            let col_chunk = tile * k_per_step;
            partition_loop::<T>(k, &tid, gm * k_blocks, threads, |k, task| {
                let (pb, kb) =
                    if k_blocks > 1 { (task.clone() / k_blocks, task % k_blocks) } else { (task, Sc::from(0)) };
                let src = a_src(k, pb.clone() * bm, kb.clone() * col_chunk, col_chunk);
                let dst_off = (pb * k_steps + kb * tile) * (bm * k_per_step);
                let dst = k.view_packed(a_pack, dst_off, Shape::new(bm, col_chunk));
                k.pack(dst, src, PackRole::A);
            });
            partition_loop::<T>(k, &tid, Sc::from(halves * gn * k_blocks), threads, |k, task| {
                let (half, pb, kb, panel_idx) = split_b(task, k_blocks);
                let src = b_src(k, half, pb * bn, kb.clone() * col_chunk, col_chunk);
                let dst_off = (panel_idx * k_steps + kb * tile) * (bn * k_per_step);
                let dst = k.view_packed(b_pack, dst_off, Shape::new(bn, col_chunk));
                k.pack(dst, src, PackRole::B);
            });
        }
        PanelPackKind::CpuSimd { .. } => {
            let k_step = simd_pack_k_step(target, T::DTYPE);
            let k_steps = kk / k_step;
            let ub = k_step * T::DTYPE.bytes();
            let fast_4x4 = ub == 4 && bn.is_multiple_of(4) && k_steps.is_multiple_of(4);
            let ks_blk = (if fast_4x4 { [16, 8, 4] } else { [8, 4, 1] })
                .into_iter()
                .find(|&c| k_steps.is_multiple_of(c))
                .unwrap_or(if fast_4x4 { 4 } else { 1 });
            let k_blocks = k_steps / ks_blk;
            let col_chunk = ks_blk * k_step;
            partition_loop::<T>(k, &tid, gm, threads, |k, bx| {
                let src = a_src(k, bx.clone() * bm, Sc::from(0), kk);
                let dst = k.view_packed(a_pack, bx * (bm * kk), Shape::new(bm, kk));
                k.pack(dst, src, PackRole::A);
            });
            partition_loop::<T>(k, &tid, Sc::from(halves * gn * k_blocks), threads, |k, task| {
                let (half, pb, kb, panel_idx) = split_b(task, k_blocks);
                let ks_base = kb * ks_blk;
                let src = b_src(k, half, pb * bn, ks_base.clone() * k_step, col_chunk);
                let dst_off = (panel_idx * k_steps + ks_base) * (bn * k_step);
                let dst = k.view_packed(b_pack, dst_off, Shape::new(bn, col_chunk));
                k.pack(dst, src, PackRole::B);
            });
        }
    }
}

/// Matrix contraction over pre-packed tile-panel buffers (`a [gm, bm * k]`,
/// `b [halves, gn, bn * k]`), reusing the full [`finish`] epilogue (`bias`,
/// `act`, `gated`, `scale`, `residual`, rounding cast, and bounded stores)
/// with a single accumulator-resident contraction per output tile.
pub fn gemm_packed<T: MmaIn>(spec: &Admitted<GemmSpec>) -> Program {
    if spec.epilogue.out_f32 {
        Kernel::record("gemm_packed", |k| build_packed::<T, F32>(k, spec))
    } else {
        Kernel::record("gemm_packed", |k| build_packed::<T, T>(k, spec))
    }
}

fn build_packed<'k, T: MmaIn, U: Elem>(k: &mut Kernel<'k>, spec: &Admitted<GemmSpec>) {
    let GemmSpec { m, n, k: kk, ref live, epilogue, windows, .. } = **spec;
    let cfg = spec.cfg();
    let [bm, bn, _] = cfg.tile;
    let halves = if epilogue.gated { 2 } else { 1 };
    let live_sc = live.as_ref().map(|live| live.sc(k));
    let gm_cap = m.div_ceil(bm);
    let gm = launched(&live_sc, m, bm);
    let gn = n.div_ceil(bn);
    let a = k.input::<T>("a", gm_cap * bm * kk);
    let b = k.input::<T>("b", halves * gn * bn * kk);
    let bias = epilogue.bias.then(|| k.input::<T>("bias", halves * n));
    let (rw, cw) = (windows.residual(n), windows.c(n));
    let residual = epilogue.residual.then(|| k.input::<U>("residual", rw.elems(m)));
    let c = k.output::<U>("c", cw.elems(m));
    k.grid([gm.clone(), Sc::from(gn), Sc::from(1)]);
    k.warps(WarpGrid { rows: cfg.warps[0], cols: cfg.warps[1] });
    let order =
        if live.is_none() && gm_cap >= 8 && gn >= 8 { TileOrder::grouped(8).unwrap() } else { TileOrder::default() };
    let (bx, by) = Tiles::Grid.tile(k, order, gm, gn);
    let (row0, col0) = (bx.clone() * bm, by.clone() * bn);
    let a_view = k.view_packed(a, bx * (bm * kk), Shape::new(bm, kk));
    let mut accs = Vec::with_capacity(halves);
    for half in 0..halves {
        let b_base = (by.clone() + half * gn) * (bn * kk);
        let b_view = k.view_packed(b, b_base, Shape::new(bn, kk));
        let zero = k.zeros::<T::Acc>(Shape::new(bm, bn));
        let acc = k.mma(zero, a_view, false, b_view, true);
        accs.push(T::widened(k, acc));
    }
    let flat = live.as_ref().and_then(LiveRows::flat).map(|f| FlatMap::new(k, f, row0.clone()));
    let tile = Tile2 { m, n, bm, bn, row0, col0, bounds: [live_bound(&live_sc, m, bm), bound(n, bn)], flat };
    finish::<T, U>(k, accs, epilogue, bias, residual.map(|r| (r, rw)), None, Dest::Tile(c, cw), &None, &tile, None);
}

/// [`gemm`] over `tiles`, split `split` ways along K as [`mainloop_gemm`]
/// splits it.
fn gemm_over<T: MmaIn>(spec: &Admitted<GemmSpec>, tiles: Tiles, split: usize) -> Program {
    let GemmSpec { m, k: kk, ref live, windows, .. } = **spec;
    let [bm, _, bk] = spec.cfg().tile;
    let w = windows.a(kk);
    let live = live.clone();
    mainloop_gemm::<T>("gemm", spec, w.elems(m), tiles, split, move |k, a, bb, row0| {
        // A flattened partition's rows are gathered only where a batch's live
        // rows fall short of its capacity; otherwise (a static GEMM's, a
        // per-batch count's) the rows lie one row stride apart and a plain
        // view under the launch's row count takes them.
        let Some(f) = live.as_ref().and_then(LiveRows::flat).filter(|f| !f.unbroken()) else {
            let live_sc = live.as_ref().map(|live| live.sc(k));
            let at = w.from(batch_offset(bb, w.elems(m)));
            let a_view = k.view(a, at, [w.ld, 1], Shape::new(bm, bk), [live_bound(&live_sc, m, bm), None]);
            let a_view = k.at(a_view, row0, 0);
            return Box::new(move |k, _step, koff| k.at(a_view, 0, koff));
        };
        // Every tile's rows are gathered: a batch's padding and the rows past
        // the launch's read zero.
        let flat = FlatMap::new(k, f, row0);
        let a_view = k.gather(a, w.from(Sc::from(0)), flat.offset(w.ld), Some(flat.valid), Shape::new(bm, bk), None);
        Box::new(move |k, _step, koff| k.at(a_view, 0, koff))
    })
}

/// A GEMM run under a [`TailPlan`]: the spec's config, raster and
/// epilogue, a single static batch, neither gated nor turned.
#[derive(Clone, Debug, PartialEq)]
pub struct TailSpec<'t> {
    pub gemm: Admitted<'t, GemmSpec>,
    pub plan: TailPlan,
}

/// Search bound: the tile of a tail's merge, f32 rows in natural layouts:
/// the conv merge's, a sub-tile of the GEMM's (whose columns are then a
/// multiple of 32).
pub(crate) const TAIL_MERGE: [usize; 2] = [32, 32];

impl TailSpec<'_> {
    /// Whether a GEMM of `m × n` over `cfg`'s tiles merges a tail: the
    /// merge tile divides the GEMM's.
    pub fn merges(cfg: &GemmCfg) -> bool {
        cfg.tile[0].is_multiple_of(TAIL_MERGE[0]) && cfg.tile[1].is_multiple_of(TAIL_MERGE[1])
    }

    /// The f32 partials' elements: a `[bm, bn]` slot a tail tile a split.
    pub fn partials(&self) -> usize {
        let [bm, bn, _] = self.gemm.cfg().tile;
        self.plan.split * self.plan.tail.count() * bm * bn
    }

    /// The merge of the tail's partials.
    pub fn merge(&self) -> SplitMergeSpec {
        let GemmSpec { m, n, epilogue, windows, .. } = *self.gemm;
        let cfg = self.gemm.cfg();
        let parts = Parts { order: cfg.order, tile: [cfg.tile[0], cfg.tile[1]], run: self.plan.tail };
        let split = self.plan.split;
        SplitMergeSpec { m, n, split, epilogue, tile: TAIL_MERGE, parts: Some(parts), windows: windows.outputs() }
    }
}

/// A [`TailPlan`]'s programs in launch order: the whole waves' GEMM where
/// there are any (parameters as [`gemm`]'s), the tail's partials (`a`,
/// `b`, the f32 partials [`TailSpec::partials`] long) and their merge
/// ([`split_merge`]'s parameters).
pub fn gemm_tail<T: MmaIn>(spec: &TailSpec) -> Vec<Program> {
    let TailSpec { gemm, plan } = spec;
    let GemmSpec { ref batch, epilogue, k, .. } = **gemm;
    let cfg = gemm.cfg();
    assert!(
        *batch == Batch::Static(1) && !epilogue.gated && epilogue.rope.is_none(),
        "{epilogue:?} over {batch:?} splits no tail"
    );
    assert!(plan.split > 1 && (k / cfg.tile[2]).is_multiple_of(plan.split), "{plan:?} divides the trips");
    let waves = plan.waves.map(|run| gemm_over::<T>(gemm, Tiles::Run(run), 1));
    let tail = gemm_over::<T>(gemm, Tiles::Run(plan.tail), plan.split);
    waves.into_iter().chain([tail, split_merge::<T>(&spec.merge())]).collect()
}

/// The GEMM around an A operand of `a_elems` elements per batch whose
/// K-step tiles `a` describes: given the kernel, the parameter, the batch
/// index and the block's first row, it returns the source of the `[bm, bk]`
/// tile at `(step, step·bk)`, over the output `tiles`. The output dtype
/// follows the epilogue.
///
/// With `split > 1` (a single static batch) grid z splits the reduction:
/// split `z` walks steps `z·trips/split..`, and the kernel writes its raw f32
/// accumulator for [`split_merge`] to finish: to `c [split, m, n]` over the
/// whole grid, to a `[bm, bn]` slot a tile of `c [split, count, bm, bn]`
/// over a run of `count` tiles: of a tile across the output's edge, only
/// the slot's elements inside it.
pub(crate) fn mainloop_gemm<T: MmaIn>(
    name: &str,
    spec: &Admitted<GemmSpec>,
    a_elems: usize,
    tiles: Tiles,
    split: usize,
    a: impl for<'k> FnOnce(&mut Kernel<'k>, ParamRef<'k, T, In>, &Option<Sc<'k>>, Sc<'k>) -> ASource<'k, T>,
) -> Program {
    assert!(T::DTYPE.bytes() >= 2 || spec.epilogue.out_f32 || split > 1, "an 8-bit product stores f32");
    if split > 1 {
        Kernel::record(name, |k| build::<T, F32>(k, spec, a_elems, tiles, split, a))
    } else if spec.epilogue.out_f32 {
        Kernel::record(name, |k| build::<T, F32>(k, spec, a_elems, tiles, 1, a))
    } else {
        Kernel::record(name, |k| build::<T, T>(k, spec, a_elems, tiles, 1, a))
    }
}

/// The source of the `[bm, bk]` A tile of a step: given the kernel, the step
/// and its column offset.
pub(crate) type ASource<'k, T> = Box<dyn Fn(&mut Kernel<'k>, Sc<'k>, Sc<'k>) -> Gmem<'k, T> + 'k>;

fn build<'k, T: MmaIn, U: Elem>(
    k: &mut Kernel<'k>,
    spec: &Admitted<GemmSpec>,
    a_elems: usize,
    tiles: Tiles,
    split: usize,
    a_source: impl FnOnce(&mut Kernel<'k>, ParamRef<'k, T, In>, &Option<Sc<'k>>, Sc<'k>) -> ASource<'k, T>,
) {
    let GemmSpec { m, n, k: kk, ref batch, ref live, epilogue, windows } = **spec;
    let cfg = spec.cfg();
    let [bm, bn, bk] = cfg.tile;
    let trips = kk / bk;
    let partial = split > 1;
    assert!(
        !partial || (*batch == Batch::Static(1) && live.is_none() && !epilogue.gated && trips.is_multiple_of(split))
    );
    assert!(
        live.as_ref().and_then(LiveRows::flat).is_none_or(|_| *batch == Batch::Static(1)),
        "a flattened GEMM is one static batch: {batch:?}, {live:?}"
    );
    let live_sc = live.as_ref().map(|live| live.sc(k));
    // A partial kernel stores the bare accumulator.
    let epi = if partial { Epilogue::DEFAULT } else { epilogue };
    let halves = if epi.gated { 2 } else { 1 };
    let cap = batch.capacity();
    let a = k.input::<T>("a", cap * a_elems);
    let b = k.input::<T>("b", halves * n * kk);
    let bias = epi.bias.then(|| k.input::<T>("bias", halves * n));
    let (rw, cw) = (windows.residual(n), if partial { Window::whole(n) } else { windows.c(n) });
    let residual = epi.residual.then(|| k.input::<U>("residual", rw.elems(cap * m)));
    let rope = epi.rope.map(|rope| {
        let plain = Epilogue { bias: epi.bias, rope: epi.rope, ..Epilogue::DEFAULT };
        assert!(epi == plain && rope.heads * rope.head_dim <= n, "{epi:?} turns no more than a bias");
        // A flattened partition's batch count is its own, the spec's `batch` the single one.
        let batches = live.as_ref().and_then(LiveRows::flat).map_or(cap, |f| f.batch.capacity());
        let table = if rope.per_batch { batches } else { 1 } * rope.seq * rope.head_dim / 2;
        let (cos, sin) = (k.input::<T>("cos", table), k.input::<T>("sin", table));
        (rope, cos, sin, rope.norm.map(|_| k.input::<T>("norm", rope.heads * rope.head_dim)))
    });
    // A run's partials take a slot a tile; the whole grid's, the output's shape.
    let slots = match tiles {
        Tiles::Run(run) if partial => Some(run.count()),
        _ => None,
    };
    let c = k.output::<U>("c", slots.map_or(cw.elems(cap.max(split) * m), |count| split * count * bm * bn));
    let (gm, gn) = (launched(&live_sc, m, bm), n.div_ceil(bn));
    let (gz, bb) = if partial { (Sc::from(split), Some(k.block(2))) } else { batch.axis(k) };
    let [gx, gy] = tiles.grid(gm.clone(), gn);
    k.grid([gx, gy, gz]);
    k.warps(WarpGrid { rows: cfg.warps[0], cols: cfg.warps[1] });

    let (bx, by) = tiles.tile(k, cfg.order, gm, gn);
    let (row0, col0) = (bx * bm, by * bn);
    let n_bound = bound(n, bn);
    let a_tile = a_source(k, a, if partial { &None } else { &bb }, row0.clone());
    let b_view = |k: &mut Kernel<'k>, half: usize| {
        let v = k.view(b, half * n * kk, [kk, 1], Shape::new(bn, bk), [n_bound.clone(), None]);
        k.at(v, col0.clone(), 0)
    };
    let schedule = cfg.schedule;
    let first_step = partial.then(|| bb.clone().expect("the split index") * (trips / split));
    let sa = Shape::new(bm, bk);
    let (accs, ring) = if epi.gated {
        let halves = [b_view(k, 0), b_view(k, 1)];
        let (accs, ring) = mainloop(k, sa, &a_tile, halves, trips / split, schedule, bk, first_step, cfg.slices());
        (Vec::from(accs), ring)
    } else {
        let whole = [b_view(k, 0)];
        let (accs, ring) = mainloop(k, sa, &a_tile, whole, trips / split, schedule, bk, first_step, cfg.slices());
        (Vec::from(accs), ring)
    };
    assert!(
        cfg.store == Store::Direct || (!partial && cfg.stages_output(T::DTYPE.bytes())),
        "{cfg:?} stages no output"
    );
    let staged = (cfg.store != Store::Direct).then_some((ring, cfg.store == Store::Bulk));
    let accs = accs.into_iter().map(|acc| T::widened(k, acc)).collect();
    let flat = live.as_ref().and_then(LiveRows::flat).map(|f| FlatMap::new(k, f, row0.clone()));
    let tile = Tile2 { m, n, bm, bn, row0, col0, bounds: [live_bound(&live_sc, m, bm), bound(n, bn)], flat };
    let dest = match slots {
        Some(count) => {
            let slot = bb.clone().expect("the split index") * count + k.block(0);
            Dest::Slot(c, slot * (bm * bn))
        }
        None => Dest::Tile(c, cw),
    };
    finish::<T, U>(k, accs, epi, bias, residual.map(|r| (r, rw)), rope, dest, &bb, &tile, staged);
}

/// Where a block's `[bm, bn]` output tile sits in an `[m, n]` output, and
/// the bounds its rows and columns are cut at (none where no tile of its
/// grid crosses the edge). Under a flat partition (`flat`) its rows are the
/// batches': gathered from their padded layout where the per-batch count is
/// bound (the row bound then the map's), a plain window otherwise.
struct Tile2<'k> {
    m: usize,
    n: usize,
    bm: usize,
    bn: usize,
    row0: Sc<'k>,
    col0: Sc<'k>,
    bounds: [Option<Sc<'k>>; 2],
    flat: Option<FlatMap<'k>>,
}

impl<'k> Tile2<'k> {
    /// The bounds measured from the tile's corner: the rows and columns of
    /// its `[bm, bn]` that lie in the `[m, n]` output.
    fn within(&self) -> [Option<Sc<'k>>; 2] {
        let [rows, cols] = self.bounds.clone();
        [rows.map(|b| b - self.row0.clone()), cols.map(|b| b - self.col0.clone())]
    }
}

/// A flattened tile's rows ([`FlatRows`]) for row `row0 + Row`: the batch it
/// lies in and its row within it, and whether it is one of the launch's live
/// rows. Under a bound per-batch count (`row` set) the rows are gathered
/// from the padded `[batch, cap_per_batch, ld]` layout, `row` the place
/// among every batch's; a static count leaves them unbroken, a plain view's.
/// Every expression is over [`Scalar::Row`].
#[derive(Clone)]
struct FlatMap<'k> {
    batch: Sc<'k>,
    within: Sc<'k>,
    row: Option<Sc<'k>>,
    valid: Sc<'k>,
}

impl<'k> FlatMap<'k> {
    /// The rows `row0 + Row` of a launch of `f`.
    fn new(k: &mut Kernel<'k>, f: &FlatRows, row0: Sc<'k>) -> Self {
        let flat = row0 + k.row();
        let valid = flat.clone().lt(f.live(k));
        let (batch, within, row) = match &f.per_batch {
            // A static count is a batch's whole capacity: its rows lie unbroken.
            PerBatch::Static(n) => (flat.clone() / *n, flat % *n, None),
            PerBatch::Dim(ld) => {
                // A launch of no live rows divides by nothing: every row is invalid.
                let per = ld.sc(k).max(1);
                let batch = flat.clone() / per.clone();
                let within = flat % per;
                let row = batch.clone() * f.cap_per_batch + within.clone();
                (batch, within, Some(row))
            }
        };
        Self { batch, within, row, valid }
    }

    /// Whether the tile's rows are gathered.
    fn gathered(&self) -> bool {
        self.row.is_some()
    }

    /// A gathered row's element offset in a buffer whose rows sit `ld` elements apart.
    fn offset(&self, ld: usize) -> Sc<'k> {
        self.row.clone().expect("gathered rows") * ld
    }
}

/// Where the epilogue stores a block's tile.
enum Dest<'k, U> {
    /// Its tile of the `[m, n]` output, in the output's window.
    Tile(ParamRef<'k, U, Out>, Window),
    /// A `[bm, bn]` slot of its own, row-major from this element.
    Slot(ParamRef<'k, U, Out>, Sc<'k>),
}

/// The epilogue on the f32 accumulators (two when gated) and the store,
/// through the ring `staged` where the tile is [`Store::Staged`], in bulk
/// from it where its flag is set ([`Store::Bulk`]).
#[allow(clippy::too_many_arguments)]
fn finish<'k, T: Elem, U: Elem>(
    k: &mut Kernel<'k>,
    accs: Vec<Regs<'k, F32>>,
    epi: Epilogue,
    bias: Option<ParamRef<'k, T, In>>,
    residual: Option<(ParamRef<'k, U, In>, Window)>,
    rope: Option<Turn<'k, T>>,
    c: Dest<'k, U>,
    bb: &Option<Sc<'k>>,
    t: &Tile2<'k>,
    staged: Option<(Ring<'k, T>, bool)>,
) {
    let Tile2 { n, bn, ref col0, ref bounds, .. } = *t;
    let n_bound = bounds[1].clone();
    let mut accs = accs.into_iter().enumerate().map(|(half, acc)| match bias {
        Some(bias) => {
            let v = k.view(bias, half * n, [0, 1], Shape::new(1, bn), [None, n_bound.clone()]);
            let v = k.at(v, 0, col0.clone());
            let v = load_f32(k, v);
            k.binary(acc, v, BinaryOp::Add)
        }
        None => acc,
    });
    let first = accs.next().expect("an accumulator");
    let up = accs.next();
    let mut out = epi.act.apply(k, first);
    if let Some(up) = up {
        out = k.binary(out, up, BinaryOp::Mul);
    }
    if let Some(scale) = epi.scale {
        let s = konst(k, out, f64::from(scale.get()));
        out = k.binary(out, s, BinaryOp::Mul);
    }
    if let Some(rope) = rope {
        out = turn(k, out, rope, bb, t);
    }
    if let Some((residual, w)) = residual {
        let r = tile(k, residual, w, bb, t);
        let r = load_f32(k, r);
        out = k.binary(out, r, BinaryOp::Add);
    }
    let out = k.cast::<F32, U>(out);
    let window = if let Dest::Tile(c, w) = &c { Some((*c, *w)) } else { None };
    let c_view = match c {
        Dest::Tile(c, w) => tile(k, c, w, bb, t),
        Dest::Slot(c, at) => k.view(c, at, [bn, 1], Shape::new(t.bm, bn), t.within()),
    };
    let Some((ring, bulk)) = staged else { return k.store(c_view, out) };
    // SAFETY: the reduction's pipeline, the ring's only one, has ended.
    let scratch = unsafe { k.ring_scratch::<U>(ring, 0, Shape::new(t.bm, bn)) };
    k.store(scratch, out);
    let natural = |k: &mut Kernel<'k>| {
        let out = k.load(scratch);
        k.store(c_view, out);
    };
    let Some((c, w)) = window.filter(|_| bulk) else { return natural(k) };
    let whole = |k: &mut Kernel<'k>| {
        // A bulk store takes a plain tile: never a flattened one's gathered rows.
        let c_view = tile(
            k,
            c,
            w,
            bb,
            &Tile2 { bounds: [None, None], flat: None, row0: t.row0.clone(), col0: t.col0.clone(), ..*t },
        );
        k.flush(c_view, scratch);
    };
    // A tile within the output on both axes; one across an edge is cut there.
    let within = [(&t.bounds[0], &t.row0, t.bm), (&t.bounds[1], &t.col0, bn)]
        .into_iter()
        .filter_map(|(bound, at, len)| Some((at.clone() + len).le(bound.clone()?)))
        .reduce(|a, b| a.and(b));
    match within {
        Some(within) => k.if_(within, whole, natural),
        None => whole(k),
    }
}

/// The block's `[bm, bn]` tile of an `[m, n]` parameter laid out in `w`: a
/// window of the batch's rows (a flattened partition's too where its rows
/// lie unbroken, the launch's row count the bound), or under a gathered one
/// (`t.flat`) the gather of its rows from the batches' padded ones, its
/// stores past the live rows dropped as its loads there read zero.
fn tile<'k, U: Elem, A: Access>(
    k: &mut Kernel<'k>,
    p: ParamRef<'k, U, A>,
    w: Window,
    bb: &Option<Sc<'k>>,
    t: &Tile2<'k>,
) -> Gmem<'k, U, A> {
    let Tile2 { m, bm, bn, ref row0, ref col0, ref bounds, ref flat, .. } = *t;
    match flat.as_ref().filter(|flat| flat.gathered()) {
        Some(flat) => {
            let v = k.gather(
                p,
                w.from(Sc::from(0)),
                flat.offset(w.ld),
                Some(flat.valid.clone()),
                Shape::new(bm, bn),
                bounds[1].clone(),
            );
            k.at(v, 0, col0.clone())
        }
        None => {
            let v = k.view(p, w.from(batch_offset(bb, w.elems(m))), [w.ld, 1], Shape::new(bm, bn), bounds.clone());
            k.at(v, row0.clone(), col0.clone())
        }
    }
}

/// [`Epilogue::rope`] on the output tile `x`, in a tile holding rotated
/// columns: `x·cos + x'·sin`, `x'` the element half a head along
/// ([`Kernel::flip`]) and `sin` negated over a head's first half.
/// A tile across the last rotated head keeps `x` past it. A normed head
/// ([`Rope::norm`]) is normalized first. Under a flat partition the rows
/// are the batches' live rows ([`FlatMap`]): each reads its own batch's
/// table row, a padded one none.
fn turn<'k, T: Elem>(
    k: &mut Kernel<'k>,
    kept: Regs<'k, F32>,
    (rope, cos, sin, norm): Turn<'k, T>,
    bb: &Option<Sc<'k>>,
    t: &Tile2<'k>,
) -> Regs<'k, F32> {
    let Tile2 { bm, bn, ref row0, ref col0, ref flat, .. } = *t;
    let (half, turned) = (rope.head_dim / 2, rope.heads * rope.head_dim);
    let [y] = k.select_if(
        col0.clone().lt(turned),
        |k| {
            let x = match rope.norm.zip(norm) {
                Some((eps, w)) => normed(k, kept, rope.head_dim, f64::from(eps.get()), (w, turned), t),
                None => kept,
            };
            let base = if rope.per_batch { batch_offset(bb, rope.seq * half) } else { Sc::from(0) };
            let table = |k: &mut Kernel<'k>, p: ParamRef<'k, T, In>| {
                // Every head of row `r` reads the table row of its position.
                let (base, at, valid) = match flat {
                    Some(flat) => {
                        let at = if rope.per_batch {
                            (flat.batch.clone() * rope.seq + flat.within.clone() % rope.seq) * half
                        } else {
                            (flat.within.clone() % rope.seq) * half
                        };
                        (Sc::from(0), at, Some(flat.valid.clone()))
                    }
                    None => (base.clone(), (row0.clone() + k.row()) % rope.seq * half, None),
                };
                let v = k.gather(p, base, at, valid, Shape::new(bm, bn), None);
                let v = k.periodic(v, half);
                load_f32(k, v)
            };
            let (c, s) = (table(k, cos), table(k, sin));
            let cols = Shape::new(1, bn);
            let col = k.coord(cols, Axis::Col);
            let int = |k: &mut Kernel<'k>, v: Sc<'k>| k.splat::<I32>(cols, v);
            // A column of a head's first half: `c / half` is twice `c / head_dim`.
            let (halves, heads, two) = (int(k, Sc::from(half)), int(k, Sc::from(rope.head_dim)), int(k, Sc::from(2)));
            let in_half = k.binary(col, halves, BinaryOp::Div);
            let head = k.binary(col, heads, BinaryOp::Div);
            let twice = k.binary(head, two, BinaryOp::Mul);
            let first = k.compare(in_half, twice, CmpOp::Eq);
            let (minus, plus) = (k.fill::<F32>(cols, Const::Float(-1.0)), k.fill::<F32>(cols, Const::Float(1.0)));
            let sign = k.where_(first, minus, plus);
            let s = k.binary(s, sign, BinaryOp::Mul);
            let partner = k.flip(x, Axis::Col, half as u32);
            let xc = k.binary(x, c, BinaryOp::Mul);
            let y = k.mul_add(partner, s, xc);
            if turned.is_multiple_of(bn) {
                return [y];
            }
            let whole = Shape::new(bm, bn);
            let at = k.coord(whole, Axis::Col);
            let end = k.splat::<I32>(whole, Sc::from(turned) - col0.clone());
            let inside = k.compare(at, end, CmpOp::Lt);
            [k.where_(inside, y, kept)]
        },
        |_| [kept],
    );
    y
}

/// The tile `x` with each head of `d` columns RMS-normalized along its row
/// and weighted by its columns of `w [turned]`: `x · rsqrt(mean(x²) + eps) · w`.
fn normed<'k, T: Elem>(
    k: &mut Kernel<'k>,
    x: Regs<'k, F32>,
    d: usize,
    eps: f64,
    (w, turned): (ParamRef<'k, T, In>, usize),
    t: &Tile2<'k>,
) -> Regs<'k, F32> {
    let Tile2 { bm, bn, ref col0, .. } = *t;
    let whole = Shape::new(bm, bn);
    let sq = k.binary(x, x, BinaryOp::Mul);
    let scaled = |k: &mut Kernel<'k>, sq: Regs<'k, F32>| {
        let sum = k.reduce(sq, Axis::Row, ReduceOp::Sum);
        let var = affine(k, sum, 1.0 / d as f64, eps);
        let inv = k.unary(var, UnaryOp::Rsqrt);
        k.binary(x, inv, BinaryOp::Mul)
    };
    let y = if bn == d {
        scaled(k, sq)
    } else {
        // A head's sum takes its own columns of the row.
        let col = k.coord(whole, Axis::Col);
        let width = k.splat::<I32>(whole, Sc::from(d));
        let head = k.binary(col, width, BinaryOp::Div);
        let zero = konst(k, x, 0.0);
        (0..bn / d).fold(zero, |y, h| {
            let at = k.splat::<I32>(whole, Sc::from(h));
            let own = k.compare(head, at, CmpOp::Eq);
            let sq = k.where_(own, sq, zero);
            let scaled = scaled(k, sq);
            k.where_(own, scaled, y)
        })
    };
    let v = k.view(w, 0, [0, 1], Shape::new(1, bn), [None, bound(turned, bn)]);
    let v = k.at(v, 0, col0.clone());
    let w = load_f32(k, v);
    k.binary(y, w, BinaryOp::Mul)
}

/// The second program of a split reduction: `c = epilogue(Σ_z partial[z])`
/// over f32 partials, `bm × bn` tiles per block: over the whole output from
/// `partial [split, m, n]`, or over the tiles of a GEMM's run ([`Parts`]).
#[derive(Clone, Debug, PartialEq)]
pub struct SplitMergeSpec {
    pub m: usize,
    pub n: usize,
    pub split: usize,
    pub epilogue: Epilogue,
    /// `[bm, bn]`, powers of two (dividing the [`Parts`]' tile).
    pub tile: [usize; 2],
    pub parts: Option<Parts>,
    /// The residual's and the output's windows; never an A.
    pub windows: Windows,
}

/// The output tiles a run of a GEMM's raster partials holds, a
/// `[tile]` slot of each per split: `partial [split, run count, tile]`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Parts {
    pub order: TileOrder,
    /// The GEMM's `[bm, bn]`.
    pub tile: [usize; 2],
    pub run: Run,
}

/// Parameters in order: `partial` f32 (`[split, m, n]`, or a [`Parts`]'
/// slots), `bias [n]` if any, `residual [m, n]` if any, `c [m, n]` (f32
/// when `out_f32`). Over a run's parts only the run's tiles of `c` are
/// written.
pub fn split_merge<T: Elem>(spec: &SplitMergeSpec) -> Program {
    if spec.epilogue.out_f32 { merge::<T, F32>(spec) } else { merge::<T, T>(spec) }
}

fn merge<T: Elem, U: Elem>(spec: &SplitMergeSpec) -> Program {
    Kernel::record("split_merge", |k| merge_body::<T, U>(k, spec))
}

fn merge_body<'k, T: Elem, U: Elem>(k: &mut Kernel<'k>, spec: &SplitMergeSpec) {
    let SplitMergeSpec { m, n, split, epilogue: epi, tile: [bm, bn], parts, windows } = *spec;
    assert!(!epi.gated && epi.rope.is_none(), "a gated or turned output is not split");
    assert!(windows.a.is_none(), "a merge reads no A");
    let elems = parts.map_or(m * n, |p| p.run.count() * p.tile[0] * p.tile[1]);
    let partial = k.input::<F32>("partial", split * elems);
    let bias = epi.bias.then(|| k.input::<T>("bias", n));
    let (rw, cw) = (windows.residual(n), windows.c(n));
    let residual = epi.residual.then(|| k.input::<U>("residual", rw.elems(m)));
    let c = k.output::<U>("c", cw.elems(m));
    let shape = Shape::new(bm, bn);
    let (sum, tile) = match parts {
        None => {
            k.grid([Sc::from(m.div_ceil(bm)), Sc::from(n.div_ceil(bn)), Sc::from(1)]);
            k.warps(4);
            let (row0, col0) = (k.block(0) * bm, k.block(1) * bn);
            let bounds = [bound(m, bm), bound(n, bn)];
            let sum = summed(k, split, shape, |k, z| {
                let part = k.view(partial, z * (m * n), [n, 1], shape, bounds.clone());
                k.at(part, row0.clone(), col0.clone())
            });
            (sum, Tile2 { m, n, bm, bn, row0, col0, bounds, flat: None })
        }
        Some(Parts { order, tile: [tm, tn], run }) => {
            assert!(
                tm.is_multiple_of(bm) && tn.is_multiple_of(bn),
                "a merge tile {:?} divides the GEMM's {:?}",
                [bm, bn],
                [tm, tn]
            );
            // Grid x: the run's tiles; grid y: a tile's merge tiles, row-major.
            let across = tn / bn;
            k.grid([Sc::from(run.count()), Sc::from(tm / bm * across), Sc::from(1)]);
            k.warps(4);
            let (local, sub) = (k.block(0), k.block(1));
            let (tr, tc) = order.walk(local.clone() + run.first(), Sc::from(m.div_ceil(tm)), n.div_ceil(tn));
            let (sr, sc) = (sub.clone() / across, sub % across);
            let (row0, col0) = (tr * tm + sr.clone() * bm, tc * tn + sc.clone() * bn);
            let slot = local * (tm * tn) + sr * (bm * tn) + sc * bn;
            // A merge tile past the edge lies in a GEMM tile across it: cut
            // where those are, in the slots as in the output.
            let tile = Tile2 { m, n, bm, bn, row0, col0, bounds: [bound(m, tm), bound(n, tn)], flat: None };
            let within = tile.within();
            let sum = summed(k, split, shape, |k, z| {
                k.view(partial, slot.clone() + z * (run.count() * tm * tn), [tn, 1], shape, within.clone())
            });
            (sum, tile)
        }
    };
    finish::<T, U>(k, vec![sum], epi, bias, residual.map(|r| (r, rw)), None, Dest::Tile(c, cw), &None, &tile, None);
}

/// The sum of the `split` f32 partials `part` views at each split.
fn summed<'k>(
    k: &mut Kernel<'k>,
    split: usize,
    shape: Shape,
    part: impl Fn(&mut Kernel<'k>, Sc<'k>) -> Gmem<'k, F32>,
) -> Regs<'k, F32> {
    let zero = k.zeros::<F32>(shape);
    let [sum] = k.loop_(split, [zero], |k, z, [acc]| {
        let part = part(k, z);
        let part = k.load(part);
        [k.binary(*acc, part, BinaryOp::Add).into()]
    });
    *sum
}

/// The K-streaming pipeline: the `sa`-shaped A tile `a(step, step·bk)` and
/// `N` B tiles per step into shared rings run as `schedule` says, each
/// operand of a slot held as `slices` k-slices ([`GemmCfg::slices`]), one
/// accumulator per B ([`MmaIn::Acc`]); with them, the ring's larger operand
/// allocation, scratch once the pipeline has ended.
#[allow(clippy::too_many_arguments)]
pub(super) fn mainloop<'k, T: MmaIn, const N: usize>(
    k: &mut Kernel<'k>,
    sa: Shape,
    a: &impl Fn(&mut Kernel<'k>, Sc<'k>, Sc<'k>) -> Gmem<'k, T>,
    bs: [Gmem<'k, T>; N],
    trips: usize,
    schedule: Schedule,
    bk: usize,
    first_step: Option<Sc<'k>>,
    slices: usize,
) -> ([Acc<'k, T::Acc>; N], Ring<'k, T>) {
    let sb = k.shape(bs[0]);
    let (sa_s, sb_s) = (Shape::new(sa.rows, bk / slices), Shape::new(sb.rows, bk / slices));
    let a_s = k.ring::<T>("a_s", sa.elems(), schedule);
    let b_s = [(); N].map(|()| k.ring::<T>("b_s", sb.elems(), schedule));
    let init = [(); N].map(|()| k.zeros::<T::Acc>(Shape::new(sa.rows, sb.rows)));
    let accs = k.pipeline(
        trips,
        a_s,
        init,
        |k, step, slot| {
            let step = first_step.map_or(step.clone(), |s| s + step);
            let koff = step.clone() * bk;
            for s in 0..slices {
                let kcol = koff.clone() + s * sa_s.cols;
                let a_g = a(k, step.clone(), kcol.clone());
                let a_g = k.narrow(a_g, sa_s);
                let a_t = k.slot_part(a_s, &slot, s, sa_s);
                k.stage(a_t, a_g, CopyMode::Async);
                for (src, alloc) in bs.into_iter().zip(b_s) {
                    let g = k.at(src, 0, kcol.clone());
                    let g = k.narrow(g, sb_s);
                    let t = k.slot_part(alloc, &slot, s, sb_s);
                    k.stage(t, g, CopyMode::Async);
                }
            }
        },
        |k, _step, slot, mut accs| {
            for s in 0..slices {
                let a_t = k.slot_part(a_s, &slot, s, sa_s);
                let mut i = 0;
                accs = accs.map(|acc| {
                    let b_t = k.slot_part(b_s[i], &slot, s, sb_s);
                    i += 1;
                    k.mma(acc, a_t, false, b_t, true)
                });
            }
            accs
        },
    );
    (accs, if sa.rows >= sb.rows { a_s } else { b_s[0] })
}
