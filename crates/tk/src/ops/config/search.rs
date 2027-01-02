//! The search machinery every family's ranking shares: the bounds that keep
//! a ranking finite, the tile twins a shortlist holds one pipeline of, and
//! the compile-driven search of the first clean configs.

use std::collections::{HashMap, HashSet};
use std::fmt::Debug;
use std::hash::Hash;
use std::num::NonZeroUsize;

use svod_dtype::GpuArch;

use crate::atoms::{Core, Target, TargetArch};
use crate::ir::Schedule;
use crate::kernels::attention::{FaCfg, Forms, WARP_ROWS, narrowest_warp_rows};
use crate::kernels::conv::ConvCfg;
use crate::kernels::gemm::{GemmCfg, Store, TailSplit, TileOrder};
use crate::kernels::nearest::{LaneQueue, NearestCfg, Pow2, SelectCfg, Way};
use crate::kernels::rows::NormCfg;
use crate::tune::Compiled;

use super::cost::BAND;

/// Targets with kernels: CUDA sm_80+ on `mma.sync` + `cp.async` + `ldmatrix`,
/// sm_90 adding the `wgmma` warpgroup core and the TMA bulk copies on
/// mbarriers, and AMD matrix cores with register-staged fills: RDNA3/3.5/4
/// WMMA and CDNA3/4 MFMA 16×16×16 on wave64. Metal has atoms but no kernels.
pub fn has_kernels(target: &Target) -> bool {
    match target.arch {
        TargetArch::Gpu(GpuArch::Cuda(c)) => c.major >= 8,
        TargetArch::Gpu(GpuArch::Amd(a)) => a.has_matrix_cores(),
        TargetArch::Gpu(GpuArch::Metal(_)) => false,
        TargetArch::Cpu(_) => target.geometry().is_some(),
    }
}

/// Why a ranking leaves a config out: what the target and the problem's
/// static part decide, settled once per
/// [`Family::Static`](super::cost::Family::Static)
/// ([`Planner::feasible`](super::cost::Planner::feasible)), or what its
/// shape does.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Rejected {
    Target(TargetRejected),
    Shape(ShapeRejected),
}

impl From<TargetRejected> for Rejected {
    fn from(why: TargetRejected) -> Self {
        Self::Target(why)
    }
}

impl From<ShapeRejected> for Rejected {
    fn from(why: ShapeRejected) -> Self {
        Self::Shape(why)
    }
}

/// Why a config runs no problem of its statics on the target, whatever the
/// shape.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TargetRejected {
    /// It does not lower on the target: no matrix core, a warp grid that
    /// does not tile the core's atoms, a fill that does not split into whole
    /// 16-byte chunks per thread ([`fills_in_chunks`](crate::layouts::fills_in_chunks)), a ring depth the
    /// fill does not run ([`Fill::runs`](crate::atoms::Fill::runs)), lists or key warps the kernel
    /// refuses ([`NearestCfg::lists`], [`FaCfg::shares_keys`]), or lane
    /// queues past the search's bounds.
    Lowers,
    /// Its shared memory passes the block's.
    Smem { need: usize, have: usize },
    /// Its tiles have no register layout.
    Layout,
    /// The registers a lane holds at once pass what it may.
    Registers { need: u32, have: u32 },
    /// It keeps more least scores a row than a register list holds.
    TopK { k: usize, most: usize },
}

/// Why a feasible config is left out of one problem's ranking: its shape.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ShapeRejected {
    /// Its step is shallower than two matrix-core depths where the
    /// reduction allows one.
    Shallow,
    /// Its step does not divide the reduction (a nearest chunk: is deeper
    /// than the whole reduction, a product over zeros; a convolution's: a
    /// tap).
    Divides,
    /// Its tiles pad the output past what a convolution bears.
    Padding,
    /// Its tail split does not run the problem: a batched, gated or turned
    /// GEMM (or a convolution), a tile the merge's does not divide, a split
    /// that does not divide the trips, or whole waves that leave no tail.
    Tail,
    /// Its tail split's f32 partials take more bytes than a call may
    /// allocate beside its operands: an eighth of device memory.
    Partials { need: usize, most: usize },
    /// A GEMM's live rows ([`LiveRows`](crate::kernels::LiveRows)) do not
    /// hold together: rows `m` other than their capacity; a flattened
    /// partition ([`FlatRows`](crate::kernels::FlatRows)) with a per-batch
    /// count off its capacity, a batch beside it, a bulk fill or store, or a
    /// tail split.
    Live,
}

/// A ranking: its configs with their costs ([`Planner::price`] ns of SM
/// time) and registers by the layout count, cheapest first (then fewer
/// registers) and [pruned](prune), logged under [`crate::ops::PLAN`] with how
/// many of the `spanned` configs it left out.
pub(super) fn sorted<C: Tiled + Debug>(
    problem: &impl Debug,
    mut ranked: Vec<(f64, u32, C)>,
    spanned: usize,
) -> Vec<(f64, u32, C)> {
    ranked.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
    let admitted = ranked.len();
    prune(&mut ranked);
    let (pruned, rejected) = (admitted - ranked.len(), spanned - admitted);
    tracing::debug!(target: crate::ops::PLAN, ?problem, admitted, rejected, pruned, "ranking");
    for (rank, (ns, regs, cfg)) in ranked.iter().take(LOGGED).enumerate() {
        tracing::debug!(target: crate::ops::PLAN, rank, ns, regs, ?cfg, "ranked");
    }
    // The shortlist times the first [`SHORTLIST`] tiles of this list and the
    // twins stage the first [`TWIN_TILES`] of its contenders, so a candidate
    // on a tile past them is never measured; a GEMM shortlist walks the
    // [`spread`] order, this the ranked one.
    if tracing::enabled!(target: crate::ops::PLAN, tracing::Level::DEBUG)
        && let Some(&(kept, ..)) = ranked.first()
    {
        let mut seen = HashSet::new();
        let (mut twins, mut shortlist) = (Vec::new(), Vec::new());
        for &(ns, _, c) in &ranked {
            if seen.insert(c.tile()) {
                if seen.len() > TWIN_TILES {
                    twins.push(ns);
                }
                if seen.len() > SHORTLIST {
                    shortlist.push(ns);
                }
            }
        }
        fired("TWIN_TILES", &twins, kept);
        fired("SHORTLIST", &shortlist, kept);
    }
    ranked
}

/// A search bound's fire-log: `bound` cut the modeled costs `dropped` from
/// a ranking whose kept best costs `kept`, and the cheapest of them within
/// [`BAND`] of it is a candidate it may have taken a contender from. One
/// line per shape names the bound, how many it cut within the band and that
/// one's ratio to the kept best; a bound whose cut sat outside the band
/// stays silent. The gathering at each bound runs only with the plan log's
/// debug level on ([`crate::ops::PLAN`]): never by default.
pub(super) fn fired(bound: &str, dropped: &[f64], kept: f64) {
    let within: Vec<f64> = dropped.iter().copied().filter(|cost| *cost <= BAND * kept).collect();
    let Some(best) = within.iter().copied().reduce(f64::min) else { return };
    tracing::debug!(
        target: crate::ops::PLAN,
        "bound {bound} dropped {} within band (best dropped {:.2}x of kept)",
        within.len(),
        best / kept
    );
}

/// Drops the configs of `ranked` (cheapest first) past [`PRUNED_PAST`] times
/// the cheapest one's cost once [`KEPT_TILES`] tiles are kept.
pub(crate) fn prune<C: Tiled>(ranked: &mut Vec<(f64, u32, C)>) {
    let Some(&(cheapest, ..)) = ranked.first() else { return };
    let gather = tracing::enabled!(target: crate::ops::PLAN, tracing::Level::DEBUG);
    let mut tiles = HashSet::new();
    let (mut past, mut kept) = (Vec::new(), Vec::new());
    let mut out = Vec::with_capacity(ranked.len());
    for (cost, regs, c) in ranked.drain(..) {
        let keep = cost <= PRUNED_PAST * cheapest || tiles.len() < KEPT_TILES;
        if keep {
            tiles.insert(c.tile());
            out.push((cost, regs, c));
        } else if gather {
            // Past the cost band [`PRUNED_PAST`] drops it; within, the kept
            // tiles ran out: [`KEPT_TILES`].
            (if cost > PRUNED_PAST * cheapest { &mut past } else { &mut kept }).push(cost);
        }
    }
    *ranked = out;
    if gather {
        fired("PRUNED_PAST", &past, cheapest);
        fired("KEPT_TILES", &kept, cheapest);
    }
}

/// Search bound: the configs of a ranking logged with their costs.
const LOGGED: usize = 16;
/// Search bound: a config this factor past the cheapest one's cost cannot
/// win (`tk_bench fit` measures the spread): the measured best and every config within the tuner's contender
/// band ([`crate::tune::CONTENDER`]) sit well inside it.
pub(crate) const PRUNED_PAST: f64 = 2.5;
/// Search bound: the tiles a ranking keeps whatever their cost, so a shortlist
/// whose cheapest tiles fail to compile clean still holds some to time.
pub(crate) const KEPT_TILES: usize = 16;

/// `ranked` (cheapest first, with its costs) led by the band's classes in
/// turn: each class's cheapest tile (classes in the order of their
/// cheapest), then each one's next, and so on, a tile's pipelines (ring
/// depth, unrolling) after it; then the rest as ranked. The model orders
/// the tiles of a class (a block tile's warp grids and depths) better than
/// it orders classes, so a shortlist from the front times every class the
/// band holds rather than one class's variants.
pub(crate) fn spread<C: Tiled, K: Eq + Hash>(ranked: Vec<(f64, C)>, class: impl Fn(&C) -> K) -> Vec<C> {
    let Some(&(best, _)) = ranked.first() else { return vec![] };
    let mut classes: Vec<(K, Vec<C>)> = vec![];
    let mut tiles = HashSet::new();
    for &(_, c) in ranked.iter().take_while(|(cost, _)| *cost <= BAND * best) {
        if !tiles.insert(c.tile()) {
            continue;
        }
        let key = class(&c);
        match classes.iter_mut().find(|(k, _)| *k == key) {
            Some((_, list)) => list.push(c),
            None => classes.push((key, vec![c])),
        }
    }
    let depth = classes.iter().map(|(_, list)| list.len()).max().unwrap_or(0);
    let mut out: Vec<C> = Vec::with_capacity(ranked.len());
    let mut placed = HashSet::new();
    for round in 0..depth {
        for (_, list) in &classes {
            let Some(&lead) = list.get(round) else { continue };
            // The tile's pipelines follow it, in ranked order.
            for &(_, c) in &ranked {
                if c.tile() == lead.tile() && placed.insert(c) {
                    out.push(c);
                }
            }
        }
    }
    out.extend(ranked.into_iter().map(|(_, c)| c).filter(|c| placed.insert(*c)));
    out
}

/// Search bound: the tiles the tune store measures per shape, their
/// pipelines compiled in parallel ([`Search`]): timing a tile costs about
/// a run budget ([`crate::tune::RUN_BUDGET`]) once the device's clock is
/// up, and the ranking cannot be trusted
/// to put the best within a few (see the module docs). Chosen so that the
/// tiles of the stored winners of every family and card sit within the
/// model's top [`SHORTLIST`].
pub(crate) const SHORTLIST: usize = 56;
/// Search bound: the most tiles of a timing whose other pipelines are
/// timed after it, among those within the tuner's contender band
/// ([`crate::tune::CONTENDER`]) of the leader: a tile enters the shortlist
/// as its first clean pipeline, which may sit well behind its best one, and
/// its standing drifts across runs, so a fixed depth would cut it on some
/// runs.
pub(crate) const TWIN_TILES: usize = 8;

/// A config's tile: all of it but its pipeline (ring depth, unrolling),
/// which the ranking orders by a cost model alone and the compiler may
/// refuse, so the shortlist holds one config per tile, its first clean
/// pipeline ([`shortlist`]); the tile that wins has its other pipelines,
/// its [`twins`](Self::twins), timed after.
pub(crate) trait Tiled: Copy + Eq + Hash + Send + Field {
    fn tile(&self) -> Self;

    /// The configs of `ranked` sharing this tile, each under this config's
    /// variant (a split count the tuner added): every pipeline of the tile.
    /// A family's `ranked` lists a tile's variants — the kinds
    /// [`represents`](Self::represents) refuses — right behind the pipeline
    /// they twin, so they reach the tuner as twins and never alone.
    fn twins(&self, ranked: &[Self]) -> Vec<Self>;

    /// Whether the config may stand for its tile in the shortlist and the
    /// first clean search; one that may not (a variant the twins stage
    /// explores) is timed only as a twin of a contender tile.
    fn represents(&self) -> bool {
        true
    }

    /// The config as the compact code a store line carries beside its
    /// index ([`super::super::tune`]'s format): its [`Field`]s in order
    /// between commas, so a line's candidates read without re-deriving the
    /// list their digest names.
    fn code(&self) -> String {
        let mut out = vec![];
        self.put(&mut out);
        out.join(",")
    }

    /// The config a [`code`](Self::code) holds; `None` where it is not the
    /// family's form.
    fn of_code(code: &str) -> Option<Self> {
        let mut fields = code.split(',').peekable();
        let cfg = Self::take(&mut fields)?;
        fields.next().is_none().then_some(cfg)
    }
}

/// A code's fields between its commas.
type Fields<'a> = std::iter::Peekable<std::str::Split<'a, char>>;

/// A field of a config's code: the tokens it writes, and what it reads back
/// from them (`None` where they are not its form).
pub(crate) trait Field: Sized {
    fn put(&self, out: &mut Vec<String>);
    fn take(fields: &mut Fields<'_>) -> Option<Self>;
}

macro_rules! number {
    ($($ty:ty),*) => {$(
        impl Field for $ty {
            fn put(&self, out: &mut Vec<String>) {
                out.push(self.to_string());
            }
            fn take(fields: &mut Fields<'_>) -> Option<Self> {
                fields.next()?.parse().ok()
            }
        }
    )*};
}
number!(usize, u32);

impl Field for bool {
    fn put(&self, out: &mut Vec<String>) {
        out.push(u8::from(*self).to_string());
    }
    fn take(fields: &mut Fields<'_>) -> Option<Self> {
        match fields.next()? {
            "1" => Some(true),
            "0" => Some(false),
            _ => None,
        }
    }
}

/// `~` a `None`, else the value's own fields.
impl<T: Field> Field for Option<T> {
    fn put(&self, out: &mut Vec<String>) {
        match self {
            Some(v) => v.put(out),
            None => out.push("~".into()),
        }
    }
    fn take(fields: &mut Fields<'_>) -> Option<Self> {
        if fields.peek() == Some(&"~") {
            fields.next();
            return Some(None);
        }
        T::take(fields).map(Some)
    }
}

impl Field for Pow2 {
    fn put(&self, out: &mut Vec<String>) {
        self.get().put(out);
    }
    fn take(fields: &mut Fields<'_>) -> Option<Self> {
        Pow2::new(usize::take(fields)?)
    }
}

/// `~` in registers, `q16` queued, `m` then the listing a score matrix, `g`
/// thin-batch CPU GEMV.
impl Field for Way {
    fn put(&self, out: &mut Vec<String>) {
        match self {
            Way::Registers => out.push("~".into()),
            Way::Queued(q) => out.push(format!("q{}", q.get())),
            Way::Matrix(select) => {
                out.push("m".into());
                select.put(out);
            }
            Way::Gemv => out.push("g".into()),
        }
    }
    fn take(fields: &mut Fields<'_>) -> Option<Self> {
        match fields.next()? {
            "~" => Some(Way::Registers),
            "m" => SelectCfg::take(fields).map(Way::Matrix),
            "g" => Some(Way::Gemv),
            q => Pow2::new(q.strip_prefix('q')?.parse().ok()?).map(Way::Queued),
        }
    }
}

impl<T: Field, const N: usize> Field for [T; N] {
    fn put(&self, out: &mut Vec<String>) {
        self.iter().for_each(|v| v.put(out));
    }
    fn take(fields: &mut Fields<'_>) -> Option<Self> {
        let mut out = Vec::with_capacity(N);
        for _ in 0..N {
            out.push(T::take(fields)?);
        }
        out.try_into().ok()
    }
}

/// `w`, `x` or `g`.
impl Field for Core {
    fn put(&self, out: &mut Vec<String>) {
        out.push(
            match self {
                Core::Warp => "w",
                Core::Wide => "x",
                Core::Group => "g",
            }
            .into(),
        );
    }
    fn take(fields: &mut Fields<'_>) -> Option<Self> {
        match fields.next()? {
            "w" => Some(Core::Warp),
            "x" => Some(Core::Wide),
            "g" => Some(Core::Group),
            _ => None,
        }
    }
}

/// A ring `r<depth>`, `u` after it when unrolled; two crews `p<kslice>`; a
/// ring filled in bulk `b<depth>`, as a ring, `l` last where its slots are
/// left ([`Schedule::leaves`]).
impl Field for Schedule {
    fn put(&self, out: &mut Vec<String>) {
        let (code, depth, unroll, leave) = match self {
            Schedule::Ring { depth, unroll } => ("r", depth.get(), *unroll, false),
            Schedule::PingPong { kslice } => ("p", kslice.get(), false, false),
            Schedule::Bulk { depth, unroll, leave } => ("b", depth.get(), *unroll, *leave),
        };
        out.push(format!("{code}{depth}{}{}", if unroll { "u" } else { "" }, if leave { "l" } else { "" }));
    }
    fn take(fields: &mut Fields<'_>) -> Option<Self> {
        let field = fields.next()?;
        let (kind, rest) = field.split_at(field.len().min(1));
        let (rest, leave) = rest.strip_suffix('l').map_or((rest, false), |rest| (rest, true));
        let (rest, unroll) = rest.strip_suffix('u').map_or((rest, false), |rest| (rest, true));
        let depth = || NonZeroUsize::new(rest.parse().ok()?);
        match kind {
            "r" if !leave => Some(Schedule::Ring { depth: depth()?, unroll }),
            "p" if !(unroll || leave) => Some(Schedule::PingPong { kslice: depth()? }),
            "b" => Some(Schedule::Bulk { depth: depth()?, unroll, leave }),
            _ => None,
        }
    }
}

/// `g` and the group's tile rows.
impl Field for TileOrder {
    fn put(&self, out: &mut Vec<String>) {
        out.push(format!("g{}", self.rows()));
    }
    fn take(fields: &mut Fields<'_>) -> Option<Self> {
        TileOrder::grouped(fields.next()?.strip_prefix('g')?.parse().ok()?)
    }
}

/// `t` and the blocks a tail tile splits over.
impl Field for TailSplit {
    fn put(&self, out: &mut Vec<String>) {
        out.push(format!("t{}", self.split()));
    }
    fn take(fields: &mut Fields<'_>) -> Option<Self> {
        TailSplit::new(fields.next()?.strip_prefix('t')?.parse().ok()?)
    }
}

/// `s` where staged, `sb` where stored from the ring in bulk, nothing where
/// direct: a code written before the field reads as direct.
impl Field for Store {
    fn put(&self, out: &mut Vec<String>) {
        match self {
            Store::Direct => {}
            Store::Staged => out.push("s".into()),
            Store::Bulk => out.push("sb".into()),
        }
    }
    fn take(fields: &mut Fields<'_>) -> Option<Self> {
        let coded = [("s", Store::Staged), ("sb", Store::Bulk)];
        let store = coded.into_iter().find_map(|(code, store)| fields.next_if_eq(&code).map(|_| store));
        Some(store.unwrap_or(Store::Direct))
    }
}

/// A config's code: its fields in order, each a [`Field`]; the comment
/// gives a code.
macro_rules! coded {
    ($(#[$doc:meta])* $ty:ident { $($field:ident),* }) => {
        $(#[$doc])*
        impl Field for $ty {
            fn put(&self, out: &mut Vec<String>) {
                $(self.$field.put(out);)*
            }
            fn take(fields: &mut Fields<'_>) -> Option<Self> {
                Some(Self { $($field: Field::take(fields)?),* })
            }
        }
    };
}
coded!(SelectCfg { warps, queue, filter });
coded!(LaneQueue { width, depth, passes });
coded!(Forms { truncate_p, sum_after, skip_rescale, raw_max, bias_direct });
/// `w,128,256,64,2,4,r3u,g8,~` (`t4` a tail split, `s` staged store, `sb` bulk
/// store, trailing `p` pre-packed panels).
impl Field for GemmCfg {
    fn put(&self, out: &mut Vec<String>) {
        self.core.put(out);
        self.tile.put(out);
        self.warps.put(out);
        self.schedule.put(out);
        self.order.put(out);
        self.tail.put(out);
        self.store.put(out);
        if self.packed {
            out.push("p".into());
        }
    }

    fn take(fields: &mut Fields<'_>) -> Option<Self> {
        let core = Field::take(fields)?;
        let tile = Field::take(fields)?;
        let warps = Field::take(fields)?;
        let schedule = Field::take(fields)?;
        let order = Field::take(fields)?;
        let tail = Field::take(fields)?;
        let store = Field::take(fields)?;
        let packed = fields.next_if_eq(&"p").is_some();
        Some(Self { core, tile, warps, schedule, order, tail, store, packed })
    }
}
coded!(
    /// `w,64,64,32,2,2,r2,g8,~,4`
    ConvCfg { gemm, split }
);
coded!(
    /// `64,64,r3,1,1,0,0,1,1,1,16,g`
    FaCfg { bq, bkv, schedule, splits, forms, key_warps, warp_rows, core }
);
coded!(
    /// `4`
    NormCfg { br }
);
/// `64,64,r2,16,~,1,~,4,2,0` (`q16` queued, `m,4,2,0` a score matrix; trailing
/// `x` when `core` is [`Core::Wide`], omitted for [`Core::Warp`]).
impl Field for NearestCfg {
    fn put(&self, out: &mut Vec<String>) {
        self.bq.put(out);
        self.bkv.put(out);
        self.schedule.put(out);
        self.warp_rows.put(out);
        self.bk.put(out);
        self.splits.put(out);
        self.list.put(out);
        self.lanes.put(out);
        if self.core != Core::Warp {
            self.core.put(out);
        }
    }

    fn take(fields: &mut Fields<'_>) -> Option<Self> {
        let bq = Field::take(fields)?;
        let bkv = Field::take(fields)?;
        let schedule = Field::take(fields)?;
        let warp_rows = Field::take(fields)?;
        let bk = Field::take(fields)?;
        let splits = Field::take(fields)?;
        let list = Field::take(fields)?;
        let lanes = Field::take(fields)?;
        let core = match fields.peek() {
            Some(&("w" | "x" | "g")) => Core::take(fields)?,
            _ => Core::Warp,
        };
        Some(Self { bq, bkv, schedule, warp_rows, bk, splits, list, lanes, core })
    }
}

/// The configs of `ranked` that may stand for their tiles, in order.
pub(crate) fn representatives<C: Tiled>(ranked: &[C]) -> Vec<C> {
    ranked.iter().copied().filter(Tiled::represents).collect()
}

/// A tile's raster and tail split are variants of it, as its pipelines
/// are: the planner walks every tile at the default raster and offers a
/// tile's split beside its unsplit pipelines where it prices the split
/// cheaper or near ([`GemmProblem::ranked`](super::GemmProblem)), timed only
/// as a twin of a contender tile; a config read back from a code may carry
/// another raster.
impl Tiled for GemmCfg {
    fn tile(&self) -> Self {
        let tile = [self.tile[0], self.tile[1], 0];
        let (order, store) = (TileOrder::DEFAULT, Store::Direct);
        GemmCfg { tile, schedule: self.schedule.tile(), order, tail: None, store, ..*self }
    }

    fn twins(&self, ranked: &[Self]) -> Vec<Self> {
        ranked.iter().filter(|c| c.tile() == self.tile()).copied().collect()
    }

    /// Neither a split, a staged store nor a bulk fill stands for a tile:
    /// each runs only where the tuner timed it against its plain pipeline,
    /// never as the untuned first pick.
    fn represents(&self) -> bool {
        self.tail.is_none() && self.store == Store::Direct && !matches!(self.schedule, Schedule::Bulk { .. })
    }
}

impl Tiled for ConvCfg {
    fn tile(&self) -> Self {
        ConvCfg { gemm: self.gemm.tile(), ..*self }
    }

    /// A split's twins keep its depth as well as its split: a partial
    /// kernel's split must divide its trips, and a tile's depths divide
    /// differently (3456 taps are 108 trips at a depth of 32, 54 at 64).
    fn twins(&self, ranked: &[Self]) -> Vec<Self> {
        self.gemm
            .twins(&ranked.iter().map(|c| c.gemm).collect::<Vec<_>>())
            .into_iter()
            .filter(|gemm| self.split == 1 || gemm.tile[2] == self.gemm.tile[2])
            .map(|gemm| ConvCfg { gemm, ..*self })
            .collect()
    }
}

/// The blocks, the splits and the softmax forms: a forms pair is two tiles.
/// A tile is its query and key block sizes and its key warps: a different
/// number of key warps is a different kernel structure, not a pipeline of
/// the same one. Its rows per warp are a variant its twins carry, as its
/// pipelines are: the one-row config represents the tile.
impl Tiled for FaCfg {
    fn tile(&self) -> Self {
        FaCfg { schedule: self.schedule.tile(), warp_rows: WARP_ROWS, ..*self }
    }

    fn twins(&self, ranked: &[Self]) -> Vec<Self> {
        let block = |c: &FaCfg| (c.bq, c.bkv, c.key_warps, c.core);
        ranked
            .iter()
            .filter(|c| block(c) == block(self))
            .map(|c| FaCfg { schedule: c.schedule, warp_rows: c.warp_rows, ..*self })
            .collect()
    }

    /// Neither two atom rows per warp nor a bulk fill stands for a tile:
    /// each is timed only as a twin of the tile's one-row `cp.async`
    /// pipeline, never taken as the untuned first pick (the wide core runs
    /// one row per warp a block, so there the rows are no variant).
    fn represents(&self) -> bool {
        let rows = self.core == Core::Wide
            || (self.stages() == 1 && self.key_warps == 1 && self.warp_rows == self.bq)
            || self.warp_rows == narrowest_warp_rows(self.core, WARP_ROWS, self.bq);
        rows && !matches!(self.schedule, Schedule::Bulk { .. })
    }
}

impl Tiled for NormCfg {
    fn tile(&self) -> Self {
        *self
    }

    fn twins(&self, _: &[Self]) -> Vec<Self> {
        vec![*self]
    }
}

/// A tile is its query and candidate blocks, its rows per warp, its depth
/// chunk and its lists; its ring depth and unrolling are its pipelines, and
/// whether its lane queues take a trip in rounds or in passes its twins too
/// (timed where the tile leads, never taking a place of the shortlist).
impl Tiled for NearestCfg {
    fn tile(&self) -> Self {
        let lanes = self.lanes.map(|l| LaneQueue { passes: false, ..l });
        NearestCfg { schedule: self.schedule.tile(), lanes, ..*self }
    }

    /// The ranked (unsplit) pipelines of the tile, at the split the tuner
    /// gave this config.
    fn twins(&self, ranked: &[Self]) -> Vec<Self> {
        let split = |c: &Self| NearestCfg { splits: self.splits, ..*c };
        ranked.iter().map(split).filter(|c| c.tile() == self.tile()).collect()
    }
}

/// The first config of each tile of `ranked`, in ranked order.
pub(crate) fn distinct<C: Tiled>(ranked: &[C]) -> impl Iterator<Item = C> + '_ {
    let mut seen = HashSet::new();
    ranked.iter().copied().filter(move |c| seen.insert(c.tile()))
}

pub(crate) fn distinct_configs<C: Tiled>(list: &[C]) -> Vec<C> {
    let mut seen = HashSet::new();
    list.iter().copied().filter(|c| seen.insert(*c)).collect()
}

/// The indices of the first [`SHORTLIST`] configs of `ranked` whose
/// compiled kernels do not spill, one per tile (its first clean pipeline,
/// so a spilling unrolled ring yields to its rolled twin), in ranked order;
/// after them, within the [`SHORTLIST`], the tiles none of whose pipelines
/// compiled clean, each by its first spilling one: the compiled kernel
/// judges what it can and the time the rest (a spilling kernel still beats
/// the graph's, and may beat the clean pick).
/// `compiles` is handed what the [`Search`] wants as soon as it wants it
/// (the tuner compiles in parallel, in the order handed), each verdict
/// taken as it lands, until nothing more is wanted. `None` when nothing
/// compiled: no device to judge on.
pub(crate) fn shortlist<C: Tiled>(ranked: &[C], compiles: &mut impl Compiles<C>) -> Option<Vec<usize>> {
    let mut search = Search::new(ranked, SHORTLIST);
    loop {
        while let Some(at) = search.next() {
            compiles.start(at, ranked[at]);
        }
        while compiles.idle()
            && let Some(at) = search.spare()
        {
            compiles.start(at, ranked[at]);
        }
        let Some((at, verdict)) = compiles.finished() else { return search.judged() };
        search.record(at, verdict);
    }
}

/// Compiles started by a ranked index, their verdicts back in any order.
pub(crate) trait Compiles<C> {
    fn start(&mut self, at: usize, config: C);
    /// Whether a compile started now would run at once, beside nothing queued.
    fn idle(&self) -> bool;
    /// A compile that finished, waiting for one; `None` when none is in flight.
    fn finished(&mut self) -> Option<(usize, Compiled)>;
}

/// The shortlist's search of a ranked list: it compiles what a walk in
/// ranked order compiling one config at a time compiles, so the verdicts
/// alone decide, never the order they come back in. That walk stops at the
/// `limit`th tile found clean and skips a config once a pipeline of its
/// tile ahead of it is clean; here a config is wanted ([`Self::next`]) once
/// every pipeline of its tile ahead of it is judged unclean and fewer than
/// `limit` tiles ahead of it are clean or have a compile in flight. Where
/// the compiler has room, the next pipeline of a tile whose pipeline ahead
/// is still compiling may start early ([`Self::spare`]): a slow compile
/// (one killed at its deadline) holds no chain of its tile's pipelines up
/// one after another, and the walk ignores what it would not have asked.
struct Search {
    /// Each config's tile, numbered in order of first appearance.
    tiles: Vec<usize>,
    limit: usize,
    verdicts: Vec<Option<Compiled>>,
    asked: Vec<bool>,
}

impl Search {
    fn new<C: Tiled>(ranked: &[C], limit: usize) -> Self {
        let mut ids = HashMap::new();
        let tiles = ranked
            .iter()
            .map(|c| {
                let next = ids.len();
                *ids.entry(c.tile()).or_insert(next)
            })
            .collect();
        Self { tiles, limit, verdicts: vec![None; ranked.len()], asked: vec![false; ranked.len()] }
    }

    /// The next config wanted, marked asked; `None` while the rest wait on
    /// verdicts in flight, and once nothing more is wanted.
    fn next(&mut self) -> Option<usize> {
        let (mut clean, mut open) = (HashSet::new(), HashSet::new());
        for (at, &tile) in self.tiles.iter().enumerate() {
            if clean.len() + open.len() >= self.limit {
                return None;
            }
            if clean.contains(&tile) || open.contains(&tile) {
                continue;
            }
            match self.verdicts[at] {
                Some(Compiled::Clean) => _ = clean.insert(tile),
                Some(_) => {}
                None if self.asked[at] => _ = open.insert(tile),
                None => {
                    self.asked[at] = true;
                    return Some(at);
                }
            }
        }
        None
    }

    /// A pipeline the walk may yet want, marked asked: the first not asked
    /// of a tile whose pipeline ahead of it is compiling, within the tiles
    /// [`Self::next`] reaches. Its verdict counts only where the walk asks
    /// for it: a clean pipeline ahead of it takes its tile first, and past
    /// the `limit`th clean tile the shortlist ends.
    fn spare(&mut self) -> Option<usize> {
        let (mut clean, mut open) = (HashSet::new(), HashSet::new());
        for (at, &tile) in self.tiles.iter().enumerate() {
            if clean.len() + open.len() >= self.limit {
                return None;
            }
            if clean.contains(&tile) {
                continue;
            }
            if open.contains(&tile) {
                if self.verdicts[at].is_none() && !self.asked[at] {
                    self.asked[at] = true;
                    return Some(at);
                }
                continue;
            }
            match self.verdicts[at] {
                Some(Compiled::Clean) => _ = clean.insert(tile),
                None if self.asked[at] => _ = open.insert(tile),
                _ => {}
            }
        }
        None
    }

    fn record(&mut self, at: usize, verdict: Compiled) {
        self.verdicts[at] = Some(verdict);
    }

    /// The shortlist the verdicts make ([`shortlist`]): the clean tiles,
    /// then the spilling ones, a pipeline each.
    fn judged(&self) -> Option<Vec<usize>> {
        let mut tiles = HashSet::new();
        let at = |want| self.verdicts.iter().enumerate().filter(move |(_, v)| **v == Some(want)).map(|(i, _)| i);
        let first = |i: &usize| tiles.insert(self.tiles[*i]);
        let out: Vec<usize> = at(Compiled::Clean).chain(at(Compiled::Spilled)).filter(first).take(self.limit).collect();
        (!out.is_empty()).then_some(out)
    }
}

/// The indices of every config of `list` that compiles, spilling or not,
/// in order; `None` when nothing does. A tile's [twins](Tiled::twins) are
/// judged so: the shortlist set its spilling pipelines aside for a clean
/// one, but among a tile's pipelines the time alone decides, and an
/// unrolled ring that spills a little may be the fastest.
pub(crate) fn compiled<C: Tiled>(list: &[C], mut compile: impl FnMut(&[C]) -> Vec<Compiled>) -> Option<Vec<usize>> {
    let mut out = vec![];
    for (n, chunk) in list.chunks(SHORTLIST).enumerate() {
        let built = compile(chunk).into_iter().enumerate().filter(|(_, c)| *c != Compiled::Failed);
        out.extend(built.map(|(i, _)| n * SHORTLIST + i));
    }
    (!out.is_empty()).then_some(out)
}

/// Search bound: configs compiled at once in search of the first clean one: the first
/// ranked config nearly always is, and a search is what runs with tuning
/// off, where no test should pay for a lattice.
pub(crate) const FIRST: usize = 8;

/// The index of the first config of `ranked` whose compiled kernel does
/// not spill, judged as [`shortlist`] judges (every one spilling: the first
/// that compiles; nothing compiling: `None`), `compile` asked about batches
/// of [`FIRST`] in ranked order until one passes.
pub(crate) fn first_clean<C: Tiled>(ranked: &[C], mut compile: impl FnMut(&[C]) -> Vec<Compiled>) -> Option<usize> {
    let mut spilled = None;
    for (n, chunk) in ranked.chunks(FIRST).enumerate() {
        for (i, compiled) in compile(chunk).into_iter().enumerate() {
            match compiled {
                Compiled::Clean => return Some(n * FIRST + i),
                Compiled::Spilled => _ = spilled.get_or_insert(n * FIRST + i),
                Compiled::Failed => {}
            }
        }
    }
    spilled
}
