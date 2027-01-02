//! The tile program: statements in program order over block-collective tile
//! values. Nothing here is a DAG; identity is position, and the order the
//! author wrote is the order the kernel runs in.
//!
//! A program's phase is its type ([`Phase`]): what the lowering has decided
//! so far is a field of the phase, so an authored program has pipelines and
//! no layouts, and a laid one has every product oriented and no pipeline.
//! Layouts are not part of a value: the lowering assigns them from the atoms
//! that consume each value and the laid program carries them
//! ([`Program::layouts`]), starting from the few an author pins
//! ([`Program::pins`]).

use std::convert::Infallible;
use std::fmt::Debug;
use std::num::NonZeroUsize;

use svod_dtype::ScalarDType;

use crate::layouts::TileLayout;

/// What a program has decided. [`Authored`], it has its pipelines and none of
/// the lowering's choices; [`Expanded`], its pipelines are loops and
/// branches ([`crate::schedule::expand`]); [`Laid`], every product is
/// oriented, every deal takes its columns as the layouts hold them, every
/// shared allocation knows how it is stored and every register value has its
/// layout ([`crate::layouts::infer`]). A pass takes the phase it needs, so
/// none re-asserts another's work.
pub trait Phase: Copy + Debug + PartialEq + 'static {
    /// The pipeline statement, or none once expanded.
    type Pipeline: Clone + Debug + PartialEq;
    /// A product's orientation: the author's pin where there is one, or the
    /// inference's choice.
    type Orient: Copy + Debug + PartialEq;
    /// The source column each element of a deal takes ([`TileOp::Deal`]).
    type Deal: Clone + Debug + PartialEq;
    /// How a shared allocation is stored ([`Storage`]).
    type Storage: Clone + Debug + PartialEq;
    /// Every register value's layout.
    type Layouts: Clone + Debug + PartialEq;
    /// A synchronization statement: [`AuthoredSync`] before the templates
    /// expand, [`Sync`] after.
    type Sync: Copy + Debug + PartialEq + Into<Sync>;

    /// The pipeline `p` is, where the phase has them.
    fn pipeline(p: &Self::Pipeline) -> &Pipeline<Self>;
    fn pipeline_mut(p: &mut Self::Pipeline) -> &mut Pipeline<Self>;
    /// The source column element `(row, i)` of a deal's result takes, `i`
    /// the column `c·n + j` a deal `j` of `n` into `[rows, w]` names.
    fn dealt(order: &Self::Deal, row: usize, i: usize) -> usize;
    /// The axis a shared allocation stores consecutive elements along.
    fn along(storage: &Self::Storage) -> Axis;
}

/// The phase an author records ([`crate::build::Kernel::record`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Authored;

impl Phase for Authored {
    type Pipeline = Pipeline<Self>;
    type Orient = Option<Orient>;
    type Deal = ();
    type Storage = ();
    type Layouts = ();
    type Sync = AuthoredSync;

    fn pipeline(p: &Pipeline<Self>) -> &Pipeline<Self> {
        p
    }
    fn pipeline_mut(p: &mut Pipeline<Self>) -> &mut Pipeline<Self> {
        p
    }
    fn dealt((): &(), _: usize, i: usize) -> usize {
        i
    }
    fn along((): &()) -> Axis {
        Axis::Col
    }
}

/// The phase whose pipelines the schedule templates have expanded.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Expanded;

impl Phase for Expanded {
    type Pipeline = Infallible;
    type Orient = Option<Orient>;
    type Deal = ();
    type Storage = ();
    type Layouts = ();
    type Sync = Sync;

    fn pipeline(p: &Infallible) -> &Pipeline<Self> {
        match *p {}
    }
    fn pipeline_mut(p: &mut Infallible) -> &mut Pipeline<Self> {
        match *p {}
    }
    fn dealt((): &(), _: usize, i: usize) -> usize {
        i
    }
    fn along((): &()) -> Axis {
        Axis::Col
    }
}

/// The phase the layout inference leaves: what the emitter consumes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Laid;

impl Phase for Laid {
    type Pipeline = Infallible;
    type Orient = Orient;
    /// Per row of the result, the source column each flat column takes.
    type Deal = Vec<Vec<u32>>;
    type Storage = Storage;
    type Layouts = Vec<Option<TileLayout>>;
    type Sync = Sync;

    fn pipeline(p: &Infallible) -> &Pipeline<Self> {
        match *p {}
    }
    fn pipeline_mut(p: &mut Infallible) -> &mut Pipeline<Self> {
        match *p {}
    }
    fn dealt(order: &Vec<Vec<u32>>, row: usize, i: usize) -> usize {
        order[row][i] as usize
    }
    fn along(storage: &Storage) -> Axis {
        storage.along
    }
}

/// How a shared allocation stores its tiles, decided once their readers are
/// laid ([`crate::layouts::infer`]): consecutive elements run along `along`
/// (`Col` is row-major, `Row` column-major), the axis the readers' fragments
/// run along, and `halves` is the row bit each 16-byte chunk's halves are
/// exchanged on ([`crate::layouts::SharedSwizzle`]) where the readers meet
/// the target's banks only so.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Storage {
    pub along: Axis,
    pub halves: Option<u32>,
}

macro_rules! id {
    ($($name:ident),*) => {$(
        #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
        pub struct $name(pub(crate) u32);
        impl $name {
            pub fn index(self) -> usize {
                self.0 as usize
            }
        }
    )*};
}
id!(ValId, ScalarId, ParamId, SmemId);

/// Where a tile value lives.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Tier {
    Global,
    Smem,
    Reg,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Shape {
    pub rows: usize,
    pub cols: usize,
}

impl Shape {
    pub const fn new(rows: usize, cols: usize) -> Self {
        Self { rows, cols }
    }
    pub fn elems(self) -> usize {
        self.rows * self.cols
    }
    pub fn transposed(self) -> Self {
        Self { rows: self.cols, cols: self.rows }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Axis {
    Row,
    Col,
}

/// A tile value: its element type, logical shape, and where it lives.
#[derive(Clone, Debug, PartialEq)]
pub struct Value {
    pub dtype: ScalarDType,
    pub shape: Shape,
    pub place: Place,
}

impl Value {
    pub fn tier(&self) -> Tier {
        match self.place {
            Place::Reg => Tier::Reg,
            Place::Smem { .. } => Tier::Smem,
            Place::Global { .. } => Tier::Global,
        }
    }
}

/// A view into an allocation. Global and shared views are windows the author
/// moves with scalar expressions; registers are the value itself.
#[derive(Clone, Debug, PartialEq)]
pub enum Place {
    Reg,
    /// `alloc[offset + r·cols + c]` in a row-major allocation,
    /// `alloc[offset + c·rows + r]` in a column-major one ([`SmemAlloc::along`]),
    /// before the swizzle the lowering applies; `offset` in elements.
    Smem {
        alloc: SmemId,
        offset: ScalarId,
    },
    /// `param[offset + r·stride.0 + c·stride.1]`, in elements; `bounds` are
    /// the valid row/col counts of the window (`None` = fully in bounds).
    /// Stores past them are dropped and register loads past them read zero.
    /// A fill into shared memory lands as zeros a row past the row bound and
    /// a 16-byte chunk starting past the column bound: the row is addressed
    /// at the last valid one, so the read stays inside the parameter, which
    /// is why the rows' stride must cover the chunk the bound falls in.
    ///
    /// With `rows`, row `r` starts at `offset + rows.offset[Row := r]`
    /// instead (`stride.0` is unused) and a row outside `rows.valid` reads
    /// zero on every path, fills included: a gather whose padding is data.
    ///
    /// With `period`, column `c` reads column `c % period`: a table every
    /// `period` columns of the window repeat. It is read into registers
    /// only, and has no column bound.
    Global {
        param: ParamId,
        offset: ScalarId,
        stride: [ScalarId; 2],
        bounds: [Option<ScalarId>; 2],
        rows: Option<RowMap>,
        period: Option<usize>,
        /// Whether this global view addresses pre-packed hardware matrix panels
        /// (e.g. ARM SME `[k_steps, tile, k_per_step]` panels) rather than
        /// strided row/col elements.
        packed: bool,
    },
}

/// A per-row offset and validity, expressions over [`Scalar::Row`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct RowMap {
    pub offset: ScalarId,
    /// Nonzero where the row is in bounds; `None`: every row is.
    pub valid: Option<ScalarId>,
}

/// Scalar expressions live in an arena and are shared by index.
#[derive(Clone, Debug, PartialEq)]
pub enum Scalar {
    Const(i64),
    /// A bound symbolic variable of the launch (e.g. the live batch).
    Var(String),
    Special(Special),
    /// A loop induction variable or pipeline step; defined by its statement.
    Induction,
    Bin(BinOp, ScalarId, ScalarId),
    /// `param[index]` of an integer parameter (lengths, offsets, row maps).
    Load {
        param: ParamId,
        index: ScalarId,
    },
    /// The row coordinate inside the view whose [`RowMap`] reads it.
    Row,
    /// Whether some element of a boolean register tile is set among those
    /// the warp evaluating it holds: one for the whole block in the
    /// interpreter, whose block is one thread. Only a branch reads it, and
    /// only one whose results agree with the other branch's wherever the
    /// tile is clear ([`crate::build::Kernel::where_any`] selects so,
    /// [`crate::build::Kernel::if_any`] leaves it to its author), so how the
    /// lowering spreads the tile over warps cannot change them.
    Any(ValId),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Special {
    /// Block index along grid axis 0..3.
    Block(u8),
    /// Warp index within the block.
    Warp,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BinOp {
    Add,
    Sub,
    Mul,
    /// Truncating toward zero, as C's.
    Div,
    /// The remainder of [`BinOp::Div`]: the numerator's sign.
    Rem,
    Min,
    Max,
    Lt,
    Le,
    Eq,
    And,
    Or,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Const {
    Int(i64),
    Float(f64),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum UnaryOp {
    Neg,
    Exp2,
    Log2,
    Recip,
    Sqrt,
    Rsqrt,
    Abs,
    Not,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BinaryOp {
    Add,
    Sub,
    Mul,
    /// `a · b`, exactly as [`BinaryOp::Mul`]; the lowering skips the
    /// multiplies of a thread whose factors in `b` are all exactly 1, so an
    /// update that rarely applies (rescaling an accumulator) costs a compare
    /// where it does not.
    Scale,
    Div,
    Max,
    Min,
    Lt,
    Le,
    Eq,
    Ne,
    And,
    Or,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ReduceOp {
    Sum,
    Max,
    Min,
}

/// Pure tile operations. Elementwise operands must share a shape, or one of
/// them is a vector (`[rows, 1]` or `[1, cols]`) broadcast along the other axis.
#[derive(Clone, Debug, PartialEq)]
pub enum TileOp<P: Phase = Authored> {
    Fill(Const),
    /// A scalar in every element.
    Splat(ScalarId),
    /// The row or column index of every element, as `i32`.
    Coord(Axis),
    Unary {
        src: ValId,
        f: UnaryOp,
    },
    Binary {
        a: ValId,
        b: ValId,
        f: BinaryOp,
    },
    Cast {
        src: ValId,
        to: ScalarDType,
        round: Round,
    },
    /// `acc + A·B`, with `A` read transposed when `a_t` (an `[k, m]` tile) and
    /// `B` read transposed when `b_t` (an `[n, k]` tile). `orient` is which
    /// way round the core issues it: the author's pin or the inference's
    /// choice, as the phase holds it.
    Mma {
        acc: ValId,
        a: ValId,
        b: ValId,
        a_t: bool,
        b_t: bool,
        orient: P::Orient,
    },
    /// Reduce along `axis`: `Row` folds every row to one column (`[rows, 1]`),
    /// `Col` folds every column to one row (`[1, cols]`). The fold runs in
    /// the destination's type, so a 16-bit source may be summed in f32.
    Reduce {
        src: ValId,
        axis: Axis,
        f: ReduceOp,
    },
    Where {
        pred: ValId,
        a: ValId,
        b: ValId,
    },
    /// `a·b + c` rounded once: one fused instruction whatever the layout
    /// around it, where a separate multiply and add leave the backend free
    /// to fuse either multiply feeding the add.
    MulAdd {
        a: ValId,
        b: ValId,
        c: ValId,
    },
    /// Logical transpose of a register tile.
    Transpose {
        src: ValId,
    },
    /// Every element one step on along `axis` (`out[r][c] = src[r][c − 1]`
    /// along `Col`), the first row or column `fill`.
    Shift {
        src: ValId,
        axis: Axis,
        fill: Const,
    },
    /// Every element exchanged with the one whose coordinate along `axis`
    /// differs by the bits of `mask` (`out[r][c] = src[r][c ^ mask]` along
    /// `Col`): a butterfly, a step of a sorting or merging network. The
    /// axis is a multiple of the power of two past `mask` long.
    Flip {
        src: ValId,
        axis: Axis,
        mask: u32,
    },
    /// The `j`th of the columns each lane holds of its rows: `src` is
    /// `[rows, w·n]`, the result `[rows, w]` (`w` its columns, `j < n`), each
    /// element one of the same row of `src`, or with `col` that element's
    /// column (`i32`). Over `j < n` a row's results take each of its columns
    /// once, in the order the lowering holds them: column `c` of the result
    /// is held by the lanes holding `src`'s columns it takes, so dealing is
    /// a renaming of registers wherever the layouts allow, else the
    /// interpreter's order, column `c·n + j`. What a program computes from
    /// a deal must not depend on that order but through `col`.
    Deal {
        src: ValId,
        j: u32,
        col: bool,
        /// The source column each element takes, per row of the result, as
        /// the layouts the inference assigned hold them
        /// ([`crate::layouts::TileLayout::dealt`]): the device's order,
        /// which the interpreter replays once laid; before, the fallback
        /// order, column `c·n + j`.
        order: P::Deal,
    },
    /// The same elements held under the layout its consumer needs; inserted
    /// by the layout inference, never by an author (who pins layouts instead).
    Relayout {
        src: ValId,
    },
    /// A copy into a value that mutually exclusive branches each define once
    /// (the merge of an `if`), or that is defined before an `if` and again
    /// in its branch, which replaces it ([`crate::build::Kernel::if_any`]).
    Move {
        src: ValId,
    },
}

impl<P: Phase> TileOp<P> {
    /// The op in phase `Q`, its product's orientation through `orient` and
    /// its deal's order through `deal`.
    pub fn map<Q: Phase>(
        self,
        orient: impl FnOnce(P::Orient) -> Q::Orient,
        deal: impl FnOnce(P::Deal) -> Q::Deal,
    ) -> TileOp<Q> {
        match self {
            TileOp::Fill(c) => TileOp::Fill(c),
            TileOp::Splat(s) => TileOp::Splat(s),
            TileOp::Coord(axis) => TileOp::Coord(axis),
            TileOp::Unary { src, f } => TileOp::Unary { src, f },
            TileOp::Binary { a, b, f } => TileOp::Binary { a, b, f },
            TileOp::Cast { src, to, round } => TileOp::Cast { src, to, round },
            TileOp::Mma { acc, a, b, a_t, b_t, orient: o } => TileOp::Mma { acc, a, b, a_t, b_t, orient: orient(o) },
            TileOp::Reduce { src, axis, f } => TileOp::Reduce { src, axis, f },
            TileOp::Where { pred, a, b } => TileOp::Where { pred, a, b },
            TileOp::MulAdd { a, b, c } => TileOp::MulAdd { a, b, c },
            TileOp::Transpose { src } => TileOp::Transpose { src },
            TileOp::Shift { src, axis, fill } => TileOp::Shift { src, axis, fill },
            TileOp::Flip { src, axis, mask } => TileOp::Flip { src, axis, mask },
            TileOp::Deal { src, j, col, order } => TileOp::Deal { src, j, col, order: deal(order) },
            TileOp::Relayout { src } => TileOp::Relayout { src },
            TileOp::Move { src } => TileOp::Move { src },
        }
    }

    /// The register values the op reads.
    pub fn srcs(&self) -> impl Iterator<Item = ValId> {
        let [a, b, c] = match *self {
            TileOp::Fill(_) | TileOp::Splat(_) | TileOp::Coord(_) => [None; 3],
            TileOp::Unary { src, .. }
            | TileOp::Cast { src, .. }
            | TileOp::Reduce { src, .. }
            | TileOp::Transpose { src }
            | TileOp::Shift { src, .. }
            | TileOp::Flip { src, .. }
            | TileOp::Deal { src, .. }
            | TileOp::Relayout { src }
            | TileOp::Move { src } => [Some(src), None, None],
            TileOp::Binary { a, b, .. } => [Some(a), Some(b), None],
            TileOp::Mma { acc, a, b, .. } => [Some(acc), Some(a), Some(b)],
            TileOp::Where { pred, a, b } => [Some(pred), Some(a), Some(b)],
            TileOp::MulAdd { a, b, c } => [Some(a), Some(b), Some(c)],
        };
        [a, b, c].into_iter().flatten()
    }
}

/// Which operand of a packed GEMM a panel-packing copy prepares.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PackRole {
    A,
    B,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CopyMode {
    /// Complete before the next statement; the sync pass fences it.
    Sync,
    /// May complete later; the schedule template waits and fences it.
    Async,
    /// One half of a register-staged copy the schedule template placed and
    /// fences itself. Its global → register half loads as the kernel's fills
    /// read (at L2 only where they are `cp.async.cg` copies, plain loads
    /// where they are register-staged), so a register load in this mode
    /// moves bytes exactly as a fill would.
    Staged,
    /// One thread's bulk copy of the whole tile, global → shared, completing
    /// on `bar`, which the schedule template arrives at and waits for.
    Bulk { bar: SlotBar },
    /// Pack a global tile into a pre-packed global panel view
    /// (`Place::Global { packed: true }`) for operand `PackRole::A` or `B`.
    Pack(PackRole),
}

/// A loop-carried register: `phi` holds `init` on entry, is assigned `next`
/// at the end of every iteration, and holds the last `next` after the loop.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Carried {
    pub init: ValId,
    pub phi: ValId,
    pub next: ValId,
}

/// `iv` runs over `start..start + extent` (no trip at all below an extent
/// of one); several loops may share an `iv` (and the scalars defined from
/// it) over consecutive ranges.
#[derive(Clone, Debug, PartialEq)]
pub struct Loop<P: Phase = Authored> {
    pub iv: ScalarId,
    pub start: ScalarId,
    pub extent: ScalarId,
    pub carried: Vec<Carried>,
    pub body: Block<P>,
    /// Copies of the body per emitted iteration (1 = rolled); the schedule
    /// template sets it so ring-slot arithmetic folds to constants.
    pub unroll: u32,
    /// Which of a pipeline's trips the loop runs, where a schedule template
    /// placed it ([`crate::schedule::expand`]); `None` for an author's loop.
    pub trip: Option<Trip>,
}

/// The trips a schedule template expands a pipeline into: the first steps
/// before the ring runs full, the steps it runs full, and the last ones
/// after it stops filling. A template folding its head and drain into
/// branches of one loop runs that loop as steady.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Trip {
    Head,
    Steady,
    Drain,
}

/// One side of a [`Pipeline`]: a body parameterized by the step it handles
/// and the ring slot that step uses.
#[derive(Clone, Debug, PartialEq)]
pub struct Stage<P: Phase = Authored> {
    pub step: ScalarId,
    pub slot: ScalarId,
    pub body: Block<P>,
}

/// How a [`Pipeline`] runs its ring of shared-memory slots; a target's
/// [`crate::atoms::Fill::ring`] builds the rings it runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Schedule {
    /// `depth` slots every warp fills and consumes, the loop copied once per
    /// slot when `unroll`, so slot addressing folds to constants.
    Ring { depth: NonZeroUsize, unroll: bool },
    /// The block's warps as two crews a cluster apart over one slot, each
    /// operand held as k-slices `kslice` deep, the target atom's k, so a
    /// slice is one product's fragments ([`crate::schedule`]'s ping-pong).
    PingPong { kslice: NonZeroUsize },
    /// A [`Schedule::Ring`] one thread fills a slot at a time, each fill
    /// completing on the slot's own barrier ([`CopyMode::Bulk`]), where the
    /// target has slot barriers and the ring runs once a block; elsewhere
    /// it is the plain ring's. A copy no bulk copy moves
    /// ([`crate::lower::bulk::NotBulk`]) stays its threads' chunks beside
    /// the fills; a row bound fixed at recording leaves its copy bulk, the
    /// rows past it the kernel's to drop. `leave`: a block of several
    /// warpgroups leaves each slot on a barrier of the slot's own instead
    /// of meeting at a block barrier a trip ([`crate::schedule`]'s
    /// `Expander::left`), where products alone read the slots.
    Bulk { depth: NonZeroUsize, unroll: bool, leave: bool },
}

impl Schedule {
    /// A ring of `stages` slots filled in bulk, its trips meeting at the
    /// block barrier.
    pub const fn bulk(stages: usize, unroll: bool) -> Self {
        Self::Bulk { depth: NonZeroUsize::new(stages).expect("a ring has a slot"), unroll, leave: false }
    }

    /// The ring's depth, whether its loop is unrolled and whether it fills
    /// in bulk; `None` for two crews.
    pub fn as_ring(self) -> Option<(usize, bool, bool)> {
        match self {
            Self::Ring { depth, unroll } => Some((depth.get(), unroll, false)),
            Self::Bulk { depth, unroll, .. } => Some((depth.get(), unroll, true)),
            Self::PingPong { .. } => None,
        }
    }

    /// Whether the ring's slots are left by each warp ([`Self::leaving`]).
    pub fn leaves(self) -> bool {
        matches!(self, Self::Bulk { leave: true, .. })
    }

    /// The ring with its slots left by each warp, where a block of several
    /// warpgroups runs it and products alone read them; elsewhere it is the
    /// ring. A twin the tuner times against the block-barrier ring; a ring
    /// whose products are left in flight (`schedule::in_flight`) keeps its
    /// barrier, so the GEMM offers none.
    pub const fn leaving(self) -> Self {
        match self {
            Self::Bulk { depth, unroll, .. } => Self::Bulk { depth, unroll, leave: true },
            ring => ring,
        }
    }

    /// A ring of `stages` slots, which is at least one, over one crew.
    pub const fn ring(stages: usize, unroll: bool) -> Self {
        Self::Ring { depth: NonZeroUsize::new(stages).expect("a ring has a slot"), unroll }
    }

    /// Two crews over one slot, the operands k-sliced `kslice` deep, which is
    /// at least one.
    pub const fn ping_pong(kslice: usize) -> Self {
        Self::PingPong { kslice: NonZeroUsize::new(kslice).expect("a slice has a depth") }
    }

    pub fn stages(self) -> usize {
        self.as_ring().map_or(1, |(depth, ..)| depth)
    }

    pub fn unroll(self) -> bool {
        matches!(self.as_ring(), Some((_, true, _)))
    }

    pub fn crews(self) -> u32 {
        if matches!(self, Self::PingPong { .. }) { 2 } else { 1 }
    }

    /// The trips one iteration of the steady loop runs: the ring's depth
    /// where the loop is copied once per slot, else one.
    pub fn per_iteration(self) -> usize {
        if self.unroll() { self.stages() } else { 1 }
    }

    pub fn kslice(self) -> Option<usize> {
        match self {
            Self::PingPong { kslice } => Some(kslice.get()),
            Self::Ring { .. } | Self::Bulk { .. } => None,
        }
    }

    /// The schedule as part of a tile: a ring's depth and unrolling, its
    /// pipelines, erased; the crews stay.
    pub fn tile(self) -> Self {
        match self {
            Self::Ring { .. } | Self::Bulk { .. } => Self::ring(1, false),
            pong @ Self::PingPong { .. } => pong,
        }
    }

    /// The schedule with its ring rolled, its fill as it was; two crews stay.
    pub fn rolled(self) -> Self {
        match self {
            Self::Ring { depth, .. } => Self::Ring { depth, unroll: false },
            Self::Bulk { depth, leave, .. } => Self::Bulk { depth, unroll: false, leave },
            Self::PingPong { kslice } => Self::PingPong { kslice },
        }
    }
}

/// A count of slots: a rolled ring of one crew.
impl From<usize> for Schedule {
    fn from(stages: usize) -> Self {
        Self::ring(stages, false)
    }
}

/// A producer/consumer loop over `extent` steps with a ring of shared-memory
/// slots run as `schedule` says. `produce` fills its slot for its step;
/// `consume` reads its slot for its step; the schedule template decides how
/// far ahead production runs and which warps do what.
#[derive(Clone, Debug, PartialEq)]
pub struct Pipeline<P: Phase = Authored> {
    pub extent: ScalarId,
    pub schedule: Schedule,
    pub carried: Vec<Carried>,
    pub produce: Stage<P>,
    pub consume: Stage<P>,
}

/// Whose threads a barrier gathers and a copy's chunks are spread over: the
/// block's, or (inside [`Stmt::Warps`]) one warp's own.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Scope {
    Block,
    Warp,
}

/// The synchronization of a program not yet expanded: an author writes a
/// block barrier ([`crate::build::Kernel::barrier`]) and the proxy fence a
/// bulk store needs ([`crate::build::Kernel::flush`]), and the sync pass
/// lands asynchronous copies ([`crate::lower::sync`]). Every other [`Sync`]
/// is a schedule template's.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AuthoredSync {
    /// [`Sync::Barrier`].
    Barrier { scope: Scope },
    /// [`Sync::CommitAsync`].
    CommitAsync,
    /// [`Sync::WaitAsync`].
    WaitAsync { pending: u32 },
    /// [`Sync::ProxyFence`].
    ProxyFence,
}

impl From<AuthoredSync> for Sync {
    fn from(sync: AuthoredSync) -> Self {
        match sync {
            AuthoredSync::Barrier { scope } => Self::Barrier { scope },
            AuthoredSync::CommitAsync => Self::CommitAsync,
            AuthoredSync::WaitAsync { pending } => Self::WaitAsync { pending },
            AuthoredSync::ProxyFence => Self::ProxyFence,
        }
    }
}

/// A ring slot's completion barrier: element `slot` of `bars`, a shared
/// allocation of one 64-bit barrier object a slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SlotBar {
    pub bars: SmemId,
    pub slot: ScalarId,
}

/// Synchronization the schedule templates and the sync pass emit
/// ([`AuthoredSync`] before the templates expand).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Sync {
    /// Every thread of the `scope` arrives before any continues;
    /// shared-memory writes before it are visible after it. A warp's own
    /// barrier orders its lanes' shared accesses and nothing else.
    Barrier { scope: Scope },
    /// A block barrier's first half: this thread's shared-memory accesses
    /// before it are done and its writes visible past every thread's
    /// [`Sync::Await`] that follows it; the thread runs on. Every thread
    /// alternates the halves; the pair back to back is a block
    /// [`Sync::Barrier`].
    Arrive,
    /// A block barrier's second half: wait until every thread of the block
    /// has passed its [`Sync::Arrive`].
    Await,
    /// Close the group of this thread's async copies issued since the last
    /// commit.
    CommitAsync,
    /// Block until at most `pending` of this thread's committed groups are in
    /// flight.
    WaitAsync { pending: u32 },
    /// No instruction moves across this point: a pipeline trip's loads stay
    /// before its products and its commit after them, where a machine
    /// scheduler would otherwise move either past them. Nothing to a target
    /// that keeps program order.
    Fence,
    /// What the generic proxy wrote of the block's shared memory, ordered
    /// before the async proxy's copies that read it (`fence.proxy.async`):
    /// every thread that wrote fences, ahead of the block barrier an elected
    /// copy follows. Nothing to a target without bulk copies.
    ProxyFence,
    /// Block until at most `pending` of this thread's warpgroup product
    /// chains are in flight (`wgmma.wait_group`): the products of the block
    /// holding this statement issue asynchronously and this is their wait.
    /// Nothing to a target without such chains.
    WaitProducts { pending: u32 },
    /// The wave's issue priority from here on (`s_setprio`): raised over a
    /// crew's products so the SIMD's other wave, loading, yields its issue
    /// slots to them. Nothing where waves have no priority.
    Prio { level: u8 },
    /// One thread of the block makes `bar` a barrier whose every phase one
    /// arrival completes, with the bytes it expects; the block sees it past
    /// its next block barrier. Nothing to a target without slot barriers,
    /// as the five below.
    SlotInit { bar: SlotBar },
    /// One thread of the block arrives at `bar` expecting `bytes` of the
    /// slot's fill: the phase completes once they have landed.
    SlotArrive { bar: SlotBar, bytes: u32 },
    /// Every thread waits for `bar`'s phase of parity `phase` (0 or 1: a
    /// barrier's phases alternate from 0, one a fill of its slot).
    SlotWait { bar: SlotBar, phase: ScalarId },
    /// [`Sync::SlotInit`] of a barrier whose every phase the arrivals of
    /// all the block's warps complete: one a consume of its slot.
    SlotOpen { bar: SlotBar },
    /// Every warp arrives at `bar`: it has read its slot's step.
    SlotLeave { bar: SlotBar },
    /// One thread of the block waits for `bar`'s phase of parity `phase`:
    /// every warp has left the slot's step before the one it refills
    /// for. The phase before the first is complete from the start.
    SlotVacant { bar: SlotBar, phase: ScalarId },
}

#[derive(Clone, Debug, PartialEq)]
pub enum Stmt<P: Phase = Authored> {
    Let {
        dst: ValId,
        op: TileOp<P>,
    },
    Copy {
        dst: ValId,
        src: ValId,
        mode: CopyMode,
        /// Whose lanes move it: the block's, or one warp's own inside a
        /// [`Stmt::Warps`].
        scope: Scope,
    },
    Loop(Loop<P>),
    /// A [`Pipeline`] where the phase has them; nothing once expanded.
    Pipeline(P::Pipeline),
    /// Every warp of the block runs `body` on its own: `Special::Warp` is
    /// its index, its copies move whole tiles with its lanes alone, and its
    /// barriers gather only itself. What the warps leave in shared memory is
    /// the block's open effect afterwards: the sync pass fences it before the
    /// block next touches it.
    Warps {
        body: Block<P>,
    },
    If {
        pred: ScalarId,
        then: Block<P>,
        otherwise: Block<P>,
        /// The branch's merge: past the statement each `dst` holds its
        /// branch's source (`None`: what `dst` held before it, which `then`
        /// replaces). Both sources keep their identity — every value stays
        /// defined once, by the branch that computes it or before — and the
        /// moves into `dst` are the branch's last, so a `dst` a loop carries
        /// moves into its `phi` at the end of the body holding the `if`,
        /// never inside the branch ([`crate::build::Kernel::select_if_vec`],
        /// [`crate::build::Kernel::if_any`]).
        results: Vec<(ValId, ValId, Option<ValId>)>,
    },
    Sync(P::Sync),
}

#[derive(Clone, Debug, PartialEq)]
pub struct Block<P: Phase = Authored>(pub Vec<Stmt<P>>);

impl<P: Phase> Default for Block<P> {
    fn default() -> Self {
        Block(vec![])
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ParamKind {
    In,
    /// Written whole and never read back ([`crate::build::Kernel::output`]).
    Out,
    /// Written, then read back by the lanes that wrote it ([`crate::build::Kernel::inout`]).
    InOut,
    /// Added to and nothing else ([`crate::build::Kernel::atomic_add`]): a
    /// copy into it is an atomic add, element by element and in no order
    /// among threads, landing by the end of the dispatch. Its contents are
    /// the launch's own, and the kernel never reads them.
    Accum,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Param {
    pub name: String,
    pub dtype: ScalarDType,
    pub kind: ParamKind,
    /// Capacity in elements (symbolic dims sized at their maximum).
    pub elems: usize,
}

/// A shared allocation. How its tiles are stored is the layout inference's
/// decision ([`Storage`]), which only a laid program holds; an author's is
/// row-major.
#[derive(Clone, Debug, PartialEq)]
pub struct SmemAlloc<P: Phase = Authored> {
    pub name: String,
    pub dtype: ScalarDType,
    pub elems: usize,
    pub storage: P::Storage,
}

impl<P: Phase> SmemAlloc<P> {
    /// The axis consecutive elements run along: `Col` row-major, `Row`
    /// column-major.
    pub fn along(&self) -> Axis {
        P::along(&self.storage)
    }
}

/// A bound symbolic variable of the launch, with the range it may take.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Var {
    pub name: String,
    pub min: i64,
    pub max: i64,
}

impl Var {
    /// Whether the range is one value: the variable is a constant of the
    /// launch (a JIT's pinned dim), which a kernel need not bind.
    pub fn pinned(&self) -> bool {
        self.min == self.max
    }
}

/// How a cast to a narrower float rounds.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Round {
    /// To the nearest value, ties to even.
    Nearest,
    /// Toward zero: f32 → bf16 keeps the upper half of the bits, one
    /// instruction per pair where the target has no bf16 convert. A NaN whose
    /// payload lies in the lower half becomes an infinity of its sign.
    Zero,
}

/// Which way round a product is issued. `C = A·B` and its transpose
/// `Cᵀ = Bᵀ·Aᵀ` are the same instruction with the operand slots exchanged,
/// and a transposed layout is a relabelling of `Row` and `Col`, so the
/// choice costs nothing and only decides which of the core's layouts each
/// value is held in. The layout inference chooses; an author may pin.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Orient {
    Direct,
    Swapped,
}

/// The width a program's scalars count in, fixed when it is built
/// ([`crate::build::Kernel::finish`]): `i32`, or `i64` where a parameter's
/// elements pass it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum IndexWidth {
    I32,
    I64,
}

impl IndexWidth {
    pub fn of(params: &[Param]) -> Self {
        if params.iter().any(|p| p.elems > i32::MAX as usize) { Self::I64 } else { Self::I32 }
    }

    pub fn dtype(self) -> svod_dtype::DType {
        match self {
            Self::I32 => svod_dtype::DType::Int32,
            Self::I64 => svod_dtype::DType::Int64,
        }
    }
}

/// A recorded tile program; read-only outside the crate, so what the
/// lowering derives from it (a parameter never stored to is `readonly`, a
/// phase's layouts) is what [`Kernel::record`](crate::build::Kernel::record)
/// and the passes made:
///
/// ```compile_fail,E0616
/// # use svod_tk::build::{F32, Kernel};
/// # use svod_tk::ir::ParamKind;
/// let mut prog = Kernel::record("k", |k| {
///     k.output::<F32>("y", 1);
/// });
/// prog.params[0].kind = ParamKind::In;
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct Program<P: Phase = Authored> {
    pub(crate) name: String,
    pub(crate) params: Vec<Param>,
    pub(crate) vars: Vec<Var>,
    pub(crate) index: IndexWidth,
    pub(crate) grid: [ScalarId; 3],
    pub(crate) warps: u32,
    /// How the warps spread a block-wide register tile: every warp, or a
    /// whole grid of them where the others run only inside
    /// [`Stmt::Warps`].
    pub(crate) warp_grid: crate::layouts::WarpGrid,
    pub(crate) smem: Vec<SmemAlloc<P>>,
    pub(crate) scalars: Vec<Scalar>,
    pub(crate) values: Vec<Value>,
    pub(crate) body: Block<P>,
    /// Register values the author holds under a fixed layout; a consumer
    /// wanting another re-holds them (a probe of what that costs, say).
    pub(crate) pins: Vec<(ValId, TileLayout)>,
    /// Every register value's layout, by [`ValId`], once laid.
    pub(crate) layouts: P::Layouts,
}

impl<P: Phase> Program<P> {
    /// The program's declarations in phase `Q`, each shared allocation's
    /// storage through `storage` (by index) and the layouts `layouts`, with
    /// an empty body; and the body in this phase, for `Q`'s pass to place.
    pub(crate) fn rephase<Q: Phase>(
        self,
        storage: impl FnMut(usize, P::Storage) -> Q::Storage,
        layouts: Q::Layouts,
    ) -> (Program<Q>, Block<P>) {
        let Program { name, params, vars, index, grid, warps, warp_grid, smem, scalars, values, body, pins, .. } = self;
        let mut storage = storage;
        let smem = smem
            .into_iter()
            .enumerate()
            .map(|(i, a)| SmemAlloc { name: a.name, dtype: a.dtype, elems: a.elems, storage: storage(i, a.storage) })
            .collect();
        let prog = Program {
            name,
            params,
            vars,
            index,
            grid,
            warps,
            warp_grid,
            smem,
            scalars,
            values,
            body: Block::default(),
            pins,
            layouts,
        };
        (prog, body)
    }

    pub fn name(&self) -> &str {
        &self.name
    }
    /// The parameters in launch order, each with the access its kernel
    /// recorded.
    pub fn params(&self) -> &[Param] {
        &self.params
    }
    pub fn body(&self) -> &Block<P> {
        &self.body
    }
    pub fn value(&self, id: ValId) -> &Value {
        &self.values[id.index()]
    }
    pub fn scalar(&self, id: ScalarId) -> &Scalar {
        &self.scalars[id.index()]
    }
    /// Whether scalar `id` reads [`Special::Warp`]: the warps of a block may
    /// see it differ.
    pub fn varies_by_warp(&self, id: ScalarId) -> bool {
        match self.scalar(id) {
            Scalar::Special(Special::Warp) | Scalar::Any(_) => true,
            Scalar::Bin(_, a, b) => self.varies_by_warp(*a) || self.varies_by_warp(*b),
            Scalar::Load { index, .. } => self.varies_by_warp(*index),
            _ => false,
        }
    }
    /// Every statement, outermost first, with its nesting depth.
    pub fn walk(&self) -> impl Iterator<Item = (usize, &Stmt<P>)> {
        self.body.walk()
    }

    /// The values scalar `id` may take, `lo..=hi`, from its inputs' ranges
    /// (a variable's, a block index's grid, the warps, and an induction's as
    /// `induction` bounds it where it is bound); `None` where an input is
    /// unbounded (a value read from memory, a row coordinate) or a bound
    /// leaves `i64`. Each operation is bounded on its own: a truncating
    /// quotient over a divisor of one sign, a remainder by the numerator's
    /// sign and the divisor's magnitude, a comparison `0..=1`.
    pub fn bounds(&self, id: ScalarId, induction: &impl Fn(ScalarId) -> Option<(i64, i64)>) -> Option<(i64, i64)> {
        match self.scalar(id) {
            Scalar::Const(v) => Some((*v, *v)),
            Scalar::Var(name) => self.vars.iter().find(|v| v.name == *name).map(|v| (v.min, v.max)),
            Scalar::Special(Special::Block(axis)) => {
                Some((0, self.bounds(self.grid[*axis as usize], induction)?.1 - 1))
            }
            Scalar::Special(Special::Warp) => Some((0, i64::from(self.warps) - 1)),
            Scalar::Any(_) => Some((0, 1)),
            Scalar::Induction => induction(id),
            Scalar::Bin(op, a, b) => {
                let ((a0, a1), (b0, b1)) = (self.bounds(*a, induction)?, self.bounds(*b, induction)?);
                let corners = |f: fn(i64, i64) -> Option<i64>| -> Option<(i64, i64)> {
                    let v = [f(a0, b0)?, f(a0, b1)?, f(a1, b0)?, f(a1, b1)?];
                    Some((v.into_iter().min()?, v.into_iter().max()?))
                };
                // `x − [c < x]` (a count less one where it passes `c`: a
                // register-staged ring's steady trips) stays at `x` up to
                // `c` and a step under it past, never a step under `x`'s
                // own low.
                let less_one_past = |b: ScalarId| match self.scalar(b) {
                    Scalar::Bin(BinOp::Lt, c, x) if *x == *a => match self.scalar(*c) {
                        Scalar::Const(c) => Some(*c),
                        _ => None,
                    },
                    _ => None,
                };
                match op {
                    BinOp::Add => Some((a0.checked_add(b0)?, a1.checked_add(b1)?)),
                    BinOp::Sub => match less_one_past(*b) {
                        Some(c) => Some((if a0 > c { a0 - 1 } else { a0 }, if a1 > c { a1 - 1 } else { a1 })),
                        None => Some((a0.checked_sub(b1)?, a1.checked_sub(b0)?)),
                    },
                    BinOp::Mul => corners(i64::checked_mul),
                    BinOp::Div if b0 > 0 || b1 < 0 => corners(i64::checked_div),
                    BinOp::Rem if b0 > 0 || b1 < 0 => {
                        let most = b0.unsigned_abs().max(b1.unsigned_abs()) as i64 - 1;
                        Some((if a0 < 0 { a0.max(-most) } else { 0 }, if a1 > 0 { a1.min(most) } else { 0 }))
                    }
                    BinOp::Div | BinOp::Rem => None,
                    BinOp::Min => Some((a0.min(b0), a1.min(b1))),
                    BinOp::Max => Some((a0.max(b0), a1.max(b1))),
                    BinOp::Lt | BinOp::Le | BinOp::Eq => Some((0, 1)),
                    BinOp::And | BinOp::Or if a0 >= 0 && b0 >= 0 && a1 <= 1 && b1 <= 1 => Some((0, 1)),
                    BinOp::And | BinOp::Or => None,
                }
            }
            Scalar::Load { .. } | Scalar::Row => None,
        }
    }
}

impl<P: Phase> Block<P> {
    /// Every statement, each before the ones it nests, with its depth below
    /// this block.
    pub fn walk(&self) -> impl Iterator<Item = (usize, &Stmt<P>)> {
        fn visit<'a, P: Phase>(block: &'a Block<P>, depth: usize, out: &mut Vec<(usize, &'a Stmt<P>)>) {
            for stmt in &block.0 {
                out.push((depth, stmt));
                stmt.blocks().for_each(|b| visit(b, depth + 1, out));
            }
        }
        let mut out = Vec::new();
        visit(self, 0, &mut out);
        out.into_iter()
    }

    /// Whether a statement waits for products left in flight: the register
    /// statements around one share a stamp ([`crate::trace::shared`]).
    pub fn waits_products(&self) -> bool {
        self.0.iter().any(|s| matches!(s, Stmt::Sync(sync) if matches!(<P::Sync as Into<Sync>>::into(*sync), Sync::WaitProducts { .. })))
    }
}

impl<P: Phase> Stmt<P> {
    /// The blocks the statement nests, in program order: a loop's or the
    /// warps' body, a pipeline's produce then consume, a branch's then and
    /// otherwise.
    pub fn blocks(&self) -> impl Iterator<Item = &Block<P>> {
        let (first, second) = match self {
            Stmt::Loop(l) => (Some(&l.body), None),
            Stmt::Pipeline(p) => {
                let p = P::pipeline(p);
                (Some(&p.produce.body), Some(&p.consume.body))
            }
            Stmt::Warps { body } => (Some(body), None),
            Stmt::If { then, otherwise, .. } => (Some(then), Some(otherwise)),
            Stmt::Let { .. } | Stmt::Copy { .. } | Stmt::Sync(_) => (None, None),
        };
        first.into_iter().chain(second)
    }

    /// [`Self::blocks`], mutably.
    pub fn blocks_mut(&mut self) -> impl Iterator<Item = &mut Block<P>> {
        let (first, second) = match self {
            Stmt::Loop(l) => (Some(&mut l.body), None),
            Stmt::Pipeline(p) => {
                let p = P::pipeline_mut(p);
                (Some(&mut p.produce.body), Some(&mut p.consume.body))
            }
            Stmt::Warps { body } => (Some(body), None),
            Stmt::If { then, otherwise, .. } => (Some(then), Some(otherwise)),
            Stmt::Let { .. } | Stmt::Copy { .. } | Stmt::Sync(_) => (None, None),
        };
        first.into_iter().chain(second)
    }

    /// The statement in phase `Q`: its nested blocks through `block`, its
    /// tile op (with the value it defines) through `op`. A pipeline is handed
    /// back for `Q`'s pass to place, as a phase without them has nothing to
    /// map it to.
    pub fn map<Q: Phase<Sync: From<P::Sync>>>(
        self,
        block: &mut impl FnMut(Block<P>) -> Block<Q>,
        op: &mut impl FnMut(ValId, TileOp<P>) -> TileOp<Q>,
    ) -> Result<Stmt<Q>, P::Pipeline> {
        Ok(match self {
            Stmt::Let { dst, op: o } => Stmt::Let { dst, op: op(dst, o) },
            Stmt::Copy { dst, src, mode, scope } => Stmt::Copy { dst, src, mode, scope },
            Stmt::Loop(Loop { iv, start, extent, carried, body, unroll, trip }) => {
                Stmt::Loop(Loop { iv, start, extent, carried, body: block(body), unroll, trip })
            }
            Stmt::Pipeline(p) => return Err(p),
            Stmt::Warps { body } => Stmt::Warps { body: block(body) },
            Stmt::If { pred, then, otherwise, results } => {
                Stmt::If { pred, then: block(then), otherwise: block(otherwise), results }
            }
            Stmt::Sync(sync) => Stmt::Sync(Q::Sync::from(sync)),
        })
    }
}
