//! The kernels as tile programs: a spec (shapes, options) admitted with its
//! tile config in, a [`Program`] out, generic over the
//! element type.

pub mod attention;
pub mod conv;
pub mod gemm;
pub mod heads;
pub mod nearest;
pub mod rows;
pub mod scatter;

use std::f64::consts::{FRAC_1_SQRT_2, LOG2_E};
use std::fmt;
use std::ops::Deref;

use crate::atoms::Device;
use crate::build::*;
use crate::ir::*;
use crate::ops::config::{Family, Planner, Rejected};

/// A kernel spec and the config the planner admitted for it: the config is
/// feasible on the planner's target for the problem the spec states and
/// claimed on its shape, through the one admission path (each spec's
/// `admitted`, which derives the problem from the spec itself). A kernel
/// takes its spec as one, so a kernel is built from nothing the planner did
/// not let through for that very spec, and the checks the admission makes
/// are not made again where the kernel is built. `'t` is the planner's
/// borrow. Neither half changes after admission: the spec is read through
/// [`Deref`], the config through [`Admitted::cfg`]. A config no planner
/// admitted for the spec is taken only through the `unsafe`
/// [`Admitted::assume`].
///
/// A spec admitted for 4096³ does not run 40×40×72, nor a gated epilogue on
/// a config admitted ungated: an admitted spec is read-only,
///
/// ```compile_fail,E0594
/// # use svod_tk::kernels::{Admitted, gemm::GemmSpec};
/// fn shrink(spec: &mut Admitted<'_, GemmSpec>) {
///     spec.k = 72;
/// }
/// ```
///
/// is minted by admission alone,
///
/// ```compile_fail,E0451
/// # use std::marker::PhantomData;
/// # use svod_tk::kernels::{Admitted, gemm::GemmSpec};
/// fn swap<'t>(admitted: Admitted<'t, GemmSpec>, other: GemmSpec) -> Admitted<'t, GemmSpec> {
///     Admitted { spec: other, cfg: admitted.cfg(), planner: PhantomData }
/// }
/// ```
///
/// and is what a kernel takes:
///
/// ```compile_fail,E0308
/// # use svod_tk::build::BF16;
/// # use svod_tk::kernels::{Batch, gemm::{Epilogue, GemmSpec, gemm}};
/// let spec = GemmSpec { m: 40, n: 40, k: 72, batch: Batch::Static(1), live: None, epilogue: Epilogue::DEFAULT, windows: Default::default() };
/// gemm::<BF16>(&spec);
/// ```
///
/// Taking a config as admitted without the planner is `unsafe`:
///
/// ```compile_fail,E0133
/// # use svod_tk::kernels::{Admitted, gemm::{GemmCfg, GemmSpec}};
/// fn forge(spec: GemmSpec, cfg: GemmCfg) -> Admitted<'static, GemmSpec> {
///     Admitted::assume(spec, cfg)
/// }
/// ```
#[derive(Clone)]
pub struct Admitted<'t, S: Spec> {
    spec: S,
    cfg: S::Cfg,
    device: Option<&'t Device>,
}

impl<S: Spec + PartialEq> PartialEq for Admitted<'_, S> {
    fn eq(&self, other: &Self) -> bool {
        self.spec == other.spec && self.cfg == other.cfg
    }
}

/// A kernel's description: its shapes and options, everything but the
/// config the planner admits for it ([`Admitted`]).
pub trait Spec {
    type Cfg: Copy + PartialEq + fmt::Debug;
}

/// A spec the planner admits: the problem it ranks and admits for it.
pub(crate) trait Admits: Spec + Sized {
    type Problem: Family<Cfg = Self::Cfg>;

    fn problem(&self) -> Self::Problem;

    /// `cfg` admitted for this spec on `planner`, or why it is not.
    fn admit(self, planner: &Planner, cfg: Self::Cfg) -> Result<Admitted<'_, Self>, Rejected> {
        planner.claim_of(&self.problem(), &cfg).map(|_| Admitted::mint(self, cfg, Some(&planner.device)))
    }

    /// `cfg`, which `planner` ranked for this spec or the tuner derived from
    /// one it ranked, admitted: a refusal is the planner's own inconsistency.
    fn admit_ranked(self, planner: &Planner, cfg: Self::Cfg) -> Admitted<'_, Self>
    where
        Self: fmt::Debug,
    {
        let spec = format!("{self:?}");
        self.admit(planner, cfg).unwrap_or_else(|why| panic!("{cfg:?} ranked for {spec} is refused: {why:?}"))
    }
}

impl<'t, S: Spec> Admitted<'t, S> {
    fn mint(spec: S, cfg: S::Cfg, device: Option<&'t Device>) -> Self {
        Self { spec, cfg, device }
    }

    /// `spec` with `cfg` taken as admitted: for a kernel built outside the
    /// op layer.
    ///
    /// # Safety
    ///
    /// The kernel built from it checks nothing admission checks: where `cfg`
    /// is not feasible on the launch's target for `spec`'s problem, or its
    /// claim does not fit the spec's shape, the kernel may read or write
    /// past its operands or compute the wrong values.
    pub unsafe fn assume(spec: S, cfg: S::Cfg) -> Self {
        Self::mint(spec, cfg, None)
    }

    /// The admitted config.
    pub fn cfg(&self) -> S::Cfg {
        self.cfg
    }

    /// The device whose planner admitted this spec.
    pub fn device(&self) -> &'t Device {
        self.device.expect("admitted spec carries its planner's device")
    }

    /// The spec, its admission dropped.
    pub fn into_spec(self) -> S {
        self.spec
    }

    /// The spec `f` derives from this one, kept under its config: for the
    /// op layer's own variants of an admitted spec (a measured batch, a
    /// timed key length, a chunk of the rows), which the kernel runs within
    /// what was admitted.
    pub(crate) fn map<U: Spec<Cfg = S::Cfg>>(&self, f: impl FnOnce(S) -> U) -> Admitted<'t, U>
    where
        S: Clone,
    {
        Admitted::mint(f(self.spec.clone()), self.cfg, self.device)
    }
}

impl<S: Spec> Deref for Admitted<'_, S> {
    type Target = S;
    fn deref(&self) -> &S {
        &self.spec
    }
}

impl<S: Spec + fmt::Debug> fmt::Debug for Admitted<'_, S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Admitted").field("spec", &self.spec).field("cfg", &self.cfg).finish()
    }
}

/// A `[rows, width]` operand inside a wider row-major buffer: row `r`,
/// column `c` at `offset + r·ld + c`; a channel slice of a channels-last
/// tensor. The buffer holds `rows · ld` elements, so `offset + width ≤ ld`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Window {
    pub offset: usize,
    pub ld: usize,
}

impl Window {
    /// The whole rows of a `width`-wide operand: no offset, no gap.
    pub fn whole(width: usize) -> Self {
        Self { offset: 0, ld: width }
    }

    /// `at` moved to the window's first element; a window at zero adds
    /// nothing, so a contiguous operand addresses as it always has.
    pub fn from<'k>(&self, at: Sc<'k>) -> Sc<'k> {
        if self.offset == 0 { at } else { at + self.offset }
    }

    /// The elements a buffer of `rows` rows holds.
    pub fn elems(&self, rows: usize) -> usize {
        rows * self.ld
    }
}

/// Where a GEMM's row-major operands sit in the buffers bound to them:
/// `None`, the operand's own contiguous rows. A window changes the program
/// (its addressing), never the work.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Windows {
    /// The A operand, `[rows, k]` (a convolution's input pixels, `[pixels, cin]`).
    pub a: Option<Window>,
    pub residual: Option<Window>,
    /// The output, `[rows, n]`.
    pub c: Option<Window>,
}

impl Windows {
    /// Every operand contiguous.
    pub const NATURAL: Self = Self { a: None, residual: None, c: None };

    pub fn a(&self, k: usize) -> Window {
        self.a.unwrap_or(Window::whole(k))
    }

    pub fn residual(&self, n: usize) -> Window {
        self.residual.unwrap_or(Window::whole(n))
    }

    pub fn c(&self, n: usize) -> Window {
        self.c.unwrap_or(Window::whole(n))
    }

    /// The windows a split's merge reads and writes: the residual's and the output's.
    pub fn outputs(&self) -> Self {
        Self { a: None, ..*self }
    }
}

/// A runtime variable dimension scaled by a positive compile-time factor
/// (`scale * var`).
#[derive(Clone, PartialEq, Eq)]
pub struct LiveDim {
    pub var: Var,
    pub scale: std::num::NonZeroUsize,
}

/// The tune store keys by this text: unit scale prints `var` directly so
/// unscaled keys remain identical to before.
impl fmt::Debug for LiveDim {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.scale.get() == 1 { self.var.fmt(f) } else { write!(f, "{:?}*{}", self.var, self.scale) }
    }
}

impl From<Var> for LiveDim {
    fn from(var: Var) -> Self {
        Self::unit(var)
    }
}

impl LiveDim {
    pub fn unit(var: Var) -> Self {
        Self { var, scale: std::num::NonZeroUsize::MIN }
    }

    pub fn scaled(var: Var, scale: std::num::NonZeroUsize) -> Self {
        Self { var, scale }
    }

    pub fn scale_by(self, factor: usize) -> Option<Self> {
        let factor = std::num::NonZeroUsize::new(factor)?;
        let scale = self.scale.checked_mul(factor)?;
        Some(Self { var: self.var, scale })
    }

    pub fn try_capacity(&self) -> Option<usize> {
        if self.var.min < 0 {
            return None;
        }
        usize::try_from(self.var.max).ok()?.checked_mul(self.scale.get())
    }

    pub fn capacity(&self) -> usize {
        self.try_capacity().expect("LiveDim capacity fits in usize")
    }

    pub fn sc<'k>(&self, k: &mut Kernel<'k>) -> Sc<'k> {
        let v = k.var(self.var.name.clone(), self.var.min, self.var.max);
        if self.scale.get() == 1 { v } else { v * self.scale.get() }
    }
}

pub(crate) fn live_sc<'k>(k: &mut Kernel<'k>, ld: &Option<LiveDim>, cap: usize, name: &str) -> Option<Sc<'k>> {
    ld.as_ref().map(|ld| {
        assert_eq!(ld.capacity(), cap, "{name} bound {} must match capacity {cap}", ld.capacity());
        ld.sc(k)
    })
}

/// The launch's batch axis, grid z.
#[derive(Clone, PartialEq, Eq)]
pub enum Batch {
    /// `n` batches, all launched; a single one is no addressing axis.
    Static(usize),
    /// A runtime variable bound by name; buffers hold its `max`.
    Var(Var),
}

/// The tune store keys by this text: a static batch prints its count, a
/// bound one its variable (name and range).
impl fmt::Debug for Batch {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Batch::Static(n) => f.debug_tuple("Static").field(n).finish(),
            Batch::Var(v) => v.fmt(f),
        }
    }
}

impl Batch {
    pub fn var(name: impl Into<String>, min: i64, max: i64) -> Self {
        Batch::Var(Var { name: name.into(), min, max })
    }

    pub fn capacity(&self) -> usize {
        match self {
            Batch::Static(n) => *n,
            Batch::Var(v) => v.max as usize,
        }
    }

    /// The grid z extent and the batch index, `None` for a single static batch.
    fn axis<'k>(&self, k: &mut Kernel<'k>) -> (Sc<'k>, Option<Sc<'k>>) {
        match self {
            Batch::Static(1) => (Sc::from(1), None),
            Batch::Static(n) => (Sc::from(*n), Some(k.block(2))),
            Batch::Var(v) => (k.var(v.name.clone(), v.min, v.max), Some(k.block(2))),
        }
    }
}

/// `batch · stride`, the element offset of the current batch.
fn batch_offset<'k>(batch: &Option<Sc<'k>>, stride: usize) -> Sc<'k> {
    batch.clone().map_or(Sc::from(0), |b| b * stride)
}

/// A count of a [`FlatRows`] partition: its batches, or the live rows a
/// batch holds: `n` static, or a scaled runtime variable's under a capacity.
#[derive(Clone, PartialEq, Eq)]
pub enum PerBatch {
    /// `n`, the whole capacity.
    Static(usize),
    /// A scaled runtime variable's count, under the capacity.
    Dim(LiveDim),
}

/// The tune store keys by this text: a static count its number, a bound one
/// its variable.
impl fmt::Debug for PerBatch {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            PerBatch::Static(n) => n.fmt(f),
            PerBatch::Dim(ld) => ld.fmt(f),
        }
    }
}

impl PerBatch {
    /// The count at capacity.
    pub fn capacity(&self) -> usize {
        match self {
            PerBatch::Static(n) => *n,
            PerBatch::Dim(ld) => ld.capacity(),
        }
    }

    /// The count at a launch.
    pub fn sc<'k>(&self, k: &mut Kernel<'k>) -> Sc<'k> {
        match self {
            PerBatch::Static(n) => Sc::from(*n),
            PerBatch::Dim(ld) => ld.sc(k),
        }
    }
}

/// A GEMM whose rows are its operands' lead dims flattened across the
/// batches: every batch holds `cap_per_batch` rows at capacity, `per_batch`
/// of them live at a launch, `batch` batches (static, or a scaled runtime
/// variable with buffers at its capacity). The launch's rows are the live
/// rows of every batch from the first (`batch · per_batch` of them); a
/// batch's padding lies between its live rows and the next batch's, read
/// zero and never stored. Tiles pack rows across batches, so the launch
/// walks grid x and y alone. A static `per_batch` is a batch's whole
/// capacity: the rows lie unbroken, and the operands are plain views.
#[derive(Clone, PartialEq, Eq)]
pub struct FlatRows {
    pub batch: PerBatch,
    pub per_batch: PerBatch,
    pub cap_per_batch: usize,
}

/// The tune store keys by this text.
impl fmt::Debug for FlatRows {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("FlatRows")
            .field("batch", &self.batch)
            .field("per_batch", &self.per_batch)
            .field("cap_per_batch", &self.cap_per_batch)
            .finish()
    }
}

impl FlatRows {
    /// The launch's live rows, every batch's.
    pub fn live<'k>(&self, k: &mut Kernel<'k>) -> Sc<'k> {
        self.batch.sc(k) * self.per_batch.sc(k)
    }

    /// Whether a batch's live rows fill its capacity, so the rows of every
    /// batch lie one row stride apart and a plain view takes them.
    pub fn unbroken(&self) -> bool {
        matches!(self.per_batch, PerBatch::Static(_))
    }
}

/// The rows a GEMM's launch binds at run time under buffers at capacity:
/// a batch's live rows (the batch, when bound, walking grid z), or the rows
/// of every batch flattened ([`FlatRows`]). A GEMM without any is static.
#[derive(Clone, PartialEq, Eq)]
pub enum LiveRows {
    /// `scale · var` live rows of the `m` a batch holds at capacity, every
    /// batch alike.
    PerBatch(LiveDim),
    /// The rows of every batch flattened across them.
    Flat(FlatRows),
}

/// The tune store keys by this text: the rows' own.
impl fmt::Debug for LiveRows {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            LiveRows::PerBatch(ld) => ld.fmt(f),
            LiveRows::Flat(flat) => flat.fmt(f),
        }
    }
}

impl LiveRows {
    /// The live rows at a launch, in the units `m` counts: a batch's, or
    /// every batch's flattened.
    pub fn sc<'k>(&self, k: &mut Kernel<'k>) -> Sc<'k> {
        match self {
            LiveRows::PerBatch(ld) => ld.sc(k),
            LiveRows::Flat(flat) => flat.live(k),
        }
    }

    /// The live rows' capacity, in the units `m` counts: `m` itself.
    pub fn capacity(&self) -> usize {
        match self {
            LiveRows::PerBatch(ld) => ld.capacity(),
            LiveRows::Flat(flat) => {
                flat.batch.capacity().checked_mul(flat.cap_per_batch).expect("rows at capacity fit usize")
            }
        }
    }

    /// The flattened partition, if the rows are one.
    pub fn flat(&self) -> Option<&FlatRows> {
        match self {
            LiveRows::PerBatch(_) => None,
            LiveRows::Flat(flat) => Some(flat),
        }
    }
}

/// A row/column bound only where the tile grid overhangs `len`.
fn bound<'k>(len: usize, tile: usize) -> Option<Sc<'k>> {
    (!len.is_multiple_of(tile)).then(|| Sc::from(len))
}

/// The blocks of `per` rows a launch of `cap` rows takes, `live` of them where
/// they vary: one at least, as a launch has no empty grid (its rows bound off).
pub(crate) fn launched<'k>(live: &Option<Sc<'k>>, cap: usize, per: usize) -> Sc<'k> {
    match live {
        Some(rows) => ((rows.clone() + (per - 1)) / per).max(1),
        None => Sc::from(cap.div_ceil(per)),
    }
}

/// A row/column bound: always `Some(live)` when dynamic, else only where the
/// tile grid overhangs `cap`.
pub(crate) fn live_bound<'k>(live: &Option<Sc<'k>>, cap: usize, tile: usize) -> Option<Sc<'k>> {
    live.clone().or_else(|| bound(cap, tile))
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Act {
    #[default]
    None,
    /// `0.5·x·(1 + erf(x/√2))`, erf by Abramowitz–Stegun 7.1.26 (|error| ≤ 1.5e-7).
    Gelu,
    /// `x·sigmoid(x)`.
    Silu,
}

impl Act {
    fn apply<'k>(self, k: &mut Kernel<'k>, x: Regs<'k, F32>) -> Regs<'k, F32> {
        match self {
            Act::None => x,
            Act::Gelu => gelu(k, x),
            Act::Silu => silu(k, x),
        }
    }
}

fn konst<'k>(k: &mut Kernel<'k>, like: Regs<'k, F32>, v: f64) -> Regs<'k, F32> {
    let shape = k.shape(like);
    k.fill(shape, Const::Float(v))
}

fn affine<'k>(k: &mut Kernel<'k>, x: Regs<'k, F32>, mul: f64, add: f64) -> Regs<'k, F32> {
    let m = konst(k, x, mul);
    let x = k.binary(x, m, BinaryOp::Mul);
    let a = konst(k, x, add);
    k.binary(x, a, BinaryOp::Add)
}

/// `x / (1 + 2^(-x·log2 e))`, the quotient the target's approximate one where
/// it has one ([`crate::atoms::Target::approx_div`]): its denominator lies in
/// `[1, 2]`, and the store rounds to 16 bits. The only `/` a kernel writes today.
fn silu<'k>(k: &mut Kernel<'k>, x: Regs<'k, F32>) -> Regs<'k, F32> {
    let e = affine(k, x, -LOG2_E, 0.0);
    let e = k.unary(e, UnaryOp::Exp2);
    let one = konst(k, x, 1.0);
    let d = k.binary(e, one, BinaryOp::Add);
    k.binary(x, d, BinaryOp::Div)
}

/// `0.5·(x + |x|·erf(|x|/√2))`, the sign of erf folded into `|x|`.
fn gelu<'k>(k: &mut Kernel<'k>, x: Regs<'k, F32>) -> Regs<'k, F32> {
    const P: f64 = 0.327_591_1;
    const A: [f64; 5] = [0.254_829_592, -0.284_496_736, 1.421_413_741, -1.453_152_027, 1.061_405_429];
    let ax = k.unary(x, UnaryOp::Abs);
    let z = affine(k, ax, FRAC_1_SQRT_2, 0.0);
    let t = affine(k, z, P, 1.0);
    let t = k.unary(t, UnaryOp::Recip);
    let mut poly = konst(k, t, A[4]);
    for a in A[..4].iter().rev() {
        let p = k.binary(poly, t, BinaryOp::Mul);
        poly = affine(k, p, 1.0, *a);
    }
    let poly = k.binary(poly, t, BinaryOp::Mul);
    let z2 = k.binary(z, z, BinaryOp::Mul);
    let e = affine(k, z2, -LOG2_E, 0.0);
    let e = k.unary(e, UnaryOp::Exp2);
    let tail = k.binary(poly, e, BinaryOp::Mul);
    let erf = affine(k, tail, -1.0, 1.0);
    let s = k.binary(ax, erf, BinaryOp::Mul);
    let s = k.binary(x, s, BinaryOp::Add);
    affine(k, s, 0.5, 0.0)
}

/// A 16-bit tile loaded and widened to f32.
fn load_f32<'k, T: Elem, P: Readable>(k: &mut Kernel<'k>, view: Tile<'k, P, T>) -> Regs<'k, F32> {
    let v = k.load(view);
    k.cast::<T, F32>(v)
}
