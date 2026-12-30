//! The consumer surface: every op returns a Tensor. A tk kernel runs when the
//! device, dtype and shape fit; otherwise the op builds the equivalent graph
//! itself. `Err` is reserved for what the graph op would also reject.
//!
//! Kernels take 16-bit operands only: f32 keeps the graph (casting it down
//! trades about three decimal digits for the speed).

pub(crate) mod attention;
pub mod config;
pub(crate) mod conv;
pub(crate) mod heads;
pub(crate) mod linear;
pub(crate) mod nearest;
pub(crate) mod norm;
pub(crate) mod pack;
pub(crate) mod scatter;
pub mod shape;

use std::cell::RefCell;
use std::collections::HashMap;
use std::fmt::Debug;
use std::sync::{Arc, LazyLock, Mutex};

use snafu::{ResultExt, Snafu, ensure};
use svod_device::BufferSpec;
use svod_dtype::default_device::default_device;
use svod_dtype::{DType, DeviceSpec, ScalarDType};
use svod_ir::{Op, SInt};
use svod_tensor::Tensor;

pub use self::attention::{Attn, Cache, Chunk, KeyMask, attention, attention_packed};
pub use self::conv::{Conv, conv2d};
pub use self::heads::{Qkv, heads};
pub use self::linear::{Linear, Rotary, linear};
pub use self::nearest::{
    MARGIN, Metric, Nearest, QuantScheme, Quantized, Rerank, Search, k_nearest, k_nearest_reranked, nearest,
};
pub use self::norm::{add_layer_norm, add_rms_norm, layer_norm, rms_norm};
pub use self::scatter::scatter_add;
use crate::atoms::{Device, Target};
pub use crate::kernels::Act;
use crate::kernels::{Batch, Window};
use crate::tune::{self, Bench, Pass, TuneKey, TuneStore};
use config::Planner;
use shape::{Fallback, Plan, shape_of};

/// The salt of the tunings the device tests and GEMM probes run, keyed by
/// the kernel's name (`gemm`) rather than an op's: [`tuned::gemm_probe`]
/// reads what they chose.
pub const DEVICE_TEST: &str = "a device test";

/// Each op's tuning off the tensors: the spec the op launches for a shape,
/// given the configs its shape gate ranked ([`shape`]) and the spec, which
/// it returns under the pick: [admitted](crate::kernels::Admitted) for a
/// ranked family, its config replaced for the norms and the heads, whose
/// specs carry one. The choices are read from and kept in a store:
/// [`TuneStore::global`] as the op runs, a [`TuneStore::replay`] of a store
/// copied from a card to read what was tuned there.
pub mod tuned {
    pub use super::attention::tuned as attention;
    pub use super::conv::tuned as conv;
    pub use super::heads::tuned as heads;
    pub use super::linear::{probed as gemm_probe, tuned as linear};
    pub use super::nearest::tuned as nearest;
    pub use super::norm::tuned as norm;
}

/// Each ranked family's programs for an admitted spec, the candidate the
/// tuner times ([`crate::tune::measure`]): the kernel with the kernels its
/// config adds (a split's merge, a tail's partials).
pub mod candidates {
    pub use super::attention::programs as attention;
    pub use super::conv::programs as conv;
    pub use super::linear::programs as gemm;
    pub use super::nearest::programs as nearest;
}

/// The tracing target of the planner's decisions, at debug: an op that
/// takes the graph and why, a ranking's front with each config's predicted
/// ns and how many it left out, on a store miss what compiling each config
/// showed (its verdict, registers and spilled bytes), and the tuned pick.
pub const PLAN: &str = "svod_tk::plan";

/// What an op ran, asked of the last one this thread ran ([`chosen`]): the
/// kernel family (the kernel's name, `gemm` say) under the op's name, with
/// the config its tuning picked — the pick's Debug text, a tile, or a
/// reranked search's rows' dtype beside its config — or why the graph ran
/// instead. A reranked op's record is its search's.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Chosen {
    /// The kernel `family` `op` launched under `cfg`: a nearest pick's text
    /// names its path (its score matrix, queue, splits), an attention one
    /// its split count.
    Kernel { op: &'static str, family: &'static str, cfg: String },
    /// The graph, and why.
    Graph { op: &'static str, why: Fallback },
}

thread_local! {
    /// The last op this thread ran's [`Chosen`], set where the op decides.
    static CHOSEN: RefCell<Option<Chosen>> = const { RefCell::new(None) };
}

/// The last op this thread ran's [`Chosen`]: the same facts the planner log
/// holds, as a value a caller (or a test) reads beside the tensors the op
/// returned. `None` before an op ran on this thread.
pub fn chosen() -> Option<Chosen> {
    CHOSEN.with(|c| c.borrow().clone())
}

/// `op`'s kernel `family` under `cfg`, its pick.
pub(crate) fn ran(op: &'static str, family: &'static str, cfg: impl Debug) {
    CHOSEN.with(|c| *c.borrow_mut() = Some(Chosen::Kernel { op, family, cfg: format!("{cfg:?}") }));
}

/// `op` took the graph for `why`.
pub(crate) fn ran_graph(op: &'static str, why: Fallback) {
    CHOSEN.with(|c| *c.borrow_mut() = Some(Chosen::Graph { op, why }));
}

/// `plan`'s ranked configs, or `None` with why `op` takes the graph logged.
fn kernel<C>(op: &'static str, plan: Plan<C>) -> Option<Arc<[C]>> {
    match plan {
        Plan::Kernel(cfgs) => Some(cfgs),
        Plan::Graph(why) => {
            tracing::debug!(target: PLAN, op, ?why, "graph");
            ran_graph(op, why);
            None
        }
    }
}

#[derive(Debug, Snafu)]
#[snafu(visibility(pub(crate)))]
pub enum Error {
    #[snafu(display("{op}: {operand} has shape {got}, expected {expected}"))]
    Shape { op: &'static str, operand: &'static str, got: String, expected: String },
    #[snafu(display("{op}: {operand} is {got:?}, the input is {want:?}"))]
    Dtype { op: &'static str, operand: &'static str, got: DType, want: DType },
    #[snafu(display("{op}: {heads} query heads are not a multiple of {kv_heads} key/value heads"))]
    Heads { op: &'static str, heads: usize, kv_heads: usize },
    #[snafu(display("{op}: a row keeps no score (k = 0)"))]
    NoScores { op: &'static str },
    #[snafu(display("{op}: k is {got}, neither a count nor a bound variable"))]
    Unbound { op: &'static str, got: String },
    #[snafu(display("{op}: {source}"))]
    Graph {
        op: &'static str,
        #[snafu(source(from(svod_tensor::error::Error, Box::new)))]
        source: Box<svod_tensor::error::Error>,
    },
    #[snafu(display("{op}: {source}"))]
    Launch { op: &'static str, source: crate::launch::Error },
    #[snafu(display("{op}: {device:?} has no atomic add of {dtype:?}, and the graph's scatter is O(rows × target)"))]
    NoAtomicAdd { op: &'static str, device: DeviceSpec, dtype: DType },
    #[snafu(display("{op}: {operand} is not a realized buffer"))]
    Unrealized { op: &'static str, operand: &'static str },
}

pub type Result<T, E = Error> = std::result::Result<T, E>;

/// Whether `device` has a planner: it is the default device, and its target
/// has kernels and reports an SM count. Its cost probes run on the first ask;
/// a probe that fails leaves its cost at zero rather than the device to the graph.
pub fn supported(device: &DeviceSpec) -> bool {
    planner(device).is_some()
}

/// The planner of a device kernels can be launched on (graph kernels lower
/// for the default device): its target, its measured costs and the
/// candidate lists ranked for it, kept for the process, one per device. A
/// device describes itself once: its probes run under the lock, and a
/// second caller waits for them.
pub fn planner(device: &DeviceSpec) -> Option<Arc<Planner>> {
    static PLANNERS: LazyLock<Mutex<HashMap<DeviceSpec, Option<Arc<Planner>>>>> = LazyLock::new(Mutex::default);
    if *device != default_device() {
        return None;
    }
    let mut planners = PLANNERS.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    planners
        .entry(*device)
        .or_insert_with(|| {
            // The compile-probe oracle gates the target's capabilities first:
            // its verdicts are asked of the device's own toolchain and cached
            // beside the probes, the tables the fallback and the cross-check.
            let target = crate::oracle::gate(Target::for_device(device).filter(config::has_kernels)?);
            // A device no probe can scale to (no SM count) has no planner; a
            // probe that fails leaves its field at zero and the planner ranks on.
            let measured = crate::probe::costs(&target)
                .inspect_err(|e| tracing::warn!("{}: no tk planner: {e}", target.arch.target_name()))
                .ok()?;
            // Its layer-0 facts are queried at the same time and kept;
            // nothing prices with them.
            config::facts_of(device);
            Planner::measured(target, measured).map(Arc::new)
        })
        .clone()
}

/// One shape's tuning on the default device: what keys its store entries
/// and the programs a config builds, compiled once on one [`Bench`] for
/// every pass that asks (admission, the choice, later knobs). Each pass is
/// a list under an op name: [`Self::admitted`] keeps the first
/// [`SHORTLIST`](config::SHORTLIST) tiles of a ranked list whose compiled
/// kernels do not spill (all spilling: the first that compile; nothing
/// compiling, no device: the first [`SHORTLIST`](config::SHORTLIST) tiles,
/// untested), [`Self::fastest`] times a list on a store miss, and
/// [`Self::pipelined`] times the winning tile's other pipelines. With tuning
/// off (`SVOD_TK_TUNE=0`) nothing is timed: the ranked list's
/// [`Self::first_clean`] config runs (its verdict kept as a `first` line), and
/// the device's cost probes still measure once ([`planner`]).
pub(crate) struct Tuner<'a, C, B> {
    store: &'a TuneStore,
    target: &'a Target,
    compiler: u64,
    dtype: ScalarDType,
    shape: Vec<usize>,
    salt: String,
    build: B,
    bench: Bench<C>,
    /// The least ns each candidate can honestly take
    /// ([`Planner::floor_of`]): a measurement under it is refused, never a
    /// pick. `None` where the family's problem carries no claim.
    floor: Option<Box<tune::Floor<'a, C>>>,
}

impl<'a, C: config::Tiled + Debug, B: Fn(C) -> tune::Candidate> Tuner<'a, C, B> {
    /// `salt` is what else the programs `build` makes vary with; the
    /// choices are read from and kept in `store`. A replaying store keys no
    /// compiler (it matches any), so no device opens.
    pub(crate) fn new(
        store: &'a TuneStore,
        device: &'a Device,
        dtype: DType,
        shape: &[usize],
        salt: impl Debug,
        build: B,
    ) -> Self {
        let compiler = if store.replays() { 0 } else { tune::compiler(&default_device()) };
        Self {
            store,
            target: &device.target,
            compiler,
            dtype: dtype.scalar().expect("a kernel dtype"),
            shape: shape.to_vec(),
            salt: format!("{salt:?}"),
            build,
            bench: Bench::default(),
            floor: None,
        }
    }

    /// [`Self::new`] refusing measurements under their candidate's floor
    /// (`floor`, of [`Planner::floor_of`] of the problem's claim): a
    /// wrong-but-fast reading — a stamp that landed off its kernel — never
    /// becomes the pick.
    pub(crate) fn floored(mut self, floor: impl Fn(&C) -> Option<f64> + 'a) -> Self {
        self.floor = Some(Box::new(floor));
        self
    }

    /// The fingerprint of the programs `build` makes of `list`, what an
    /// admission's store line carries: a lowering change re-judges.
    /// The programs lowered for it are kept in `keep` for their compile.
    fn programs(store: &TuneStore, build: &B, list: &[C], keep: &tune::Lowerings) -> u64 {
        store.fingerprint_keeping(&list.iter().map(|&c| build(c)).collect::<Vec<_>>(), Some(keep)).0
    }

    fn key(&self, op: &'static str, list: &[C]) -> TuneKey {
        self.keyed(op, "", list)
    }

    /// [`Self::key`] under `rule`, the name of the judgement stored where it
    /// is not the plain one: a verdict stored under an older rule is left
    /// orphaned rather than read.
    fn keyed(&self, op: &'static str, rule: &str, list: &[C]) -> TuneKey {
        let candidates = format!("{}{rule} {list:?}", self.salt);
        TuneKey::new(op, self.target, self.compiler, self.dtype, &self.shape, &candidates)
    }

    /// The first config of `ranked` whose compiled kernel does not spill
    /// ([`config::first_clean`]; nothing compiling: the first; nothing
    /// ranked: `None`), compiled in ranked batches on a store miss and kept
    /// in the store under the batch's programs: what runs with tuning off,
    /// and where a pass that starts from one config starts.
    pub(crate) fn first_clean(&mut self, op: &'static str, ranked: &[C]) -> Option<C> {
        let ranked = &config::representatives(ranked);
        let key = self.key(op, ranked);
        let (store, bench, build) = (self.store, &mut self.bench, &self.build);
        let keep = bench.lowered.clone();
        let programs = || Self::programs(store, build, &ranked[..ranked.len().min(config::FIRST)], &keep);
        let find = || config::first_clean(ranked, |batch| bench.admit(batch, build, store));
        let at = store.first(&key, ranked, programs, find);
        let cfg = ranked.get(at.unwrap_or(0)).copied();
        tracing::debug!(target: PLAN, op, shape = ?self.shape, ?cfg, stored = at.is_some(), "first");
        cfg
    }

    /// The configs of `ranked` (best guess first) the tuner chooses among
    /// ([`config::shortlist`]), compiled in parallel on a store miss
    /// and kept in the store under the shortlist's programs; with tuning
    /// off, the [`Self::first_clean`] alone.
    pub(crate) fn admitted(&mut self, op: &'static str, ranked: &[C]) -> Vec<C> {
        if !tune::enabled() {
            return self.first_clean(op, ranked).into_iter().collect();
        }
        let key = self.key(op, ranked);
        let (store, bench, build) = (self.store, &mut self.bench, &self.build);
        let keep = bench.lowered.clone();
        let programs = || Self::programs(store, build, &ranked[..ranked.len().min(config::SHORTLIST)], &keep);
        let admit = || bench.shortlist(ranked, build, store);
        let found = store.admitted(&key, ranked, programs, admit);
        let configs: Vec<C> = match &found {
            Some(at) => at.iter().map(|&i| ranked[i]).collect(),
            None => config::distinct(ranked).take(config::SHORTLIST).collect(),
        };
        tracing::debug!(target: PLAN, op, shape = ?self.shape, ?configs, stored = found.is_some(), "admitted");
        configs
    }

    /// `candidates` in the order they ran by the global store under `op`,
    /// fastest first, each with its device ns, timed through `pass` on a
    /// miss (a screen's order kept under its own key); as given and untimed
    /// when tuning is off, alone or nothing ran.
    pub(crate) fn ordered(&mut self, op: &'static str, candidates: &[C], pass: Pass) -> Vec<(C, Option<u64>)> {
        let untimed = || candidates.iter().map(|&c| (c, None)).collect();
        if !tune::enabled() || candidates.len() == 1 {
            return untimed();
        }
        let key = self.keyed(op, if pass == Pass::Screen { " screened" } else { "" }, candidates);
        let bench = &mut self.bench;
        let floor = self.floor.as_deref();
        let Some(timed) = self.store.choose(&key, candidates, &self.build, bench, pass, floor) else {
            return untimed();
        };
        let timed: Vec<(C, u64)> = timed.iter().map(|&(i, ns)| (candidates[i], ns)).collect();
        tracing::debug!(target: PLAN, op, shape = ?self.shape, ?timed, "choice");
        timed.into_iter().map(|(c, ns)| (c, Some(ns))).collect()
    }

    /// The fastest of `candidates` ([`Self::ordered`]).
    pub(crate) fn fastest(&mut self, op: &'static str, candidates: &[C]) -> C {
        self.ordered(op, candidates, Pass::Whole)[0].0
    }

    /// The candidate to launch: `expand` makes the admitted configs of
    /// `ranked`'s tile [representatives](config::Tiled::represents) the
    /// candidates (adding variants, such as key splits, the
    /// plain one first), they are screened ([`Pass::Screen`]), and the
    /// fastest pipeline of the leading tiles ([`Self::pipelined`], which
    /// times them again) is the choice.
    pub(crate) fn tuned(&mut self, op: &'static str, ranked: &[C], expand: impl Fn(&[C]) -> Vec<C>) -> C {
        self.tuned_timed(op, ranked, expand).0
    }

    /// [`Self::tuned`] with the pick's device ns as last timed, where it was.
    pub(crate) fn tuned_timed(
        &mut self,
        op: &'static str,
        ranked: &[C],
        expand: impl Fn(&[C]) -> Vec<C>,
    ) -> (C, Option<u64>) {
        let candidates = expand(&self.admitted(op, &config::representatives(ranked)));
        let ordered = self.ordered(op, &candidates, Pass::Screen);
        let (pick, ns) = self.pipelined_timed(op, &ordered, ranked);
        tracing::debug!(target: PLAN, op, shape = ?self.shape, ?pick, ns, "tuned");
        (pick, ns)
    }

    /// The fastest pipeline of the leading tiles of `ordered` (fastest
    /// first, with their times): the tiles within the contender band of the
    /// leader, at most [`config::TWIN_TILES`], their [twins](config::Tiled::twins)
    /// in `ranked` compiled and timed together, every one that compiles,
    /// spilling or not ([`config::compiled`]), the winner among them (the
    /// shortlist held one pipeline per tile, the model's first clean one,
    /// and a tile's place in it is that pipeline's). The leader itself with
    /// tuning off, alone, or where no other twin compiles to be judged.
    #[cfg(test)]
    pub(crate) fn pipelined(&mut self, op: &'static str, ordered: &[(C, Option<u64>)], ranked: &[C]) -> C {
        self.pipelined_timed(op, ordered, ranked).0
    }

    /// [`Self::pipelined`] with the pick's device ns as last timed.
    fn pipelined_timed(&mut self, op: &'static str, ordered: &[(C, Option<u64>)], ranked: &[C]) -> (C, Option<u64>) {
        let (winner, lead) = ordered[0];
        let near: Vec<C> = ordered
            .iter()
            .filter(|(_, ns)| lead.zip(*ns).is_none_or(|(lead, ns)| ns as f64 <= lead as f64 * tune::CONTENDER))
            .map(|&(c, _)| c)
            .collect();
        let leaders: Vec<C> = config::distinct(&near).take(config::TWIN_TILES).collect();
        let twins: Vec<C> = config::distinct_configs(&leaders.iter().flat_map(|l| l.twins(ranked)).collect::<Vec<_>>());
        tracing::debug!(?leaders, twins = twins.len(), "tuner's twins");
        if !tune::enabled() || twins.len() < 2 {
            return (winner, lead);
        }
        let key = self.keyed(op, " compiled", &twins);
        let (store, bench, build) = (self.store, &mut self.bench, &self.build);
        let keep = bench.lowered.clone();
        let admit = || config::compiled(&twins, |batch| bench.admit(batch, build, store));
        let judged = store.admitted(&key, &twins, || Self::programs(store, build, &twins, &keep), admit);
        let compiled: Vec<C> = judged.iter().flat_map(|at| at.iter().map(|&i| twins[i])).collect();
        tracing::debug!(target: PLAN, op, shape = ?self.shape, ?compiled, "twins admitted");
        if compiled.len() > 1 { self.ordered(op, &compiled, Pass::Whole)[0] } else { (winner, lead) }
    }
}

fn fmt_shape(shape: &[SInt]) -> String {
    let dims: Vec<String> = shape.iter().map(SInt::to_string).collect();
    format!("[{}]", dims.join(", "))
}

/// The kernel batch axis of an operand whose leading dim is `var` where a
/// variable binds it.
fn batch_of(var: &Option<SInt>, static_batches: usize) -> Batch {
    match var.as_ref().and_then(shape::live_var) {
        Some(v) => Batch::Var(v),
        None => Batch::Static(static_batches),
    }
}

/// A kernel output: allocated at capacity, shaped with the live batch in dim 0
/// so a consumer kernel binds the realized buffer itself rather than a copy.
fn output(dims: &[usize], var: &Option<SInt>, dtype: DType) -> svod_tensor::error::Result<Tensor> {
    let mut shape: Vec<SInt> = dims.iter().map(|&d| SInt::Const(d)).collect();
    if let Some(var) = var {
        shape[0] = var.clone();
    }
    output_shaped(&shape, dtype)
}

/// A kernel output allocated at capacity and carrying `shape` (including any
/// non-leading symbolic dimensions via a capacity-prefix shrink matching
/// `flatten_bufferize`).
pub(crate) fn output_shaped(shape: &[SInt], dtype: DType) -> svod_tensor::error::Result<Tensor> {
    if shape.iter().skip(1).any(|d| !d.is_const()) {
        let cap: Vec<SInt> = shape
            .iter()
            .map(|d| {
                d.vmax().map(SInt::Const).ok_or_else(|| {
                    svod_tensor::error::ErrorKind::SymbolicShapeUnsupported { operation: "output_shaped".into() }.into()
                })
            })
            .collect::<svod_tensor::error::Result<_>>()?;
        let buf = kernel_buffer(&cap, dtype)?;
        let ranges: Vec<Option<(SInt, SInt)>> = shape.iter().map(|d| Some((SInt::Const(0), d.clone()))).collect();
        return buf.try_shrink(ranges);
    }
    kernel_buffer(shape, dtype)
}

/// Bytes a window's offset and row stride keep a multiple of: a row's
/// vector loads and stores stay whole.
const WINDOW_RUN: usize = 16;

/// `t` as a kernel binds it in place: a last-axis shrink of a realized
/// buffer (a chunk of a kernel's output) is that buffer and the shrink's
/// window, every other tensor itself (a view the launch materializes).
pub(crate) fn bound(t: &Tensor) -> (Tensor, Option<Window>) {
    window_of(t).map_or_else(|| (t.clone(), None), |(base, w)| (base, Some(w)))
}

fn window_of(t: &Tensor) -> Option<(Tensor, Window)> {
    let u = t.uop();
    let Op::Shrink(svod_ir::ops::Shrink { src, .. }) = u.op() else { return None };
    svod_ir::UOp::realized_capacity_base(src)?;
    let ranges = svod_ir::shape::shrink_ranges(&u)?;
    let full = src.shape().ok()??;
    let ((at, _), lead) = ranges.split_last()?;
    let whole = lead.iter().zip(full.iter()).all(|((o, size), dim)| o.as_const() == Some(0) && size == dim);
    let (offset, ld) = (at.as_const()?, full.last()?.as_const()?);
    let run = WINDOW_RUN / t.dtype().bytes().max(1);
    (whole && offset.is_multiple_of(run) && ld.is_multiple_of(run))
        .then(|| (Tensor::from_lazy(src.clone()), Window { offset, ld }))
}

/// Where `op` writes into an `out=` buffer: channels `at..at + width` of
/// `into`, whose shape is the op's output `out` but for the last axis, of
/// the output's dtype; the window, where a kernel may store it.
pub(crate) fn window_into(
    op: &'static str,
    into: &Tensor,
    at: usize,
    out: &[SInt],
    dtype: &DType,
) -> Result<Option<Window>> {
    use snafu::OptionExt;
    ensure!(into.dtype() == *dtype, DtypeSnafu { op, operand: "into", got: into.dtype(), want: dtype.clone() });
    let got = shape_of(into).context(GraphSnafu { op })?;
    let width = out.last().and_then(SInt::as_const);
    let expected = || format!("{} widened to hold channels {at}.. past the last axis", fmt_shape(out));
    let shape_err = || ShapeSnafu { op, operand: "into", got: fmt_shape(&got), expected: expected() };
    let ld = got.last().and_then(SInt::as_const).context(shape_err())?;
    let fits = got.len() == out.len() && got[..got.len() - 1] == out[..out.len() - 1];
    ensure!(fits && width.is_some_and(|w| at + w <= ld), shape_err());
    let run = WINDOW_RUN / dtype.bytes().max(1);
    Ok((at.is_multiple_of(run) && ld.is_multiple_of(run)).then_some(Window { offset: at, ld }))
}

/// The channels a windowed operand `width` wide touches of its buffer's
/// last axis, for [`crate::launch::graph_launch_ranged`].
pub(crate) fn channels(w: Option<Window>, width: usize) -> Option<std::ops::Range<usize>> {
    w.map(|w| w.offset..w.offset + width)
}

/// `y` stored into channels `at..` of `into` (an `out=` buffer, as an op's
/// `into`) by the graph: `into` after the store. What an op does where its
/// kernel cannot store in place, and how a caller lands what no op made.
pub fn store_into(into: &Tensor, at: usize, y: &Tensor) -> Result<Tensor> {
    assigned(into, at, y).context(GraphSnafu { op: "store_into" })
}

pub(crate) fn assigned(into: &Tensor, at: usize, y: &Tensor) -> svod_tensor::error::Result<Tensor> {
    let width = y.dim_const(-1)?;
    let rank = into.shape()?.len();
    let ranges: Vec<Option<(isize, isize)>> =
        (0..rank).map(|d| (d + 1 == rank).then_some((at as isize, (at + width) as isize))).collect();
    into.try_shrink(ranges)?.try_assign(y)?;
    Ok(into.clone())
}

/// An `out=` buffer for ops to store channel windows of (their `into`):
/// storage as an op's own output, preserving any symbolic dimensions at
/// capacity strides.
pub fn buffer(shape: &[SInt], dtype: DType) -> Result<Tensor> {
    output_shaped(shape, dtype).context(GraphSnafu { op: "buffer" })
}

/// Storage a kernel writes: device-local where the backend tells it apart
/// from host-visible memory, as the scheduler places graph intermediates;
/// the host reads it back through `copyout`.
fn kernel_buffer(shape: &[SInt], dtype: DType) -> svod_tensor::error::Result<Tensor> {
    let local = svod_device::registry::registry().get(&default_device()).is_ok_and(|a| a.supports_device_local());
    Tensor::empty_dynamic_spec(shape, dtype, BufferSpec { cpu_access: !local, ..BufferSpec::default() })
}

/// `f::<T>(spec)` for the 16-bit element type `dtype`; with `int8`, an
/// 8-bit integer one too; with `f32`, a 32-bit float one too; with
/// `f32_int8`, both 32-bit float and 8-bit integer.
macro_rules! typed {
    ($dtype:expr, $f:ident, $spec:expr, f32_int8) => {
        match $dtype.scalar() {
            Some(svod_dtype::ScalarDType::Int8) => $f::<crate::build::I8>($spec),
            Some(svod_dtype::ScalarDType::Float32) => $f::<crate::build::F32>($spec),
            _ => typed!($dtype, $f, $spec),
        }
    };
    ($dtype:expr, $f:ident, $spec:expr, int8) => {
        match $dtype.scalar() {
            Some(svod_dtype::ScalarDType::Int8) => $f::<crate::build::I8>($spec),
            _ => typed!($dtype, $f, $spec),
        }
    };
    ($dtype:expr, $f:ident, $spec:expr, f32) => {
        match $dtype.scalar() {
            Some(svod_dtype::ScalarDType::Float32) => $f::<crate::build::F32>($spec),
            _ => typed!($dtype, $f, $spec),
        }
    };
    ($dtype:expr, $f:ident, $spec:expr) => {
        match $dtype.scalar() {
            Some(svod_dtype::ScalarDType::BFloat16) => $f::<crate::build::BF16>($spec),
            Some(svod_dtype::ScalarDType::Float16) => $f::<crate::build::F16>($spec),
            other => unreachable!("{other:?} has no kernel"),
        }
    };
}
use typed;
