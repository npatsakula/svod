//! Graph-level offload traits: pre-rangeify [`GraphPlanner`], prepare-time
//! [`GraphCompiler`] / [`GraphCompileSession`], and runtime [`CompiledGraph`] /
//! [`GraphReplayState`].

use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use svod_dtype::{AddrSpace, DType, DeviceSpec};
use svod_ir::{Op, ParamArg, SInt, UOp, ops};

use crate::Buffer;
use crate::error::Result;

/// Base bit-pattern for schedule-local buffer slots allocated by a [`GraphPlanner`].
/// Disjoint from both runtime `UOp::new_buffer` slots (low IDs) and `bufferize_to_store`
/// slots (top bit set, second bit clear).
pub const PLANNER_LOCAL_BUFFER_SLOT_BASE: usize = (1usize << (usize::BITS - 1)) | (1usize << (usize::BITS - 2));

/// Context passed to a device's pre-rangeify [`GraphPlanner`].
#[derive(Debug)]
pub struct GraphPlanContext {
    /// The device whose planner is being invoked.
    pub device: DeviceSpec,
    /// Companion device for unclaimed ops (typically `CPU` or the host GPU).
    pub companion_device: DeviceSpec,
    /// All non-disk devices present in the graph being scheduled.
    pub graph_devices: Vec<DeviceSpec>,
    /// UOp IDs of graph-level buffers (or schedule-cache-normalized `PARAM`s)
    /// backed by storages marked immutable (`Buffer::is_immutable()`), e.g.
    /// model weights.
    pub immutable_uop_ids: HashSet<u64>,
    next_buffer_slot: AtomicUsize,
}

impl GraphPlanContext {
    /// Construct a planning context for `device`.
    pub fn new(device: DeviceSpec, companion_device: DeviceSpec, graph_devices: Vec<DeviceSpec>) -> Self {
        Self {
            device,
            companion_device,
            graph_devices,
            immutable_uop_ids: HashSet::new(),
            next_buffer_slot: AtomicUsize::new(0),
        }
    }

    /// Construct a planning context with a starting slot offset (so multiple
    /// planners invoked in sequence never collide on schedule-local buffer slots).
    pub fn with_slot_start(
        device: DeviceSpec,
        companion_device: DeviceSpec,
        graph_devices: Vec<DeviceSpec>,
        slot_start: usize,
    ) -> Self {
        Self {
            device,
            companion_device,
            graph_devices,
            immutable_uop_ids: HashSet::new(),
            next_buffer_slot: AtomicUsize::new(slot_start),
        }
    }

    /// Attach the set of UOp IDs backed by immutable storages (`Buffer::is_immutable()`).
    pub fn with_immutable_uop_ids(mut self, immutable_uop_ids: HashSet<u64>) -> Self {
        self.immutable_uop_ids = immutable_uop_ids;
        self
    }

    /// Whether the buffer (or schedule-cache-normalized `PARAM`) with `uop_id`
    /// is backed by an immutable storage (`Buffer::is_immutable()`).
    pub fn is_immutable_buffer(&self, uop_id: u64) -> bool {
        self.immutable_uop_ids.contains(&uop_id)
    }

    /// Current next slot sequence number (for threading across sequential planners).
    pub fn next_slot_seq(&self) -> usize {
        self.next_buffer_slot.load(Ordering::Relaxed)
    }

    /// Mint a deterministic schedule-local global `Op::Buffer` for an offloaded
    /// subgraph output.
    ///
    /// Allocates a 1D `[numel]` buffer (matching `UOp::new_buffer` and
    /// `new_lunique_buffer`) so downstream `flatten_bufferize` always sees 1D
    /// storage; pair with [`Self::wrap_output`] when the logical output shape
    /// has rank != 1. Tagged with `TAG_SCHEDULE_LOCAL_BUFFER` so `SCHEDULE_CACHE`
    /// restoration replaces it with a fresh runtime buffer per prepare.
    pub fn new_output_buffer(&self, device: DeviceSpec, shape: &[usize], dtype: DType) -> Arc<UOp> {
        let seq = self.next_buffer_slot.fetch_add(1, Ordering::Relaxed);
        let slot = PLANNER_LOCAL_BUFFER_SLOT_BASE | seq;
        let numel: usize = shape.iter().product();
        let shape_uop = svod_ir::shape::shape_to_uop(&smallvec::smallvec![SInt::Const(numel)]);
        let arg = ParamArg::buffer(slot, dtype.clone(), AddrSpace::Global, Some(device));
        UOp::new(Op::Buffer(ops::Buffer { shape: shape_uop, arg: arg.into() }), dtype)
            .with_tag(smallvec::smallvec![svod_ir::uop::canonical::TAG_SCHEDULE_LOCAL_BUFFER])
    }

    /// Wrap an offloaded call's 1D output buffer in `Op::After` and, when
    /// `shape` is not 1D, a logical `Op::Reshape` to `shape` so downstream ops
    /// and schedule validation observe the tensor's logical ND shape while the
    /// underlying `Op::Buffer` stays 1D.
    pub fn wrap_output(&self, out_buf: Arc<UOp>, call: Arc<UOp>, shape: &[usize]) -> Arc<UOp> {
        let after = out_buf.after(smallvec::smallvec![call]);
        if shape.len() == 1 {
            after
        } else {
            let sint_shape: smallvec::SmallVec<[SInt; 4]> = shape.iter().map(|&d| SInt::Const(d)).collect();
            after.try_reshape(&sint_shape).expect("wrap_output shape product must match output buffer numel")
        }
    }
}

/// Pre-rangeify structural graph planner (weight-value-free).
///
/// Runs after `multi_pm` and before `resolve_calls` and `run_rangeify`.
///
/// Transactional contract:
/// - To **decline**, return `Ok(sink)` unchanged (`Arc::ptr_eq`).
/// - To **accept**, rewrite eligible subgraphs into `Op::Call(Op::Program(..))`
///   or `Op::Call(Op::OpaqueGraph { .. })` (wrapped in `Op::After(out_buf, [call])`,
///   with explicit companion-device `Op::Copy` boundaries as needed).
///
/// On acceptance, core verifies structural invariants and convexity (no cycles
/// between opaque graph nodes and unclaimed ops) and fails loudly on any violation.
pub trait GraphPlanner: Send + Sync {
    /// Stable identifier included in `SCHEDULE_CACHE` keys.
    fn planner_id(&self) -> &str;

    /// Inspect `sink` and optionally rewrite claimed subgraphs.
    fn plan(&self, sink: Arc<UOp>, ctx: &GraphPlanContext) -> Result<Arc<UOp>>;
}

/// Per-plan mutable execution state for a [`CompiledGraph`]
/// (e.g., ANE `_ANERequest`, RKNN `rknn_dup_context`, QNN HTP execution context).
///
/// Re-minted by [`CompiledGraph::new_replay_state`] during `ExecutionPlan::replicate`
/// so replicas run concurrently without sharing mutable driver state.
pub trait GraphReplayState: Send + Sync + std::fmt::Debug {
    fn as_any_mut(&mut self) -> &mut dyn std::any::Any;
}

/// Default stateless replay state for graphs that require no per-plan driver state.
#[derive(Debug, Default)]
pub struct EmptyGraphReplayState;

impl GraphReplayState for EmptyGraphReplayState {
    fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
        self
    }
}

/// A compiled opaque subgraph ready for typed-buffer execution.
///
/// Shared (`Arc`) across `ExecutionPlan::replicate()` replicas, while each replica
/// owns its own [`GraphReplayState`] minted via [`Self::new_replay_state`].
pub trait CompiledGraph: Send + Sync {
    /// Human-readable name (for debugging, profiling, and origin attribution).
    fn name(&self) -> &str;

    /// Mint fresh per-plan mutable state for one `ExecutionPlan` or replica.
    fn new_replay_state(&self) -> Result<Box<dyn GraphReplayState>> {
        Ok(Box::new(EmptyGraphReplayState))
    }

    /// Execute the compiled graph against typed [`Buffer`] handles (never raw `&[u64]`)
    /// and positional runtime variable values (`vals`, matching [`Self::var_names`]).
    fn execute(&self, buffers: &[&Buffer], vals: &[i64], state: &mut dyn GraphReplayState) -> Result<()>;

    /// Execute synchronously and report on-device (or wall-clock) duration for
    /// `ExecutionPlan::profile` integration.
    fn execute_timed(
        &self,
        buffers: &[&Buffer],
        vals: &[i64],
        state: &mut dyn GraphReplayState,
    ) -> Result<Option<std::time::Duration>> {
        let start = std::time::Instant::now();
        self.execute(buffers, vals, state)?;
        Ok(Some(start.elapsed()))
    }

    /// Runtime variable names expected in `vals` (in positional order).
    /// Used by `ExecutionPlan::execute_with_vars` (e.g. dynamic shape-bucket selection).
    fn var_names(&self) -> &[String] {
        &[]
    }

    /// Optional estimated floating-point ops for Tier-2 roofline profiling.
    fn est_flops(&self) -> Option<u64> {
        None
    }

    /// Optional completion token for scoped-sync after execution.
    fn completion_token(&self, _state: &dyn GraphReplayState) -> Option<Arc<dyn crate::sync::CompletionToken>> {
        None
    }

    /// Whether `storage` physically belongs to the device this compiled graph targets.
    fn owns_storage(&self, _storage: &dyn crate::allocator::Storage) -> bool {
        true
    }
}

/// Per-subgraph compilation request handed to [`GraphCompileSession::compile`].
pub struct GraphCompileRequest<'a> {
    /// Target device for this subgraph.
    pub target: DeviceSpec,
    /// Planner identifier from `OpaqueGraphInfo::planner_id`.
    pub planner_id: &'a str,
    /// Structural subgraph AST (`Op::OpaqueGraph::subgraph`).
    pub subgraph: &'a Arc<UOp>,
    /// Concrete allocated buffers for every slot of the enclosing `Op::Call` (in slot order).
    pub buffers: &'a [&'a Buffer],
    /// Disjoint slot indices for dynamic inputs.
    pub input_slots: &'a [usize],
    /// Disjoint slot indices for baked/constant weights (sealed immutable by core).
    pub weight_slots: &'a [usize],
    /// Disjoint slot indices for outputs written by this graph.
    pub output_slots: &'a [usize],
    /// Optional backend-private structural metadata from `OpaqueGraphInfo::metadata`.
    pub metadata: &'a [u8],
    /// Fixed variable values known at prepare time.
    pub fixedvars: &'a HashMap<String, i64>,
}

/// Per-prepare compilation session opened by [`GraphCompiler::begin_session`].
///
/// Supports both eager per-subgraph compilation (ANE, RKNN) and multi-graph
/// shared-weight context packing (Qualcomm QNN) finalized in [`Self::finish`].
pub trait GraphCompileSession: Send {
    /// Compile (or stage) one opaque subgraph.
    fn compile(&mut self, request: &GraphCompileRequest<'_>) -> Result<Arc<dyn CompiledGraph>>;

    /// Finalize the session after all subgraphs for this prepare have been submitted.
    fn finish(self: Box<Self>) -> Result<()> {
        Ok(())
    }
}

/// One op in a contiguous same-device [`CompiledGraph`] run passed to
/// [`GraphStreamExecutor::execute_batch`].
pub struct GraphBatchItem<'a> {
    pub graph: &'a dyn CompiledGraph,
    pub buffers: &'a [&'a Buffer],
    pub vals: &'a [i64],
    pub state: &'a mut dyn GraphReplayState,
    /// `true` if any output buffer of this op is a plan output or is consumed
    /// by an op outside this batch. When `false`, the executor may forward the
    /// output purely on-chip to downstream ops in the same batch and skip
    /// writing back staging conversions to the logical buffer.
    pub output_observed_outside_batch: bool,
}

/// Optional per-plan stream executor that batches consecutive same-device
/// [`CompiledGraph`] ops into a single hardware stream submission (e.g. one
/// Apple `e5rt_execution_stream`, Ascend ACL stream, or QNN command batch).
///
/// Minted per `ExecutionPlan` (and re-minted on `ExecutionPlan::replicate()`),
/// so concurrent plan replicas never share mutable stream state.
pub trait GraphStreamExecutor: Send + Sync + std::fmt::Debug {
    /// Execute a contiguous run of same-device [`CompiledGraph`]s in order on a
    /// shared hardware stream, caching encoded streams across replays when
    /// buffer bindings are unchanged.
    fn execute_batch(&mut self, items: &mut [GraphBatchItem<'_>]) -> Result<()>;
}

/// Prepare-time compiler turning `Op::OpaqueGraph` subgraphs + concrete buffers
/// into executable [`CompiledGraph`] objects.
pub trait GraphCompiler: Send + Sync {
    /// Begin a compilation session for one `prepare_execution_plan` call.
    fn begin_session(&self) -> Result<Box<dyn GraphCompileSession>>;

    /// Optional per-plan stream executor for batching consecutive same-device
    /// [`CompiledGraph`] runs into a single hardware stream submission.
    fn new_stream_executor(&self) -> Result<Option<Box<dyn GraphStreamExecutor>>> {
        Ok(None)
    }
}
