//! Schedule-level cache for the tensor realize pipeline.
//!
//! Caches the expensive rangeify + try_get_kernel_graph pipeline output so that
//! structurally identical computations (same shape, different data) skip
//! those passes and go straight to buffer allocation + codegen.
//!
//! The per-kernel OPT_CACHE in `prepare_execution_plan` already caches
//! optimization + compilation. This cache sits one level above, deduplicating
//! the schedule creation step itself.

use std::sync::{Arc, OnceLock};

use papaya::HashMap;
use svod_ir::{Op, UOp, ops};

/// Compute a deterministic content hash for a UOp tree.
///
/// Unlike UOp IDs (which depend on allocation order and weak-ref lifetimes),
/// this hash is purely structural — identical trees always produce the same hash.
/// Matches the role of Tinygrad's `UOp.key` (SHA-256 of tree structure).
pub(crate) fn content_hash(uop: &UOp) -> u64 {
    uop.content_hash
}

/// Cache key: `(content hash of normalized sink, sorted dedup device schedule identities)`.
pub(crate) type ScheduleCacheKey = (u64, Vec<String>);

/// Collect deterministic, sorted, deduplicated non-disk participating devices
/// from a normalized sink graph.
pub(crate) fn schedule_devices(normalized: &Arc<UOp>) -> Vec<svod_dtype::DeviceSpec> {
    let mut devices: Vec<svod_dtype::DeviceSpec> = Vec::new();
    for node in normalized.toposort() {
        let dev = match node.op() {
            Op::Param(ops::Param { arg, .. }) | Op::Buffer(ops::Buffer { arg, .. }) => arg.device,
            Op::Copy(ops::Copy { device, .. })
            | Op::AllReduce(ops::AllReduce { device, .. })
            | Op::GetAddr(ops::GetAddr { device, .. }) => Some(*device),
            Op::Stage(ops::Stage { opts, .. }) => opts.device,
            Op::Program(ops::Program { info, .. }) => Some(info.target),
            Op::OpaqueGraph(ops::OpaqueGraph { info, .. }) => Some(info.target),
            _ => None,
        };
        if let Some(spec) = dev
            && !spec.is_disk()
        {
            devices.push(spec);
        }
    }
    if devices.is_empty() {
        let default = svod_dtype::default_device::default_device();
        if !default.is_disk() {
            devices.push(default);
        }
    }
    devices.sort_unstable();
    devices.dedup();
    devices
}

/// Resolve the active companion compute device for graph-only accelerators.
///
/// Uses `default_device()` when it has a SIMT `KernelBackend` (e.g. `Metal:0`
/// or `CPU:0`), otherwise falls back to `target_device`'s PCIe-local host CPU
/// (`host_affinity`, defaulting to `CPU:0`).
pub(crate) fn resolve_companion_device(target_device: Option<svod_dtype::DeviceSpec>) -> svod_dtype::DeviceSpec {
    let default_dev = svod_dtype::default_device::default_device();
    if default_dev.is_disk() || !svod_device::has_kernel_backend(&default_dev) {
        target_device
            .map(|spec| svod_runtime::DEVICE_FACTORIES.host_affinity(&spec))
            .unwrap_or_else(svod_dtype::DeviceSpec::cpu)
    } else {
        default_dev
    }
}

fn format_device_identity(spec: &svod_dtype::DeviceSpec, planner_id: Option<&str>) -> String {
    let base = match spec.max_buffers() {
        Some(limit) => format!("{}#max_buf={limit}", spec.canonical()),
        None => format!("{}#max_buf=none", spec.canonical()),
    };
    let with_kernel = if svod_device::has_kernel_backend(spec) {
        base
    } else {
        format!("{base}#graph_only#companion={}", resolve_companion_device(Some(*spec)).canonical())
    };
    match planner_id {
        Some(id) => format!("{with_kernel}#planner={id}"),
        None => with_kernel,
    }
}

fn append_default_device_if_needed(identities: &mut Vec<String>, normalized: &Arc<UOp>) {
    let default_dev = svod_dtype::default_device::default_device();
    let has_bufferless_root = match normalized.op() {
        Op::Sink(ops::Sink { sources, .. }) => sources.iter().any(|s| s.device_spec().is_none()),
        _ => normalized.device_spec().is_none(),
    };
    if has_bufferless_root || (!default_dev.is_disk() && !svod_device::has_kernel_backend(&default_dev)) {
        identities.push(format!(
            "@default={}#companion={}",
            default_dev.canonical(),
            resolve_companion_device(Some(default_dev)).canonical()
        ));
    }
}

/// Collect deterministic, sorted, deduplicated schedule-relevant device identities
/// from a normalized sink graph (without config-specific planner overrides).
#[cfg(all(test, feature = "cpu"))]
pub(crate) fn schedule_device_identities(normalized: &Arc<UOp>) -> Vec<String> {
    let mut ids: Vec<String> = schedule_devices(normalized)
        .into_iter()
        .map(|spec| {
            let planner = svod_runtime::DEVICE_FACTORIES.graph_planner(&spec);
            format_device_identity(&spec, planner.as_deref().map(svod_device::GraphPlanner::planner_id))
        })
        .collect();
    append_default_device_if_needed(&mut ids, normalized);
    ids
}

/// Collect deterministic, sorted, deduplicated schedule-relevant device +
/// planner identities from a normalized sink graph using `config` (without
/// calling `DeviceResolver::resolve()`).
pub(crate) fn schedule_device_identities_with_config(
    normalized: &Arc<UOp>,
    config: &crate::PrepareConfig,
) -> Vec<String> {
    let mut ids: Vec<String> = schedule_devices(normalized)
        .into_iter()
        .map(|spec| {
            let planner = config.graph_planner(&spec);
            format_device_identity(&spec, planner.as_deref().map(svod_device::GraphPlanner::planner_id))
        })
        .collect();
    append_default_device_if_needed(&mut ids, normalized);
    ids
}

/// Cached output of rangeify + try_get_kernel_graph pipeline.
///
/// Contains the kernel graph, but NOT buffer allocations.
/// Buffer allocation happens fresh each time in `create_schedule`, because
/// buffers are tensor-specific (different input data).
pub(crate) struct CachedSchedule {
    /// Pre-schedule artifact after rangeify + callable extraction.
    ///
    /// Stores callable AST/dependency structure (without concrete buffers),
    /// mirroring Tinygrad's cached `pre_schedule` stage.
    pub pre_schedule: Arc<crate::schedule::PreSchedule>,
}

/// Global schedule-level cache.
///
/// Keyed by normalized graph content hash and sorted, deduplicated device
/// schedule identities (without probing compilers or depending on `uop.id`).
static SCHEDULE_CACHE: OnceLock<HashMap<ScheduleCacheKey, Arc<CachedSchedule>>> = OnceLock::new();

pub(crate) fn schedule_cache() -> &'static HashMap<ScheduleCacheKey, Arc<CachedSchedule>> {
    SCHEDULE_CACHE.get_or_init(HashMap::new)
}

/// In-flight dedup for schedule-cache misses: rangeify takes seconds, so N
/// threads preparing the same shape must not each pay it.
pub(crate) fn schedule_flight() -> &'static crate::singleflight::Singleflight<ScheduleCacheKey> {
    static FLIGHT: OnceLock<crate::singleflight::Singleflight<ScheduleCacheKey>> = OnceLock::new();
    FLIGHT.get_or_init(crate::singleflight::Singleflight::new)
}

/// Compute the schedule cache key for a normalized sink using default planner discovery.
#[cfg(all(test, feature = "cpu"))]
pub(crate) fn key_for_normalized(normalized: &Arc<UOp>) -> ScheduleCacheKey {
    (content_hash(normalized), schedule_device_identities(normalized))
}

/// Compute the schedule cache key for a normalized sink including any
/// participating devices' `GraphPlanner::planner_id()` and immutable param slots.
pub(crate) fn key_for_normalized_with_config(
    normalized: &Arc<UOp>,
    immutable_param_slots: &[usize],
    config: &crate::PrepareConfig,
) -> ScheduleCacheKey {
    let mut ids = schedule_device_identities_with_config(normalized, config);
    if !immutable_param_slots.is_empty() {
        let slots = immutable_param_slots.iter().map(usize::to_string).collect::<Vec<_>>().join(",");
        ids.push(format!("@immutable={slots}"));
    }
    (content_hash(normalized), ids)
}

/// Compute the cache key for a tensor.
///
/// Uses pre-schedule cache normalization (BUFFER->PARAM + strip BIND
/// runtime values), then pairs the structural content hash with the
/// deterministic device + planner schedule identities.
#[cfg(all(test, feature = "cpu"))]
pub(crate) fn cache_key_for(tensor: &crate::Tensor, config: &crate::PrepareConfig) -> Option<ScheduleCacheKey> {
    let sink = UOp::sink(vec![tensor.uop().contiguous()]);
    let normalized = crate::realize::normalize_for_schedule_cache(&sink).ok()?;
    Some(key_for_normalized_with_config(&normalized.normalized, &normalized.immutable_param_slots, config))
}
