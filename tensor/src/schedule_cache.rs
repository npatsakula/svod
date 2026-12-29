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

/// Collect deterministic, sorted, deduplicated schedule-relevant device identities
/// from a normalized sink graph.
///
/// Rangeify and kernel-graph extraction depend only on the normalized graph and
/// its participating devices' structural limits (e.g. `max_buffers`, and in the
/// future pre-rangeify graph planners) — never on compiler toolchains or
/// process-local `uop.id` ordering. Skips `DISK` devices and falls back to
/// [`svod_dtype::default_device::default_device`] for bufferless/all-disk graphs.
pub(crate) fn schedule_device_identities(normalized: &Arc<UOp>) -> Vec<String> {
    let mut devices: Vec<svod_dtype::DeviceSpec> = Vec::new();
    for node in normalized.toposort() {
        let dev = match node.op() {
            Op::Param(ops::Param { arg, .. }) | Op::Buffer(ops::Buffer { arg, .. }) => arg.device,
            Op::Copy(ops::Copy { device, .. })
            | Op::AllReduce(ops::AllReduce { device, .. })
            | Op::GetAddr(ops::GetAddr { device, .. }) => Some(*device),
            Op::Stage(ops::Stage { opts, .. }) => opts.device,
            Op::Program(ops::Program { info, .. }) => Some(info.target),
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
        .into_iter()
        .map(|spec| match spec.max_buffers() {
            Some(limit) => format!("{}#max_buf={limit}", spec.canonical()),
            None => format!("{}#max_buf=none", spec.canonical()),
        })
        .collect()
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

/// Compute the schedule cache key for a normalized sink.
pub(crate) fn key_for_normalized(normalized: &Arc<UOp>) -> ScheduleCacheKey {
    (content_hash(normalized), schedule_device_identities(normalized))
}

/// Compute the cache key for a tensor.
///
/// Uses pre-schedule cache normalization (BUFFER->PARAM + strip BIND
/// runtime values), then pairs the structural content hash with the
/// deterministic device schedule identities.
#[cfg(test)]
pub(crate) fn cache_key_for(tensor: &crate::Tensor, _config: &crate::PrepareConfig) -> Option<ScheduleCacheKey> {
    let sink = UOp::sink(vec![tensor.uop().contiguous()]);
    let normalized = crate::realize::normalize_for_schedule_cache(&sink).ok()?;
    Some(key_for_normalized(&normalized.normalized))
}
