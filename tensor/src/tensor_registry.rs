//! Global tensor registry for atomic graph substitution.
//!
//! This module implements Tinygrad's `all_tensors` pattern using papaya's lock-free HashMap.
//! When rangeify transforms a UOp (e.g., NEG → STAGE(NEG)), the `becomes_map` must be
//! applied to ALL tensors that reference it - not just the one being realized.
//!
//! Without this, diamond patterns (like argmin's NEG feeding both MAX and EQ) fail because
//! different consumers see different versions of the same producer.
//!
//! # Thread Safety
//!
//! All operations are lock-free and thread-safe. Uses papaya's epoch-based reclamation
//! for concurrent access and parking_lot::RwLock for interior UOp mutation.
//!
//! # Memory Management (Tinygrad-aligned)
//!
//! Tensors are stored as `Weak<TensorEntry>` in the registry. When all strong references
//! (held by `Tensor` structs) are dropped, the entry becomes eligible for cleanup.
//! Dead weak refs are cleaned lazily on access or via `gc_dead_refs()`.
//!
//! This matches Tinygrad's `weakref.WeakKeyDictionary` pattern - no manual cleanup required.
//!
//! # Buffer Storage
//!
//! A runtime BUFFER uop owns its storage (`UOp::bind_storage`) for as long as
//! the node lives — Tinygrad's model, where a BUFFER's `Buffer` sits in its
//! arg. The node is hash-consed, so one allocation is one node: every tensor
//! and plan referencing the allocation resolves the same storage through
//! [`storage_of`], and the last `Arc<UOp>` releases it, synchronously. Nothing
//! here holds a buffer; this module states the binding rule.
//!
//! TensorEntry also caches the buffer for direct access via tensor.buffer().

use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock, Weak};

use papaya::HashMap as PapayaMap;
use parking_lot::RwLock;
use svod_device::Buffer;
use svod_ir::ops;
use svod_ir::uop::SubtreeMemo;
use svod_ir::{Op, UOp, UOpKey};

/// Atomic counter for unique tensor IDs.
static TENSOR_ID_COUNTER: AtomicU64 = AtomicU64::new(0);

fn next_tensor_id() -> u64 {
    TENSOR_ID_COUNTER.fetch_add(1, Ordering::Relaxed)
}

/// Entry in the global tensor registry.
///
/// Uses RwLock for interior mutability of the UOp during global substitution.
/// The RwLock allows concurrent reads (typical tensor operations) with exclusive
/// writes only during `apply_map_to_tensors`.
///
/// The tensor's storage is whatever BUFFER node its graph resolves to; the
/// entry keeps one handle to it as a borrow anchor for the zero-copy views.
pub struct TensorEntry {
    /// Unique tensor ID (stable across UOp updates).
    pub id: u64,
    /// The computation graph (mutable for global substitution).
    pub uop: RwLock<Arc<UOp>>,
    /// A handle on the tensor's one storage, so a view can borrow it for
    /// `&Tensor`'s lifetime without holding the graph's `Arc<UOp>` — which the
    /// node owning the storage would otherwise force. Filled from that node
    /// or from the identity-checked re-registration, never elsewhere: a
    /// tensor's storage identity never changes, so a second, different fill
    /// is an identity bug.
    anchor: OnceLock<Arc<Buffer>>,
}

impl TensorEntry {
    /// The storage this tensor is anchored to, if it has one yet.
    pub fn buffer(&self) -> Option<&Arc<Buffer>> {
        self.anchor.get()
    }

    /// Anchor the tensor to `storage`, once it is what its graph's BUFFER node
    /// owns. Anchoring again to the same storage is the in-place assign
    /// re-registration; to a different one, an identity bug.
    pub fn anchor(&self, storage: Arc<Buffer>) -> crate::error::Result<()> {
        let Err(lost) = self.anchor.set(storage) else { return Ok(()) };
        match self.anchor.get() {
            Some(bound) if bound.storage_id() == lost.storage_id() => Ok(()),
            Some(bound) => crate::error::StorageAnchorSnafu {
                tensor: self.id,
                bound: bound.storage_id().0,
                incoming: lost.storage_id().0,
            }
            .fail()
            .map_err(Into::into),
            None => unreachable!("an entry that refused an anchor holds a storage"),
        }
    }
}

// Global tensor registry using lock-free concurrent HashMap.
//
// Design: Stores Weak<TensorEntry> for automatic memory management (Tinygrad-aligned).
// - Tensor structs hold Arc<TensorEntry> (strong refs)
// - Registry holds Weak<TensorEntry> (weak refs)
// - When Tensor is dropped, TensorEntry can be cleaned up
// - Dead weak refs cleaned lazily on access or via gc_dead_refs()
static TENSORS: OnceLock<PapayaMap<u64, Weak<TensorEntry>>> = OnceLock::new();

fn tensors() -> &'static PapayaMap<u64, Weak<TensorEntry>> {
    TENSORS.get_or_init(PapayaMap::new)
}

/// Register a new tensor without buffer (for lazy computation graphs).
///
/// Thread-safe: each call creates a unique tensor ID.
/// The registry stores a weak reference; the caller holds the strong reference.
///
/// # Arguments
///
/// * `uop` - The tensor's computation graph
///
/// # Returns
///
/// Arc to the registered TensorEntry (caller owns the strong reference)
pub fn register_tensor(uop: Arc<UOp>) -> Arc<TensorEntry> {
    let id = next_tensor_id();
    let entry = Arc::new(TensorEntry { id, uop: RwLock::new(uop), anchor: OnceLock::new() });

    // Store weak ref in registry - entry stays alive as long as caller holds Arc
    let guard = tensors().guard();
    tensors().insert(id, Arc::downgrade(&entry), &guard);

    entry
}

/// Register a new tensor with buffer (for input tensors and realized tensors).
///
/// Stores buffer in both:
/// 1. BUFFERS map (indexed by UOp ID) - for schedule buffer lookups
/// 2. TensorEntry.buffer - for direct tensor access
///
/// The registry stores a weak reference; the caller holds the strong reference.
///
/// # Arguments
///
/// * `uop` - The tensor's computation graph
/// * `buffer_node` - The runtime BUFFER uop that comes to own the storage
/// * `buffer` - The materialized buffer
///
/// # Returns
///
/// Arc to the registered TensorEntry (caller owns the strong reference)
pub fn register_tensor_with_buffer(uop: Arc<UOp>, buffer_node: Arc<UOp>, buffer: Arc<Buffer>) -> Arc<TensorEntry> {
    let id = next_tensor_id();
    let entry = Arc::new(TensorEntry { id, uop: RwLock::new(uop), anchor: OnceLock::from(buffer.clone()) });

    // Store weak ref in tensor registry - entry stays alive as long as caller holds Arc
    let guard = tensors().guard();
    tensors().insert(id, Arc::downgrade(&entry), &guard);

    // A tensor built here gets a fresh BUFFER, so the bind cannot lose.
    bind_storage(&buffer_node, buffer);

    entry
}

/// The storage a BUFFER uop owns, as a shared handle.
///
/// `None` until the node is bound: a placeholder carries no storage until a
/// plan first runs over it.
pub fn storage_of(uop: &Arc<UOp>) -> Option<Arc<Buffer>> {
    uop.storage::<Buffer>()
}

/// The storage a BUFFER uop owns, as a `Buffer` handle.
pub fn buffer_of(uop: &Arc<UOp>) -> Option<Buffer> {
    storage_of(uop).map(|storage| (*storage).clone())
}

/// First bind of a node that may still be unbound — `bind_graph_buffers`
/// racing other prepares of graphs that share a placeholder. The node is bound
/// once; the loser gets its own storage back, and that allocation frees here,
/// the rule `BufferData::ensure_allocated` follows for the allocation itself.
pub fn bind_storage(node: &Arc<UOp>, storage: Arc<Buffer>) {
    let _ = node.bind_storage(storage);
}

/// Bind a realized output's storage to the runtime BUFFER `node`: a fresh node
/// takes it; an in-place assign's target already owns this very storage, and
/// binding it again is a no-op. A different storage means two realizes
/// disagreed about one identity — an upstream bug that must not pass.
pub fn rebind_storage(node: &Arc<UOp>, storage: Arc<Buffer>) -> crate::error::Result<()> {
    let Err(lost) = node.bind_storage(storage) else { return Ok(()) };
    match storage_of(node) {
        Some(bound) if bound.storage_id() == lost.storage_id() => Ok(()),
        Some(bound) => crate::error::StorageRebindSnafu {
            node: node.id,
            bound: bound.storage_id().0,
            incoming: lost.storage_id().0,
        }
        .fail()
        .map_err(Into::into),
        None => unreachable!("a node that refused a bind owns a storage"),
    }
}

/// Give a tensor its realized storage: the runtime BUFFER `node` comes to own
/// it, and `tensor` anchors to it.
///
/// Used by realize() to associate output buffers with tensors.
pub fn register_buffer(node: &Arc<UOp>, tensor: &TensorEntry, storage: Arc<Buffer>) -> crate::error::Result<()> {
    rebind_storage(node, storage.clone())?;
    tensor.anchor(storage)
}

/// Get a tensor entry by ID.
///
/// Thread-safe read operation. Returns None if tensor was dropped.
pub fn get_tensor(id: u64) -> Option<Arc<TensorEntry>> {
    let guard = tensors().guard();
    tensors().get(&id, &guard)?.upgrade()
}

/// Remove dead weak references from the tensor registry.
///
/// Tensors: removes entries whose `Weak<TensorEntry>` can no longer be
/// upgraded. Buffers need no sweep: a node's storage dies with the node.
pub fn gc_dead_refs() {
    let map = tensors();
    let guard = map.guard();
    let to_remove: Vec<u64> = map.iter(&guard).filter(|(_, weak)| weak.upgrade().is_none()).map(|(k, _)| *k).collect();
    for id in to_remove {
        map.remove(&id, &guard);
    }
}

/// Legacy alias for gc_dead_refs (for compatibility).
///
/// With weak references, tensors are automatically cleaned up when no longer
/// referenced. This function now just cleans up dead weak refs in the registry.
#[deprecated(note = "Tensor registry now uses weak refs - cleanup is automatic. Use gc_dead_refs() to clean registry.")]
pub fn gc_unused_tensors() {
    gc_dead_refs();
}

/// Apply a transformation map to ALL live tensors globally.
///
/// This is Svod's equivalent of Tinygrad's `_apply_map_to_tensors`.
/// When rangeify creates a becomes_map (old UOp → new UOp), this function
/// ensures ALL tensors see the same transformed versions.
///
/// # Arguments
///
/// * `becomes_map` - Mapping from original UOps to their transformed versions
///
/// # Thread Safety
///
/// This function acquires write locks on affected tensors during the update phase.
/// Other tensors can still be read/written concurrently.
pub fn apply_map_to_tensors(becomes_map: &HashMap<UOpKey, Arc<UOp>>) {
    apply_map_to_tensors_inner(becomes_map, false, None);
}

/// [`apply_map_to_tensors`] for the realize-final `{old → realized BUFFER}`
/// broadcast. Device-scoped: the rewrite pulls a concrete device into the
/// receiver's graph, so it only folds tensors already anchored to the SAME
/// device. Device-less (pure) receivers keep their graphs and recompute on
/// whatever device their own realize resolves — value identity must never
/// move a tensor onto another device (an `amd` test variant realizing a
/// constant must not turn the concurrent `clang` variant's plan into an AMD
/// plan).
pub fn apply_map_to_tensors_realized(becomes_map: &HashMap<UOpKey, Arc<UOp>>) {
    let device = becomes_map.values().find_map(|new| new.device_spec());
    apply_map_to_tensors_inner(becomes_map, false, device);
}

/// Walk variant: replacements are NOT re-traversed.
///
/// Use when a replacement may contain the original key, such as the
/// view-assign case `Buffer → After(Buffer, [Store(...)])`.
pub fn apply_map_to_tensors_walk(becomes_map: &HashMap<UOpKey, Arc<UOp>>) {
    apply_map_to_tensors_inner(becomes_map, true, None);
}

fn apply_map_to_tensors_inner(
    becomes_map: &HashMap<UOpKey, Arc<UOp>>,
    walk: bool,
    same_device: Option<svod_dtype::DeviceSpec>,
) {
    if becomes_map.is_empty() {
        return;
    }

    let map = tensors();
    let guard = map.guard();

    // Phase 1: Find affected tensors (read-only scan, skip dead weak refs).
    //
    // One memo shared across every live tensor: tensor graphs overlap heavily,
    // so a per-tensor walk would re-answer "does this subtree touch a replaced
    // node" for the same shared nodes on every realize (the dominant
    // multi-model prepare cost).
    let replaced: HashSet<u64> = becomes_map.keys().map(|key| key.0.id).collect();
    let mut touches_replaced = SubtreeMemo::new(|node: &Arc<UOp>| replaced.contains(&node.id));
    let affected: Vec<Arc<TensorEntry>> = map
        .iter(&guard)
        .filter_map(|(_, weak)| {
            let entry = weak.upgrade()?; // Skip dead entries
            let is_affected = {
                let uop = entry.uop.read();
                // Device scope (realize-final broadcasts): only fold tensors
                // anchored to the realized buffer's device.
                if let Some(device) = same_device.as_ref()
                    && uop.device_spec().as_ref() != Some(device)
                {
                    return None;
                }
                touches_replaced.contains(&uop)
            }; // uop lock dropped here
            if is_affected { Some(entry) } else { None }
        })
        .collect();

    if affected.is_empty() {
        return;
    }

    // Phase 2: Create SINK of affected tensor UOps
    let sources: Vec<Arc<UOp>> = affected.iter().map(|e| e.uop.read().clone()).collect();
    let sink = UOp::sink(sources.clone());

    // Phase 3: Atomic substitution across all affected UOps
    let new_sink = if walk { sink.substitute_walk(becomes_map) } else { sink.substitute(becomes_map) };

    // Phase 4: Update each tensor's UOp (acquires write locks). An entry may
    // have been concurrently finalized (`set_uop` from another realize)
    // between the Phase-2 snapshot and here; a blind store would lose that
    // update — the historical cross-plan input-aliasing bug. Under the write
    // lock the entry cannot move, so on a detected change re-apply the
    // substitution to the CURRENT value instead of storing the stale batch
    // result. Re-applying is idempotent: realize maps are `old → replacement`
    // where the replacement no longer contains the old key, so an
    // already-rewritten value comes back unchanged and is left alone.
    //
    // A replaced graph may hold the last reference to a BUFFER node, whose
    // storage is released with it — never under the entry's write lock, so the
    // old graphs are dropped after the loop.
    let mut replaced = Vec::new();
    if let Op::Sink(ops::Sink { sources: new_sources, .. }) = new_sink.op() {
        for (entry, (old, new)) in affected.iter().zip(sources.iter().zip(new_sources.iter())) {
            if Arc::ptr_eq(old, new) {
                continue;
            }
            let mut slot = entry.uop.write();
            if Arc::ptr_eq(&slot, old) {
                replaced.push(std::mem::replace(&mut *slot, new.clone()));
                continue;
            }
            tracing::debug!(
                tensor_id = entry.id,
                "apply_map: entry changed concurrently; re-substituting its current value"
            );
            let current = slot.clone();
            let updated = if walk { current.substitute_walk(becomes_map) } else { current.substitute(becomes_map) };
            if !Arc::ptr_eq(&updated, &current) {
                replaced.push(std::mem::replace(&mut *slot, updated));
            }
        }
    }
    drop(replaced);
}

#[cfg(test)]
#[path = "test/unit/tensor_registry.rs"]
mod tests;
