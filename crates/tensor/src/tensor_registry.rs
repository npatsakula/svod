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
//! Thread-safe: papaya's epoch-based reclamation for the weak map, and a
//! parking_lot::RwLock for the in-place rewrite of an entry's graph.
//!
//! # Memory Management (Tinygrad-aligned)
//!
//! Tensors are stored as `Weak<TensorEntry>` in the registry. When all strong references
//! (held by `Tensor` structs) are dropped, the entry becomes eligible for cleanup.
//! A dead entry is swept once the map outgrows its live tensors ([`sweep_dead_entries`]).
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

use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock, Weak};

use papaya::HashMap as PapayaMap;
use parking_lot::RwLock;
use svod_device::Buffer;
use svod_ir::ops;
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
/// A tensor is a graph reference and nothing else: its storage is whatever
/// BUFFER node the graph resolves to, and anything that wants to hold device
/// memory — a plan, a view — takes its own handle to that node's storage.
pub struct TensorEntry {
    /// Unique tensor ID (stable across UOp updates).
    pub id: u64,
    /// The computation graph (mutable for global substitution).
    pub uop: RwLock<Arc<UOp>>,
}

// Global tensor registry using lock-free concurrent HashMap.
//
// Design: Stores Weak<TensorEntry> for automatic memory management (Tinygrad-aligned).
// - Tensor structs hold Arc<TensorEntry> (strong refs)
// - Registry holds Weak<TensorEntry> (weak refs)
// - When Tensor is dropped, TensorEntry can be cleaned up
// - Dead weak refs are swept once the map outgrows its live tensors
static TENSORS: OnceLock<PapayaMap<u64, Weak<TensorEntry>>> = OnceLock::new();

/// Tensors created so far, and the count at which the next sweep of dead
/// `TENSORS` entries happens.
static CREATED: AtomicUsize = AtomicUsize::new(0);
static SWEEP_AT: AtomicUsize = AtomicUsize::new(64);

/// Drop the entries whose tensor is gone, once enough tensors have been
/// created since the last sweep. Every realize walks the whole map to find the
/// tensors a rewrite touches, so the map must scale with the live tensors,
/// not with every tensor ever created; a tensor's death is silent — a `Weak`
/// with no hook — hence a periodic sweep rather than an event. Driven by
/// creation, the one thing that grows the map, so a workload that only ever
/// prepares is swept too. Amortized O(1) per tensor: at most max(64, twice the
/// live count) tensors are created between sweeps.
fn sweep_dead_entries() {
    let map = tensors();
    let guard = map.guard();
    map.retain(|_, weak| weak.strong_count() != 0, &guard);
    let next = CREATED.load(Ordering::Relaxed) + (map.len() * 2).max(64);
    SWEEP_AT.store(next, Ordering::Relaxed);
}

fn tensors() -> &'static PapayaMap<u64, Weak<TensorEntry>> {
    TENSORS.get_or_init(PapayaMap::new)
}

/// Register a new tensor for a lazy computation graph.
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
    let entry = Arc::new(TensorEntry { id, uop: RwLock::new(uop) });

    // Store weak ref in registry - entry stays alive as long as caller holds Arc
    let guard = tensors().guard();
    tensors().insert(id, Arc::downgrade(&entry), &guard);
    drop(guard);
    if CREATED.fetch_add(1, Ordering::Relaxed) >= SWEEP_AT.load(Ordering::Relaxed) {
        sweep_dead_entries();
    }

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

/// The first bind of a node that may still be unbound — `bind_graph_buffers`
/// racing other prepares of graphs that share a placeholder. The node is bound
/// once; the loser's storage is dropped here, freeing the allocation it made,
/// the rule `BufferData::ensure_allocated` follows for the allocation itself.
/// Silent by design: the winner's storage is the one every reader resolves.
pub fn first_bind(node: &Arc<UOp>, storage: Arc<Buffer>) {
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
        None => unreachable!("a node that refused a bind owns a storage of another type"),
    }
}

/// Get a tensor entry by ID.
///
/// Thread-safe read operation. Returns None if tensor was dropped.
pub fn get_tensor(id: u64) -> Option<Arc<TensorEntry>> {
    let guard = tensors().guard();
    tensors().get(&id, &guard)?.upgrade()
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
    let mut touches_memo: HashMap<u64, bool> = HashMap::new();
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
                touches_replaced_call_aware(&uop, &replaced, &mut touches_memo)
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

    // Phase 3: Atomic substitution across all affected UOps (preserving
    // `Op::Function`/`Op::Call` formal bodies so unrelated realizations never
    // inject `Op::Buffer` nodes into semantic function templates).
    let new_sink = if walk {
        sink.substitute_walk_preserve_calls(becomes_map)
    } else {
        sink.substitute_preserve_calls(becomes_map)
    };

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
    // old graphs are dropped after the loop. (Today the `sources` snapshot
    // also holds them through the loop; the explicit drop keeps the invariant
    // local to this loop rather than resting on that.)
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
            let updated = if walk {
                current.substitute_walk_preserve_calls(becomes_map)
            } else {
                current.substitute_preserve_calls(becomes_map)
            };
            if !Arc::ptr_eq(&updated, &current) {
                replaced.push(std::mem::replace(&mut *slot, updated));
            }
        }
    }
    drop(replaced);
}

fn touches_replaced_call_aware(root: &Arc<UOp>, replaced: &HashSet<u64>, memo: &mut HashMap<u64, bool>) -> bool {
    if let Some(&hit) = memo.get(&root.id) {
        return hit;
    }
    let mut stack: Vec<(Arc<UOp>, bool)> = vec![(Arc::clone(root), false)];
    while let Some((node, expanded)) = stack.pop() {
        if memo.contains_key(&node.id) {
            continue;
        }
        if replaced.contains(&node.id) {
            memo.insert(node.id, true);
            continue;
        }
        if !expanded {
            stack.push((Arc::clone(&node), true));
            match node.op() {
                Op::Call(ops::Call { args, .. }) | Op::Function(ops::Function { args, .. }) => {
                    for arg in args {
                        if !memo.contains_key(&arg.id) {
                            stack.push((Arc::clone(arg), false));
                        }
                    }
                }
                Op::Program(..) | Op::OpaqueGraph(..) => {}
                _ => {
                    node.op().map_child(|child| {
                        if !memo.contains_key(&child.id) {
                            stack.push((Arc::clone(child), false));
                        }
                    });
                }
            }
        } else {
            let mut any = false;
            match node.op() {
                Op::Call(ops::Call { args, .. }) | Op::Function(ops::Function { args, .. }) => {
                    for arg in args {
                        any |= memo.get(&arg.id).copied().unwrap_or(false);
                    }
                }
                Op::Program(..) | Op::OpaqueGraph(..) => {}
                _ => {
                    node.op().map_child(|child| {
                        any |= memo.get(&child.id).copied().unwrap_or(false);
                    });
                }
            }
            memo.insert(node.id, any);
        }
    }
    memo.get(&root.id).copied().unwrap_or(false)
}

#[cfg(all(test, feature = "cpu"))]
#[path = "test/unit/tensor_registry.rs"]
mod tests;
