# Buffer management: from a global registry to node-owned storage

Status: rationale (2026-11-30). The action plan is `buffer_management_plan.md`. Evidence:
PR #200, four parallel deep-dives (codebase audit, JAX/XLA, PyTorch/tinygrad/MLX/ORT,
Rust crates), every claim below checked against the cited source. Line numbers are
against `gigaam-v4` @ `a6697411`.

## Summary

PR #200 fixes a device-memory leak by emptying a slot before papaya retires it. The
diagnosis is right, but the leak is a symptom of an architectural choice: **a BUFFER's
storage is owned by a process-global table keyed by uop id, cleaned through a global
drop hook, and that table defers value destruction**. The same choice produces several
other hazards the PR cannot cover (two sources of truth for a tensor's storage, a
double-bind race, an unswept `TENSORS` table scanned on every realize, an unbounded
LRU pool).

Every framework studied converges on one rule: *whoever needs a buffer holds a refcounted
handle to it, and the last handle's drop is the free — synchronous, in the owning thread;
no global table owns memory.* Svod already states the matching semantic
(`realize.rs:164`: "Matches Tinygrad, where a BUFFER uop owns its `Buffer`") but
implements it indirectly because `UOp` is immutable and hash-consed.

The proposal makes the semantic literal: a BUFFER uop owns its storage through a
**set-once, hash-consing-invisible slot on the node** — the same kind of slot `UOp` already
carries nine times for lazy caches. That deletes the global table and the drop hook,
makes release synchronous, resolves the double-bind race with the existing
`ensure_allocated` rule, and turns every lookup (~200 ns papaya probe) into a field read.
A second phase makes `Allocator::free` cheap by construction (byte-budgeted pool; evict
on allocation, never on free), so dropping storage is safe wherever a node dies.

## 1. What PR #200 is, mechanically

`BUFFERS: PapayaMap<u64, Arc<Buffer>>` (`tensor_registry.rs:100`) holds a strong
`Arc<Buffer>` per BUFFER uop id. `UOp::drop` fires an install-once global hook
(`hash_consing.rs:353-382`) that calls `map.remove`. In papaya 0.2.5 / seize 0.5.1:

- `remove` tombstones the slot and hands the `Box<Entry>` to `defer_retire` → the
  removing thread's local batch (`papaya-0.2.5/src/raw/mod.rs:770-771, 953-987`;
  `seize-0.5.1/src/raw/collector.rs:163-210`).
- The batch is reclaimed only when `len >= batch_size` (`collector.rs:205`) where
  `batch_size = max(32, cpus)` rounded to a power of two (`collector.rs:31, 49`), and
  only if every thread pinned at retirement has unpinned (`collector.rs:283-289,
  309-377`).
- `LocalBatch` has no `Drop`; a thread's partial batch is stranded at exit
  (`collector.rs:570-610`). The only unconditional reclaim is `Collector::drop →
  reclaim_all`, which never runs for a `static`.
- Nothing returns ownership on remove: `remove` returns `Option<&V>`
  (`papaya-0.2.5/src/map.rs:846-856`); `Operation::Remove` returns references too.

So the hook fires, the key disappears, `buffer_count()` drops, and the `Arc<Buffer>` —
and with it the device allocation — stays alive indefinitely. The PR's `BufferSlot(Mutex<
Option<Arc<Buffer>>>)` + `take()` forces the drop. Correct, and it must keep a replaced
slot full because in-place assign re-registers a live id (`realize.rs:144-149, 355`).

## 2. Root cause: four decisions, only the last one patched

1. **Semantic (keep):** a node's realized storage outlives any single `Tensor`. This is
   required for correctness: `let x = Tensor::empty(..); y = (&x * 2).assign(); z = &x +
   1; drop(x); drop(y); z.realize()` must read what was stored. If storage died with
   `x`'s entry, `z` would bind a fresh zeroed storage and silently compute from zeros.
   This is tinygrad's model (`tinygrad/uop/ops.py:806-816, 955-956`: the `Buffer` lives
   in the BUFFER uop's `ParamArg`).
2. **Representation (the real culprit):** `UOp` is immutable and `arg` participates in
   structural equality (`hash_consing.rs:170-172`), so storage went into a global side
   table instead of a non-structural slot on the node — even though `UOp` already has
   `shape_cache`, `device_spec_cache`, `metadata`, … as interior-mutable fields that
   hash consing ignores (`ir/src/uop/core.rs:122-210`).
3. **Cleanup trigger:** a side table needs a trigger → the global `fn(u64)` hook with a
   "must not block" contract (`hash_consing.rs:350-352`) that the free path violates
   (§3.7).
4. **Reclamation:** the table defers value destruction (§1). PR #200 patches this layer.

Patching (4) leaves (2) and (3) in place, so the class survives.

## 3. What the audit found beyond PR #200

Severity: **C** confirmed from source, **L** likely, **S** speculative.

| # | Hazard | Evidence | Sev | PR #200 covers |
|---|---|---|---|---|
| 1 | `BUFFERS` value drop deferred indefinitely (the PR) | `tensor_registry.rs:115` | C | yes |
| 2 | Two sources of truth: `TensorEntry.buffer` (`OnceLock`, read first) vs the node's storage; `ensure_buffer` silently no-ops on a set slot; `prepare_with` lacks the realized guard `prepare_batch_with` has, so re-preparing a realized tensor rewrites its graph while the entry keeps the old storage | `data.rs:212-218`, `lib.rs:271-276`, `realize.rs:426-432` vs `:580`, `tensor_registry.rs:81-83` | L | no |
| 3 | Caches do **not** pin BUFFER uops: Global BUFFERs are rewritten to PARAMs before caching and rebound per invocation | `realize.rs:835-853, 938-986` | — (invariant the design relies on) | — |
| 4 | `gc_dead_refs` has no production caller; `TENSORS` grows by one entry per `Tensor` ever created and `apply_map_to_tensors_inner` scans all of them per realize | `tensor_registry.rs:262-269, 339-356` | C | no |
| 5 | LRU pool: 32 per exact `(size, BufferSpec)` key, unbounded keys, drained only on backend OOM (unreachable on CPU: `_alloc` aborts); arenas of arbitrary sizes pooled with their prototype's spec | `allocator.rs:490-505, 646-651, 655-680`, `memory_planner/mod.rs:662-671` | C | no |
| 6 | Install-once global hook, no context; all tests in a process share the registries, which is why cleanup tests are `#[ignore]`d | `hash_consing.rs:357-359`, `test/unit/realize_internal.rs:697, 745` | C | no |
| 7 | Free can block for seconds: `nolru`/overflow reach backend `_free` = full device drain (`amd/allocator.rs:236`, "potentially multi-second waits" `amd/device.rs:480-481`). The hook runs inside `UOp::drop`, which runs under `entry.uop.write()` in `apply_map_to_tensors_inner` and `set_uop`; the PR's synchronous `drop(buffer)` therefore drains **under a write lock** | `tensor_registry.rs:383-397`, `lib.rs:972-974` | C | no — it introduces the blocking |
| 8 | `bind_graph_buffers` TOCTOU: `get_buffer_arc(id).is_some()` → allocate → `register_buffer_by_uop_id` (plain insert, no identity check). Two threads preparing graphs that share an unbound placeholder each allocate; the second insert wins while plan A writes allocation #1 | `realize.rs:165-182` | L | no |
| 9 | `register_buffer`'s "identity bug" check compares handle ids, so a re-realized alias (fresh view id, same `storage_id`) is misreported | `tensor_registry.rs:229` | C | no |
| 10 | Plain `Buffer` clones pin storage pervasively (plans, schedules, arena views) — correct while the plan lives, and the reason storage must stay refcounted | `execution_plan.rs:454`, `schedule.rs:707, 763` | — (constraint) | — |
| 11 | Existing cleanup tests assert `buffer_count()`, which drops on `remove` even when the value is never reclaimed — they cannot detect the leak | `test/unit/realize_internal.rs:724-735` | C | no |
| 12 | Weights: one `nolru` storage under N ids (one per model instance); released only when all N are removed **and** reclaimed | `data.rs:134-138`, `weight_cache.rs:79-89` | C | partially |

Also noted: `Debug for Tensor` performs a registry probe (`lib.rs:200`); the registry docs
reference a nonexistent `collect_input_buffers()`; `SCHEDULE_CACHE`,
`MOVEMENT_CACHE`, `RESHAPE_CACHE` and `CachedKernel.global_size` grow without bound (host
memory, out of scope here).

## 4. How other frameworks do it

**JAX / XLA.** `jax.Array` → `ArrayRef` → `shared_ptr<PjRtBuffer>` → `unique_ptr<
AbstractTrackedDeviceBuffer>` → `RCReference<PjRtRawBuffer>` → `allocator->Deallocate`.
One owner at each level; the only registry (`PyClient::arrays_`) stores **non-owning**
pointers for diagnostics. `Delete` *"may briefly block if another thread is in the
process of enqueuing… but it will never block for a stream operation to complete"*
(`pjrt_client.h:1283-1292`). Async safety comes from definition/usage **events** and from
in-flight ops holding their own ref (`usage_event.AndThen([raw_buffer]{})`), never from
delayed frees. Caches key on `CallSignature` (dtype/dims/sharding/layout) — types, never
buffers. A buffer freed by Python's cycle GC is treated as a user *bug*
(`jax_garbage_collect_array_guard`). The allocator is a BFC over preallocated regions
with immediate coalescing; "return memory to the driver" is a mode, not the default.

**PyTorch.** `TensorImpl` → `StorageImpl` → one move-only `DataPtr` whose deleter is
`raw_delete → free(block)`. Release is refcount-driven and CPU-synchronous; the *pooling*
happens inside `free`. Reuse, not free, is gated: same-stream reuse is free (stream
order), cross-stream reuse is gated by `record_stream` events polled at the next `malloc`.
OOM ladder: free list → GC → release oversize → release all (with sync) → retry → error
with `allocated` vs `reserved` stats. Size classes (512 B, 2 MiB, 20 MiB) bound key
cardinality; best-fit ordered set `(stream, size, ptr)`; bounded split + coalesce.

**tinygrad (the model Svod follows).** `Buffer` lives in the BUFFER uop's `arg`;
`Buffer.__del__ → deallocate → allocator.free` is immediate via refcounting; `ucache`
and `all_tensors` are weakref-only. Its `Allocator.cache` keyed by `(nbytes, BufferSpec)`
is what Svod's `LruAllocator` ports — including its weaknesses: unbounded per key,
exact-size keys, every real `_free` is a full `dev.synchronize()`. Its own code warns
"the trace must not retain the device Buffer… the real one would pin memory"
(`uop/ops.py:518`).

**MLX.** `free` never synchronizes: it recycles to a size-keyed cache under a byte
budget (`max_pool_size_`), trimming at the next `malloc`. In-flight safety: the command
buffer's completion handler captures the `shared_ptr`s of every buffer it reads. Donation
is a refcount check (`use_count == 1`). Known pitfall: the default cache budget is
≈ all RAM, so frees are invisible to the OS (mlx-lm #1757).

**ONNX Runtime.** `unique_ptr` with an allocator-capturing deleter; BFC arena with
same-stream coalescing; a static `MemPattern` planner that records one run and then
allocates one block per device, making intermediates non-owning views — with a per-value
exact-size fallback to the allocator rather than corruption.

### Principles that transfer

1. **One owner; the last handle's drop is the free, in the owning thread.** Any design
   whose actual `drop` waits on a batched reclamation that may never run is a leak by
   construction.
2. **Registries, if any, are non-owning.** Caches key on types, never on buffers.
3. **Async safety via events / scoped holds, not delayed frees.** An in-flight op holds
   its own `Arc` and chains on the producer's event.
4. **Free is cheap by construction: push to a pool now; gate *reuse*, not *free*.**
   Driver release happens only at explicit or allocation-time pressure points.
5. **Byte-budgeted pool with size classes and LRU-tail eviction**; pressure handling lives
   on the allocation path only.
6. **Identity by storage, not by id-table.** Compare `storage_id`, not handle ids.
7. **Report `allocated` vs `reserved`** so a leak is observable.

## 5. What the Rust ecosystem provides — and what it cannot

Verified from local crate sources unless noted.

- **Deferred-reclamation maps are the wrong owner for resource-holding values.** papaya/
  seize never drop on remove (§1); crossbeam-epoch is worse (a single pinned thread
  blocks all reclamation) though it at least flushes at thread exit and offers
  `epoch::unprotected()` for immediate `defer`. `dashmap 6.2.1` (`_remove` moves
  `(k, v)` out owned, `src/lib.rs:959-976`) and `scc 3.9.3` (`remove_sync → Option<(K,V)>`)
  drop synchronously. They fix the *symptom* for a table; they do not remove the table.
- **Hand-rolled slot patterns** for "take the `Arc` out and drop it now":
  `parking_lot::Mutex<Option<Arc<T>>>` + `take()` (PR #200's shape; drop outside the
  lock) or `arc_swap::ArcSwapOption::swap(None)` (wait-free, but `Guard`s must be
  short-lived). Both are fine interim tools.
- **Arena crates** (`slotmap`, `slab`, `thunderdome`, `generational-arena`) return the
  value on `remove`, but are single-threaded: an `Arc<RwLock<SlotMap>>` costs a lock per
  lookup and still needs a removal trigger. **Ghost-cell / `qcell` brands are
  `!Sync`** — not applicable to a graph shared across rayon threads.
- **GPU RAII in Rust**: `cudarc 0.19` `CudaSlice<T>: Drop` → `cuMemFreeAsync` on the
  owning stream; `vulkano::DeviceMemory` frees on drop; `gpu-allocator`/`gpu-alloc`/
  `vk-mem` are explicit-free suballocators (TLSF/buddy) — useful as a *base* allocator
  under a Svod pool, not as a lifetime mechanism.
- **Stream-ordered pools**: `cuMemAllocAsync`/`cuMemFreeAsync` + a tuned
  `CU_MEMPOOL_ATTR_RELEASE_THRESHOLD` (default 0!) make the driver pool *the* LRU; the
  host pool and the `wait_storage` fence become unnecessary for same-stream reuse, and
  still required for host-side access and cross-stream users. HIP mirrors the API.
- **Leak tooling cannot see this class.** Miri and valgrind ignore memory reachable from
  a `static`; dhat/heaptrack see the host heap, never VRAM. The only oracle is a
  **counting allocator decorator** plus `Weak::strong_count() == 0` immediately after
  `drop(tensor)` with no flush in between. `loom`/`shuttle` are unnecessary while the
  slot is `std::sync::OnceLock`.

## 6. Proposed rework

Sequenced and specified as reviewable steps in `buffer_management_plan.md` (phase 1 →
steps 1–3, phase 2 → step 4, phase 3 → step 5); this section is the design rationale.

### Phase 1 — node-owned storage (removes the class)

**IR.** Add one non-structural, set-once slot to `UOp`:

```rust
pub struct UOp {
    // ... existing fields; hash consing keeps comparing only dtype, tag, origin, op
    storage: OnceLock<Arc<dyn Any + Send + Sync>>,   // +24 B on a 544 B node; type-erased
                                                      // because svod-ir cannot name svod_device::Buffer
}

impl UOp {
    /// Bind storage to this BUFFER node. Set-once: a later binder gets its own
    /// value back (`Err`) — the `BufferData::ensure_allocated` race rule.
    pub fn bind_storage<T: Any + Send + Sync>(&self, storage: Arc<T>) -> Result<(), Arc<T>>;
    pub fn storage<T: Any + Send + Sync>(&self) -> Option<Arc<T>>;
    pub fn has_storage(&self) -> bool;
}
```

Delete `UOP_DROP_HOOK`, `set_uop_drop_hook`, and the hook branch in `UOp::drop`. The
slot is a field, so the last `Arc<UOp>` releases the `Arc<Buffer>` synchronously when
`drop()` returns, wherever the node dies. Hash consing already guarantees a node created
while a dying one is mid-teardown never aliases it (`InternKey::eq`: a dead entry equals
nothing but itself), so a fresh node can never inherit a dying node's slot.

**Tensor.** Delete `BUFFERS`. `tensor_registry` becomes thin helpers over the node:

```rust
fn storage_of(uop: &Arc<UOp>) -> Option<Arc<Buffer>> { uop.storage::<Buffer>() }
// bind: `node.bind_storage(arc)`; `Err(existing)` with the same `storage_id()` is the
// legal in-place-assign re-bind, a different `storage_id()` is the identity bug.
```

Every one of the 8 lookup sites already holds the `Arc<UOp>` and only degrades it to
`.id` to probe the table (`lib.rs:200, 273`, `data.rs:217`, `realize.rs:106, 147, 170,
1051, 1879`); each becomes a field read. The 8 registration sites (`data.rs:95, 115, 138`,
`realize.rs:179, 355, 453, 549, 628`) become `bind_storage`.
`bind_graph_buffers` fixes hazard 8 for free: the loser of the race gets `Err` and frees
the allocation it just made. The plan-side `uop id → Buffer` maps (`InputBuffers`,
`ast_to_buffer`, JIT `*_ast_id`) are plan-scoped ownership and do not change.

**1b — one source of truth.** `Tensor::buffer()` derives from `self.uop().base()`.
Delete `TensorEntry.buffer`, `set_buffer`, `ensure_buffer`. Hazard 2 disappears; the
identity check moves into `bind_storage` and compares `storage_id` (hazard 9).

**Drop outside the uop write lock.** In `set_uop` (`lib.rs:972-974`) and
`apply_map_to_tensors_inner` (`tensor_registry.rs:383-397`), `mem::replace` the old
`Arc<UOp>` under the lock and drop it after releasing. Two lines; it is what makes
"release synchronously wherever the node dies" safe with respect to hazard 7 even before
Phase 2 lands.

What this does *not* change: storage still outlives any single tensor (decision 1), the
`Arc<BufferData>` refcount still protects every plain `Buffer` clone (hazard 10), and
caches still hold no BUFFER uops (hazard 3's invariant — now load-bearing, so add a test
that no `Arc<UOp>` in `SCHEDULE_CACHE`/`OPT_CACHE`/`KERNELS` is a bound `Op::Buffer`).

### Phase 2 — `free` never blocks (removes hazard 7 and 5)

Contract for `Allocator`, modelled on PyTorch/MLX/tinygrad:

- `free` = O(1) push into a **size-classed** pool under a **byte budget**; records the
  storage's completion token (today's `wait_storage` fence on pop stays for host and
  cross-stream access). No sync, no ioctl, no drain.
- Eviction runs **only on the allocation path**: OOM ladder — trim the LRU tail → release
  oversize entries → full `empty_cache` (sync + backend `_free`) → retry → error with
  `allocated_bytes` vs `reserved_bytes`. Also expose `empty_cache`/`stats` publicly.
- Size classes (round requests; best-fit within a class, or PyTorch's `(stream, size,
  ptr)` ordered set with bounded split) replace exact `(size, BufferSpec)` keys.
- `nolru` retires for weights (the budget makes it unnecessary); keep a `pinned` flag
  only for device infrastructure that must bypass the pool, and route its real free
  through the same eviction path rather than `Drop`.
- Optional per backend: CUDA/HIP stream-ordered pools as the base allocator.

### Phase 3 — hygiene in the same class

- `TENSORS`: count-triggered `retain(|_, w| w.strong_count() > 0)` (papaya `retain`
  exists) so `apply_map_to_tensors_inner` is O(live), not O(ever); or drop `TENSORS` for
  a weak list.
- `prepare_with`: apply the `has_buffer_identity` guard `prepare_batch_with` has.
- Remove `gc_dead_refs`/`gc_unused_tensors`, `remove_buffer`, `buffer_count`,
  `live_uop_ids` if still callerless; fix the stale `collect_input_buffers` docs;
  un-`#[ignore]` the cleanup tests once they assert on storage, not map length.

## 7. Testing

- **Counting allocator decorator** (`cfg(test)`/`testing` feature): `live_bytes`,
  `allocs`, `frees`, `pool_bytes`. Assert `live_bytes == 0` after dropping a model on
  CPU and (ignoring the budgeted pool) `allocated_bytes == 0` on CUDA/AMD.
- **Leak oracle**: PR #200's `dropping_a_weight_tensor_releases_its_storage`, generalized
  to intermediates, arenas and shared placeholders; `Weak::upgrade().is_none()` right
  after `drop`, inside `thread::scope`, no flush.
- **Double-bind race** (`proptest`): N threads realize graphs sharing one unbound
  `Tensor::empty`; assert `allocs == 1` and every plan resolves the same `storage_id`.
- **Re-bind semantics**: same `storage_id` → no-op; different → `Err` (identity bug).
- **No-pinning invariant**: after a realized tensor is dropped, no cache holds an
  `Op::Buffer` uop with `has_storage()`.
- Miri for the CPU path's UB (not leaks); `loom` only if a hand-rolled lock-free slot is
  ever introduced (it is not: `OnceLock` is `std`).

## 8. Risks and open questions

- **`UOp` grows by 24 B** (measured: `size_of::<UOp>()` = 544 B today; std's `OnceLock<T>`
  is a `Once` state word plus `Option<T>`, so the fat `Arc<dyn Any>` slot is 24 B, +4.4 %).
  The node already carries nine `OnceLock` cache slots plus `metadata`. If that matters, folding them into one
  `OnceLock<Box<Caches>>` sidecar would shrink every node by far more than the slot
  costs — a separate, independent change.
- **Type erasure** costs a type-id compare per lookup (`Arc::downcast`), still far below
  a map probe. A `svod-ir` trait for "node resource" would be tidier than bare `Any`.
- **Ordering inside `TEARDOWN`**: a BUFFER child's slot drops during the iterative drain,
  on the dropping thread; `BufferData::drop` never touches `UOp`s, so no reentrancy.
- **Phase ordering**: Phase 1 makes release synchronous, which turns the deferred
  (leaky) free into an immediate one — correct, but with today's `nolru` path it can
  drain under a lock. Land "drop outside the write lock" with Phase 1 and Phase 2 soon
  after; or keep `nolru` only for device infra in the interim.

## 9. Decision on PR #200

Not adopted. Its diagnosis is right and its two tests are the regression oracle (folded
into step 2 of `buffer_management_plan.md`), but its mechanism is a patch on layer (4)
that keeps the global table, the global hook, and hazards 2, 5, 6, 8, 9, and adds the
blocking-under-lock of hazard 7. The action plan replaces the mechanism instead.

## Sources

- PR #200 (mexus), `gh pr view 200`; seize 0.5.1 `src/raw/collector.rs`,
  `src/collector.rs`; papaya 0.2.5 `src/raw/mod.rs`, `src/map.rs`; crossbeam-epoch
  0.9.21 `src/guard.rs`; dashmap 6.2.1 `src/lib.rs` — all in `~/.cargo/registry`.
- tinygrad @ `2daecaf4e`: `tinygrad/device.py:111-201, 249-298`,
  `tinygrad/uop/ops.py:806-816, 933-956, 518`, `runtime/support/memory.py`,
  `schedule/memory.py`, `engine/jit.py:156-164`.
- JAX/XLA `main`: `xla/pjrt/pjrt_client.h:1120-1440`,
  `xla/pjrt/abstract_tracked_device_buffer.{h,cc}`, `xla/pjrt/common_pjrt_client.cc`,
  `xla/pjrt/se/se_raw_buffer.h:132`, `xla/tsl/framework/bfc_allocator.{h,cc}`,
  `xla/pjrt/gpu/allocator_config.h`; `jaxlib/py_array.cc`, `jaxlib/pjit.cc`.
- PyTorch `v2.8.0`: `c10/cuda/CUDACachingAllocator.{h,cpp}`, `c10/core/StorageImpl.h`,
  `c10/core/Allocator.h`, `docs/source/notes/cuda.rst`.
- MLX `main`: `mlx/allocator.h`, `mlx/backend/common/buffer_cache.h`,
  `mlx/backend/metal/allocator.cpp`, `mlx/backend/metal/eval.cpp`; mlx-lm #1757.
- ONNX Runtime 1.27.1 (Debian mirror): `core/framework/bfc_arena.{h,cc}`,
  `mem_pattern_planner.h`, `execution_frame.cc`, `allocator.h`.
- CUDA Driver API §6.39 (stream-ordered allocator); HIP stream-ordered allocation docs;
  cudarc 0.19 `src/driver/safe/core.rs:855-875`.
