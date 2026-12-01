# Buffer management: action plan

Companion to `buffer_management_design.md` (evidence and rationale). Decision: PR #200's
mechanism is not adopted; its two tests become the regression oracle in step 2. Each step
is one reviewable change that leaves the tree green. Line numbers against `gigaam-v4` @
`a6697411`.

## The architecture, in six decisions

1. **The BUFFER node owns its storage.** `UOp` gets one non-structural, set-once slot
   (`storage: OnceLock<Arc<dyn Any + Send + Sync>>`, +24 B on a 544 B node). The last
   `Arc<UOp>` releases it synchronously, wherever the node dies. No global table, no drop
   hook, no deferred reclamation. Hash consing ignores it as it ignores `metadata`.
2. **A `Tensor` holds no storage; it is a graph reference.** `TensorEntry = { id, uop }`.
   Whatever wants device memory — a plan, a view — takes its own handle to the node's
   storage: `Tensor::buffer()` hands out a `Buffer`, `Tensor::array_view()` a
   `TensorView<T>` that owns an `Arc<Buffer>`, keeps the memory alive for its own
   lifetime and indexes as the ndarray view it can also build. Nothing is adopted, cached
   or anchored on the tensor, so nothing there can go stale or disagree; the identity rule
   lives on the node alone.
3. **The re-bind rule lives in the tensor layer**, not the IR: binding the same
   `storage_id` again is a no-op (in-place assign); a different `storage_id` is an
   identity error; the loser of a bind race frees the allocation it just made — the
   rule `BufferData::ensure_allocated` already follows (`buffer.rs:93-97`).
4. **Nothing is dropped under a uop lock.** `set_uop` and `apply_map_to_tensors_inner`
   replace under the lock and drop after it.
5. **`free` of pool-eligible storage never blocks.** The pool is a first-class,
   size-classed, byte-budgeted structure; reuse is gated by completion tokens on pop;
   eviction happens only on the allocation path (OOM ladder) or via explicit
   `empty_cache`. A `pinned` policy (not a cache-key flag) replaces `nolru` for device
   infrastructure. Weights are pooled like everything else.
6. **Globals own no resources.** `TENSORS` and `WEIGHTS` stay weak and get a bounded,
   count-triggered sweep; the `svod-ir → svod-tensor` callback (the drop hook) disappears.

---

## Step 0 — Oracles (no behaviour change)

**0.1 Counting hooks in `svod-device`.**
Add a `testing = []` feature (the `svod-schedule` pattern, `schedule/Cargo.toml:36`).
Under it, `svod_device::testing` exposes `stats() -> AllocatorStats { allocs, frees,
live_bytes }` fed by global atomics incremented where backend `_alloc`/`_free` are
actually invoked (today inside `LruAllocator`, later the pool). Count *backend* events,
not pool traffic: the question is "did device memory come back".
- Files: `device/Cargo.toml`, `device/src/lib.rs`, `device/src/allocator.rs`,
  `device/src/testing.rs` (new). `tensor/Cargo.toml` dev-deps: `svod-device` with
  `features = ["testing"]`.
- Tests: `device/src/test/unit/registry.rs` — alloc/free through `registry::cpu()` moves
  the counters by the buffer's size; `pinned` (`nolru` today) frees immediately.

**0.2 Baseline measurements** (record in the PR description of step 1):
`size_of::<UOp>()` (544 B), `cargo bench -p svod-tensor --bench optimization` and
`conformer_ffn` on this machine, and an XLM-RoBERTa-style load (f32 → f16 cast, drop
model) noting `live_bytes` after the drop — PR #200's reproducer.

## Step 1 — IR: the storage slot

**1.1 Field + API on `UOp`** (`ir/src/uop/core.rs`):
```rust
#[debug(skip)]
storage: OnceLock<Arc<dyn Any + Send + Sync>>,

/// Bind storage to this BUFFER node. Set-once: a later binder gets its own
/// value back. Not part of hash consing; released synchronously with the node.
pub fn bind_storage<T: Any + Send + Sync>(&self, storage: Arc<T>) -> Result<(), Arc<T>>;
// debug_asserts a *runtime* buffer: Op::Buffer, Global, device.is_some(),
// and a slot below the schedule-local range (`slot >> (usize::BITS - 1) == 0`,
// transforms.rs:908) — only `new_buffer`-minted nodes may own storage.
pub fn storage<T: Any + Send + Sync>(&self) -> Option<Arc<T>>;
pub fn has_storage(&self) -> bool;
```
`UOp::fresh` (`core.rs:1546`) initialises it. `same_structure` and the `Probe`/`InternKey`
equality (`hash_consing.rs:158-195`) are untouched by construction: they compare named
fields, so hash consing is blind to the slot exactly as it is to `metadata`.

**1.2 Tests** (`ir/src/test/unit/memory.rs`):
- set-once: second bind returns the caller's `Arc`; `storage()` still returns the first;
  dropping the returned loser `Arc` drops that value (a `Weak` inside it fails to upgrade).
- hash consing is blind to the slot: two `Op::Buffer` built with the same `slot` intern to
  one node; binding one is visible through the other; `content_hash` is identical before
  and after a bind; `with_metadata_raw` copy has no storage; a non-buffer node's bind
  panics in debug, and so does a schedule-local buffer (top-bit slot, `transforms.rs:908`)
  or a LOCAL/REG buffer — the two populations that must never own storage.
- a rebuild that preserves `arg` (`core.rs:1233`, `hardware.rs:324`) returns the same
  `Arc` for a runtime buffer (its shape child is always a strong `Const`), so the slot
  survives commit/canonicalize passes.
- release: bind a value holding a `Drop` counter; drop the last `Arc<UOp>`; counter is 1
  synchronously, including when the node dies as a child of a deep chain (the `TEARDOWN`
  drain, `hash_consing.rs:361-419`).

**Verify:** `cargo test -p svod-ir`; `cargo clippy -p svod-ir --all-targets -D warnings`.

## Step 2 — Tensor: migrate to the slot; delete `BUFFERS` and the hook

Write 2.3's leak tests first and confirm they are red on the old registry, then migrate.

**2.1 `tensor/src/tensor_registry.rs`** — remove `BUFFERS`, `buffers()`, `get_buffer`,
`get_buffer_arc`, `remove_buffer`, `buffer_count`, `register_buffer`,
`register_buffer_by_uop_id`, and the `BUFFERS` insert in `register_tensor_with_buffer`
(`:162-175`). Add:
```rust
pub(crate) fn storage_of(uop: &Arc<UOp>) -> Option<Arc<Buffer>>;      // uop.storage::<Buffer>()
pub(crate) fn bind_storage(uop: &Arc<UOp>, storage: Arc<Buffer>) -> Result<()>; // decision 3
```
`register_tensor_with_buffer(uop, buffer, _id)` loses its third parameter and binds.
Rewrite the module docs (they describe a table that no longer exists).

**2.2 Sixteen call sites**, mechanical: lookups `get_buffer_arc(x.id)` →
`storage_of(&x)` at `lib.rs:200, 273`, `data.rs:217`, `realize.rs:106, 147, 170, 1051,
1879`; registrations → `bind_storage(&node, arc)` at `data.rs:95, 115, 138`,
`realize.rs:179, 355, 453, 549, 628`. `bind_graph_buffers` (`realize.rs:165-182`) keeps
its check-then-allocate shape; the race loser now gets `Err` from `bind_storage` and its
allocation is freed when the returned `Arc` drops — no separate fix needed.

**2.3 IR cleanup** (`ir/src/uop/hash_consing.rs`, `uop/mod.rs:41`): delete
`UOP_DROP_HOOK`, `set_uop_drop_hook`, the hook branch in `UOp::drop` (`:378-382`) and the
re-export. Fix the module's "Memory lifecycle" paragraph.

**2.4 Tests** (`tensor/src/test/unit/buffer_lifetime.rs`, new; `test_case` for the
variants): after `drop(tensor)` inside `thread::scope`, with no flush or sweep,
- a `from_shared_weight` weight's `Weak` does not upgrade (PR #200's test);
- the same for `from_slice` input, realized intermediate, `Tensor::empty` placeholder
  after an in-place assign, and an arena-planned output — `testing::stats().live_bytes`
  back to baseline;
- re-bind: same `storage_id` is a no-op; different `storage_id` is an error;
- double-bind race (`proptest` over thread counts): N threads realize graphs sharing one
  unbound `Tensor::empty`; exactly one backend alloc; every plan resolves one
  `storage_id`;
- no cache pins storage: after dropping a realized tensor, no `Arc<UOp>` reachable from
  `SCHEDULE_CACHE`/`OPT_CACHE`/`KERNELS` is a bound `Op::Buffer`.
Update `test/unit/tensor_registry.rs` (it calls the removed API) and convert
`realize_internal.rs:697, 745` from `buffer_count()` to liveness assertions, then remove
their `#[ignore = "Flaky under parallel global registry activity…"]` — the global state
that made them flaky is gone.

**Verify:** `cargo test -p svod-ir -p svod-tensor --release --lib` (release: ~3.2k tests,
debug is slow), `cargo clippy --all-targets -D warnings`, `cargo fmt --check`; rerun 0.2's
load reproducer: `live_bytes` returns to baseline after the drop.

## Step 3 — The tensor is a graph reference; nothing dropped under a lock

**3.1** `TensorEntry` keeps only `id` and `uop`. `TensorEntry.buffer`/`set_buffer`,
`ensure_buffer`, `register_tensor_with_buffer` and `register_buffer` are gone: the
constructors bind the node and register the tensor, the realize paths call
`rebind_storage(&node, storage)`, `Tensor::buffer()` reads the node and `Tensor::storage()`
returns an owned `Arc<Buffer>`. `wire_output_tensor` keeps the `has_buffer_identity` guard
`realize_with` always had: a plan built for a realized tensor may copy it, never rebind it.

**3.2** `array_view<T>(&self) -> Result<TensorView<T>>`. The one zero-copy accessor no
longer lends a borrow of `&self`: every path to the node's storage clones an `Arc` out of
`RwLock<Arc<UOp>>`, and a `set_uop` on another thread can release the node's reference
while such a borrow is live — the old `OnceLock<Arc<Buffer>>` on the entry existed to pin
it. `TensorView<T>` owns the `Arc<Buffer>` instead: `view()` builds the ndarray
(re-checking host writes and device completion), `Index<I: NdIndex<IxDyn>>` indexes through
`index_checked` on the storage's own slice, plus `shape()`/`as_slice()`/`buffer()`; it is
`Clone`, `Send` and `Sync`. The ~75 call sites are unchanged except where they needed an
ndarray (`iter`, equality with an owned array). A `Deref` to the ndarray is not available
soundly without a lifetime parameter on the view — checked against yoke 0.8.4 (`get<'a>(&'a
self) -> &'a Output<'a>`) and `self_cell`; hence `Index` and `view()`.

**3.3** `set_uop` (`lib.rs`) and `apply_map_to_tensors_inner` (`tensor_registry.rs`) drop
the graphs they replace after the write lock, never under it: a replaced graph may hold a
BUFFER node's last reference, and a backend free can wait on the device.

**3.4 Tests** (`test/unit/buffer_lifetime.rs`, `realize_internal.rs`): a view outlives
its tensor and is the last handle to let the storage go; a view survives a graph rewrite
that releases the node's reference; `TensorView<T>: Send + Sync`; replacing a graph
releases the old graph's storage *outside* the write lock — a `Drop` probe in a node's
`metadata` (it drops in the same field sequence as `storage`) holding a `Weak` to the
entry and asserting `uop.try_write()` succeeds, which fails on the old `set_uop` ("a graph
died under the entry's write lock": hazard 7 confirmed empirically; `Allocator` cannot be
implemented from the `tensor` crate, `_alloc` returns the unexported `RawBuffer`, hence
the metadata probe); wiring a plan into a realized tensor leaves its graph and storage
alone.

**Verify:** as step 2.

## Step 4 — Allocator: best-fit pool under a byte budget; `free` never blocks

**4.1 `nolru` leaves `BufferSpec`** — a policy never belonged in the reuse key — and
`Buffer`/`BufferData` carry no flag: the three AMD infrastructure sites (code object,
queue rings, SQTT window) hold a bare `AmdAllocator` and free through the device, so
`nolru` was already inert there; it only ever meant "do not hand me a recycled block".
That intent is now explicit: `Allocator::alloc_direct` / `free_direct`, straight to the
backend through every decorator, outside the pool and its accounting. Weights pool like
everything else (`weight_cache.rs`).

**4.2 `LruAllocator` becomes `BufferPool`** (`device/src/allocator.rs`; still the
registry's wrapper, so `Arc<dyn Allocator>` is unchanged):
- a request takes the **smallest free block of its spec that fits, never one more than
  twice its size** — PyTorch's block-pool rule: distinct sizes do not strand, a large
  block is not spent on a small one, and nothing is rounded, so a block always holds
  exactly what the backend allocated. (Size classes were the first attempt and were
  wrong: classing blocks by actual size let a 1100-byte block serve a 2000-byte request
  — heap corruption, caught by the suite as `corrupted size vs. prev_size`; rounding
  every allocation up to a power of two would cost up to 2× memory on large tensors.)
- `free` only pushes. Reuse is gated on hand-out as before: the popped block's recorded
  producers are waited for, and it is re-zeroed when `zero` was asked.
- **Byte budget** (`SVOD_POOL_BUDGET_MB`, default 1 GiB, 0 keeps nothing) with
  **hysteresis**: past the budget, the next allocation releases the least recently freed
  blocks until the pool is back under half of it, so a workload at the budget does not
  pay a backend release per allocation. `free` never evicts: a backend release can wait
  on the device. The allocation takes its block from the pool *first* and trims after,
  so a block the request fits is never released in front of it (on AMD a release is a
  full device drain). `empty_cache` drains the maps outright.
- **Ladder** when the backend is out of memory (`Error::is_out_of_memory`): release the
  older half and retry, then everything and retry, then the backend's error. Any other
  backend error is returned as is — releasing the pool for a poisoned context would send
  every block through a failing free and quarantine the lot.
- `Allocator::stats() -> AllocatorStats { allocated_bytes, pooled_bytes, pool_entries }`
  and `Allocator::empty_cache()` are public — the observation points a leak or a
  retention shows up in.

**4.3 Deferred, deliberately:** skipping an entry whose producers are still in flight
(instead of waiting on it at hand-out) needs a non-blocking `storage_retired` probe on
both GPU backends' scoped-sync paths, which cannot be verified without a GPU; the
existing wait-at-hand-out stays. Also noted: a CPU `Buffer::new` (no `zero_init`) used to
come back zeroed by accident of fresh pages and may now recycle stale bytes — which is
the documented contract and what the GPU backends always did.

**4.4 Tests** (`device/src/test/unit/pool.rs`, a counting backend that records what
reaches it and can refuse allocations): best-fit reuse across sizes; the 2× cap (unit
and `proptest` over the fit rule); specs never share; `free` never reaches the backend;
the trim's hysteresis and its steady state; the ladder's half-then-everything order;
direct allocations bypass pool and accounting; stats. The weight-cache test that asserted
the `nolru` exemption asserts what survives instead: a reload uploads every byte.

**Verify:** `cargo test -p svod-device`; `SVOD_DEVICE=… cargo test -p svod-tk --release
--lib` (host variant where no GPU is attached); the model suite.

## Step 5 — Globals own no resources

**5.1** `TENSORS` sweep, driven by creation (the one thing that grows the map, so a
workload that only ever prepares is swept too): `register_tensor` counts creations and,
at a stored threshold, `retain`s the entries whose `Weak` still upgrades, then sets the
threshold to `created + max(64, 2 × live)`. Test: ten thousand dropped tensors do not
survive the sweep.

**5.2** Delete callerless API after a workspace grep: `gc_dead_refs`,
`gc_unused_tensors`, `live_uop_ids` (`hash_consing.rs:227`), any remaining
`remove_buffer`/`buffer_count` test helpers. Decide `prepare_with` on a realized tensor
(`realize.rs:426-432` vs the `:580` filter): return a plan over the existing storage
rather than re-materialising it, or document why re-materialising is intended.

**5.3** Docs: `tensor_registry.rs` module header; `CLAUDE.md` needs nothing.

**Verify:** as step 2.

## Step 6 — Close out

- `cargo fmt --check`; `cargo clippy --workspace --all-targets -D warnings`;
  `cargo test --workspace` (tensor and tk in release); tk3 suite per CLAUDE.md.
- Re-measure 0.2: `size_of::<UOp>()` (expected 568 B), both benches, the load
  reproducer. A regression beyond noise in schedule-build is a stop: the registry probe
  was ~200 ns and is now a field read, so the slot should be neutral-to-positive.
- Close PR #200 with a link to steps 2–4.

## Risks

- **Step 2 turns a deferred (leaky) release into an immediate one.** Correct, but with
  today's `nolru` path the release of a weight can drain the device inside `UOp::drop`.
  Step 3.2 keeps that out of the write lock; step 4 removes the drain from the free path.
  Land 2 and 3 together if the intermediate window matters.
- **Hash-consing blindness of the slot is load-bearing.** It is true by construction
  (`same_structure` names its fields) and tested in 1.2; anyone adding a field to
  `same_structure` breaks it loudly in that test.
- **Type erasure** costs a type-id compare per lookup and one `Arc<dyn Any>` fat pointer.
  A named `svod-ir` trait is tidier than bare `Any` if more node resources appear; not
  needed now.

## Out of scope (named so they are not mistaken for omissions)

`apply_map_to_tensors`' global scan beyond the sweep (a subscription model is its own
project); `SCHEDULE_CACHE`/`MOVEMENT_CACHE`/`RESHAPE_CACHE` eviction; stream-ordered
CUDA/HIP pools as the base allocator (becomes attractive once the pool is a clean
decorator); donation; folding `UOp`'s nine lazy caches into a sidecar (would shrink every
node by far more than the slot costs; independent).

## Review (two independent read-only reviews at `2a399f97`)

Both reviewers independently re-derived the soundness of the fit rule, the ledger, the
hash-consing blindness, drop-once and the bind race, and found no bug there. What they
did find, and what was done:

- **Bug** — `TensorView` validated with `Buffer::as_array` but indexed with
  `Buffer::as_slice`, which disagree in `device` (`cpu_access`, read-only mappings): a
  device-local CPU buffer built a view that panicked at its first index. One primitive
  now (`as_slice`, which takes a read-only mapping), `device/src/buffer.rs`.
- **Abort** — `UOp::drop`'s `TEARDOWN` flag was reset only on the normal path; a storage
  released under the slot can panic (a backend free runs there), and the stuck flag
  deferred every later teardown on the thread into the queue, whose drops at thread exit
  aborted the process. A reset-on-unwind guard; the test aborts on the old code.
- **Pool** — `trim` before `pop` could release the block the request was about to hit
  (a device drain each on AMD); the ladder drained the pool on *any* backend error;
  `empty_cache` paid `evict_while`'s scan per entry; `alloc_direct` pooled again under
  another decorator; a zero-size block pooled invisibly to the budget; `size * 2`
  overflowed; a bad `SVOD_POOL_BUDGET_MB` silently meant 1 GiB. All fixed (`969f7d7f`),
  with the tests the review specified: best-fit among several fitting blocks, eviction
  by time freed, `Drop` releasing everything, a recycled hand-out accounted, a recycled
  block zeroed to its last byte, an oversized block released first, the ladder with one
  entry, zero size and zero budget.
- **Sweep** — ran from a rewrite only, so a `prepare()`-only workload was never swept;
  creation-driven now (`d534e59d`).
- **Documented, not changed** — each `TensorView` index re-fences the storage (a wait
  per element on a GPU; loops take `view()` once); a CPU `Buffer::new` without
  `zero_init` may hand `Tensor::empty` a freed tensor's bytes (the contract, and what
  the GPU backends always did; `Tensor::empty` says so); the phase-4 drop-after-lock
  change is defensive today (the rewrite's snapshot also holds the old graphs) and has
  a pinning test rather than a discriminating one.
- **Corrected while writing the tests** — an identity `try_reshape` returns the same
  `Arc`; two chain tests had been leaning on that without knowing.
- **Not verifiable here** — `recycled`'s fence/zero paths on AMD/CUDA/Metal, the
  per-index wait cost on a real backend, and the ladder on a poisoned context.
