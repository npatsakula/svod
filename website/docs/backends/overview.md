---
sidebar_label: Overview
---

# Backends

Svod separates core compilation and execution from hardware drivers through a
pluggable backend architecture. All five shipped backends live in independent
crates under `backends/`:

| Device | Crate | Hardware | Execution model | Compile path | Graph replay / batching | Status |
|---|---|---|---|---|---|---|
| [`CPU`](./cpu.md) | `svod-cpu` | x86_64, aarch64, riscv64, loongarch64, ppc64le | Kernel (`KernelBackend`) | LLVM IR via in-process `libLLVM` (else `clang -x ir`) or C via `clang -c`; [in-memory ELF loader](./jit-loader.md) | none (synchronous calls) | production |
| [`AMD:N`](./amd/overview.md) | `svod-amd` | CDNA3, RDNA3, RDNA3.5, RDNA4 (Linux, KFD) | Kernel (`KernelBackend`) | AMDGPU LLVM IR (`LlvmTargetHooks`) → `clang --target=amdgcn-amd-amdhsa` → ELF code object | AQL command stream (PM4 opt-in) | production |
| [`CUDA:N`](./cuda/overview.md) | `svod-cuda` | NVIDIA, driver CUDA 12.0+ | Kernel (`KernelBackend`) | NVPTX LLVM IR (`LlvmTargetHooks`) → `clang` → PTX → `ptxas` or driver JIT | CUDA graphs | production |
| [`METAL:N`](./metal.md) | `svod-metal` | Apple GPUs | Kernel (`KernelBackend`) | MSL (`CDialectHooks`) → `MTLCodeGenService` in-process → metallib | indirect command buffers | validated on Apple9 / macOS 26 |
| [`ANE:0`](./ane.md) | `svod-ane` | Apple Neural Engine (Apple Silicon macOS) | Graph offload (`GraphPlanner` + `GraphCompiler`, companion CPU fallback) | CoreML MIL `ios18` + `BLOBFILE` weights → Espresso `e5rt` (`mask = 0x4`) | `e5rt_execution_stream` batching (`GraphStreamExecutor`) | validated on Apple Silicon macOS |

Core crates (`svod-dtype`, `svod-ir`, `svod-schedule`, `svod-codegen`,
`svod-device`, `svod-runtime`) contain no vendor backend code. Compiling
`svod-tensor --no-default-features` is completely backend-free (its default
`cpu` feature links `svod-cpu`). Compiled kernel objects of every SIMT backend
share one on-disk object cache keyed by source and `CompilerIdentity`
([CPU page](./cpu.md)); `svod-ane` caches compiled E5 bundles under its own
content-addressed directory.

---

## Open `DeviceId` / `DeviceSpec` and selecting a device

Device identity (`crates/dtype/src/device_id.rs`) is an open, interned `DeviceId`
(aliased as `DeviceSpec`) rather than a closed enum, so out-of-tree backends
introduce new device families without editing `svod-dtype`:

- Built-in convenience constructors: `DeviceSpec::cpu()`, `DeviceSpec::metal(0)`,
  `DeviceSpec::cuda(0)`, `DeviceSpec::amd(0)`, `DeviceSpec::disk(path)`,
  `DeviceSpec::webgpu()`.
- Generic constructors for any backend: `DeviceSpec::indexed("ANE", 0)`,
  `DeviceSpec::singleton("ASCEND")`, `DeviceSpec::named("MYNPU", "Core/A")`.

`SVOD_DEVICE` picks the process default device, parsed case-insensitively as
`NAME[:N]` against the registered `DeviceClass`es in `svod-device`:

| Spelling | Canonical `DeviceSpec` |
|---|---|
| `CPU`, `CPU:0` | `DeviceSpec::cpu()` |
| `AMD[:N]`, `HIP[:N]` | `DeviceSpec::amd(N)` |
| `CUDA[:N]`, `GPU[:N]` | `DeviceSpec::cuda(N)` |
| `METAL[:N]` | `DeviceSpec::metal(N)` |
| `ANE[:0]` | `DeviceSpec::indexed("ANE", 0)` |
| `DISK:<path>` | `DeviceSpec::disk(path)` (read-only mmap; cannot run kernels) |

`NAME` alone defaults to index `0`. The full precedence is a
`with_default_device` scope, then thread-local `set_default_device`, then
`SVOD_DEVICE` (read once per process; unknown or malformed values fail loudly
instead of falling back silently), then `platform_default()` (**`CPU`** by
default, overridable before first read with `set_platform_default`). Hardware
architecture (such as `sm_89`, `gfx1201`, `Apple9`) is a property of the opened
device, never part of `DeviceSpec`.

---

## Registration and runtime hardware detection

Every backend crate compiles on every host (`svod-metal`, `svod-cuda`, and
`svod-ane` bind system libraries at run time via `libloading`; `svod-amd`'s
KFD bindings are `cfg(unix)`). Each crate exposes an idempotent `register()`
entry point (called by applications, tests, or `svod_examples::init()`):

1. Registers its [`DeviceClass`](https://github.com/npatsakula/svod/blob/main/crates/device/src/registry.rs)
   with `svod_device::register_device_class` (canonical name, aliases,
   `max_buffers`, allocator factory, `use_buffer_pool`, `has_kernel_backend`,
   and storage/compute dtype hooks).
2. Calls its side-effect-free, memoized `has_devices()` probe; if hardware is
   present, registers a `DeviceFactory` with `DEVICE_FACTORIES.register_factory`.
3. Registers a device-disabled `CodegenFactory` (and `unsafe fn register_worker_init_symbol`
   for spawned BEAM worker processes) for SIMT backends, or registers a
   pre-rangeify `GraphPlanner` via `DEVICE_FACTORIES.register_graph_planner` for
   graph-offload backends.

`svod-device` ships only the host-neutral `CPU` and `DISK` classes (plus the
`WEBGPU` placeholder). Opening an unavailable or unregistered device fails with
`UnsupportedDevice` or `DeviceUnavailable`.

---

## Capability-based `Storage` and `Allocator`

Every allocator returns a capability-based `Box<dyn Storage>`
(`crates/device/src/allocator.rs`) exposing optional hardware capabilities:

| Capability | Method | Role |
|---|---|---|
| Linear address | `Storage::device_address(offset) -> Result<u64>` | Flat device/host virtual address passed in the `&[u64]` kernel ABI. Handle-only storage (e.g. ANE `IOSurface`) returns `Err(Error::Unsupported { op: "device_address" })` |
| Sub-buffer views | `Storage::supports_views() -> bool` | Whether `Buffer::view` and TLSF arena packing are legal (`false` for non-offsettable handles) |
| Host mapping | `Storage::host_mapped() -> Option<&dyn HostMapped>` | Zero-copy host reads/writes (`host_read_ptr`, `host_write_ptr`, `finish_host_write`) for CPU, mmap, Metal shared, CUDA managed/pinned, and BAR-mapped buffers |
| Pool lifecycle | `fence_reuse`, `try_zero_in_place`, `record_completion` | Teardown lives in `Drop`; `BufferPool` recycles freed storage under `SVOD_POOL_BUDGET_MB` (default 1 GiB), matching exact `(spec, size, shape, dtype)` when `!supports_views()` |
| External wrapping | `Buffer::from_storage` | Zero-copy wrapping of externally allocated storage (`IOSurface`, DMA-BUF, etc.) |
| Immutability | `Buffer::mark_immutable` / `Tensor::mark_immutable` | One-way seal rejecting host writes and signaling constant weights to `GraphPlanner`s |
| Peer/unified copy | `Allocator::supports_foreign_copy_{from,to}`, `try_copy_{from,to}_foreign` | Single-copy cross-allocator transfer (e.g. `IOSurface <-> CPU/Metal`) without a staging `Vec` |

---

## Composable `Device` architecture

A `Device` (`crates/device/src/device.rs`) pairs an `Allocator` with optional
kernel-level and/or graph-level execution capabilities:

```rust
pub struct Device {
    pub device: DeviceSpec,
    pub allocator: Arc<dyn Allocator>,
    pub kernel: Option<KernelBackend>,
    pub graph_planner: Option<Arc<dyn GraphPlanner>>,
    pub graph_compiler: Option<Arc<dyn GraphCompiler>>,
}
```

This supports three accelerator shapes behind one interface:

- **SIMT / vector devices** (`CPU`, `AMD`, `CUDA`, `METAL`): `kernel: Some(KernelBackend)`.
- **Hybrid devices**: `kernel: Some(KernelBackend)` plus `graph_planner` / `graph_compiler`.
- **Graph-only NPUs** (`ANE`): `kernel: None` (`Device::without_kernel`) plus `graph_planner` and `graph_compiler`. When `DeviceClass::has_kernel_backend == false`, Svod's core scheduler automatically routes any unclaimed ops to `companion_device` with explicit `Op::Copy` boundaries.

### Kernel execution (`KernelBackend`)

| Component | Role |
|---|---|
| `Renderer` | Lowers a kernel UOp AST into a `ProgramSpec` (source, entry, ABI, launch sizes) and reports `supported_ops`, `decompositor`, `extra_matcher`, `target_arch`, and `optimizer_spec() -> Option<OptimizerSpec>` |
| `Compiler` | Compiles `ProgramSpec` → `CompiledSpec` bytes; `cache_key` (`CompilerIdentity`) keys the object cache |
| `RuntimeFactory` | Loads `CompiledSpec` into a `Box<dyn Program>` after validating its semantic stage identity |
| `Program` | Executes a kernel with `&[u64]` buffer addresses and `&[i64]` scalar vars (`execute`, `execute_timed`, `owns_storage`, `new_exec_context`, `resource_usage`) |
| `PlanContext` | Per-plan state for async queues, completion tokens, timestamps, PMC/SQTT profiling, and native linked replay |
| `GraphFactory` / `Graph` | Optional capture/replay of static kernel chains (CUDA Graphs, AMD AQL/PM4, Metal ICBs) |

### Graph offload (`crates/device/src/graph_offload.rs`)

| Trait | Phase | Role |
|---|---|---|
| `GraphPlanner` | Pre-rangeify (before `resolve_calls()`) | Inspects the structural graph (with semantic `"svod.*"` `Op::Function`s intact) and transactionally claims eligible subgraphs into `Op::Call(Op::OpaqueGraph)` |
| `GraphCompiler` / `GraphCompileSession` | Plan prepare | Compiles each `Op::OpaqueGraph` with concrete buffers (`input_slots`, `weight_slots`, `output_slots`) into `Arc<dyn CompiledGraph>`; session `finish()` supports multi-graph weight packing |
| `CompiledGraph` / `GraphReplayState` | Execution | Runs against typed `&[&Buffer]` handles (never raw `&[u64]`) with per-replica mutable replay state re-minted in `ExecutionPlan::replicate()` |
| `GraphStreamExecutor` | Execution | Optional per-plan batcher submitting contiguous same-device `CompiledGraph` runs on a single hardware stream |

### Open extension hooks

Backends plug into shared compiler infrastructure without modifying core crates:

- **`OptimizerSpec` & `OptimizerProfile`** (`crates/device/src/device.rs`): pure-data
  target specification (wave size, vector access width, tensor-core shapes,
  local/shared limits, tile policy, BEAM parallel compile flag) returned from
  `Renderer::optimizer_spec()`.
- **`CDialectHooks`** (`crates/codegen/src/c/dialect.rs`): specializes `CRenderer` via
  `CRenderer::with_hooks` (used by `svod-metal` for MSL).
- **`LlvmTargetHooks`** (`crates/codegen/src/llvm/common/target.rs`): specializes
  `LlvmTextRenderer` via `LlvmTextRenderer::with_hooks` (used by `svod-amd` and
  `svod-cuda`).
- **`CodegenFactory` & `unsafe fn register_worker_init_symbol`**
  (`crates/runtime/src/device_registry.rs`): lets spawned BEAM worker processes
  register a backend via `dlsym` before `main()` and compile candidates without
  opening hardware contexts.

---

## Conformance and hardware testing

`svod-conformance` (`crates/conformance/`) provides a capability-driven test harness
(`libtest-mimic`) shared by every in-tree and out-of-tree backend. A backend
implements `ConformanceTarget` returning `BackendCapabilities` (supported
`DTypeSet`, `FeatureFlags`, numerical tolerances, and explicit
`unsupported_cases`) and exposes `harness = false` integration tests:

- `svod_conformance::run(target)` — tensor, reduction, movement, fusion,
  profiling, replication, and backend-contract cases (`--features hw-tests` on
  hardware crates).
- `svod_conformance::run_onnx(target)` — full ONNX `light/` and `node/`
  conformance (`--features onnx-conformance`, backed by `svod-conformance/onnx`
  and `svod_onnx::conformance`).

```bash
# Auto-detect and test all available backends on this host
scripts/test-hw.sh
scripts/test-hw.sh --list
scripts/test-hw.sh --onnx --require metal --require ane

# Run one backend directly
cargo test -p svod-cpu --lib --test conformance
cargo test -p svod-metal --features hw-tests --lib --test conformance --test metal_hardware
cargo test -p svod-ane --features onnx-conformance --test onnx_conformance
```

---

## Adding a backend

Create a standalone crate depending on `svod-dtype`, `svod-ir`, `svod-device`,
and `svod-runtime` (plus `svod-codegen` for SIMT backends).

### SIMT / kernel backend

1. **Storage & allocator**: implement `Storage` (with `device_address` and
   optionally `HostMapped`) and `Allocator`; register a `DeviceClass`
   (`has_kernel_backend: true`) via `svod_device::register_device_class`.
2. **Renderer**: implement `CDialectHooks` or `LlvmTargetHooks` (or a custom
   `svod_device::device::Renderer`) and return an `OptimizerSpec` describing
   wave size, limits, and tensor cores.
3. **Compiler & loader**: implement `Compiler` (with a `CompilerIdentity` cache
   key and `ObjectCache`) and a `RuntimeFactory` returning `Box<dyn Program>`
   (optionally `PlanContext` and `GraphFactory`).
4. **Registration**: expose `has_devices()` and `register()`, registering the
   device factory (gated on `has_devices()`), `CodegenFactory`, and
   `register_worker_init_symbol` for BEAM.
5. **Conformance**: wire `tests/conformance.rs` and `tests/onnx_conformance.rs`
   to `svod-conformance`.

### Graph-offload backend (NPU / accelerator)

1. **Storage & allocator**: implement `Storage` (setting `supports_views() -> false`
   for handle-only memory) and `Allocator` (with optional direct foreign copies);
   register a `DeviceClass` with `has_kernel_backend: false` if unclaimed ops
   should fall back to the companion CPU.
2. **Planner**: implement `GraphPlanner` to claim static subgraphs (and any
   supported `"svod.*"` semantic `Op::Function`s) into `Op::Call(Op::OpaqueGraph)`
   using `GraphPlanContext::new_output_buffer` and `wrap_output`.
3. **Compiler & runtime**: implement `GraphCompiler`, `GraphCompileSession`,
   `CompiledGraph` (with per-replica `GraphReplayState`), and optionally
   `GraphStreamExecutor` for stream batching.
4. **Registration**: expose `has_devices()` and `register()`, registering the
   `DeviceClass`, `DEVICE_FACTORIES.register_graph_planner`, and a
   `Device::without_kernel(...)` factory (or `Device::new(...)` for a hybrid
   accelerator).
5. **Conformance**: implement `ConformanceTarget` (with
   `FeatureFlags::COMPANION_FALLBACK` / `BAKED_WEIGHTS` as appropriate) and run
   `svod-conformance` + ONNX conformance.
