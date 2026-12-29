---
sidebar_label: Apple Neural Engine (ANE)
---

# The Apple Neural Engine Backend

Svod runs static neural subgraphs on the Apple Neural Engine (`ANE:0`) on Apple
Silicon macOS (`aarch64`). Unlike the CPU and GPU backends, `svod-ane` is a
pure **graph-offload backend** with no SIMT kernel compiler: a pre-rangeify
`GraphPlanner` claims maximal static-shape subgraphs into `Op::OpaqueGraph`,
lowers them to CoreML MIL (`program(1.3)` / `ios18`) with packed fp16 weights,
and compiles and executes them through Apple's private `Espresso.framework`
(`e5rt`) and `IOSurface.framework`.

Nothing links against Apple frameworks at build time. `CoreFoundation`,
`IOKit`, `IOSurface`, and `Espresso` are `dlopen`ed at run time with
`libloading`, so `backends/svod-ane` compiles and runs its MIL and planner unit
tests on both Linux and macOS. Unclaimed operations (unsupported ops, symbolic
shapes, integer/f64 ops, or ops below the FLOP floor) are left intact by the
planner and routed automatically to the companion `CPU` device with explicit
`Op::Copy` boundaries by Svod's core scheduler.

The code lives in `backends/svod-ane/src/`: `lib.rs` (registration and config),
`ffi.rs` (runtime-bound `CoreFoundation` / `IOKit` / `IOSurface` / `e5rt` FFI),
`storage.rs` (`AneSurfaceStorage`, `AneAllocator`, `AneMetrics`), `planner.rs`
(`AneGraphPlanner`), `mil.rs` (MIL `ios18` emitter, BlobFile v2 weight packer,
NEON `f32 <-> f16` converters), and `compiler.rs` (`AneGraphCompiler`,
`AneCompiledGraph`, `AneReplayState`, `AneStreamExecutor`).

---

## Status

`ANE:0` is exercised on Apple Silicon macOS (`aarch64`), where the
`svod-conformance` suite, ANE hardware integration tests, and ONNX conformance
suite run via `hw-tests` / `onnx-conformance`. All MIL compute executes in
native fp16 on the Neural Engine; `Float32` and `Bool` tensor buffers are
supported at graph boundaries through staging conversion. Only device index `0`
is exposed (`ANE:0`).

---

## Runtime detection and registration

`svod_ane::has_devices()` probes availability once per process (`OnceLock`):

1. Checks `cfg!(all(target_os = "macos", target_arch = "aarch64"))`.
2. Queries IOKit (`IOServiceMatching` / `IOServiceGetMatchingService`) for a
   live ANE hardware service (`H1xANELoadBalancer`, `H11ANEIn`,
   `AppleH11ANEInterface`, or `AppleH13ANEInterface`).
3. Dynamically loads `CoreFoundation.framework`, `IOSurface.framework`, and
   `Espresso.framework` and binds all required `IOSurface*` and `e5rt_*`
   symbols.

`svod_ane::register()` (or `register_with_config` / `register_with_metrics`)
wires the backend through Svod's public plugin registries:

- `svod_device::register_device_class` registers `"ANE"` with
  `has_kernel_backend: false`, `use_buffer_pool: true`, supported storage
  dtypes `{Float16, Float32, Bool}`, and preferred compute dtype `Float16`.
  Requesting a device index other than `0` or opening on a host without ANE
  returns `Error::DeviceUnavailable`.
- `DEVICE_FACTORIES.register_graph_planner("ANE", ...)` registers
  `AneGraphPlanner` so schedule caching and pre-rangeify planning discover it
  without opening hardware state.
- `DEVICE_FACTORIES.register_factory("ANE", ...)` constructs
  `Device::without_kernel(spec, allocator).with_graph_planner(...).with_graph_compiler(...)`.

Select the device with `SVOD_DEVICE=ANE:0` or `DeviceSpec::indexed("ANE", 0)`
(`svod_ane::ane_device(0)`).

---

## Handle-only storage

`AneSurfaceStorage` wraps an owned `IOSurfaceRef` (`IoSurfaceHandle`, released
via `CFRelease` in `Drop`), allocated as a 1-D byte-addressed `IOSurface`.

| Property | Behavior on `ANE:0` |
|---|---|
| `supports_views()` | `false` — `Buffer::view` returns `Error::Unsupported { op: "view" }` |
| `device_address()` | `Err(Error::Unsupported { op: "device_address" })` — no flat VA |
| `host_mapped()` | `None` — `_copyin` / `_copyout` lock via `IOSurfaceLock` / `IOSurfaceUnlock` under an internal `RwLock` |
| Foreign copies | `supports_foreign_copy_from` / `supports_foreign_copy_to` return `true` for `CPU` and `METAL`; `try_copy_from_foreign` and `try_copy_to_foreign` copy directly between the locked `IOSurface` and the peer storage's `HostMapped` pointer in one copy with no staging `Vec` |
| Pool & memory planner | `BufferPool` matches exact `(spec, size, shape, dtype)`; the memory planner skips `!supports_views()` buffers under `PlannerMode::Arena` and allows exact-size, exact-shape whole-buffer reuse under `PlannerMode::Remap` |

---

## Graph planning and MIL `ios18` lowering

### Pre-rangeify partitioning

`AneGraphPlanner` runs in `rangeify_with_map` **before `resolve_calls()`**, so
high-level semantic `"svod.*"` `Op::Function` nodes are still intact rather
than expanded into low-level loops or high-rank im2col graphs. It partitions
static-shape float subgraphs on `ANE:0` into `Op::Call(Op::OpaqueGraph)` nodes
and enforces:

- **Hardware bounds**: non-empty static shapes, rank ≤ 5 (excluding transient
  internal nodes of a matched strided slice), per-dimension extent ≤ 65536, and
  convolution kernel ≤ 32 / stride ≤ 16 (covering vision CNNs, FireRedVAD
  `K=20`, and Conformer `K=31`, while declining DSP-scale STFT convolutions
  such as `K=512, stride=160`).
- **Runtime input-port budget**: at most **64** non-baked runtime input ports
  per subgraph (`ANE_MAX_SUBGRAPH_INPUTS`), propagated bottom-up so baked
  weights do not trigger spurious splits while deep networks stay within ANE's
  hardware surface limit.
- **Diamond boundary materialization**: compute nodes feeding two or more
  distinct downstream subgraph regions are materialized once to avoid
  cross-subgraph recomputation.
- **Optional planner controls** (`AnePlannerConfig`): `min_flops` cost floor
  (default `0`), `bake_weights` (default `true`), `max_subgraph_ops` soft
  subgraph cap (`0` = unlimited), and `decline` for testing fallback paths.

### Native MIL lowering

`mil.rs` emits CoreML MIL `program(1.3)` targeting `ios18`. High-level ops lower
directly to native MIL ops via two spoof-proof mechanisms (never by matching
untrusted `CallInfo::name` strings):

- **Sealed `svod-ops` markers** (`CallInfo::semantic_as::<T>()` via `TypeId`)
  for layout-heavy `Op::Function`s whose primitive fallback DAG varies with
  shape, padding, stride, or masking (`LinearOp`, `ConvOp`, `SdpaOp`).
- **Structural `UOpMatcher` templates** (`patterns.rs` built on
  `svod_ir::TemplateBuilder`) for algebraic ops directly on raw primitive UOp
  graphs — automatically matching both `svod-tensor` outputs and decomposed
  ONNX subgraphs.

| Matched op | Mechanism | MIL lowering |
|---|---|---|
| `svod_ops::LinearOp` | Sealed `SemanticOp` | Flattens activations to 2D `[rows, d_in]` and emits native `linear` when weight/bias fold to constants; falls back to `matmul(transpose_y = true)` (+ `add`) for runtime weights |
| `svod_ops::ConvOp` | Sealed `SemanticOp` | Native `conv` with compile-time constant weight (`BLOBFILE`); lifts 1D convolutions with `K > 15` to 2D-H (`[N, C, L, 1]` / `[C_out, C_in/g, K, 1]`) because ANE limits horizontal `kW <= 15`; materializes asymmetric or large (`pad >= K` or `pad > 15`) padding via explicit `fill(0.0)` + `concat` followed by `pad_type = "valid"` conv |
| `svod_ops::SdpaOp` | Sealed `SemanticOp` | Emits 3D `[B*H, Q, D]` native `scaled_dot_product_attention` when non-causal, `[B, H]` matches across Q/K/V, and no constant mask is present; for causal, constant-masked, GQA head-repeated, or batch-broadcast attention, emits 3D-flattened `[B*H, ...]` decomposed `matmul(Q, K^T) * scale + mask -> softmax -> matmul(probs, V)` (avoiding `ANECompiler`'s silent drop of constant `BLOBFILE` `attn_mask` and its 4D `B > 1, H > 1` batched matmul limit) |
| LayerNorm, RMSNorm | `UOpMatcher` | Native `layer_norm` (with optional affine `gamma`/`beta`) / fp16-safe scaled RMSNorm (`u = x / max(|x|)` to avoid fp16 flush-to-zero on `x^2` and `eps = 1e-6`) |
| Softmax | `UOpMatcher` | Native `softmax` |
| SiLU, GELU (tanh & exact), Sigmoid, Tanh | `UOpMatcher` | Native MIL activations (`gelu` selects `TANH_APPROXIMATION` or `EXACT` from the matched UOp formula) |

Standard primitive ops (`add`, `sub`, `mul`, `real_div`, `maximum`, `pow`,
comparisons, `select`, `relu`, unary math, `reduce_sum`/`reduce_max`,
`reshape`, `transpose`, `slice_by_index`, `pad`, `concat`, `log_softmax`
decompositions, unrolled depthwise tap-conv sums, and `Reshape(Shrink(Reshape))`
strided slices) are also lowered inside claimed subgraphs. Explicit
`Op::Expand` wrappers are peeled on elementwise ops so MIL uses native
broadcasting instead of materializing `tile` buffers.

### Weight baking and `BLOBFILE` folding

External buffers are classified as baked `weight_slots` when either:

1. the buffer was explicitly sealed immutable via `Tensor::mark_immutable()` /
   `Buffer::mark_immutable()` (`GraphPlanContext::is_immutable_buffer`), or
2. the buffer occupies a structural weight/bias slot of a sealed `LinearOp` /
   `ConvOp`, a `UOpMatcher`-matched LayerNorm / RMSNorm, or an unrolled
   tap-conv and is not also consumed as a dynamic activation elsewhere in the
   subgraph.

View chains over baked weights (`Reshape`, `Permute`, `Shrink`, `Expand`,
`Flip`, `Cast`) are folded at compile time into 64-byte-aligned fp16 BlobFile
v2 chunks in `@model_path/weights/weight.bin` (`BLOBFILE`), up to a **128 MiB**
cap per folded tensor (`MAX_FOLDED_WEIGHT_BYTES`).

---

## `e5rt` compilation, execution, and caching

### Compilation and on-disk cache

`AneGraphCompiler` compiles MIL subgraphs via Espresso `e5rt` with
`e5rt_e5_compiler_options_set_compute_device_types_mask` set to `0x4`
(ANE-only) and enables minimal-allocation reshape optimization when
`e5rt_e5_compiler_options_set_enable_reshape_with_minimal_allocations` is
exported.

Artifacts and compiled E5 bundles are cached both in process and on disk,
keyed by the 64-character SHA-256 hex digest of the MIL text and packed
`weight.bin`:

```text
<cache_root>/<64-char sha256>/
├── .compile.lock               # cross-process file lock
├── bundle_path.txt             # cached path to compiled E5 bundle
├── e5_cache/                   # e5rt compiler bundle cache directory
└── model.mlmodelc/
    ├── model.mil
    └── weights/weight.bin
```

`<cache_root>` resolves to `AneCompilerConfig::cache_dir`, else
`$SVOD_ANE_CACHE_DIR`, else `~/.cache/svod/ane`. Concurrent compiles of the
same digest are serialized in-process (per-digest single-flight) and across
processes (`.compile.lock`), and files are written atomically via temp-file
rename. On a warm start, `bundle_path.txt` is loaded directly through
`e5rt_program_library_create`, bypassing the MIL frontend compiler; if a cached
bundle fails to load, `bundle_path.txt` is removed and the subgraph is
recompiled.

### Execution, staging, and stream batching

- **Per-plan replay state**: `AneCompiledGraph::new_replay_state` mints an
  `AneReplayState` holding its own `E5ComputeOp`, `E5IoPort`s, and
  `SharedE5Stream`. `ExecutionPlan::replicate()` mints a fresh replay state per
  replica so concurrent replicas never share mutable `e5rt` stream state.
- **Zero-copy vs. staging ports**: a compact `Float16` buffer whose byte size
  matches `e5rt`'s reported `E5PortLayout` binds directly zero-copy to the
  `E5IoPort`. `Float32`, `Bool`, or 64-byte-row-strided ports use a dedicated
  staging `IOSurface`; `f32 <-> f16` staging uses inline AArch64 NEON
  (`fcvtn`/`fcvtn2` and `fcvtl`/`fcvtl2`) on Apple Silicon macOS with a fast
  row-wise strided packer.
- **Stream batching (`AneStreamExecutor`)**: consecutive `AneCompiledGraph` ops
  in a plan are encoded into a single cached `e5rt_execution_stream` (`SharedE5Stream`).
  When an intermediate buffer is not observed outside the batch and producer
  and consumer ports share a compatible `IOSurface` layout, the downstream input
  port binds directly to the producer's on-chip staging `IOSurface`, avoiding
  CPU `f16 <-> f32` round-trips.
- **QoS and prewiring**: when exported by `Espresso.framework`, new streams
  automatically set `QOS_CLASS_USER_INTERACTIVE` (`0x21`) via
  `e5rt_execution_stream_set_quality_of_service` and call
  `e5rt_execution_stream_prewire_in_use_allocations` after encoding.

---

## Environment variables

| Variable | Default | Effect |
|---|---|---|
| `SVOD_DEVICE` | `CPU` | Set to `ANE:0` to target Apple Neural Engine |
| `SVOD_ANE_CACHE_DIR` | `~/.cache/svod/ane` | Relocates the on-disk MIL artifact and compiled E5 bundle cache |
| `SVOD_MEMORY_PLANNER` | `arena` | `remap` enables exact-size, exact-shape whole-buffer reuse for non-viewable `IOSurface` intermediates |

---

## Tests and examples

```bash
# Host-side MIL lowering, weight packing, and planner unit tests (Linux and macOS)
cargo test -p svod-ane --lib

# Hardware integration tests and svod-conformance suite (Apple Silicon macOS)
cargo test -p svod-ane --features hw-tests

# ONNX conformance suite on ANE:0 (Apple Silicon macOS)
cargo test -p svod-ane --features onnx-conformance --test onnx_conformance

# Auto-detecting workspace hardware runner (add --require ane to fail if absent)
scripts/test-hw.sh
scripts/test-hw.sh --require ane --onnx

# End-to-end model inference on ANE:0
SVOD_DEVICE=ANE:0 cargo run -p svod-examples --release --bin gigaam_infer -- audio.wav
```
