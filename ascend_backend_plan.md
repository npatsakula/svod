# Ascend Backend Implementation Plan

## Goal

Add an `ASCEND:N` backend targeting **one Ascend 910B** initially, with this vertical slice working end to end:

```rust
let a = Tensor::from_slice([1.0f32, 2.0, 3.0]).to(DeviceSpec::Ascend { device_id: 0 });
let b = Tensor::from_slice([4.0f32, 5.0, 6.0]).to(DeviceSpec::Ascend { device_id: 0 });
let c = (&a + &b)?;
c.realize()?;
assert_eq!(c.as_vec::<f32>()?, vec![5.0, 7.0, 9.0]);
```

The initial backend should support ordinary graph kernels, reusable execution plans, memory copies and correct synchronization. Native graph replay, tensor cores, hardware profiling and `tk` kernels are explicitly later work.

## Phase 0: Resolve the CANN Contract First

This is the architectural gate. Use the official Ascend C sample and public CANN sources to determine:

- exact SoC, host architecture, OS, CANN and driver versions;
- how source becomes a loadable kernel;
- kernel binary format, entry-point validation and compiler identity;
- runtime libraries and exported symbols needed for allocation, copies, module/kernel loading, launch and synchronization;
- kernel argument layout and scalar-width rules;
- how Svod's three-dimensional grid/work-group convention maps to Ascend;
- whether host-visible allocations support Svod's `HostWrite` semantics;
- asynchronous free/reuse requirements;
- whether stopping CANNLab preserves storage and stops billing.

**Recommended route:** native Ascend C custom kernels, provided arbitrary kernels can be loaded and launched with a stable ABI. If only higher-level graph/operator APIs are usable, stop and revise the plan rather than disguising a vendor graph executor as a compiler backend.

Public CANN sources confirm that this route exists. The initial implementation should follow the official [`0_launch_kernel`](https://gitcode.com/cann/runtime/tree/master/example/2_advanced_features/kernel/0_launch_kernel) contract:

- Compile a standalone fatbin with the installed CANN CMake helper `ascendc_fatbin_library`; current BiSheng toolchains use `--npu-arch=dav-2201` for 910B. A plain `bisheng -c` object is not the documented standalone-fatbin workflow.
- Load with `aclrtBinaryLoadFromFile` or `aclrtBinaryLoadFromData`, resolve the `extern "C"` entry with `aclrtBinaryGetFunction`, and launch with `aclrtLaunchKernelWithConfig`.
- Build arguments through `aclrtKernelArgsInit`, `aclrtKernelArgsAppend` and `aclrtKernelArgsFinalize` so CANN owns the version-sensitive layout. Pass device pointers by the address of the host pointer value with native pointer width; do not widen every scalar to 64 bits or invent a packed raw ABI.
- Use Ascend's one-dimensional SPMD block model: `numBlocks`, `block_idx` and `block_num`, with software partitioning/index calculations. Atlas A2 does not support the separate 3D SIMT launch API.
- Treat the generated file as version-sensitive ELF/fatbin and compile/run with the same exact product model and CANN installation. Inspect it with `msobjdump` during the hardware probe.
- RTC is an optional later/conditional compiler path when the deployed `libacl_rtc.so` and matching symbols are available; the fatbin workflow is the baseline.

This phase also decides whether Ascend C belongs in `CRenderer` as another dialect or needs a separate renderer. Do not force Ascend into Metal's thread model without evidence.

## Implementation Workstreams

After Phase 0, the following work can be divided among agents with mostly disjoint file ownership.

| Agent | Scope | Deliverables |
|---|---|---|
| **Core target** | `dtype`, `ir`, `schedule` | `DeviceSpec::Ascend`, `AscendArch`, `GpuArch::Ascend`, canonicalization and parsing; `RendererDevice` support; a conservative optimizer profile with real launch/dtype limits, no tensor cores and no accidental CPU/CUDA fallback |
| **Codegen** | `codegen` | Ascend source renderer, launch-index lowering, ABI descriptors, supported-operation table, required decompositions and golden tests for arithmetic, control flow, loads/stores, reductions and launch geometry |
| **Device** | `device` | Runtime-loaded CANN bindings, memoized hardware detection, opened-device state, `RawBuffer::Ascend`, allocator, copies, synchronization, program loading and dispatch |
| **Runtime** | `runtime` | Compiler invocation, binary validation, object-cache identity, `create_ascend_device`, `create_ascend_codegen` and runtime-gated factory registration |
| **Tensor integration** | `tensor` | Optimizer selection, storage-dtype queries, explicit BEAM behavior and `codegen_tests!` Ascend variants |
| **Integration owner** | Cross-crate | API reconciliation, cache/protocol compatibility, review fixes, documentation and final verification |

### Core Target Details

- Use `ASCEND:N`; avoid a generic `NPU` alias.
- Keep architecture off `DeviceSpec`, matching CUDA/AMD: it belongs to the opened device.
- Start with a 910B-only architecture profile and reject unknown SoCs cleanly.
- Do not enable f16, bf16, fp8, shared memory or matrix instructions until compile and hardware tests prove them.
- Audit every exhaustive `DeviceSpec`, `GpuArch` and `RendererDevice` match, including BEAM and `tk`. New `tk` matches should report no supported kernels so operations retain their graph fallback.

### Device and Synchronization Details

Follow the project's existing rule: **compile the backend on every host, dynamically load CANN, and register only when supported hardware is present**. Probe `libacl_rt.so` first and `libascendcl.so` for older installations; do not link either unconditionally.

The official CANN runtime documentation establishes these initial memory rules, subject to confirmation against the deployed headers:

- `aclrtMalloc` returns device storage, not a CPU-dereferenceable allocation; use `aclrtMallocHost` for pinned staging and explicit H2D/D2H copies.
- Queue async copies, kernels, D2D copies and `aclrtMemsetAsync` on the same in-order stream. Keep staging alive until successful completion.
- `aclrtFree` and `aclrtFreeHost` neither synchronize nor provide stream-ordered release. Retire allocations into a pending-reclamation list and reuse/free them only after successful synchronization. A failed synchronization is not a safe reclamation point.
- Explicitly synchronize before stream destruction and custom-binary unload. Coordinate process-wide ACL initialization/finalization and device resets across all Svod device instances.
- Check both submission return codes and stream/device synchronization results. CANN contexts are thread-local, so every calling thread must have the correct context.

For the first correct version:

- one in-order device stream is sufficient;
- `Device.graph` remains `None`;
- `PlanContext` may remain unimplemented, using `Program::execute`;
- device-wide synchronization is acceptable initially;
- frees and pooled-buffer reuse must not release memory still referenced by running kernels;
- zero-initialization must be ordered against earlier work;
- default buffers must use the explicit staging design above for input writes and output reads;
- `execute_timed` can initially use the default wall-clock implementation.

### Runtime and Cache Details

The compiler identity must include:

- Ascend target/SoC;
- CANN compiler and relevant runtime/toolchain versions;
- flags affecting output or numerics;
- kernel ABI version;
- binary/object format.

Cached objects need validation before loading. No Ascend binary should share a cache namespace with another backend. Unsupported hosts should fail with structured `DeviceUnavailable`/Ascend-specific errors, not panics.

## Execution Sequence

1. Create integration branch `feature/ascend-backend`.
2. Complete the Phase 0 hardware/ABI probe.
3. Merge the core-target workstream to establish shared types.
4. Develop **codegen and device** in parallel against the recorded contract.
5. Integrate the runtime compiler/factory.
6. Add tensor selection and test-harness support.
7. Run the minimal hardware vertical slice.
8. Expand operation coverage and fix synchronization/lifetime issues.
9. Run the full host and Ascend test matrices.
10. Document supported hardware, installation, selectors and limitations.

Agents can use separate worktrees/branches such as `ascend/core`, `ascend/codegen`, `ascend/device` and `ascend/runtime`, merged in dependency order. The integration owner should handle cross-crate edits rather than letting every agent modify shared files.

## Hardware Validation Ladder

Use short CANNLab sessions in this order:

1. Device open, allocation, copies, memset and synchronization.
2. Load and launch one hand-written f32 addition kernel.
3. Render and execute one Svod-generated addition kernel.
4. Repeated launches and host reads/writes.
5. `prepare()` once, execute repeatedly with changed inputs.
6. Fused elementwise expressions and dynamic dimensions.
7. Reductions and control flow.
8. Repeated allocation/pool reuse and concurrent independent plans.
9. Graph-based matmul.
10. Tensor and ONNX suites.

## Completion Criteria

The initial backend is done when:

- the workspace builds and tests on hosts without CANN;
- requesting Ascend without hardware fails cleanly;
- f32 addition and the other declared operations produce correct results on the 910B;
- prepared plans replay correctly with changed input data;
- host access cannot race in-flight kernels;
- repeated execution does not leak or prematurely free device allocations;
- unsupported dtypes, operations and hardware fail explicitly;
- these checks pass:

```bash
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- --deny warnings
cargo test --workspace

SVOD_DEVICE=ASCEND:0 cargo test -p svod-device ascend
SVOD_DEVICE=ASCEND:0 cargo test -p svod-tensor ascend
SVOD_DEVICE=ASCEND:0 cargo test -p svod-onnx
```

## Validated Implementation Status

The `backend-ascend` branch has been exercised on a CANNLab **Ascend 910B3** with
**CANN 9.1.0**, BiSheng, aarch64 Ubuntu 20.04 and Rust 1.100.1. ACL exposes the
single device as logical `ASCEND:0`; `npu-smi` labels the physical chip NPU 2.

Environment setup on that machine:

```bash
source "$HOME/Ascend/cann/set_env.sh"
export ASCEND_TOOLKIT_HOME="$HOME/Ascend/cann"
```

Hardware-verified results:

- generated f32 addition compiles to a CANN fatbin, launches and returns the expected values;
- reusable execution plans work with changed inputs and changing symbolic dimensions;
- staged host writes preserve view offsets, partial writes, mutable-slice updates and drop publication;
- final Ascend device suite: **61 passed, 0 failed**;
- reduction group: **449 passed, 0 failed**;
- matmul group: **141 passed, 0 failed, 4 ignored**;
- broad Ascend tensor suite: **446 passed, 0 failed, 1 ignored**, excluding only `test::unit::rand::dtype`, which reaches an unrelated host LLVM BF16 selection failure on this aarch64 environment;
- full ONNX suite with the pinned ONNX submodule initialized: **700 passed, 0 failed, 2 ignored**, plus its doctests.

Hardware testing also fixed repeated ACL initialization, boolean/numeric casts,
wide float conversion saturation, bounded nested-max generation, all wide
integer comparison decompositions, scalar rounding lowerings and emulated
narrow-float result rounding.

Current Ascend limitations:

- 910B only; validated specifically on 910B3 with CANN 9.1;
- eligible contiguous f32 addition uses block-parallel UB/Vector lowering; other graph operations use single-block scalar Ascend C;
- no generalized vector lowering, tensor cores, `tk` kernels, hardware graph replay or custom `PlanContext`;
- one in-order stream and wall-clock `execute_timed`;
- device-only storage with staged host copies; borrowed CPU views are unavailable, while `host_write` supports staged read-modify-write;
- narrow floats are emulated without claiming native f16/bf16 storage or ALU support.

The host workspace has an unrelated Whisper FP16 fixture failure in
`model/src/test/unit/whisper/blocks_internal.rs`; that code was not changed by
the Ascend work. CANNLab also required the standard build packages
`libclang-18-dev` and `protobuf-compiler` for Svod's existing AMD bindgen and
ONNX protobuf build scripts.

## Performance Follow-Up

The inspected hardware/compiler contracts are recorded in
[ascend_hardware_notes.md](ascend_hardware_notes.md). The physical-planning and
optimization roadmap is in [ascend_performance_plan.md](ascend_performance_plan.md).
