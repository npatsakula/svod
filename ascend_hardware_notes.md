# Ascend 910B Hardware and Compiler Notes

This document records the hardware and CANN contracts established by inspecting
CANN 9.1 headers and tools on the CANNLab Ascend 910B3. It is a reference for
future implementation work, not a performance result. The correctness-backend
history is in [ascend_backend_plan.md](ascend_backend_plan.md); the follow-up
implementation roadmap is in [ascend_performance_plan.md](ascend_performance_plan.md).

## Verified Environment

- SoC: Ascend 910B3, architecture `dav-2201`, `__NPU_ARCH__ == 2201`.
- CANN 9.1.0, BiSheng/Clang 15.0.5, driver 25.5.0.
- Host: aarch64 Ubuntu 20.04.
- ACL exposes one logical device, `ASCEND:0`; `npu-smi` labels it physical NPU 2.
- CANN root on that machine: `/home/developer/Ascend/cann-9.1.0`.

No general Ascend C sample suite is installed with this CANN distribution.
Public samples cited below were cross-checked against the installed 9.1 headers.
Samples marked CANN 9.2 or newer must not be assumed to work unchanged on 9.1.

## Software Layers and the Direct-Kernel Route

Svod's supported route is:

```text
Svod IR and physical schedule
  -> generated Ascend C
  -> BiSheng device compilation
  -> ld.lld static device link / fatbin object
  -> aclrtBinaryLoadFromData or aclrtBinaryLoadFromFile
  -> aclrtBinaryGetFunction
  -> aclrtLaunchKernelWithConfig
  -> libruntime / driver / device
```

The installed CMake implementation is under:

```text
/home/developer/Ascend/cann-9.1.0/aarch64-linux/tikcpp/ascendc_kernel_cmake/asc_modules/
```

`FindASC.cmake` provides `ascendc_fatbin_library`. Its ASC compile rule in
`CMakeASCInformation.cmake` is equivalent to:

```text
bisheng <defines> <includes> --npu-arch=dav-2201 -std=c++17 \
  <flags> -o <object> -c --asc-aicore-lang <source>
```

The module link rule uses:

```text
ld.lld -m aicorelinux -Ttext=0 <objects> -static -o <target>
```

This is a Huawei device ELF/fatbin container, not a CUDA-compatible object.
`msobjdump --list-elf`, `--extract-elf`, summary and verbose modes inspect its
embedded images, sections and metadata. The installed tool is not an instruction
disassembler; confirming emitted Vector/DMA/Cube instructions requires a separate
supported disassembly or profiling route. A plain `bisheng -c` object is not the
established standalone fatbin route.

The public ACL declarations are in
`/home/developer/Ascend/cann-9.1.0/aarch64-linux/include/acl/acl_rt.h`.
Svod correctly uses CANN-managed argument handles:

```cpp
aclrtBinaryLoadFromData(...);
aclrtBinaryGetFunction(...);
aclrtKernelArgsInit(...);
aclrtKernelArgsAppend(...);
aclrtKernelArgsFinalize(...);
aclrtLaunchKernelWithConfig(...);
```

Device pointers are appended by the address of the native pointer value;
scalars retain their declared native widths. Do not replace this with an
invented packed ABI. The runtime dependency chain confirmed with `readelf` is:

```text
libacl_rt.so -> libacl_rt_impl.so -> libruntime.so -> libascend_hal.so
```

The direct-kernel route does **not** require GE graph execution, `aclnn`, OPP
operator registration, TBE host tiling JSON, HCCL, or a vendor graph executor.
`libascendc_runtime.a` is primarily needed by generated host launch stubs;
Svod calls ACL directly and does not need those stubs.

## Physical Resources Queried on the 910B3

| Resource | Verified value | Notes |
|---|---:|---|
| AIC / Cube cores | 20 | Matrix execution and associated L1/L0 storage |
| AIV / Vector cores | 40 | Vector execution and associated UB |
| AICPU cores | 6 | Separate device CPU execution path |
| Global memory | 65,452,113,920 bytes reported by ACL | Approximately 64 GiB |
| L2 | 192 MiB | Shared cache, not an explicitly managed scratchpad |
| UB | 192 KiB physical per AIV | Installed helpers expose 184 KiB normal local storage plus an 8 KiB temporary region; mixed kernels have additional reserves |
| L1 | 512 KiB physical per AIC | Installed helper reserves 128 bytes; effective availability must follow target helpers |
| L0A / L0B | 64 KiB each per AIC | Cube inputs |
| L0C | 128 KiB per AIC | Cube accumulator/output |

The core and memory values came from `aclrtGetDeviceInfo`,
`aclrtGetResInCurrentThread`, and installed target constants. Public 2201
documentation also describes a 256-byte mixed-kernel UB reserve, so mixed-kernel
plans must use target-specific effective-capacity rules rather than assuming the
entire 184 KiB normal region is available. CUDA-like queries for warp size,
threads per vector core, and similar properties returned zero; zero is not a
hardware limit.

Installed constants are in:

```text
/home/developer/Ascend/cann-9.1.0/aarch64-linux/asc/include/basic_api/
/home/developer/Ascend/cann-9.1.0/aarch64-linux/asc/impl/basic_api/utils/kernel_utils_constants.h
```

## Execution Model

### Pure vector kernels

A generated entry such as `extern "C" __global__ __vector__` runs AIV work.
`GetBlockNum()` is the launch's `numBlocks`; `GetBlockIdx()` is in
`[0, numBlocks)`.

A block is one software work item, not a CUDA thread, warp, or automatically
persistent core. Forty AIVs are available on this machine. Additional blocks
wait for execution resources. A persistent kernel needs an explicit tile or
grid-stride loop and a deliberately selected block count.

Normal scheduling starts work as resources become available. Batch scheduling
waits for all requested resources and matters for algorithms that assume
co-resident blocks, such as global barriers. Avoid introducing such algorithms
without proving their scheduling requirements.

### Mixed Cube/Vector kernels

On Atlas A2, AIC and AIV have separate scalar schedulers and instruction
streams. One logical AI Core group contains one AIC and two AIVs. A 1:2 mixed
kernel launches groups: AIC indices cover `[0, numBlocks)`, while AIV indices
cover `[0, 2 * numBlocks)`. Cube and Vector cores exchange data through GM,
with ordinary L2 caching, plus explicit synchronization; L2 is not a workspace
or direct on-chip AIC-to-AIV path.

AIC/AIV scalar units are weak sequencers for address calculation, control and
instruction issue. They are not AICPU cores.

## Memory and Pipeline Model

| Storage | Primary role | Typical movement |
|---|---|---|
| GM/HBM | Global tensors and workspaces | MTE2 loads; MTE3 stores |
| UB | Vector input/output and temporary tiles | GM to/from UB through MTE2/MTE3 |
| L1 | Cube staging and reuse | GM to L1 through MTE2, often with ND/NZ conversion |
| L0A/L0B | Cube left/right inputs | L1 to L0 through MTE1/`LoadData` |
| L0C | Cube accumulator | `Mmad` output; Fixpipe drains/converts to GM |

`GlobalTensor<T>` and `LocalTensor<T>` are typed address/length views, not
allocations. `TPipe` manages local-memory pools and event IDs. `TQue` combines
buffer slots with producer/consumer hardware events:

- `AllocTensor` obtains a buffer.
- `EnQue` records queue state and sets the producer-to-consumer event.
- `DeQue` waits for the event and releases that event ID.
- - `FreeTensor` makes the slot reusable.
- `InitBuffer(queue, count, bytes)` allocates `count` slots; internal lengths
  are rounded to 32 bytes.
- Event IDs come from `TPipe` (`AllocEventID`/`FetchEventID`, with matching
  release). `SetFlag` and `WaitFlag` must use identical event types and IDs.
  Do not manually select arbitrary IDs; public 2201 guidance reserves IDs 6 and 7.

A queue depth of two enables double buffering but does not itself create
overlap. The generated schedule must allow MTE2 to fill one slot while Vector
computes another and MTE3 drains a previous result. Relevant pipeline classes
are Scalar, Vector, Cube, MTE1, MTE2, MTE3 and FIX. Cross-pipeline ordering uses
`SetFlag`/`WaitFlag`; same-pipeline ordering may use `PipeBarrier`.

There is no implicit global barrier between blocks. Host stream ordering also
does not replace intra-kernel DMA/Vector/Cube synchronization.

### Alignment and tails

Ordinary count-based `DataCopy` requires `count * sizeof(T)` to be a multiple
of 32 bytes, with base-address alignment requirements as well. The installed
implementation warns that an invalid count may be silently rounded down in NPU
mode. Tail handling therefore requires `DataCopyPad`, masked vector operations,
or an explicit scalar path. A shorter ordinary `DataCopy` is not sufficient.

Do not infer that an arbitrary Svod buffer view is DMA-aligned merely because
its base allocation came from `aclrtMalloc`.

## Instruction and Dtype Contracts

### Vector addition and reduction

The installed 2201 vector `Add` implementation accepts `half`, `float`,
`int16_t`, and `int32_t`. It does not accept `bfloat16_t`; this is an
Add-specific restriction, not a statement about every Vector instruction.

CANN 9.1 exposes `ReduceSum` and lower-level `ReduceRepeat`/`ReduceDataBlock`
interfaces. These reduce within one block's local data. A full multi-block
reduction still needs GM partials and another reduction stage, or a separately
proven atomic implementation.

The public runtime Add sample uses depth-two queues and a
CopyIn/Compute/CopyOut loop:
[add_custom.cpp](https://github.com/hicann/runtime/blob/master/example/kernel_func/add_custom.cpp).

### SiLU and exponential APIs

The basic Vector API on `dav-2201` supports f32 `Exp` and `Reciprocal`, but has
no corresponding basic `Exp2` entry point. The advanced f32 `Silu` primitive is
available and lowers to `Muls(-1) -> Exp -> Adds(1) -> Div` without a separate
shared temporary buffer. Svod uses it for the aligned UB body of its exact SiLU
region. Its scalar tail keeps Svod's existing `xexp2` decomposition so special
values and sub-32-byte tails do not depend on an unsupported scalar `expf` API.

### Cube matrix multiplication

The basic Cube pipeline is:

```text
GM -> L1 -> L0A/L0B -> Mmad -> L0C -> Fixpipe -> GM
```

The installed 2201 `Mmad` implementation confirms these combinations:

- f16 inputs, f32 accumulator;
- bf16 inputs, f32 accumulator;
- f32 inputs, f32 accumulator;
- int8/int4 inputs, int32 accumulator.

Fixpipe can convert the f32 accumulator to the selected GM output type. Cube
layout, fractal, alignment and K-accumulation rules are target-specific. Do not
map this path onto Svod's SIMT `Wmma` abstraction or assume CUDA TF32 semantics.
The exact f32 rounding mode still requires hardware measurement.

Public samples cross-checked against the headers:

- [CANN runtime launch sample](https://github.com/hicann/runtime/tree/master/example/2_advanced_features/kernel/0_launch_kernel)
- [Basic Matmul sample](https://gitcode.com/cann/asc-devkit/blob/master/examples/01_simd_cpp_api/00_introduction/02_matrix/matmul_basic_api/matmul_basic_api.asc)
- [Reduction sample](https://gitcode.com/cann/asc-devkit/blob/master/examples/01_simd_cpp_api/03_basic_api/01_memory_vector_compute/reduce_computation/reduce_computation.asc)

## What This Means for Svod's Current Backend

The implementation now has one validated hardware-aware path for eligible
contiguous f32 Add/Mul regions and exact SiLU graphs. The generic limitations
below still apply to other operations:

- Generic global-loop conversion is disabled for Ascend in
  `schedule/src/optimizer/scheduler.rs:908`, and GPU-dimension injection is
  skipped in `schedule/src/optimizer/mod.rs:359`.
- Outside the contiguous f32 Add/Mul/SiLU fast path, ordinary graph kernels
  launch **one block**. The region lowering inserts `gidx0` and a tiled block
  loop before canonical launch metadata is computed.
- Scalar-fallback loads and stores are direct GM accesses in
  `codegen/src/ascend/ops.rs:215`. Eligible regions instead generate GM-to-UB
  `DataCopy`, fused Vector `Add`/`Mul` or direct `Silu`, and UB-to-GM `DataCopy`
  operations from `codegen/src/ascend/vector.rs`.
- Shared devectorization scalarizes shaped operations, while
  `codegen/src/ascend/types.rs:48` rejects vector values and LOCAL storage.
- Eligible static, row-major canonical f32/f16/bf16 GEMMs are claimed before
  generic reduction lowering and use the restricted AIC Cube path in
  `codegen/src/ascend/cube.rs` when explicitly enabled on the validated target.
  All use f32 accumulation; f16/bf16 return their input dtype. F32 K8 tiles
  support independent M/N/K tails; f32 K16/K32 retain aligned non-unit-K
  restrictions. Unit output axes are preserved through shared analysis. Other
  unsupported matmuls retain the ordinary path.
- Generic `LOCAL` means SIMT workgroup-shared memory and activates matching
  barrier inference. It must not be treated as synonymous with block-private UB.
- The existing direct fatbin loader, managed argument handles, prepared-plan
  execution, and ACL stream remain suitable for optimized kernels.

The restricted Cube implementation uses the direct compiler/runtime route and a
target-owned execution artifact for its AIC launch and physical choices. The
conservative shared kernel was first validated on `16x16x1`, `16x16x8`,
`32x48x16` and `64x64x64`; the broader current envelope is specified below. This
does not validate dynamic shapes, arbitrary/noncanonical layouts, other dtypes or unrestricted matmul support; the separately validated batch/ownership envelope is below.
Narrower synchronization experiments and their timings are recorded in
[ascend_performance_plan.md](ascend_performance_plan.md); the full drains remain
because the correct narrower barriers did not show a repeatable across-shape
win, and an explicit `MTE2_MTE1` event hung during stress replay.

### Valid-extent Cube M/N/K tails

Cube schema v7 supports explicit f32 16x16x8, 32x32x8, 64x32x8, 32x64x8,
64x64x8, 64x64x16 and 64x64x32 through `SVOD_ASCEND_CUBE_TILE`; the separate
16-bit contract is below. With no explicit selection, automatic policy v5
retains the established f32 geometry choices from
logical M/N/K, output tile count and measured work thresholds. It prefers
64x64x32 whenever N%64=0, K!=1, K%32=0 and M%64!=1; smaller and incompatible
shapes use the measured K=8 M/N tiers, and newly supported N/K tails
conservatively select 16x16x8. The policy and concrete selected tile are in
plan, scheduler and cache identity, and post validation recomputes it.

The launch is `ceil(M/tileM) * ceil(N/tileN)` AIC blocks, with checked arithmetic
and the existing 65,535-block limit. For each tile, `mm = min(tileM, M - m0)` and
`nn = min(tileN, N - n0)`. The shared kernel passes valid M to GM-to-L1,
L1-to-L0A, Mmad and Fixpipe; valid N bounds the GM copy and Fixpipe output. B
uses `ceil(nn/16)` fractals, including one partial final fractal. L0C uses fixed
`tileM` row spacing and Fixpipe uses logical `N` as destination stride. Only
logical A/B extents are copied and only logical C elements are stored.

L0C fractal outputs use a fixed `tileM` row stride, and Fixpipe receives that
same `srcStride`. The previous `mm`-based multi-fractal offset caused ACL 507015
on partial-M 32x32 tiles; fixed tile-M spacing corrected it. L1/L0 buffers retain
their selected full-tile capacities, but no GM padding or logical-shape change is
needed. On a K tail, `InitConstValue` zeros full A/B L1 tiles before valid-extent
copies; on an N-only tail it zeros B. This covers every element full-K Mmad can
consume and makes all padding exactly zero without changing ascending K order.
A tail-only PIPE_MTE2 barrier precedes copying; existing PIPE_ALL drains remain.
Generated aligned shapes compile with `CUBE_ALIGNED_NK=1`, removing tail work.

K16/K32 still decline M%64=1 with K!=1 because the hardware produced a wrong
one-row tail. They now decline all N/K tails, including K=1: the explicit local
zero-fill experiment failed six K16 no-host-padding cases, so neither larger-K
geometry relies on the old incidental K16/K=1 contents or K32 host padding.

The tail policy, logical shape, selected tile, launch geometry and derived memory
sizes are included in plan and scheduler/cache identity. Post validation also
requires the original whole-parameter `M*K`, `K*N`, and `M*N` extents and
row-major affine addresses. Conservative synchronization remains unchanged.

Single-buffered resource requirements are derived from the selected geometry:
L0B holds one 16x8 f32 B fractal at a time regardless of tile N, while L1 holds
both full input tiles and L0C holds the full output tile.

| Tile | L1 A+B | L0A | L0B | L0C |
|---|---:|---:|---:|---:|
| 16x16x8 | 1,024 B | 512 B | 512 B | 1,024 B |
| 32x32x8 | 2,048 B | 1,024 B | 512 B | 4,096 B |
| 64x32x8 | 3,072 B | 2,048 B | 512 B | 8,192 B |
| 32x64x8 | 3,072 B | 1,024 B | 512 B | 8,192 B |
| 64x64x8 | 4,096 B | 2,048 B | 512 B | 16,384 B |
| 64x64x16 | 8,192 B | 4,096 B | 1,024 B | 16,384 B |
| 64x64x32 | 16,384 B | 8,192 B | 2,048 B | 16,384 B |

All fit the validated target. The native sweep passed 41 variant/shape
combinations and generated prepared replay passed every exposed tile, including
M tails, K=1, rectangular outputs and composition. The partial-M 32x32 ACL
507015 failure was fixed before any claim of support; no requested variant was
rejected after the stride correction.

Native validation passed for M=1/15/16/17/31/32/33/65/2750, N=15/16/17/31/32/
33/47/63/64/65, K=1/2/7/8/9/15/16/17/31/32/33/63/64/65, rectangular and
multi-block cases. The no-host-padding baseline suite covered 31 shapes; each
other K8 tile passed ten more. Every case passed original/changed references,
full-output sentinels and 20 alternating bit-exact replays. Generated prepared
plans passed explicit baseline tails, every other K8 geometry, automatic-v5
selection, and fused matmul+SiLU with exact `M*N` temporaries. Unit M/N output
recognition is now validated through production graphs rather than inferred from
native or synthetic specs; see the unit-axis paragraph below.

Prepared, synchronized real-FFN matmul results (all passed original/changed f64
references and 20 bit-exact stress replays) were:

| Tile | Expansion `2750x3072x768` | Contraction `2750x768x3072` |
|---|---:|---:|
| 16x16x8 | 67.548 ms, 192.1 GFLOP/s | 64.098 ms, 202.4 GFLOP/s |
| 32x32x8 | 19.645 ms, 660.5 GFLOP/s | 18.523 ms, 700.5 GFLOP/s |
| 64x32x8 | 11.191 ms, 1,159.5 GFLOP/s | 10.951 ms, 1,184.9 GFLOP/s |
| 32x64x8 | 12.444 ms, 1,042.7 GFLOP/s | 12.271 ms, 1,057.5 GFLOP/s |
| 64x64x8 | 7.000 ms, 1,853.7 GFLOP/s | 6.938 ms, 1,870.3 GFLOP/s |
| 64x64x16 | 3.678 ms, 3,528.3 GFLOP/s | 3.620 ms, 3,584.3 GFLOP/s |
| 64x64x32 | **1.974 ms, 6,574.3 GFLOP/s** | **1.913 ms, 6,783.6 GFLOP/s** |

Fresh 64x64x8 repeats were 7.009/6.942 ms. Complete FFN times for the five K=8
M/N variants were 131.70, 38.133, 22.130, 24.690 and 13.922 ms. K16 measured
7.274 ms and K32 measured 3.8704/3.8701 ms in fresh explicit runs. Automatic-v2
originally selected K32 and measured **3.8675 ms, 6.710 TFLOP/s**. After the
schema-v6 tail changes and compile-time aligned fast path, automatic-v3 measured
3.8727 ms. The automatic-v4 unit-axis recognition run measured
**3.8729 ms, 6.701 TFLOP/s**, with identical 64x64x32 tiles, 2,064/516 blocks,
two logical kernels, three children and full correctness/stress validation.
Schema-v7 automatic-v5 retained those choices and measured **3.8668 ms / 6.712
TFLOP/s** over 20 Criterion samples after the dtype extension, within noise of
that reference. Full-size standalone Vector SiLU was 61.4 us.
Detailed crossover tables, block counts, analytic rereads and composition
comparisons are in [ascend_performance_plan.md](ascend_performance_plan.md).
Double buffering was not implemented: the permitted scope exit was taken after
the simpler K32 single-buffered variant delivered a large stable win, so no
overlap is claimed. K64, further FFN-only tuning and larger-K tail diagnosis
remain separate follow-ups.

Production unit-output matmuls previously lost M/N through 1-D broadcast
construction, final vector/scalar reshapes and extent-1 range elimination; K=1
was also discarded by the tensor REDUCE constructor. The current target-neutral
pipeline retains those axes internally, marks rangeify extent-1 RANGEs as
`TAG_UNIT_AXIS`, and preserves the source iteration space through realized
unit-removing reshapes. Public vector/scalar shapes are unchanged. Shared
analysis projects only a missing unit M/N in the canonical `[M,N]` output
suffix with operand and reduction membership proved; any batch prefix is retained. An absent address
coefficient is accepted only for an extent-1 axis, where its coordinate is zero.
Unclaimed graphs release the marker before generic scheduling, and existing
NVIDIA/explicit-TC trials do not acquire unit axes.

Automatic-v4 selects 16x16x8 for every unit M/N/K shape. Generated Cube replay
passed 1x1x1, 1x1x7, 1x1x8, 1x16x8, 16x1x8, 1x47x7, 17x1x9, 17x47x7,
17x16x1, 16x16x1, 1x64x32, 65x1x32, 2750x1x16, 1x2750x16 and aligned
regressions. Actual 1-D vector-matrix, matrix-vector and scalar-dot forms also
passed. Every accepted case had original/changed references, full-output
sentinel checks and 20 alternating bit-exact replays. Seven fused unit/tail
matmul->SiLU cases each used one logical Cube->Vector sequence with an exact
`M*N` temporary. Scalar reductions, elementwise product reductions without
two-axis output provenance and squeezed elementwise graphs were not claimed;
Cube-disabled generic replay also passed. Noncanonical output orders, arbitrary
views and ambiguous multi-writer claims still decline.

### FP16/BF16 Cube inputs with f32 accumulation

Schema v7 accepts same-dtype `f16 x f16 -> f16` and `bf16 x bf16 -> bf16`
matmuls, with f32 L0C accumulation, through the existing shared analyzer and
physical-plan path. Automatic-v5 conservatively selects **16x16x16** for both;
`SVOD_ASCEND_CUBE_TILE=16x16x16` selects the same contract explicitly. Mixed
inputs, 16-bit accumulators, implicit f32 outputs, other dtypes and other 16-bit
geometries decline. Explicit `matmul_with(...).dtype(Float32)` therefore keeps
ordinary execution rather than acquiring an implicit output cast. The f32 tile
rules and HF32-disabled mode are unchanged.

The target-specific evidence is in CANN's
`asc/impl/basic_api/dav_c220/kernel_operator_mm_impl.h` (16-bit Mmad and LoadData),
`kernel_operator_fixpipe_v2_impl.h` (f32 conversion targets), and
`asc/impl/basic_api/kernel_operator_mm_check.h` (K0 and alignment checks).
The 32-byte input fractal has K0=16 for 16-bit inputs instead of f32 K0=8. The
shared C++ implementation is templated on the real input/output types; Nd2Nz and
LoadData use those types, Mmad is `float <- input,input`, and L0C allocation and
all resource accounting remain byte-based. L1 A and B each use 512 B, L0A 512 B,
one L0B fractal 512 B, and the 16x16 f32 L0C tile 1,024 B. `InitConstValue`
zeroes typed L1 padding. In addition to N/K-tail initialization, a 16-bit M tail
zeroes A and rounds the LoadData M extent up to 16 while Mmad and Fixpipe retain
valid logical `mm`. Fixpipe uses `F322F16` or `F322BF16`, fixed f32 L0C source
spacing, logical output strides, and valid M/N only. Fully aligned 16-bit tiles
do not pay the local zero-fill.

Ordinary `Tensor::matmul` exposes the same input/output dtype and f32
accumulator. Fixpipe conversion matched Svod's host round-to-nearest-even
reference at tested FP16/BF16 midpoint cases, including overflow and subnormal
rounding. Signed zero, NaN, infinities and cancellation cases passed; NaN payload
bits are not part of the host comparison, while same-input replay is bit-exact.
Mmad does not insert a separate 16-bit product rounding before its f32
accumulation, and CANN's internal tile accumulation order is not specified, so
bitwise equality with every generic scalar evaluation is not promised.

Native logical-unpadded-K screening passed nine shapes per dtype, including
1x1x1, K=1, aligned/multi-tile, unit M/N and combined M/N/K tails. Generated
prepared plans passed 12 boundary shapes per dtype through actual production
graphs, three actual rank-1 forms per dtype, a case distinguishing f32 from
repeated 16-bit accumulation, and the special-value/rounding matrix. Every case
had original/changed references, complete sentinel checks and 20 alternating
bit-exact stress replays. The post pipeline may rewrite the retained semantic
16-bit cast into UInt16 storage and scalar conversion IR; post validation still
requires the unique original whole PARAM, exact row-major affine index, selected
dtype contract and physical chain. The emitted AIC kernel does not execute that
scalar conversion IR. FP16/BF16 matmul->SiLU does not form a Cube->Vector
sequence while Vector SiLU remains f32-only.

Synchronized prepared replay with 200 timed iterations measured:

| Input/accumulator/output | Shape | Tile / AIC blocks | Median | Throughput |
|---|---|---|---:|---:|
| f16 / f32 / f16 | 64x64x64 | 16x16x16 / 16 | 92.468 us | 5.670 GFLOP/s |
| f16 / f32 / f16 | 256x256x256 | 16x16x16 / 256 | 198.876 us | 168.720 GFLOP/s |
| f16 / f32 / f16 | 2750x3072x768 | 16x16x16 / 33,024 | 35.876 ms | 361.692 GFLOP/s |
| f16 / f32 / f16 | 2750x768x3072 | 16x16x16 / 8,256 | 32.822 ms | 395.346 GFLOP/s |
| bf16 / f32 / bf16 | 64x64x64 | 16x16x16 / 16 | 92.472 us | 5.670 GFLOP/s |
| bf16 / f32 / bf16 | 256x256x256 | 16x16x16 / 256 | 201.181 us | 166.788 GFLOP/s |
| bf16 / f32 / bf16 | 2750x3072x768 | 16x16x16 / 33,024 | 35.863 ms | 361.822 GFLOP/s |
| bf16 / f32 / bf16 | 2750x768x3072 | 16x16x16 / 8,256 | 32.838 ms | 395.159 GFLOP/s |

These are conservative correctness-first numbers, not comparisons of equivalent
f32 and 16-bit numerical contracts or claims of peak Cube throughput. No larger
16-bit tile, double buffering or dtype-specific performance search is exposed.

### Canonical batching, broadcast and owned output regions

Cube schema v8 extends the same f32/f16/bf16 plans to canonical static
`[batch..., M, K] x [batch..., K, N]` graphs, including rank-1 operands and any
ordered batch-prefix broadcast. Shared analysis uses the canonical output suffix
to distinguish M/N from batch: a prefix axis used by only one operand becomes an
explicit `OperandAxis::Broadcast`, not another M/N axis. Existing noncanonical
multi-axis recognition is unchanged. Scalar and broadcast reductions without
canonical M/N ownership continue declining.

The target independently proves the flattened A/B/C affine addresses. A and B
have one stride per output batch axis; a zero stride is legal only for an
analyzer-marked broadcast axis (or a unit axis whose coordinate is always zero).
Nonzero strides follow reverse output-batch order over that operand's
nonbroadcast axes. C uses canonical contiguous batch strides. `lda=K`,
`ldb=parent_N`; the output has a separate `ldc=parent_N`. Dynamic or empty
extents, transposes, padded/noncanonical views, mixed dtypes, aliases and
noncanonical output order decline before claim.

A physical block maps to `flat_batch = block / tiles_per_batch`, then to an N-
fastest M/N tile. Batch coordinates are decoded in reverse row-major order and
A/B/C base offsets use 64-bit element arithmetic. Batch products, per-batch tile
products, logical allocation sizes and the 65,535-block ceiling use checked
arithmetic. Product-one batch addressing is elided from device code. Ordinary
unbatched, unsliced plans preprocess to the prior shared-kernel body; generalized
addressing does not alter their GM copies, constructor, launch loop or Fixpipe.

For sliced outputs, `CubeShape` contains owned M/N/K extents while
`CubeAddressing` contains M/N origins, parent M/N and per-matrix/batch strides.
The C base is `batch + M_origin*ldc + N_origin`; A and B use the same M/N origins
and their own canonical strides. Launch covers only the owned region, and
Fixpipe writes valid owned M/N with parent `ldc`. Each Cube program accepts one
output owner; a sink with multiple matmul candidates or ambiguous/overlapping
ownership is not claimed as one program. Independent output owners remain
separate ordinary kernels. Ordered K ranges still contribute to one accumulator;
split-K partial outputs, atomics and a second reduction stage are not supported.

All batch extents, flattening order, A/B/C strides, origins, parent extents,
broadcast policy and dtype/tile/padding choices join schema-v8 source and cache
identity and are rechecked after post passes. Existing f32 automatic-v5 uses the
per-matrix M/N/K thresholds unchanged; 16-bit plans remain 16x16x16. Cube->Vector
SiLU composition remains f32-only, with temporary extent `batch_product*M*N`.

Generated prepared-plan validation on Ascend910B3 covered f32, f16 and bf16 for
batch 1, 2 and 3, two batch axes, `16x16x8`, `17x47x7`, whole and partial A/B
broadcast, zero/nonzero stride combinations, batched scalar and actual rank-1
forms. Every case checked each batch against original and changed host inputs,
filled the complete output with sentinels and passed 20 alternating bit-exact
replays. Sliced production assignment graphs passed combined M/N, N-only with
`ldc > owned_N`, and full-width M-only ownership for f32, plus combined M/N
ownership for both 16-bit dtypes. Elements outside the owned region retained a
known parent pattern. Existing aligned, unit, tail, 16-bit special-value and
round-to-nearest-even suites also passed in the consolidated run.

During investigation, FP16 K=1 intermittently returned `0x7fff` in both generated
and native replay, including an A/B run with the committed kernel body. Three
subsequent fresh native runs and the complete generated suite passed unchanged;
this is recorded as an intermittent platform/baseline observation, not as proof
that a failing variant is correct. No synchronization was changed.

The schema-v8 default FFN retained Cube->Vector->Cube, 64x64x32 tiles and
2,064/516 blocks. Changed-input and 20 stress validation passed; 20 Criterion
samples measured **3.8672 ms / 6.711 TFLOP/s**, statistically unchanged from the
3.8668 ms schema-v7 reference.

### Ordered Cube and Vector programs

Eligible fused matmul+SiLU logical kernels now lower to separate AIC Cube and
AIV Vector programs through one composite physical claim. This is not a mixed
`__cube__`/`__vector__` entry: each child has its own fatbin, function handle,
launch geometry and ABI. The prepared runtime submits both on the existing
in-order ACL stream without a host wait between them. Completion means the final
child completes. Backend graph capture is not required and currently declines
sequence aggregates.

The Cube child writes an f32 device temporary and Vector SiLU consumes it. The
allocation is owned by each prepared `ExecutionPlan`, not by either loaded
program or the process-global kernel cache, so replay does no allocation and
replicated plans receive independent scratch. Producer/consumer order is part of
the sequence identity. The composite remains restricted to static, row-major f32
Cube geometries with the K8 arbitrary-M/N/K and larger-K restrictions above,
together with the existing exact Vector SiLU region. Its temporary always has
the logical `batch_product*M*N` extent. Unsupported graphs retain ordinary execution.

Hardware validation included automatic matmul+SiLU and the default small
Conformer FFN graph, changed inputs, sentinel-filled outputs and 20 alternating
bit-exact replays. Measured synchronized times were 36.8 us for
`32x48x16` matmul+SiLU and 50.1 us for `BT=16 D=16 FF=32` FFN. These are ordered
separate-engine programs, not evidence for intra-kernel AIC/AIV synchronization
or general matmul support.

The original 16x16x8 default FFN at `BT=2750 D=768 FF=3072` also passed full
original/changed f64 host-reference checks and 20 alternating bit-exact replays. Its two logical
kernels contain three physical programs: Cube with 33,024 blocks, persistent
Vector SiLU, then Cube with 8,256 blocks. Synchronized prepared replay measured
132.46 ms and 195.9 GFLOP/s. The intermediate allocation remains exactly
2750*3072 f32 elements. An aligned BT=2752 fresh-process comparison used the
same 33,024/8,256-block paths, passed the same validation, and measured 131.71 ms
and 197.2 GFLOP/s; the M=2750 tail therefore cost about 0.6% throughput in this
pair.

## Reusable Prior Art

- [AscendNPU IR / HIVM](https://github.com/Ascend/AscendNPU-IR): explicit GM/UB/L1/L0
  address spaces, Vector/Cube/MTE operations, events and multi-buffer pipelining.
- [TileLang Ascend](https://github.com/tile-ai/tilelang-ascend): concrete physical
  memory planning, liveness-based reuse and automatic synchronization passes.
- [PTO ISA](https://github.com/hw-native-sys/pto-isa) and
  [PTOAS](https://github.com/hw-native-sys/PTOAS): typed tiles, layouts, event tokens
  and a tile-level lowering route.
- [Triton Ascend](https://github.com/triton-lang/triton-ascend): Linalg/AscendNPU IR
  integration and toolchain-version handling.
- [DeepJIT](https://github.com/deepseek-ai/DeepJIT): independent Ascend C compile,
  cache, load and launch infrastructure through ACL.

These projects validate the direct-compiler approach. They are design
references, not reasons to replace Svod's graph IR or runtime.

## Remaining Unknowns

The following require experiments, not more assumptions:

- Effective HBM bandwidth, Vector/Cube throughput and optimal tile sizes.
- BiSheng's actual machine instructions for current scalar kernels and for new
  explicit vector/Cube kernels. Use `msobjdump` for ELF/section/resource
  inspection and establish a separate supported instruction-inspection or
  profiling route.
- Allocation and view-alignment guarantees needed by each DMA path.
- Exact f32 Cube rounding and numerical differences from scalar accumulation.
- Device timestamp/profiling support for steady-state tuning.
- Block scheduling fairness and whether particular persistent-kernel schemes
  interact badly with other work.
- Which fused graphs benefit from Cube/Vector fusion after GM exchange, L2 caching
  and synchronization costs are included.

Compilation success alone does not establish a legal or fast physical plan.
Hardware tests remain mandatory for pipeline synchronization and tails.
