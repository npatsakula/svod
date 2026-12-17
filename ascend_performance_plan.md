# Ascend Performance Implementation Plan

## Goal

Make Svod-generated Ascend kernels use the 910B's block parallelism, Vector
units, on-chip memory and Cube units while preserving the validated scalar
backend as a per-kernel correctness fallback.

Svod will continue to own graph optimization, fusion, scheduling, physical
planning, source generation, memory planning and prepared-plan execution. CANN
remains the device compiler and low-level runtime boundary. Do not introduce GE,
`aclnn`, OPP or another vendor graph/operator executor.

Read [ascend_hardware_notes.md](ascend_hardware_notes.md) before implementation.
The validated correctness baseline and its hardware test results are recorded in
[ascend_backend_plan.md](ascend_backend_plan.md).

## Architectural Finding

The current performance problem is larger than scalar arithmetic: ordinary
Ascend graph kernels launch one block. The existing generic GPU scheduler does
not create an SPMD axis for Ascend, generic devectorization removes shaped
operations, and the renderer accesses GM scalar-by-scalar.

The main addition is therefore **Ascend physical execution planning**. It has two
distinct insertion levels:

```text
Svod graph IR
  -> existing logical optimization and fusion
  -> optional graph restructuring for workspaces/layouts/multiple kernels
  -> rangeify, kernel graph and pre-schedule
  -> per-kernel Ascend eligibility and physical planning
  -> Ascend C dataflow and instruction generation
  -> existing BiSheng/fatbin/ACL path
```

Decisions that change kernel count, GM workspaces, layout-conversion CALLs or
cross-kernel dependencies must happen before
`try_get_kernel_graph`/`create_pre_schedule` in the tensor scheduling pipeline.
Single-kernel launch, tile and on-chip planning can use the final Ascend matcher
before canonical `ProgramInfo` is computed.

Increasing `upcast_max`, enabling generic LOCAL scheduling, adding a `TensorCore`
table entry, or tuning the current one-block launch count cannot solve this.

## Settled Design Constraints

1. **One backend with explicit execution modes.** Use automatic selection among
   Vector, Cube and scalar lowering. Scalar selection must also be available as
   a diagnostic override. Eligibility failure selects scalar; a device launch or
   synchronization failure must not be hidden by silently retrying another path.
2. **A target-specific physical plan.** Describe execution engine, block/work
   mapping, tile extents and valid regions, address spaces, layouts, operations,
   memory effects, buffer slots, synchronization and workspace requirements.
   Keep it serializable and deterministic so it can participate in cache and BEAM
   identities.
3. **Ascend-specific physical operations.** Do not force UB/L1/L0 into generic
   workgroup-local semantics or Cube into thread-distributed `Wmma`. Reuse generic
   IR facilities only where their semantics already match.
4. **Correct synchronous dataflow before overlap.** Start with one UB tile per
   input/output and explicit CopyIn/Compute/CopyOut ordering. Add double buffering
   only after slot lifetimes and event dependencies are correct.
5. **Explicit workspace ownership.** GM partials and multi-kernel dependencies
   introduced by graph restructuring must be introduced before
   `try_get_kernel_graph` and `create_pre_schedule`. A physical sequence instead
   declares its private temporaries in the finalized sequence contract; each
   prepared `ExecutionPlan` allocates and owns them through the ordinary device
   allocator. Do not hide mutable workspace state in `AscendProgram` or share it
   through the global kernel cache.
6. **Measure every stage.** Compare generated kernels with equivalent native
   Ascend C kernels on the same 910B3. Preserve numerical correctness and include
   tails, dynamic shapes and replay in every milestone.

## Physical Plan Contents

The implementation may refine names and representation, but must preserve these
semantics:

| Area | Required information |
|---|---|
| Execution | Vector, Cube or mixed entry; AIC/AIV ratio where applicable |
| Launch | Block count, block-to-tile mapping, persistent loop bounds |
| Tiles | Static capacities, symbolic valid extents, axis order and layout |
| Storage | GM/UB/L1/L0A/L0B/L0C views, sizes, offsets, alignment and lifetimes |
| Operations | DMA, Vector ALU/reduction, `Mmad`, Fixpipe and scalar operations |
| Effects | Read/write sets, pipeline class, aliasing and ordering dependencies |
| Pipelining | Buffer slots, producer/consumer events, prologue/steady-state/drain |
| ABI | Tensor/scalar arguments, dynamic dimensions and global workspaces |
| Identity | SoC, toolchain, plan format, tile/layout choices and numeric options |

For the first vector milestones, this plan can remain an Ascend-internal lowering
representation rather than a new public graph IR. Global graph rewrites are still
required when introducing additional kernels or GM workspaces.

## Milestone 0: Baseline and Inspection

### Work

- Follow existing benchmark conventions and dependencies; measure f32 addition,
  sum reduction and matmul at small and large shapes.
- Separate first execution/compilation from prepared-plan replay. Report kernel
  time, end-to-end time, GB/s or TFLOP/s as appropriate.
- Measure staged H2D writes and D2H reads independently of device computation.
- Build equivalent native Ascend C reference kernels for the same operations.
- Save generated Ascend C and inspect fatbin ELF images, sections and resources
  with `msobjdump`; do not infer machine vectorization from source or container
  inspection alone. Establish a supported instruction-disassembly or profiling
  route where available, and record any inspection gap explicitly.
- Query and record actual AIC/AIV resources and relevant target limits rather than
  hardcoding 40/20 as universal Ascend constants.

### Exit criteria

- Reproducible baseline tables identify dispatch, copy and kernel costs.
- Native reference kernels produce correct results and provide performance
  yardsticks.
- Benchmark and inspection commands work on the CANNLab machine and are recorded
  with the relevant source changes.

## Milestone 1: Physical-Plan Skeleton and Vector F32 Addition

### Work

- Add the target kernel router and a minimal physical-plan representation covering
  one flattened contiguous f32 elementwise region.
- Introduce block parallelism before canonical `ProgramInfo` computes launch and
  ABI metadata. The existing final renderer matcher is a candidate insertion point;
  validate that it is sufficient rather than enabling generic SIMT scheduling.
- Generate a persistent block/tile loop using `GetBlockIdx()` and `GetBlockNum()`.
- Generate the real Vector dataflow:

  ```text
  GM -> aligned UB input tiles -> vector Add -> UB output tile -> GM
  ```

- Begin with one buffer per tile and explicit synchronization. Use a calibrated
  one-wave block count as the initial candidate, not a hardcoded optimum.
- Handle aligned full tiles and lengths that are not multiples of the vector/DataCopy
  granularity. Initially, an explicit scalar tail is acceptable when its ordering
  with DMA/Vector work is correct.
- Leave broadcast-heavy, gathered, unaligned or otherwise unproven graphs on the
  scalar path.

### Verification

- Parity with the scalar backend for empty, tiny, aligned, unaligned, tail and large
  inputs, including non-zero view offsets.
- Repeated prepared-plan replay with changed inputs and dynamic lengths.
- ELF/section/resource inspection validates the emitted artifact. Use the
  instruction-inspection or profiling route established in Milestone 0 where
  available; container inspection alone does not prove Vector/DMA instructions.
- Performance is reported against both the old kernel and native Ascend C Add.

### Gate

Do not generalize the planner until this vertical slice is correct and its generated
source, physical plan, launch geometry and binary have been inspected.

## Validated Milestone 0–1 Results

The benchmark harness is `tensor/benches/ascend.rs`. It verifies outputs against
an f64 host reference, distinguishes synchronized execution from host enqueue,
and separately measures changed-input replay, copies, readback and preparation.
Use `SVOD_ASCEND_VECTOR=0` for the old one-block addition baseline; the default
uses vector lowering. Sum and matmul remain scalar at this stage.

CANN 9.1 / 910B3 measurements below are medians with a warm object cache. Svod
`execute` and native `exec` include launch plus stream synchronization and no
readback. Bandwidth counts three f32 tensors. Scalar and vector runs used the
same shapes, ten samples, one-second warm-up and two-second measurement windows.

| Elements | Scalar execute | Vector execute | Native Ascend C exec | Vector bandwidth |
|---:|---:|---:|---:|---:|
| 1 Ki | 117.5 us | 28.1 us | 26.1 us | 0.44 GB/s |
| 64 Ki | 1.346 ms | 29.4 us | 28.3 us | 26.8 GB/s |
| 1 Mi | 88.7 ms | 30.8 us | 50.6 us | 408 GB/s |
| 4 Mi | 358.6 ms | 38.5 us | 69.4 us | 1,308 GB/s |
| 64 Mi | 5.686 s | 703.8 us | 740.3 us | 1,144 GB/s |

The native yardstick is a direct Ascend C TPipe/TQue f32 kernel with one buffer,
8192-element tiles and at most 40 AIV blocks, launched through the same ACL
binary/argument APIs. It is a reference, not a tuned performance ceiling. The
working sets through 4 Mi elements fit in the 192 MiB L2; the 64 Mi point has a
768 MiB working set. HBM peak remains unmeasured, so these numbers do not claim
a fraction of theoretical peak.

Measured consequences:

- Scalar-to-vector speedups range from 4.2x at 1 Ki elements to approximately
  8,000x at 64 Mi; the old scalar path sustains only about 142 MB/s.
- Small shapes are bounded by a roughly 26–30 us launch/synchronization floor.
- Svod's vector kernel is at the native yardstick at 64 Mi and faster than this
  particular reference configuration at 1–4 Mi elements.
- Staged Svod copies reach approximately 5.3–7 GB/s, versus 25–28 GB/s for the
  native direct `aclrtMemcpy` reference. Copies now dominate end-to-end transfer
  cases; this is a later runtime milestone, not a reason to retune the vector
  arithmetic without evidence.

Correctness validation on the final recognizer included tiny/tail/multi-tile
sizes, dynamic lengths with changed-input replay, odd view offsets and transposed
inputs falling back to scalar, scalar-mode parity, and 450 final post-review tail
stress replays. The earlier 1,200-iteration stress run also passed before the
recognizer was tightened. Host codegeneration has 28 focused Ascend-plan tests,
including host execution through an alignment/bounds-checking Ascend C mock.
`svod-codegen` passed 480 tests and the schedule optimizer group passed 492.

The focused Ascend device suite passed 61 tests during this implementation. A
broad tensor run's 37 failures were reproduced unchanged with the new files
reverted; they are pre-existing device-selection/host-assumption failures, not
vector regressions. The unrelated host Whisper fixture failure remains as
recorded in `ascend_backend_plan.md`.

Raw benchmark logs are under `/tmp/ascend_add_*` on the CANNLab machine, and the
native reference is `/tmp/ascend_native_add/`; these are diagnostic artifacts,
not repository dependencies.

## Milestone 2: General Contiguous Elementwise Lowering

### Work

- Extend physical-plan construction from addition to fused elementwise expressions
  whose indexing, dtypes and alignment can be proven legal.
- Represent per-operation dtype support explicitly; do not assume all Vector APIs
  accept the same types.
- Add masked or padded tails where they improve performance without weakening
  correctness. Preserve scalar fallback for arbitrary views and irregular control
  flow.
- Add per-address-space resource calculation, 32-byte rounding, liveness and alias
  checks. Reject plans that exceed effective UB capacity before compilation;
  mixed-kernel plans must include target-specific reserves rather than assuming
  the entire normal UB region is allocatable.
- Include the physical-plan version and all tile choices in optimizer/compiler cache
  identities.

### Verification

- Differential tests against scalar kernels across fused expressions, broadcasts,
  views and symbolic dimensions.
- Resource-boundary tests around UB capacity and tile-size limits.
- Benchmarks establish when the vector path is beneficial; keep a measured fallback
  for cases where it is not.

### Validated Add/Mul Region and Production Replay Results

Commits `b1d1088b`, `cf1e6413`, `ca5e3f71` and `2a7d0922` extend the existing
Ascend benchmarks and lower contiguous f32 Add/Mul regions through the ordinary
physical-planning/rendering hooks. The planner accepts only ungated,
identity-indexed global f32 loads and Add/Mul expression nodes. It owns the
operation sequence, distinct-input count, launch/tile choices and 32-byte-rounded
UB usage. Non-root results use `TBuf` temporaries; unsupported indexing, dtypes,
aliasing, operations and over-capacity regions remain scalar. Physical-plan
version 3 and the operation/input identity are embedded in generated source.

The benchmark realizes inputs and prepares/compiles plans outside timing.
`execute` replays the prepared `ExecutionPlan` and synchronizes the output
stream. Changed-input uploads, enqueue-only submission, transfers, readback and
cached preparation are separate measurements. Criterion used ten samples,
one-second warm-up and two-second measurement windows on the 910B3 with CANN
9.1.0. The paired modes below ran in the same fresh process; values are absolute
medians, not Criterion cross-mode change estimates.

For `(a + b) * c`, the fused plan uses one Vector kernel. The explicit
`contiguous()` baseline uses separate Vector Add and Mul kernels and writes the
intermediate to GM. Both execute through prepared-plan replay.

| Elements | Fused kernels / execute | Unfused kernels / execute | Fused / unfused enqueue-only |
|---:|---:|---:|---:|
| 1 Ki | 1 / 30.1 us | 2 / 40.5 us | 14.0 / 25.1 us |
| 64 Ki | 1 / 30.0 us | 2 / 41.8 us | 14.0 / 25.5 us |
| 163,841 | 1 / 30.5 us | 2 / 40.8 us | 14.3 / 25.1 us |

Before region support, the fused 1 Ki graph was one generic-scalar kernel at
226.4 us and the boundary version was Vector Add plus scalar Mul at 127.9 us.
The first hardware run after fusion completed in 28.7 us; the final committed
full-mode run above confirms the result. At 1 Ki, changed-input replay was
119.5 us fused versus 136.3 us unfused, and execute-plus-readback was 42.1 us
versus 55.8 us. Large changed-input runs are upload-dominated (445.5 us versus
449.1 us at 163,841 elements).

Original and changed inputs passed f64 host-reference checks with sentinel-filled
outputs. Every physical plan also passed 20 alternating changed-input stress
replays. Additional hardware runs covered the 1003-element scalar tail and the
persistent 163,841-element case (40 blocks, 4096-element tiles, 81,920 UB bytes).
All 506 `svod-codegen` tests passed. Clippy could not run because that component
is not installed in the Rust toolchain.

The same benchmark measures matmul epilogues at `32x48x16`. `fused` is the current
single generic-scalar kernel; `sequence` inserts a normal graph materialization
boundary and uses separate physical kernels. No mixed-engine fusion is hidden in
either mode.

| Epilogue | Fused generic execute | Prepared sequence | Sequence path | Fused / sequence enqueue-only |
|---|---:|---:|---|---:|
| Matmul + full-size bias | 126.9 us | 40.9 us | Cube + Vector Add | 94.9 / 25.8 us |
| Matmul + SiLU | 181.3 us | 132.1 us | Cube + generic scalar SiLU | 150.2 / 99.6 us |

Changed-input replay was 224.9 us versus 136.4 us for fused/sequence bias and
243.3 us versus 201.0 us for SiLU. The clean physical-kernel sequences therefore
outperform the fused generic kernels despite GM exchange. Reduced kernel count
alone is not evidence for mixed-engine fusion, and none was implemented. SiLU
itself remains generic scalar at 96.1 us for 1 Ki elements; adding its
Exp2/Reciprocal/scalar-Mul decomposition to Vector regions is the next
highest-value elementwise optimization.

The Conformer FFN benchmark now synchronizes every replay and validates original
and changed inputs plus 20 stress replays. For `BT=16, D=16, FF=32`, heuristic
mode prepared two kernels (generic matmul+SiLU, then Cube) and completed in
88.8 us, or 0.369 GFLOP/s. This small synchronized result is not a measurement of
the default model shape. The optional Beam configuration remained unavailable
because of a worker renderer-identity mismatch; `FFN_CONFIGS=heuristic` selects
the validated configuration explicitly.

Raw logs are `/tmp/svod_ascend_chain_fused.log`,
`/tmp/svod_ascend_epilogues.log` and `/tmp/svod_conformer_ffn_validated.log`.

### Validated Vector SiLU Results

Commit `a07249e0` adds a pre-decomposition physical rewrite for Svod's exact
`x * reciprocal(1 + Exp2(x * -log2(e)))` graph. This is necessary because the
ordinary Ascend transcendental pass otherwise expands Exp2 before the Vector
region matcher runs. The claimed operation is preserved as a typed
`svod.ascend.vector.silu` custom expression inside the existing tiled IR; Add/Mul
lowering and unsupported-graph fallback are unchanged. Physical-plan version 4
records the new choice.

CANN 9.1's advanced f32 `Silu` primitive is supported on `dav-2201` and lowers to
`Muls(-1) -> Exp -> Adds(1) -> Div`. It needs only input and output UB tiles.
The scalar tail retains Svod's `xexp2` polynomial, overflow/underflow handling,
NaN handling and reciprocal formulation rather than introducing an unproven
`expf` call. The pre-decomposition hook participates in renderer cache identity.

Prepared replay on the 910B3 produced these synchronized results:

| Case | Previous physical result | Vector SiLU result | Vector enqueue-only |
|---|---:|---:|---:|
| Standalone SiLU, 1 Ki | 96.1 us generic scalar | 29.3 us | 13.2 us |
| Standalone SiLU, 1003 elements | not measured | 29.1 us | 13.5 us |
| Matmul + SiLU, `32x48x16` | 132.1 us Cube + generic scalar | 42.5 us Cube + Vector | 26.4 us |

At 1 Ki, changed-input SiLU replay was 62.9 us and execute plus readback was
43.5 us. The signed-input matmul+SiLU suite's one generic-scalar kernel took
187.0 us, so the clean two-kernel physical sequence remained much faster despite
GM exchange. No mixed-engine fusion was added.

Validation covered positive and negative values, signed zero, small and large
magnitudes, Exp overflow/underflow, NaN, positive/negative infinity, aligned and
1003-element tail inputs. NaN and infinities were checked explicitly, and signed
zero was checked by bit representation. Changed inputs and 20 alternating
sentinel-filled stress replays passed for every physical plan. The test suites
passed 1,057 device, 1,891 schedule and 507 codegen tests.

The small Conformer FFN benchmark demonstrates why graph selection matters. Its
default two-kernel graph remains 89.0 us because the first kernel is generic
fused matmul+SiLU and never selects Vector SiLU. Setting
`FFN_MATERIALIZE_SILU=1` inserts ordinary graph boundaries around SiLU and
selects Cube -> Vector SiLU -> Cube in three kernels:

| FFN `BT=16, D=16, FF=32` | Kernels | Synchronized execute | Completed throughput |
|---|---:|---:|---:|
| Default graph | 2 | 89.0 us | 0.368 GFLOP/s |
| Explicit physical sequence | 3 | 55.7 us | 0.589 GFLOP/s |

Both modes passed original/changed host-reference validation and 20 stress
replays. The boundary mode is a benchmark control, not an automatic epilogue
scheduler; production still needs a measured physical-sequence choice for
matmul+SiLU graphs. This is not AIC/AIV mixed-engine fusion.

Raw logs are `/tmp/svod_ascend_silu_final.log`,
`/tmp/svod_conformer_ffn_silu.log` and
`/tmp/svod_conformer_ffn_silu_sequence.log`.

### Validated Automatic Cube/Vector Physical Sequences

The production planner now composes eligible fused matmul+SiLU kernels without
changing generic graph fusion or adding an Ascend scheduler. The logical kernel
receives one composite claim. Its claimed sink contains two target-owned custom
markers around the projected Cube and Vector child sinks; the ordinary post
pipeline traverses that parent once, so each child receives the required passes
once. Finalization unwraps both children and propagates any validation or
rendering error. Neither child can fall back to generic scalar rendering after
acceptance.

The target-neutral contract is `PhysicalExecution::{Program, Sequence}` with
`PhysicalProgramSequence`, ordered child `PhysicalProgramPlan`s, scalar/storage
bindings and fixed-size temporaries. Sequence identity covers the schema,
ordered child identities, program order, temporary dtype/size and access order,
bindings and outer ABI. Every child retains its own PROGRAM, source, binary,
launch and ABI through the existing staged compiler and object cache. The
runtime's `SequenceProgram` submits child programs in order with `wait=false`;
only a synchronous aggregate request waits for the final child. No host
synchronization, vendor graph execution or mixed AIC/AIV entry is involved.

The slice accepts one static, row-major f32 Cube GEMM followed by Svod's exact
SiLU expression when both Cube and Vector planning succeed. The K8 geometries
support independent positive M/N/K tails; larger-K geometries retain their
explicit aligned non-unit-K restrictions below. It uses one f32 temporary of the
logical `M*N` elements, never a padded physical-tile allocation. Cube writes it
as child slot 0 and the flattened contiguous Vector SiLU reads it as child slot
1; the parent ABI still contains only output, A and B. Unsupported dtypes,
layouts, dynamic scalars, unit-output-axis graphs eliminated before shared
matmul analysis, failed UB/resource checks and disabled physical planners
decline without a partial claim. Child
launches are currently static. Sequence-aware
backend graph capture and native linked replay decline to ordinary direct
prepared-plan dispatch.

Each prepared occurrence allocates its temporary through the normal device
allocator with `cpu_access=false`, after the external CALL-to-ABI projection.
The temporary is not host-visible and is never uploaded or read back. It remains
in `ExecutionPlan::buffers` for the plan's lifetime, is rebound on every replay,
and is included in written storage so plan replication forks it instead of
sharing scratch across concurrent replicas.

Prepared, synchronized hardware results on the same 910B3 are:

| Production graph | Previous result | Automatic physical result | Explicit reference |
|---|---:|---:|---:|
| Matmul+SiLU `32x48x16` | 132.1 us Cube + generic scalar | **36.8 us**, one logical kernel / Cube+Vector children | 42.3 us, two logical kernels |
| FFN `BT=16 D=16 FF=32` | 89.0 us, 0.368 GFLOP/s | **50.1 us, 0.654 GFLOP/s**, two logical / three physical | 52.1 us, 0.629 GFLOP/s, three logical / three physical |

An earlier automatic run measured 39.8 us for matmul+SiLU and 53.2 us for the
FFN, so the improvement is repeatable and not based on Criterion's comparison
between differently named modes. The automatic sequence exchanges the same
`2*M*N` temporary GM traffic as the explicit sequence. Its advantage here comes
from physical operator quality and prepared dispatch, not from claiming that
fewer programs execute.

Original and changed inputs passed host-reference checks, sentinel-filled final
outputs had no unwritten elements, and every case passed 20 alternating replays
with bit-exact output for the same input set. Eligible `32x48x16` and the small
FFN selected the expected paths. Before M-tail enablement, `15x48x16` correctly
retained ordinary fused execution. At that stage `32x47x16` and `32x48x7` also
retained it; schema v6 later enabled both through Cube and Cube->Vector. Standalone
Cube (`16x16x1`, `32x48x16`, `64x64x64`), Vector SiLU (1024 and 1003 elements),
and fused/unfused Add-Mul retained their paths and passed validation.

The final M-tail change passed 524 codegen, 1,891 schedule and 1,057 device
tests. Focused runtime runs passed 56 execution-plan, three physical-sequence
and two kernel-cache tests. All 27 tensor schedule-cache tests passed. The
tensor matmul module had 125 passes and 17 failures, all explicitly caused by
the unavailable Clang JIT (16 Clang backend cases and one BEAM candidate); a
broad matmul-name run likewise had 192 passes and 30 missing-Clang failures.
An earlier full runtime run had 353 passes and 19 failures requiring unavailable
Clang/LLVM command-line tools, and an unrestricted tensor run encountered an
unrelated LLVM bf16 selection abort. Clippy and the external clang++ host mock
remain unavailable.

Cube schema v6 supports explicit single-buffered 16x16x8, 32x32x8, 64x32x8,
32x64x8, 64x64x8, 64x64x16 and 64x64x32 plans through
`SVOD_ASCEND_CUBE_TILE=MxNxK`. With that variable unset, automatic policy v3
selects the concrete tile. Invalid or unvalidated geometry is an error rather
than a fallback. The planner launches `ceil(M/tileM) * ceil(N/tileN)` blocks
with checked arithmetic and the existing 65,535-block limit. All five K8 tiles
accept arbitrary positive N/K; K16/K32 retain the restrictions below. Automatic
mode conservatively selects 16x16x8 for N/K tails. Logical shapes are never
padded.

The shared kernel's per-tile `mm` bounds the GM-to-L1 copy, L1-to-L0A transfer,
Mmad and Fixpipe output rows. L0C uses a fixed `tileM` stride between 16-column
fractals, and Fixpipe uses that same source stride. This avoids unaligned Mmad
destinations on partial-M multi-fractal tiles without reading or writing padded
GM rows. The logical shape, selected tile, launch geometry, derived L1/L0 memory
sizes and tail policy are in plan and scheduler/cache identity; post validation
still requires exact logical `M*K`, `K*N`, and `M*N` whole-parameter extents and
affine addresses. Composite temporaries remain exactly `M*N` f32 elements.

Native and generated prepared-plan validation passed partial, aligned,
rectangular, multi-block and K=1 cases through M=2750, with two input sets,
sentinel-filled outputs and 20 alternating bit-exact replays. Automatic fused
matmul+SiLU selected Cube->Vector for `17x16x8` (38.2 us) and `2750x32x16`
(85.4 us); their explicit two-kernel references measured 42.9 and 81.1 us.
N=47 and K=7 fused graphs still used ordinary execution before schema v6.
Unit-M native execution was correct, while the simplified production unit-row
graph remained generic.

The default `BT=2750 D=768 FF=3072` FFN now automatically selects two logical
kernels and three physical children: Cube (33,024 blocks) -> persistent Vector
SiLU -> Cube (8,256 blocks). Prepared, synchronized replay measured **132.46 ms
and 195.9 GFLOP/s**. A separate fresh-process aligned M=2752 run used the same
physical paths and block counts and measured **131.71 ms and 197.2 GFLOP/s**.
Thus the 14-row tail cost about 0.6% throughput here; aligned execution is not
being used as tail correctness evidence. Both shapes passed their full original
and changed f64 host references, final output sentinels and 20 alternating
bit-exact replays. No large-shape generic-scalar performance run was attempted.
Those measurements motivated the following larger-tile sweep. Replay dispatch
profiling remains the main small-shape cost.

### Measured Single-Buffered Cube Tile Sweep

All five variants were compiled and screened through the native shared kernel;
41 variant/shape combinations passed original/changed references, sentinels and
20 bit-exact alternating replays. The first partial-M 32x32 attempt failed stream
synchronization with ACL 507015 because the second B-fractal Mmad destination
used an `mm`-dependent, unaligned L0C offset. Fixed `tileM` L0C spacing and
Fixpipe source stride corrected it. No requested variant was omitted after that
fix.

Every variant also passed generated prepared-plan replay with selected-tile M
tails, single/multi-tile and rectangular outputs, K=1, multiple K iterations and
Cube->Vector composition. Selected-tile N tails and K tails continued to execute
correctly through ordinary paths. All five real-FFN per-stage and complete-graph
runs passed original/changed f64 references, full-output sentinels and 20
bit-exact alternating replays. Host reference rows use up to 16 scoped workers;
this is outside preparation and timed replay and preserves each output's K order.

The matmul labels below are MxNxK. Both have 12.976 G logical FLOP and 51.677 MB
of unique logical A+B+C GM traffic. Estimated physical GM traffic counts valid
logical-element rereads as `4*(M*K*(N/tileN) + K*N*ceil(M/tileM) + M*N)`; it is
not a hardware counter and includes neither cache hits nor padded GM traffic,
because no GM padding exists.

Expansion, `2750x3072x768`:

| Tile | AIC blocks | Synchronized execute | Completed GFLOP/s | Estimated GM traffic |
|---|---:|---:|---:|---:|
| 16x16x8 | 33,024 | 67.548 ms | 192.1 | 3.279 GB |
| 32x32x8 | 8,256 | 19.645 ms | 660.5 | 1.656 GB |
| 64x32x8 | 4,128 | 11.191 ms | 1,159.5 | 1.251 GB |
| 32x64x8 | 4,128 | 12.444 ms | 1,042.7 | 1.251 GB |
| 64x64x8 | 2,064 | **7.000 ms** | **1,853.7** | 0.845 GB |

Contraction, `2750x768x3072`:

| Tile | AIC blocks | Synchronized execute | Completed GFLOP/s | Estimated GM traffic |
|---|---:|---:|---:|---:|
| 16x16x8 | 8,256 | 64.098 ms | 202.4 | 3.254 GB |
| 32x32x8 | 2,064 | 18.523 ms | 700.5 | 1.631 GB |
| 64x32x8 | 1,032 | 10.951 ms | 1,184.9 | 1.225 GB |
| 32x64x8 | 1,032 | 12.271 ms | 1,057.5 | 1.226 GB |
| 64x64x8 | 516 | **6.938 ms** | **1,870.3** | 0.820 GB |

A fresh 64x64 repeat measured 7.009/6.942 ms for expansion/contraction, within
0.2% of the first run. Thus 64x64 wins on both stages, not only through reduced
block count. The 64x32 tile is second fastest on both; 32x64 is slower than
64x32 despite the same block count and nearly identical analytic traffic.

Complete default FFN, `BT=2750 D=768 FF=3072`, always retains two logical
kernels and three physical programs (Cube -> persistent Vector SiLU -> Cube):

| Cube tile | First/second AIC blocks | Synchronized execute | Completed GFLOP/s |
|---|---:|---:|---:|
| 16x16x8 | 33,024 / 8,256 | 131.70 ms | 197.1 |
| 32x32x8 | 8,256 / 2,064 | 38.133 ms | 680.6 |
| 64x32x8 | 4,128 / 1,032 | 22.130 ms | 1,172.7 |
| 32x64x8 | 4,128 / 1,032 | 24.690 ms | 1,051.1 |
| 64x64x8 | 2,064 / 516 | **13.922 ms** | **1,864.2** |

The fresh 64x64 FFN repeat measured 13.946 ms, within 0.2%. This is a repeatable
9.46x speedup over the refreshed 16x16 baseline. The logical f32 sequence
temporary remains 2750*3072 elements (33.792 MB), with 67.584 MB of write+read
GM traffic. Standalone Vector SiLU over the same 8,448,000 elements measured
61.4 us (about 1.10 TB/s), approximately 0.44% of the 64x64 FFN; per-child stream
timestamps were not available.

For `matmul->SiLU 2750x32x16`, current automatic-composite/explicit-sequence
times were 79.7/82.6 us at 16x16, 41.5/44.0 us at 32x32 and 38.2/41.4 us at
64x32. Larger tiles did not reverse the ordering in this sweep, but the earlier
16x16 run measured 85.4/81.1 us. Composition therefore still has no universal
performance ordering and no new cost model was added. N=32 is not eligible for
the 64-wide tiles.

At the end of this K=8 sweep the default still remained 16x16x8 because the
small/medium crossover had not been measured. The next section establishes that
policy and then evaluates larger K tiles without changing buffering or
synchronization. These results do not claim the FP16/BF16 peak or general
matmul performance; the path is f32 with HF32 disabled and remains restricted
to the validated target.

The tile-work host regressions passed 535 codegen, 1,891 schedule and 1,057
device tests, plus 56 execution-plan, three physical-sequence, two kernel-cache
and 27 tensor schedule-cache tests. The tensor matmul module again had 125
passes and 17 failures, all explicitly the unavailable Clang JIT/BEAM dependency.
Clippy and the external clang++ host mock remain unavailable; full runtime and
unrestricted tensor suites retain their previously documented environment
limitations.

### Automatic Shape Policy and Larger K Tiles

Explicit-tile prepared-replay crossover measurements are below. Every entry is
synchronized completed execution in microseconds, not enqueue-only submission.
Every eligible variant passed original/changed references, sentinels and 20
alternating bit-exact replays. A dash means the selected N tile is ineligible;
the graph was not padded to make it eligible.

| MxNxK | 16x16x8 | 32x32x8 | 64x32x8 | 32x64x8 | 64x64x8 |
|---|---:|---:|---:|---:|---:|
| 64x64x1 | 39.162 | 33.393 | 34.875 | **30.555** | 31.395 |
| 64x64x8 | 32.383 | 30.351 | 30.144 | **29.614** | 29.973 |
| 64x64x64 | 35.614 | **34.178** | 36.110 | 35.560 | 35.283 |
| 128x128x128 | 59.644 | **36.945** | 38.148 | 39.164 | 40.458 |
| 192x192x192 | 118.15 | 53.844 | **44.805** | 45.770 | 47.357 |
| 256x128x128 | 82.840 | 47.324 | **39.148** | 39.628 | 40.198 |
| 256x256x256 | 243.51 | 95.461 | 71.987 | 74.661 | **52.497** |
| 64x256x64 | 56.931 | 35.612 | 36.463 | **35.467** | 36.326 |
| 65x64x64 | 36.060 | **34.757** | 35.305 | 35.205 | 35.792 |
| 129x64x64 | 39.308 | 34.702 | 36.207 | **34.636** | 35.609 |
| 256x64x16 | 38.741 | 31.948 | 31.852 | 30.148 | **29.890** |
| 2750x64x16 | 127.89 | 50.055 | 41.578 | 41.139 | **36.683** |

The N=32 and N-only-16 cases establish the other side of the policy:

| MxNxK | 16x16x8 | 32x32x8 | 64x32x8 |
|---|---:|---:|---:|
| 64x32x16 | 39.651 | **29.107** | 30.726 |
| 256x32x16 | 35.008 | **30.322** | 31.183 |
| 2750x32x16 | 77.927 | 39.184 | **36.513** |

Only 16x16x8 is eligible for 16x16x1 (31.256 us) and 32x48x16 (32.205 us).
The tiny differences among some small 64-wide shapes are not treated as broad
wins; the large crossovers are at 128->192->256 output work and at many output
tiles for long-M rectangles.

Automatic policy v1 therefore used these deterministic K=8 tiers, where
`work=M*N*K` and all arithmetic is checked or widened:

1. N aligned to 64: choose 64x64 if `ceil(M/64)*(N/64)>=16` or work is at least
   8,388,608; otherwise choose 32x64 for K<=16 with work<=262,144, 64x32 for
   work>2,097,152, and 32x32 for the remaining small cases.
2. Otherwise N aligned to 32: choose 64x32 when
   `ceil(M/64)*(N/32)>=16`, otherwise 32x32.
3. Other N aligned to 16: retain 16x16x8. Before schema v6, N/K tails declined.

Automatic mode records `automatic-v1`, `automatic-v2`, `automatic-v3` or current
`automatic-v5` plus the concrete tile in plan, scheduler and cache identity. Post validation
recomputes the policy. Generated hardware replay confirmed every tier, including
M tails and the original N/K-tail fallbacks. The small FFN selected 32x32 for
expansion and 16x16 for
contraction and passed at 49.24 us. Explicit environment selection remains
available for every validated candidate.

The larger-K experiment changed only tile K. L1/L0A/L0B requirements grew to
8/4/1 KiB for 64x64x16 and 16/8/2 KiB for 64x64x32; L0C remained 16 KiB. All
fit the target. Mmad and LoadData3D K=16/32 worked on aligned and validated tail
shapes, but compilation was not treated as correctness evidence.

Two hardware restrictions were found and encoded in both planning and post
validation:

- For either K>8 candidate, `M mod 64 == 1 && K != 1` produces 64 wrong outputs
  on the one-row tail (M=1/65 failed; M=2/17/66/67/80/2750 passed). Such plans
  decline.
- Before schema v6, K16/K=1 had passed generated replay with incidental local
  contents, while K32/K=1 passed native only with host-padded GM and failed
  generated replay. The explicit L1 zero-fill experiment did not make larger-K
  tails coherent: K16 failed six of seven no-host-padding tail cases, including
  K=1. Both larger-K geometries therefore decline K=1 and all other K/N tails;
  only aligned K>1 plans remain accepted.

Common-shape results for the 64x64 output tile were:

| MxNxK | K=8 | K=16 | K=32 |
|---|---:|---:|---:|
| 64x64x64 | 35.283 us | 30.320 us | **29.567 us** |
| 128x128x128 | 40.458 us | 35.970 us | **31.607 us** |
| 192x192x192 | 47.357 us | 37.516 us | **35.755 us** |
| 256x128x128 | 40.198 us | 42.101 us | **31.772 us** |
| 256x256x256 | 52.497 us | 41.293 us | **37.146 us** |
| 64x256x64 | 36.326 us | 31.187 us | **30.010 us** |
| 2750x64x16 | **36.683 us** | 43.594 us | ineligible |

K16 is consequently explicit-only: it helps several shapes but regresses the
last two K8-preferred cases. K32 wins every tested eligible N=64 case, including
small, medium, rectangular and real-FFN shapes. Automatic policy v2 therefore
adds only a narrow override: when N%64=0, K!=1, K%32=0 and M%64!=1, select
64x64x32 before the v1 tiers. M=65 avoids that override and remains on the
correct 32x32x8 plan. K16-only and K=1 shapes retain the v1 policy.

Real-FFN results, all with the same AIC block counts and full correctness/stress
validation, are:

| 64x64 tile | Expansion `2750x3072x768` | Contraction `2750x768x3072` | Full FFN |
|---|---:|---:|---:|
| K=8 | 7.000 ms, 1.854 TFLOP/s | 6.938 ms, 1.870 TFLOP/s | 13.922 ms, 1.864 TFLOP/s |
| K=16 | 3.678 ms, 3.528 TFLOP/s | 3.620 ms, 3.584 TFLOP/s | 7.274 ms, 3.568 TFLOP/s |
| K=32 | **1.974 ms, 6.574 TFLOP/s** | **1.913 ms, 6.784 TFLOP/s** | **3.870 ms, 6.705 TFLOP/s** |

Fresh K32 full-FFN repeats measured 3.8704, 3.8701 and automatic-v2 3.8675 ms;
the automatic result is 6.710 TFLOP/s and about 34x faster than the original
131.70 ms 16x16 baseline. Automatic per-stage replays measured 1.974/1.917 ms.
The Vector SiLU plan and logical temporary are unchanged.

No double-buffered variant was implemented. The task allowed this scope exit
when larger K already supplied a useful win, and K32 supplied a stable ~1.9x
additional improvement over K16 and ~3.6x over K8. There is therefore no claim
of pipeline overlap or double-buffered performance. Conservative PIPE_ALL drains
and single buffering remain unchanged. K64 and further FFN-only tuning are
paused while the general f32 extent contract is completed below.

Final host regressions passed 553 codegen, 1,891 schedule, 1,057 device, 56
execution-plan, three physical-sequence, two kernel-cache and 27 tensor
schedule-cache tests. Tensor matmul again passed 125 tests with the same 17
missing-Clang/BEAM failures. Clippy and the external clang++ host mock remain
unavailable; no new failure was hidden by those environment limitations.

### General Logical N/K Extents and Local Padding (Schema v6)

The current K8 Cube contract is one static, contiguous, row-major f32 GEMM with
positive M/N/K and zero accumulation, subject to shared-analyzer recognition,
whole-input/output parameters, non-aliasing and the 65,535-block launch limit.
All five K8 tiles support independent M/N/K tails. Launch geometry is
`ceil(M/tileM) * ceil(N/tileN)`. Each block computes `mm`, `nn` and `k1` as the
valid logical extents; only those GM elements are copied. B processing uses
`ceil(nn/16)` fractals, and Fixpipe receives logical `nn`/`N` so padded output
columns are not stored. L0C retains fixed `tileM` fractal spacing.

On a K tail, `InitConstValue` zeros the complete A and B L1 tiles in 512-byte
units before the valid `Nd2Nz` copies. On an N-only tail it zeros B. Thus every
A/B element consumed by full-K Mmad is initialized, padded products contribute
exactly zero, and valid K tiles retain ascending accumulation order. The
existing PIPE_ALL schedule is unchanged; tail-only initialization adds a
PIPE_MTE2 drain before copying. Generated aligned plans define
`CUBE_ALIGNED_NK=1`, eliminating these branches; tail plans define it as zero.
The source, padding policy, logical shape, tile, resources and automatic-v5
selection are covered by plan/cache identity and post validation.

The native runner now allocates exactly logical K by default and reports
`host padding disabled`; `--host-pad-k` is only an explicit comparison mode. The
16x16x8 boundary suite passed 31 N/K/M shapes covering N=15/16/17/31/32/33/47/
63/64/65, K=1/2/7/8/9/15/16/17/31/32/33/63/64/65, combined tails and M=2750.
Separate baseline/final runs passed 1x1x1 and aligned regressions. Each of the
other four K8 tiles passed ten additional tail/regression shapes. Every accepted native case passed original/changed f64 references, full
output sentinels and 20 alternating bit-exact replays. Six aligned K16/K32
regression cases also passed. The rejected K16 tail experiment failed 64x64x1,
64x47x1, 17x47x7, 66x65x17, 67x47x33 and 2750x47x7; it was not exposed.

Generated prepared `ExecutionPlan` replay is the acceptance evidence. Explicit
16x16x8 passed standalone 16x16x1, 16x16x8, 32x47x16, 32x48x7, 17x47x7,
33x65x33, 65x64x64 and 2750x47x7, plus fused and explicit matmul->SiLU tails.
Every other K8 tile passed generated 17x47x7 and 65x65x65 and fused 17x47x7.
Automatic-v4 selected 16x16x8 for N/K tails, retained 64x64x32 on aligned
64x64x64, and selected safe 32x32x8 for restricted 65x64x64. Fused N/K tails use
one logical kernel with Cube->Vector children and an exact `M*N` temporary.
Original/changed references, sentinels and 20 alternating bit-exact replays
passed for every generated case.

### Unit M/N Output-Axis Recognition (Automatic Policy v4)

Unit-axis provenance was lost at three separate points. Tensor matmul did not
insert an internal M/N broadcast axis for a 1-D operand, and its final public
vector/scalar reshape removed that axis before range assignment. The tensor
REDUCE constructor also discarded unit K axes, while `IndexingContext::new_range`
turned every remaining extent-1 axis into constant zero. Production 1x1x1 thus
reached the analyzer as `STORE(A[0] * B[0])`, without REDUCE or M/N ranges.

The implementation preserves internal unit axes without changing public tensor
shapes. One-D matmul construction retains canonical M/N positions and reshapes
only the final result back to its existing vector/scalar shape. Requested unit
reduction axes remain tensor REDUCEs. Rangeify marks extent-1 RANGEs with
`TAG_UNIT_AXIS`; range conversion, renumbering and cleanup retain that marker.
For a realized reshape that only removes unit dimensions, the contiguous output
uses the source iteration space, so provenance survives until physical planning.
No logical padding, semantic `Op::Matmul` or persistent candidate sidecar exists.

Shared analysis projects a missing unit M/N only for the canonical `[M,N]`
output suffix with any batch prefix retained and the other operand axis and K
membership already proved. Extent-1 coordinates may be absent from physical A/B/C addresses because
they are always zero; non-unit missing or repeated coordinates still decline.
Scalar reductions, elementwise product reductions without two-axis provenance,
and squeezed elementwise graphs are negative tests and remain unclaimed.
Existing NVIDIA trials and explicit `Opt::TC` do not acquire these temporary unit
axes. If no physical plan claims a marked graph, release passes collapse the
unit loops, flatten unit-bearing indices and remove empty ENDs before ordinary
scheduling; this covers heuristic, explicit, disabled, BEAM and scheduler-setup
entries.

Automatic-v4 conservatively selects 16x16x8 whenever logical M=1, N=1 or K=1.
Other automatic-v3 aligned choices are unchanged. Cube post validation accepts a
missing address coefficient only for the corresponding proven extent-1 axis and
retains all whole-allocation, layout, launch and larger-K checks. A one-element
Vector child carries the same unit marker until its tiled-region rewrite.

Actual generated prepared-plan replay selected one Cube child for 1x1x1,
1x1x7, 1x1x8, 1x16x8, 16x1x8, 1x47x7, 17x1x9, 17x47x7, 17x16x1,
16x16x1, 1x64x32, 65x1x32, 2750x1x16, 1x2750x16, 16x16x8, 32x48x16 and
64x64x64. Every case passed original/changed host references, complete sentinel
coverage and 20 alternating bit-exact replays. Actual 1-D vector-matrix
(1x16x8), matrix-vector (16x1x8) and scalar-dot (1x1x1) construction passed the
same checks. Fused matmul->SiLU passed all seven unit/tail cases as one logical
kernel with Cube->Vector children and exact `M*N` temporaries; explicit-boundary
references also passed. Cube-disabled production 1x1x1, 1x16x8, 16x1x8 and
17x47x7 retained correct ordinary execution.

The default FFN retained two logical kernels and Cube->Vector->Cube children,
64x64x32 tiles and 2,064/516 AIC blocks. It passed changed-input and 20 stress
validation and measured **3.8729 ms / 6.701 TFLOP/s**, versus the previous
3.8727 ms / 6.701 TFLOP/s. This stage is recognition work, not a unit-shape
performance claim.

Current host regressions passed 619 IR, 568 codegen, 1,891 schedule (one
ignored), 1,057 device (11 ignored), 56 execution-plan, three physical-sequence,
two kernel-cache and 27 tensor schedule-cache tests. Clippy and the external
clang++ host mock remain unavailable; full runtime and unrestricted tensor
suites retain their documented environment limitations.

Aligned performance regression snapshots, all synchronized prepared replay:

| Case | Automatic tile | Time |
|---|---|---:|
| 16x16x1 | 16x16x8 | 30.463 us |
| 16x16x8 | 16x16x8 | 30.642 us |
| 32x48x16 | 16x16x8 | 30.060 us |
| 17x47x7 | 16x16x8 | 30.733 us |
| 32x47x16 | 16x16x8 | 31.177 us |
| 32x48x7 | 16x16x8 | 31.116 us |
| 64x64x64 | 64x64x32 | 30.150 us |
| 128x128x128 | 64x64x32 | 32.194 us |
| 256x256x256 | 64x64x32 | 36.754 us |
| 2750x32x16 | 64x32x8 | 36.020 us |

Automatic fused matmul->SiLU measured 38.024 us at 32x48x16, 38.265 us at
17x47x7 and 38.553 us at 2750x32x16; explicit two-kernel references measured
42.126, 42.590 and 42.684 us. The complete default FFN retained two logical
kernels, Cube->Vector->Cube children, 64x64x32 tiles and 2,064/516 AIC blocks.
It passed full original/changed host references, sentinels and 20 stress
replays, and measured **3.8727 ms / 6.701 TFLOP/s**, versus the previous
3.8675 ms / 6.710 TFLOP/s (about 0.14% slower). An earlier version without the
compile-time aligned branch measured 3.9153 ms, which motivated restoring that
fast path before acceptance.

Final schema-v6 host regressions passed 565 codegen, 1,891 schedule, 1,057
device, 56 execution-plan, three physical-sequence, two kernel-cache and 27
tensor schedule-cache tests. A broad tensor matmul-name run passed 192 tests and
failed 30, all explicitly missing-Clang/BEAM JIT cases; no Ascend case failed.
Clippy and the external clang++ host mock remain unavailable. At this historical
stage, unit projection was limited to unbatched canonical two-axis outputs.
Schema v8 subsequently added the canonical batch and owned-output envelope below;
unrelated layout forms remain declines. Larger-K local-tail diagnosis, K64,
double buffering and further FFN-only tuning remain separate work.

## FP16/BF16 Cube Inputs With F32 Accumulation

Schema v7 adds target-owned dtype contracts without changing the f32 automatic
geometry choices. Ordinary same-dtype `f16 x f16` and `bf16 x bf16` matmuls retain
their public input/output dtype, accumulate in f32 L0C, and convert once through
Fixpipe. Both automatically use 16x16x16 (K0=16 for a 32-byte 16-bit fractal).
Explicit 16x16x16 selection is available; other 16-bit geometries, mixed inputs,
16-bit accumulators and implicit f32 outputs decline. Existing f32 HF32,
synchronization, aligned/tail behavior and f32-only Cube->Vector composition are
unchanged. No 16-bit SiLU sequence is claimed.

The shared kernel uses C++ input/output types rather than textual substitution.
Resource sizes are byte-based; the 16-bit 16x16x16 plan uses 512 B each for L1 A,
L1 B, L0A and one L0B fractal, plus 1,024 B f32 L0C. Typed zero initialization
covers K/N padding and the aligned LoadData reads needed for M tails, while
Mmad/Fixpipe receive valid logical M/N and Fixpipe writes only logical outputs.
Aligned inputs avoid zero filling. `F322F16`/`F322BF16` matched host RNE at
midpoint, overflow and underflow cases; signed zero, NaN and infinities were also
exercised. Mmad has no separate 16-bit product-rounding stage and its internal
accumulation order remains CANN-native.

Native no-host-padding screening passed nine shapes for each dtype. Generated
production prepared-plan validation passed 12 aligned/unit/tail shapes per dtype,
actual rank-1 vector-matrix/matrix-vector/scalar-dot forms, an f32-versus-16-bit
accumulation discriminator, and special-value/RNE cases. All included original
and changed inputs, complete sentinel coverage and 20 alternating bit-exact
replays. Post validation follows the unique underlying whole PARAM and affine
address through CANN's UInt16 storage/cast decomposition; emitted code remains
the direct typed AIC pipeline.

Prepared synchronized replay medians over 200 iterations were:

| Dtype (input / accumulator / output) | Shape | Tile | AIC blocks | Time | GFLOP/s |
|---|---|---|---:|---:|---:|
| f16 / f32 / f16 | 64x64x64 | 16x16x16 | 16 | 92.468 us | 5.670 |
| f16 / f32 / f16 | 256x256x256 | 16x16x16 | 256 | 198.876 us | 168.720 |
| f16 / f32 / f16 | 2750x3072x768 | 16x16x16 | 33,024 | 35.876 ms | 361.692 |
| f16 / f32 / f16 | 2750x768x3072 | 16x16x16 | 8,256 | 32.822 ms | 395.346 |
| bf16 / f32 / bf16 | 64x64x64 | 16x16x16 | 16 | 92.472 us | 5.670 |
| bf16 / f32 / bf16 | 256x256x256 | 16x16x16 | 256 | 201.181 us | 166.788 |
| bf16 / f32 / bf16 | 2750x3072x768 | 16x16x16 | 33,024 | 35.863 ms | 361.822 |
| bf16 / f32 / bf16 | 2750x768x3072 | 16x16x16 | 8,256 | 32.838 ms | 395.159 |

These conservative numbers are not like-for-like f32 numerical comparisons or
peak-performance claims. Larger 16-bit tiles, automatic dtype-specific
performance thresholds and double buffering were not explored. As a shared-kernel
f32 regression, the native 16x16x1, 16x16x8, 32x48x16 and 64x64x64 cases passed
both references and 20 stress replays, with 200-iteration launch+sync medians of
19.4, 19.9, 23.4 and 24.3 us respectively. The schema-v7 automatic-v5 default
f32 FFN retained two logical kernels, Cube->Vector->Cube children and
64x64x32/2,064+516-block plans; changed-input and 20 stress validation passed,
and 20 Criterion samples measured **3.8668 ms / 6.712 TFLOP/s**, within noise of
the prior 3.8729 ms / 6.701 TFLOP/s.

Host regressions passed 619 IR, 571 codegen, 1,891 schedule (one ignored), 1,057
device (11 ignored), 56 execution-plan, three physical-sequence, two kernel-cache
and 27 tensor schedule-cache tests. Formatting and `git diff --check` passed.
Clippy and the external clang++ host mock remain unavailable; full runtime and
unrestricted tensor suites retain their documented environment limitations.
The next
highest-value general-backend work is broader canonical matmul/layout coverage;
16-bit tile tuning should follow only with separately measured production wins.

## Milestone 3: Explicit Pipelining and Double Buffering

### Work

- Extend physical operations and effects so DMA completion, Vector consumption,
  output draining and slot reuse are explicit.
- Allocate multiple physical slots per logical tile buffer and track RAW/WAR/WAW
  dependencies across their actual address ranges.
- Generate prologue, steady state and drain. Allocate event IDs through `TPipe`,
  pair identical `SetFlag`/`WaitFlag` types and IDs, and release IDs according to
  their lifetimes. Do not manually rotate arbitrary numeric IDs.
- Produce the fast plan and scalar-tail/fallback expansion during final target
  lowering. Insert Ascend async/effect synchronization before or alongside generic
  `add_implicit_barriers`; ordinary pre-ISEL is too late for launch/workspace
  changes because `ProgramInfo` is already fixed.
- Run synchronization analysis after physical lowering and fallback expansion so
  scalar operations cannot bypass it.
- Keep single-buffer mode as a correctness and performance bisection option.

### Verification

- Stress steady-state execution with sentinel-filled outputs, zero/one/many tile
  iterations, concurrent plans and repeated replay.
- Test every supported tail and slot count. CPU simulation, if added, is not accepted
  as evidence of race freedom.
- Enable double buffering by default only for measured wins; account for the smaller
  tiles caused by increased UB usage.

## Milestone 4: Vector Reductions

### Work

- Add one-block streaming reductions using UB tiles and hardware/local reduction
  primitives where legal.
- Add deterministic multi-block reduction as two graph kernels:

  ```text
  input -> per-block GM partials -> final reduction -> output
  ```

- Introduce partial buffers and kernel dependencies before
  `try_get_kernel_graph`/`create_pre_schedule` so ordinary allocation, liveness
  and replay machinery owns them.
- Select one-block versus two-stage lowering using measured shape thresholds.
- Do not use floating-point atomics or reassociation unless their numerical contract
  is explicitly accepted and tested.

### Verification

- Reuse the full existing reduction suite, including empty inputs, NaNs, infinities,
  signed zero, min/max, dynamic axes and wide dtypes.
- Differential tests against scalar reduction and native references.
- Report bandwidth and replay overhead for small and large reductions.

## Milestone 5: Cube Matmul

The target-neutral design and implementation sequence are detailed in
[Target-Neutral Matmul Execution Plan](matmul_execution_plan.md). That document
refines this milestone with pure semantic recognition, atomic claim-before-
rewrite planning, target-owned physical plans and artifacts, and out-of-tree
backend registration. A declined claim leaves the canonical generic graph
unchanged; there is no semantic-to-generic reverse expansion or post-claim
runtime fallback.

### Work

- Add a target hook before generic reduction lowering destroys the matmul pattern.
  Reuse the existing matmul axis analysis where its semantics fit.
- Define a Cube physical plan for M/N/K tiles, K accumulation, operand layouts,
  GM->L1->L0 data movement, `Mmad`, L0C accumulation and Fixpipe output.
- Start with a restricted f32 vertical slice on proven shapes. The installed CANN
  9.1 headers confirm f32 `Mmad`; measure its numerical behavior rather than assuming
  CUDA-like TF32 semantics.
- Add f16/bf16 inputs with f32 accumulation after native storage and surrounding
  Vector/epilogue support are ready.
- Materialize required layout conversions explicitly and include their cost in
  fusion decisions. If they introduce additional CALLs or workspaces, perform
  that restructuring at the early graph-planning level, not in the final kernel
  matcher. Unsupported layouts and shapes retain scalar matmul.
- Do not route Cube through the existing SIMT `TensorCore`/`Wmma` lowering.

**Implementation status:** the target-owned execution artifact and restricted
16x16x8 f32 AIC path are implemented and host-tested, including deterministic
plan identity, post-pass validation, planned launch/render/cache handling, and
decline coverage. The generated and native harnesses share
`codegen/src/ascend/cube_kernel.cpp`. Cube is opt-in with `SVOD_ASCEND_CUBE=1`
and an exact target snapshot, including `SVOD_ASCEND_DRIVER_VERSION=25.5.0`; it
is disabled by default. Hardware correctness and launch-plus-synchronization
measurements are now established for the restricted shapes below; this is not
general matmul support or a peak-performance claim.

### Validated Cube Baseline and Synchronization Experiments

On the Ascend 910B3 (`dav-2201`, CANN 9.1.0, driver 25.5.0), the conservative
shared-kernel baseline passed host-reference checks for two changed input sets,
wrote every sentinel-filled output, and produced zero differences across 20
bit-exact stress replays for `16x16x1`, `16x16x8`, `32x48x16`, and `64x64x64`.
These measurements use checkout base `bfc307e7` plus the intentional
working-tree Cube implementation. Each timing run used five warm-ups and 200
launch-plus-synchronization iterations; readback and input copies are excluded.

Three post-`CopyIn`/post-`Fixpipe` schedules were compared. The table lists the
median launch-plus-synchronization time from each of three independent runs, in
microseconds.

| Post-CopyIn / post-Fixpipe | 16x16x1 | 16x16x8 | 32x48x16 | 64x64x64 |
|---|---:|---:|---:|---:|
| `PIPE_ALL` / `PIPE_ALL` | 13.3, 16.2, 13.6 | 13.4, 19.3, 10.8 | 18.4, 22.9, 14.5 | 23.3, 22.8, 23.2 |
| `PIPE_MTE2` / `PIPE_ALL` | 18.9, 13.7, 13.9 | 20.0, 13.8, 13.9 | 24.6, 20.2, 21.6 | 24.4, 22.3, 23.9 |
| `PIPE_ALL` / `PIPE_FIX` | 13.4, 21.5, 17.3 | 13.7, 21.0, 13.7 | 17.5, 15.7, 18.3 | 23.1, 21.9, 22.5 |

Both single-pipeline barrier variants passed the same native correctness and
stress checks in their initial run and all three timing runs. Neither
demonstrated a repeatable across-shape win: the MTE2-only drain was generally
slower, while the FIX-only drain regressed the small shapes and improved only
the larger-shape medians. Both were reverted and the conservative full drains
remain in the implementation.

The requested explicit `MTE2_MTE1` event after `CopyIn` was also tested. On an
isolated `16x16x1` run it reported zero mismatches and sentinels for both input
sets, then hung during stress replay and was terminated by a 30-second timeout;
no stress result was produced. The earlier all-shape invocation also hung.
Restoring `PIPE_ALL` immediately passed the same isolated shape and then the
complete suite. This event variant is rejected, not treated as correct.

Because no narrower schedule passed native validation **and** demonstrated a
repeatable performance win, no experimental variant advanced to generated-Svod
replay. Double buffering was not started. Generated-Svod replay therefore
remains required before accepting any future native synchronization winner.

### Canonical batch and output-ownership extension

Schema v8 now accepts canonical static batched matmul for all existing Cube dtype
contracts, including explicit A/B broadcast and rank-1 forms. The shared analyzer
classifies an operand-exclusive canonical output-prefix axis as batch, not M/N,
and records explicit broadcast provenance. The target separately proves all
affine strides, logical buffer extents and output ownership. Physical launch is
flat `batch -> M/N tile`, with checked products and 64-bit GM element offsets.
Product-one batch addressing and ordinary unbatched plans retain the original
kernel body.

Owned M/N slices carry origins and parent `ldc`; only that region launches and
Fixpipe stores. A physical Cube program has one unambiguous output owner;
multiple, overlapping or ambiguous writers do not become one claim. Split-K
partial kernels remain unsupported, while existing ordered K ranges retain one
accumulator. All addressing and ownership choices are in plan/cache/post
identity. Noncanonical layouts, arbitrary views, dynamic/empty extents, mixed
dtypes and split-M/N factor axes still decline.

Actual generated prepared replay passed batch 1/2/3, two batch axes, rectangular
M/N/K tails, whole and partial broadcast, unit/rank-1 combinations, and sliced
parent-output assignments for f32/f16/bf16. Every accepted case had original and
changed references, complete sentinels and 20 alternating bit-exact replays;
sliced tests also verified all elements outside the owned region. Existing
unit/tail/numerical suites passed again. One intermittent FP16 K=1 NaN was also
reproduced with the committed kernel body, followed by three clean fresh native
runs and a clean consolidated generated run; it is documented in the hardware
notes rather than hidden.

The default f32 FFN retained Cube->Vector->Cube, 64x64x32 tiles and 2,064/516
blocks. It passed changed-input/stress validation and measured **3.8672 ms /
6.711 TFLOP/s** over 20 Criterion samples, with no statistically significant
change from schema v7. No new tile tuning or 16-bit performance heuristic was
introduced. Native f32 200-iteration medians for 16x16x1, 16x16x8, 32x48x16 and
64x64x64 were 17.3, 17.6, 21.0 and 22.8 us respectively, all with zero reference,
sentinel or stress failures. See `ascend_hardware_notes.md` for the detailed
addressing contract.

Final host regressions passed 619 IR, 1,893 schedule (one ignored), 1,057 device
(11 ignored), 583 codegen, 56 execution-plan, three physical-sequence, two
kernel-cache and 27 tensor schedule-cache tests. Clippy and the external clang++
host mock remain unavailable. Full runtime and unrestricted tensor suites retain
their documented Clang/LLVM and unrelated bf16 limitations.

### Verification

- Compare against scalar matmul and native Ascend C Cube references over aligned,
  unaligned, rectangular, batched, transposed and K-accumulation cases.
- Test accumulator initialization, partial tiles, Fixpipe conversion and all
  synchronization stages on hardware.
- Report TFLOP/s including and excluding layout/epilogue work where relevant.

## Milestone 6: Tuning and Prepared-Plan Integration

### Work

- Add tile shape, block count, layout, buffering depth and workspace choices to the
  tuning space and persistent artifact identity.
- Extend BEAM artifacts with physical resource requirements and plan identity; a
  source hash alone is not an adequate tuning descriptor. Bump
  `BEAM_WORKER_PROTOCOL_VERSION` and the relevant Ascend object-cache/ABI schema
  identities whenever these contracts change.
- Evaluate symbolic shapes across representative bound values, not only one midpoint.
- Add device timestamps or hardware profiling if supported, while retaining
  wall-clock end-to-end measurements.
- Inspect resource usage and actual instructions for tuned artifacts.

### Verification

- Cache hits reproduce the exact physical plan and binary contract.
- Dynamic-shape replay never uses stale workspace sizes or launch values.
- Tune-store corruption or incompatible CANN/toolchain identities fail safely.

## Milestone 7: Runtime Overhead and Model Enablement

Only after the important kernels are fast:

- Reuse pinned staging allocations and avoid unnecessary per-copy synchronization.
- Improve argument preparation, asynchronous retirement and allocation reuse while
  preserving the rule that frees cannot race in-flight work.
- Add custom plan contexts/completion tracking or multiple streams only when traces
  show a benefit and lifetime semantics remain explicit.
- Consider hardware graph replay after kernel and copy costs are understood.
- Enable native f16/bf16 model compute only after storage, Vector, Cube, casts and
  numerics are validated end to end. Update `model/src/lib.rs` based on measurements,
  not on the availability of `Mmad` alone.
- Evaluate mixed Cube/Vector fusion with GM exchange, L2 caching and
  synchronization costs included; fusion is not automatically beneficial on A2.

## Implementation Order and Agent Ownership

The physical-plan and cache/ABI contracts must land before parallel kernel work.
After that, independent agents can own:

| Workstream | Primary scope | Dependency |
|---|---|---|
| Baselines and native references | Existing bench/test locations, hardware measurement | Can start immediately |
| Physical planner and router | Ascend lowering, schedule/codegen integration | Integration-owner work; lands first |
| Vector elementwise | Vector planner and emitter | Physical-plan skeleton |
| Reduction | Graph workspace rewriting, Vector reduction | Vector planner; early graph-hook agreement |
| Cube | Pre-reduction hook, Cube planner and emitter | Matmul-hook contract; can then proceed independently |
| Runtime/tuning | Prepared plans, BEAM, staging and profiling | Stable physical-plan identity |

The integration owner should reconcile shared schedule, IR, ABI and cache changes.
Each milestone should be a separate commit series and pass hardware correctness
before the next milestone builds on it.

## Standard Verification

For every milestone:

```bash
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- --deny warnings
SVOD_DEVICE=CPU cargo test --workspace
```

Run the relevant existing Ascend device, tensor and ONNX suites on the 910B3, plus
focused differential tests against the scalar path. Do not claim the host suite is
green while the pre-existing Whisper FP16 fixture failure documented in
`ascend_backend_plan.md` remains unchanged.

Performance reports must include:

- exact commit, CANN/BiSheng version and SoC;
- shape, dtype, layout and dynamic bindings;
- warm-up and steady-state methodology;
- old Svod, new Svod and native Ascend C results;
- whether copies, compilation and layout conversion are included;
- correctness results for the same artifact.

## Completion Criteria

The performance phase is complete when:

- hardware-aware Vector and Cube paths are the primary lowering for their proven
  operation/shape classes, with scalar fallback for the rest;
- physical plans validate resources, layouts, effects and synchronization before
  compilation;
- prepared plans preserve buffers, workspaces, launch values and cache identity
  across replay and dynamic shapes;
- full Ascend correctness suites pass without weakening numerical tests;
- representative elementwise and reduction kernels approach measured native
  Ascend C bandwidth, and matmul is compared honestly with native Cube code;
- remaining performance gaps are attributed with measurements rather than guesses.

No universal percentage-of-peak or parity claim is a precondition. The target is
measured, reproducible use of Ascend's hardware through Svod's own compiler and
runtime.
