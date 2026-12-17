# Target-Neutral Matmul Execution Plan

**Status:** proposed architecture and implementation plan; no part of this document is implemented work, with one explicit exception: section 10.C records local Apple AMX probe results that were measured and whose artifacts were removed.

**Baseline:** `backend-ascend` at `1b27467b`. Source references below describe that baseline. Rust declarations are illustrative proposed interfaces, not current APIs. Future external crate names and locations are deliberately not fixed.

## 1. Outcome and settled boundaries

One generalized, target-neutral `MatmulSpec` is produced by a shared pure analyzer and used transiently. Single-kernel specialized paths lower the spec directly to target-owned physical operations: NVIDIA to physical `Op::Wmma`, Ascend to a `CubePlan`, a future Apple AMX backend to an `AppleAmxPlan`. A successful claim returns an **intermediate claimed sink**, not a finished physical program: the existing post passes then run exactly once on that sink, and only targets with hidden launch/layout/sync/runtime state finalize a target execution artifact (`PhysicalProgramPlan`) after those passes. A semantic `Op::Matmul` is optional, deferred, and exists only so an accepted claim can survive a graph/pass boundary.

The existing `REDUCE(ADD, MUL(a, b))` graph remains the canonical generic representation and generic lowering. It is not a fallback execution system and is never expanded from `Op::Matmul`.

The rules are:

1. **Analysis is pure and transient.** The shared analyzer enumerates `MatmulCandidate`s for one immutable graph snapshot without modifying a scheduler, commuting operands, padding, selecting target dtypes, or assuming the first `REDUCE` is the matmul. Candidates are transient recognizer output on the stack: they are not carried through the graph, serialized, canonically encoded, stored in BEAM artifacts, assigned a durable cache identity, or passed as lists through planning requests. Any graph rewrite invalidates them; analysis is recomputed after rewrites.
2. **Hooks receive graphs and context, not candidates.** `plan_graph` and `plan_kernel` receive the graph/sink and a planning context. A backend calls the shared analyzer itself when it needs candidates. `PlanContext` is initially an empty/default value; it gains content only when persistent workers need it.
3. **Direct lowering for single-kernel paths.** Candidate/`MatmulSpec` -> direct physical Wmma, `CubePlan`, or `AppleAmxPlan` lowering -> candidate discarded. No persistent `Op::Matmul` is introduced for ordinary single-kernel lowering on any target.
4. **Optional semantic op for cross-stage claims only, and deferred.** When an accepted claim must survive a graph/pass boundary, `plan_graph` inserts `Op::Matmul`, and later `plan_kernel` consumes that op directly without rediscovery or a scheduler-local sidecar. Returning `None` for a graph-claimed op is a compile error, not a decline. The op lands with its first real consumer; its linked spec UOps are explicit ordered children (section 4.4).
5. **Claim before rewrite; a claim is an intermediate sink.** `Ok(None)` from a target planner is a pre-claim decline: the original graph is untouched and ordinary generic optimization continues. Acceptance commits only the target-lowered sink. Existing symbolic cleanup, expansion, generic reduction lowering of every *other* reduction, decompositions, and final target post passes then run on it exactly once. Only the claimed original `REDUCE` bypasses generic scalar reduction lowering, because the planner already replaced it. A target execution artifact is finalized after post, never at claim time.
6. **No post-claim fallback and no reverse expansion.** Compiler, validation, loader, launch, and synchronization errors propagate. There is no `Op::Matmul -> REDUCE/MUL` pass and no runtime fallback. When the optional op exists, final `PROGRAM` input must contain none.
7. **Physical execution remains target-owned.** NVIDIA retains physical `Op::Wmma` with the existing PROGRAM/SOURCE/BINARY identities; Ascend gets a `CubePlan` and the execution artifact it needs; a future Apple AMX backend gets its own plan and artifact. WGMMA remains a hybrid register/shared-memory/async target lowering, not a case in a universal execution taxonomy.
8. **No universal physical IR.** Do not add `MatrixExecution`, Cube-as-`Wmma`, or generic memory-space/layout/instruction enums. A generic physical effect graph is not required until a second real backend demonstrates shared need.
9. **Hardware capabilities are not universal renderer features.** Each planner evaluates the exact SoC/CPU, OS and toolchain support, and dtypes/shapes/layouts/numerics before it claims. Unsupported targets decline before claim and keep the canonical generic execution. `TargetProfile` carries the exact target and planner fingerprint, and compiled/cache identities prevent an artifact built for one target from being used on another (section 8).
10. **Explicit tensor-core tuning is unchanged in the first slice.** Explicit `Opt::TC` and BEAM `Opt::TC` keep their immediate, sequential scheduler mutation; only the automatic heuristic claim uses the new analyzer. Subsequent BEAM opts keep seeing post-TC axes (section 3.3).
11. **Extension is compile-time Rust registration.** Application-linked backend crates register allocator, codegen, device, planning, and worker factories. Registration is process-lifetime, append-only, and transactional across the registries. No stable Rust dynamic ABI or dynamic Rust plugin loading is introduced. Runtime loading of vendor SDKs is a separate existing concern.

Non-goals and genuinely open decisions are listed in sections 18 and 19.

## 2. What the current source establishes

| Area | Baseline evidence | Consequence for this plan |
|---|---|---|
| Matmul recognition | `schedule/src/optimizer/tc.rs:37-108` calls `scheduler.reduceop()`, obtains ranges by operand-exclusive membership, and builds axis choices. `schedule/src/optimizer/scheduler.rs:294-313` confirms `reduceop()` is the first toposort `REDUCE`. | Replace the first-`REDUCE` assumption in the automatic path with deterministic enumeration of every `REDUCE` and explicit axis-use proofs; thread the selected candidate root through every NVIDIA lowering stage. |
| Operand/cast recognition | `schedule/src/optimizer/tc.rs:111-134` peels a cast above `MUL` and exact integer widening. | Preserve provenance and dtype changes as linked UOps; recognition must not silently discard numeric conversions. |
| Target selection/application | `schedule/src/optimizer/tc.rs:169-241` chooses a `TensorCore`; `:335-440` commutes and pads; `:442-480` splits ranges; `:583-638` constructs and substitutes WMMA. Trials are cloned at `:726-760`. | Selection and physical mutation belong in the target planner. Keep trial isolation, and commit only the lowered sink. |
| Explicit `Opt::TC` | `schedule/src/optimizer/opts.rs:27-30` applies TC immediately through `apply_with_axis_choice`; `:159` refuses a second application. | Unchanged in the first slice: explicit TC stays immediate and sequential, and later opts observe post-TC axes. |
| Existing hazard check | `schedule/src/optimizer/tc.rs:688-701` rejects an output axis that is also a reduce axis. | Keep this as physical WMMA eligibility. A semantic Matmul may legally remain inside an outer reduction; a target that cannot lower the combination declines before claim. |
| Tensor-core scheduling order | `schedule/src/optimizer/heuristics.rs:124-129` skips the remaining generic heuristics after tensor cores; `:1484-1553` owns axis/level trials and post-TC tiling. | The automatic call site becomes the target planner; the finishing passes are factored into a reusable helper the planner runs without recursing into itself. |
| Generic reduction destruction | `schedule/src/optimizer/mod.rs:310-345` runs `pre_expand` before `PM_REDUCE_COMBINED`; `schedule/src/devectorize.rs:1859-1867` converts ranged reductions to accumulators. | The per-kernel claim must run before generic post-optimization destroys the matmul pattern; the claimed sink then goes through those same passes once. |
| Program construction | `codegen/src/program_pipeline.rs:283-306` adds control flow, numbers params, verifies the sink, computes `ProgramInfo`, then runs renderer matchers and validates the result. `:152-178` collects executable params call-aware. | CFG/PARAM numbering, launch UOps, and `ProgramInfo` must be finalized coherently; planned rendering must not independently alter launch or ABI. |
| Launch discovery | `ir/src/types.rs:800-810` (`ProgramInfo::from_sink`) derives vars and global/local sizes from the sink. | This canonical SPECIAL-derived launch remains the rule for legacy programs; artifact-owning targets supply a launch projection that a planned-program validator checks without demanding canonical equality. |
| Staged identity | `ir/src/types.rs:16-62` defines SOURCE/BINARY identities. `device/src/device.rs:492-565` mints them; `:919-949` validates before loading. | Unchanged in Milestone 1. A plan identity is added only where a real target consumer owns the execution artifact. |
| Current physical WMMA | `ir/src/types.rs:1489-1510` puts dimensions, dtypes, renderer, threads, upcast axes, and reduce axes in `WmmaMetadata`. `ir/src/uop/constructors/hardware.rs:27-34` constructs `D = A * B + C`. | These are physical fields, remain outside `MatmulSpec`, and already carry everything NVIDIA needs; NVIDIA needs no execution artifact. |
| NVIDIA physical complexity | `codegen/src/llvm/nvptx/wmma.rs:52-119` selects `mma.sync`; `codegen/src/llvm/nvptx/wgmma.rs:1-17`, `:151-199`, and `:225-278` implements hybrid SS/RS, shared descriptors, async fences, commit/wait, and inline PTX. | Do not force a tile/thread execution taxonomy on the target plan. |
| Ascend current state | `codegen/src/ascend/plan.rs:81-85` has only `Engine::Vector`; `:96-183` is a vector-add plan. `codegen/src/ascend/mod.rs:154-226` and `:372-434` implement scalar/vector rendering. | Cube is not implemented. Existing vector matching is not evidence for Cube readiness. |
| Existing Ascend late matcher | `codegen/src/ascend/plan.rs:301-330` returns the original path on vector planning failure; hardware notes at `ascend_hardware_notes.md:251-258` explain that matmul is already scalarized before a final matcher could recognize it. `codegen/src/ascend/mod.rs:399-412` discovers launch late. | Cube claims occur before generic reduction lowering. Planned Ascend rendering uses a launch projection finalized before `ProgramInfo`, not the late discovery. |
| Physical hooks available | `ir/src/op.rs:281-292` defines `Custom`/`CustomI` with dependency lists and code strings; `:310-313` defines `Ins` with sources and an `InsArg`; `:70-73` defines `Special`. | Target-owned physical nodes can be expressed without new core enums, provided their effects are declared so post passes treat them correctly. |
| `CALL` traversal | `ir/src/op.rs:223-227` gives `Call` a `body` child. `codegen/src/program_pipeline.rs:161-169` walks `Call`/`Function` bodies; `schedule/src/rangeify/transforms.rs:75-76` only excludes call bodies from range tagging. | `CALL` is not opaque to generic traversal. A target physical region must use post-compatible IR or target-owned nodes with proper effects; it cannot rely on `CALL` hiding it. |
| Scheduling insertion points | `tensor/src/realize.rs:698-725` and `:740-759` call `rangeify_with_map`, `try_get_kernel_graph`, then `create_pre_schedule`. `schedule/src/rangeify/kernel.rs:477-501` splits stores and assigns kernel graphs. | Graph planning, once it has a consumer, sits after rangeification and before kernel splitting, in both cached and uncached paths. Independent outputs may be split into separate kernels. |
| Runtime factories | `runtime/src/device_registry.rs:19-26` defines full device factories; `:150-160` permits registration; `:179-209` caches constructed devices. `device/src/registry.rs:59-115` separately constructs allocators with a closed match. | Extend the existing split registration model with one transactional operation; do not create a dynamic plugin ABI or a circular device/runtime dependency. |
| BEAM worker entry | `tensor/src/beam_worker.rs:46-71` runs the worker constructor before `main` from `__mod_init_func`/`.init_array`; a started worker serves and never reaches `main`. `:242-277` serializes target-specific init/artifacts; `:320-409` matches devices; `:411-511` compiles candidates. | Spawned workers cannot depend on registration performed in application `main`. Worker reconstruction needs registered factories and, where used, a plan record. |
| Hardware facts | `ascend_hardware_notes.md:209-227` confirms f32 `Mmad` and the Cube pipeline; `:281-298` leaves exact f32 rounding and other measurements open. | Implement a narrow hardware slice and record measured numeric behavior; do not assume TF32 semantics or throughput. |

Existing source comments use “fallback” for old Ascend vector/scalar behavior. This plan does not extend that behavior to claimed matmuls.

## 3. End-to-end pass ordering

### 3.1 Graph scheduling

The cached and uncached branches in `tensor/src/realize.rs` must converge on the following order:

```text
normalized tensor graph
  -> resolve registered device, codegen, and TargetProfile
  -> schedule-cache lookup keyed by normalized graph + complete backend identity
  -> on miss:
       rangeify_with_map
       -> renderer.plan_graph(sink, context)          (default: no-op decline; no backend yet)
       -> try_get_kernel_graph
       -> wrap_scan_loops_verified
       -> create_pre_schedule
       -> cache the resulting pre-schedule
  -> instantiate concrete schedule and ordinary graph buffers/workspaces
```

`plan_graph` runs after `rangeify_with_map` because its analysis needs concrete `RANGE` bindings. It runs before `try_get_kernel_graph` because layout-conversion CALLs, split-K kernels, GM partials, and cross-kernel dependencies must become ordinary kernels and graph storage. The existing schedule-cache key already includes normalized graph content and compiler identity (`tensor/src/realize.rs:698-723`); backend codegen identity includes planner/schema identity so a cached pre-schedule cannot cross plan contracts. Because candidates are never stored, a cached pre-schedule contains only ordinary UOps (plus, once it exists, the optional `Op::Matmul` as ordinary graph content).

The graph hook carries only the graph and context:

```rust
struct GraphPlanRequest<'a> {
    sink: &'a Arc<UOp>,
    context: &'a PlanContext<'a>,
}

struct GraphPlan {
    // Complete graph with every conversion/workspace/dependency made ordinary.
    sink: Arc<UOp>,
}

trait GraphPlanning {
    fn plan_graph(&self, request: GraphPlanRequest<'_>)
        -> Result<Option<GraphPlan>>;
}
```

A backend that needs recognition calls the shared analyzer on `request.sink` inside `plan_graph`; candidates live on its stack and are discarded when it returns. The hook is declared with a default decline, but no backend implements it before a real multi-kernel consumer exists.

`GraphPlan` does not carry a generic physical effect graph. The backend proves all projected kernel plans and resources on owned trial graphs before returning it. Later per-kernel planning deterministically produces the concrete claimed sinks (and, where the target owns one, execution artifacts); failure to honor an already accepted graph claim is a compilation error, not permission to decline.

A declined graph plan preserves the rangeified `Arc<UOp>` identity. An accepted graph plan may insert `Op::Matmul` for each accepted graph-level claim, together with conversion kernels, GM workspaces, and ordinary dependencies, but only after every required kernel and resource in the complete plan has proved supported.

### 3.2 Per-kernel optimization: decline versus claimed sink

Refactor post-optimization into two mutually exclusive exits:

```text
pre-post-optimization kernel AST
  -> renderer.plan_kernel(sink, context)
       |-- Ok(None): original AST identity unchanged
       |       -> existing Stage 8 symbolic cleanup
       |       -> existing Stage 9 expansion
       |       -> existing Stage 10 generic reduction lowering
       |       -> remaining existing target passes
       |       -> existing PROGRAM construction, render, compile, load
       |
       '-- Ok(Some(ClaimedKernel { sink })):  INTERMEDIATE claimed sink
               -> existing Stage 8 symbolic cleanup        (once)
               -> existing Stage 9 expansion               (once)
               -> existing Stage 10 generic reduction lowering (once; only the
                  remaining, unclaimed reductions are lowered)
               -> existing decompositions and final target post passes (once)
               -> claimed-post sink
               -> PROGRAM-boundary validation: no unlowered Op::Matmul (once the op exists)
               -> [artifact-owning targets only] finalize the target execution
                  artifact from the claimed-post sink; error if post altered
                  a target invariant
               -> PROGRAM construction (CFG/PARAM numbering, ProgramInfo), render,
                  compile, load
```

`plan_kernel` handles two kinds of input:

- **Unclaimed canonical graph.** The kernel may contain `REDUCE(ADD, MUL(a, b))`. The backend calls the shared analyzer on the sink, selects a candidate, lowers its `MatmulSpec` directly to physical operations, and discards the candidate. It may return `Ok(None)` before claiming; the original AST is then unchanged.
- **Graph-claimed `Op::Matmul`.** The backend must lower that semantic op directly and deterministically from the spec carried in the op. It does not rediscover the pattern and cannot return `None`; doing so is reported as an unlowered semantic op.

The claimed sink is an ordinary pre-PROGRAM sink whose claimed `REDUCE` has been replaced by target-owned physical operations. It is not a finished program and is never cached, serialized, or rendered directly. Expansion, residual reduction lowering, decompositions, and final target post passes run on it exactly once, through the same code as the generic path, so a kernel that also contains unrelated reductions, scans, or control flow keeps its ordinary behavior for everything except the claimed `REDUCE`. The planner's target lowering must therefore produce nodes those passes already handle: physical `Op::Wmma` on NVIDIA, or post-compatible target-owned nodes elsewhere (section 6.4). A planner may not skip, pre-empt, or re-run a post pass on its own behalf.

The current automatic `try_tensor_cores` call at `schedule/src/optimizer/heuristics.rs:124-129` becomes the NVIDIA target-planner invocation rather than a separate core rewrite path. Existing Wmma-specific selection, padding, swizzle, and tiling remain in that target planner. The existing Stage 9-onward target finishing passes are factored into a reusable schedule helper so that the pipeline, not the planner, runs them once on the claimed sink.

### 3.3 Explicit `Opt::TC` and BEAM `Opt::TC`

Explicit `Opt::TC` and BEAM `Opt::TC` candidates keep their current behavior: `apply_opt` at `schedule/src/optimizer/opts.rs:27-30` validates the argument and immediately mutates the scheduler through the existing TC path, and the following opts in the same sequence see the post-TC axes, exactly as today. Their semantic mutation is not deferred to the claim boundary and their selection is not rerouted through `plan_kernel` in the first slice. Only the automatic heuristic claim uses the new analyzer and claim protocol. Explicit TC may later share the analyzer's candidate enumeration for *selection* while keeping immediate mutation semantics; that is an optional follow-up, not a milestone.

### 3.4 BEAM ordering and failure semantics

The automatic planner claim runs at the same point for parent and worker, before expansion at `tensor/src/beam_worker.rs:435-453` and `tensor/src/realize.rs:2194-2216`. Failure classes are:

- **Fatal to the search:** protocol/schema version mismatch, worker setup failure, registration or factory absence, planner fingerprint or exact-target mismatch, identity disagreement between the worker artifact being timed and the parent's reproduction, and any compile/validation/load/launch error while reproducing the final selected program. These propagate; they never select generic execution.
- **Dropped candidate, search continues:** an individual tuning candidate fails to compile, validate, or lower under the target planner. That candidate is removed from the search without any generic execution of it; the remaining candidates continue.

Explicit BEAM stays unchanged in the first slice. Later target-owned tuning (section 13, after Milestone 5) is deterministic: choices are made on the symbolic graph at prepare time, the worker reports the winner's plan identity, and the parent re-derives and verifies that identity before publishing. No midpoint dynamic-shape specialization is introduced: a candidate either plans symbolically for the declared variable ranges or is dropped.

## 4. Semantic analysis contracts

### 4.1 `MatmulSpec`

`MatmulSpec` is one generalized, target-neutral description of the claimed computation. It is an ordinary Rust value with no serialization, canonical encoding, or identity requirements. It lives beside the analyzer under `schedule/src/optimizer/`; if `Op::Matmul` is introduced, the type moves to `ir` unchanged in meaning.

The following is an interface sketch; field names may be refined during implementation without changing their contracts.

```rust
struct MatmulSpec {
    axes: MatmulAxes,
    operands: OperandMaps,
    output: OutputMap,
    product_dtype: DType,
    accumulator_dtype: DType,
    initialization: AccumulatorInitialization, // Zero | PostAdd
    reduction: MatmulReduction,
}

struct MatmulAxes {
    batch: Vec<AxisBinding>, // output order, outermost to innermost
    m: Vec<AxisBinding>,     // output order, outermost to innermost
    n: Vec<AxisBinding>,     // output order, outermost to innermost
    k: Vec<AxisBinding>,     // reduction order, outermost to innermost
}

struct AxisBinding { axis: AxisId, end: Arc<UOp> } // end: the original RANGE bound, not a copied expression

struct OperandMaps { a: OperandMap, b: OperandMap, c: Option<OperandMap> }

struct OperandMap {
    dims: Vec<OperandAxis>,    // named bindings or an explicit broadcast extent UOp
    provenance: Vec<Arc<UOp>>, // original load/view/index/cast roots, retained as linked UOps
}

enum OperandAxis { Axis(AxisBinding), Broadcast { extent: Arc<UOp> } }

struct OutputMap { dims: Vec<OutputAxis> }
enum OutputAxis { Batch(AxisBinding), M(AxisBinding), N(AxisBinding) }

struct MatmulReduction { op: MatmulReduceOp, reassociation: Reassociation } // op: Sum only initially
enum Reassociation { SourceOrdered, DeterministicTargetOrder }
```

`MatmulAxes`, operand maps, and output maps contain only references to existing UOps and small axis-role variants. They do not introduce index expressions, address expressions, tiles, layouts, address spaces, threads, events, workspaces, launch geometry, or physical instructions. `provenance` points to the existing UOps; it is not a second serialization of their math.

The initial slice may use one M and one N binding while retaining ordered vectors for K and batch. Multiple K bindings are necessary to avoid reintroducing the first-reduce assumption. Supporting multiple M/N bindings is an implementation simplification choice, not a reason to change the contracts.

### 4.2 Meaning and invariants

For zero-based `C = A * B`, each output element is:

```text
acc = +0
for k in declared outer-to-inner K order:
    acc = acc + product_dtype(A[m, k, batch] * B[k, n, batch])
D[m, n, batch] = accumulator_dtype(acc)
```

For `PostAdd(C)`, `C` is added exactly once outside K. Initializing the physical accumulator from `C` is not numerically equivalent for every floating-point rounding and K order; a target may do so only when its declared numeric policy permits that reassociation, and the choice joins the target's numeric identity. Any cast outside the claimed REDUCE/ADD remains outside the claim.

Required invariants:

- Every M binding occurs in A and every N binding occurs in B with its original logical role; neither is a reduction binding. A rangeify-proven extent-1 M/N binding may instead be projected from a canonical two-axis output when its physical coordinate is constant zero. Every occurrence of the same `AxisId` names the same bound UOp; conflicting extents are a candidate hazard.
- Every K binding occurs once in the ordered reduction list and exactly once in each operand's logical index, except that an extent-1 K binding may have constant-zero physical operand addresses. K is consumed exactly once, not once per physical tile.
- Batch bindings and broadcast extents explicitly define input/output correspondence. No implicit batch, M, N, or output dimension reordering is allowed.
- `OutputMap.dims` is the authoritative output shape order. Its batch, M, and N entries preserve the original logical output order; shape inference does not reorder them or infer a different order by broadcasting three prefixes.
- `product_dtype` equals the dtype of the original multiplication result; `accumulator_dtype` equals the claimed reduction/output dtype. C has accumulator dtype or its cast remains outside the op.
- `OperandMaps.c.is_some()` iff `initialization == PostAdd`; `Zero` has no C source. Spec validation rejects the mismatch.
- **Alias eligibility.** A and B may alias each other (both are read-only inside the claim). The output may not alias A, B, or C unless the target proves its physical schedule never reads an element after writing it; the default physical policy is to decline aliased outputs before claim. Alias eligibility is part of the target's physical identity.
- **Integer overflow policy.** Integer matmul is declined until a target declares whether accumulation wraps, saturates, or is out of domain, and records that choice in its numeric identity. The first slices are floating-point only.
- K order is explicit. `SourceOrdered` preserves the original nested-loop addition order. `DeterministicTargetOrder` is permitted only where the source graph's existing optimization contract already permits deterministic reassociation; the exact target order becomes part of the target's numeric identity. No floating atomic reassociation is implicit.
- K = 0 returns accumulator zero for `Zero`, and exactly C for `PostAdd`, including signed zero and NaN propagation. Restricted targets may decline this case before claim.
- The described computation is a pure value operation. Its linked operand UOps retain their ordinary LOAD effects; the claim itself has no writes, barriers, events, workspaces, or launch effect.

Unit output-axis projection uses the canonical output suffix `[M,N]`, with any proven batch prefix retained. Scalar reductions, elementwise products without that output provenance, arbitrary reshapes, and broadcast-only graphs remain declines. The unit marker is temporary graph provenance, not a persistent candidate or a semantic `Op::Matmul`; an unclaimed optimizer path releases it before ordinary scheduling. Requested unit reduction axes likewise remain tensor REDUCEs through rangeification instead of being discarded before analysis.

For canonical `[batch..., M, N]` outputs, an output-prefix range used by only one operand is a broadcast batch axis, not an additional M or N axis. The corresponding `OperandAxis::Broadcast` entry is required before a target may use a zero batch stride. This role rule does not apply to noncanonical multi-axis output orders; their existing explicit output mapping is preserved. Physical plans must separately prove the affine addresses, logical buffer extents, and output ownership rather than treating this semantic role as a layout proof.

An outer cast after the claimed expression stays linked outside the claim. A candidate that would require moving a cast into or out of K without preserving the original dtype semantics is not a matmul candidate.

### 4.3 Pure analysis and the transient `MatmulCandidate`

Create a focused matmul analysis module under `schedule/src/optimizer/`, refactoring reusable range/cast logic from `tc.rs`. Its input is a read-only scheduler/kernel view. For each `Op::Reduce(Add)` in deterministic graph order it:

1. Recognizes `REDUCE(ADD, MUL(a, b))`, or a separately claimed `ADD(reduce, C)` / `ADD(C, reduce)` post-add root.
2. Proves axis uses from actual dependencies, not merely range membership in a backward slice.
3. Records M-exclusive, N-exclusive, ordered K, batch, broadcast, output mapping, product/accumulator dtypes, and linked view/cast provenance.
4. Produces zero or more `MatmulCandidate`s and structured decline diagnostics. Multiple candidates are normal; there is no “first REDUCE wins” rule.

```rust
struct MatmulCandidate {
    root: Arc<UOp>,   // claimed root: the REDUCE, or the whole outer ADD for PostAdd
    reduce: Arc<UOp>, // the original REDUCE
    spec: MatmulSpec,
}
```

A `MatmulCandidate` contains no target tile, dtype emulation, launch choice, physical resource, digest, or cache identity. It is valid only while its input graph snapshot is unchanged; any rewrite, including one made by a planner trial on an owned clone, makes it stale, and analysis is rerun on the new snapshot. It never leaves the stack of the planner that requested it.

Target policy decides whether to claim `Zero` by replacing only the REDUCE or `PostAdd` by replacing the whole outer ADD. A shared REDUCE with independent users can still be claimed as `Zero`; a fused `PostAdd` claim requires proving that replacing the whole ADD preserves every user.

Candidate hazards requiring decline include:

- an ambiguous M/N/K role within the claimed contraction, including an axis required to be both an output and K reduction binding;
- a K axis absent from either operand, consumed more than once, or outside the claimed reduction;
- C depending on K, an ambiguous broadcast/output mapping, or a second outer accumulation of the same result;
- unsupported dtype/cast semantics, vector/image values that cannot be represented exactly, or a product/output dtype mismatch;
- writes, control flow, volatile/gated effects, or unresolved callable boundaries inside the required view/provenance that prevent a complete proof;
- two operands sharing the would-be exclusive M or N range, or any axis with conflicting logical roles;
- an output/store mapping that cannot be preserved without restructuring the graph (route to `plan_graph`, not to a per-kernel claim).

An outer reduction over an M/N result is semantically legal and remains a candidate, although a physical target such as the current WMMA planner may decline it before claim.

Loads and ordinary value producers may remain opaque linked UOps; the target planner decides whether it can lower them. Decline diagnostics must distinguish “not a matmul”, “candidate hazard”, and “target declined”; only the latter is a normal generic-path selection.

### 4.4 Optional `Op::Matmul` for cross-stage claims (deferred)

`Op::Matmul` is introduced only alongside the first real graph-plan consumer that needs an accepted claim to survive `plan_graph` -> kernel splitting -> `plan_kernel` (for example Ascend split-K with layout-conversion kernels or GM partials). It is not needed for Milestone 1 NVIDIA, the restricted single-kernel Cube slice, or the Apple AMX slice, and it is not added as unused scaffolding.

When it exists, its linked spec UOps are explicit, ordered children. The a, b, and optional c sources come first, followed by every `Arc<UOp>` the spec references in a fixed documented order (batch ends, M ends, N ends, K ends in declared order, broadcast extents, then A, B, and C provenance roots). `children()` returns exactly that list; `with_sources` rebuilds the op only when the source count and order match, and reconstructs the spec with each linked UOp placed back at its documented position, failing otherwise. Substitution may replace a linked UOp only by one that keeps the same `AxisId` and logical role. A spec that hides `Arc` links inside metadata and is therefore invisible to generic substitution is not ordinary graph content and is not accepted.

```rust
Op::Matmul {
    // Ordered children: a, b, c (iff PostAdd), then the spec's linked UOps
    // in the documented order above. The spec stores roles and order, and
    // refers to children by position.
    sources: SmallVec<[Arc<UOp>; N]>,
    spec: Box<MatmulSpec>,
}
```

Its contracts are:

- `plan_graph` inserts it for each accepted graph-level claim. `plan_kernel` lowers it directly; it cannot decline.
- Scheduler semantics are ordinary semantics: shape is derived solely from `OutputMap` and linked extent UOps; dtype is exactly `accumulator_dtype`; ranges name existing `AxisId`s and linked `RANGE` bounds, with no new range kind or physical axis. Generic value cleanup may substitute sources only by rebuilding the exact spec and verifying all axis references; it may not commute, pad, reinterpret K, or drop provenance as a generic “simplification”.
- Cost: let `B` be the product of batch extents and M/N/K the products of their respective binding extents. One multiply plus one add per logical output/K iteration gives `2 * B * M * N * K`, with saturating arithmetic. `PostAdd` adds `B * M * N` only when the estimator is reporting arithmetic ops rather than MAC work. Do not also count a physical instruction's tile MACs for the same work. Physical padding cost belongs to target cost evaluation.
- Effects: pure value op; final global reads/writes/workspaces are ordinary graph/SINK effects.
- Serialization: wire and canonical forms encode the ordered children and every axis role, map, dtype, K order, and numeric policy; decoding re-links children by position and must round-trip exactly.
- `spec_program` rejects it in final PROGRAM input. `verify_final_sink` at `codegen/src/program_pipeline.rs:108-113` and the equivalent PROGRAM adoption path must fail on `Op::Matmul`; `do_render` must assert that its LINEAR list contains none.

**Alternative to evaluate with the first consumer:** instead of a semantic op, `plan_graph` could emit a target physical region (for example a target-owned `CALL` whose body is the already-lowered physical computation). This avoids new IR/schema work, but `CALL` bodies are traversed by generic passes (section 2), so the region must be post-compatible or built from target-owned nodes with declared effects, and kernel splitting must treat it as an ordinary kernel. The first real consumer evaluates both and picks one; neither lands before it.

The IR/schema work lands with that consumer and not before:

| File | Change (only when `Op::Matmul` lands) |
|---|---|
| `ir/src/op.rs:216-222`, `:416-436`; `ir/src/uop/core.rs:403-407`, `:1356-1362`; `ir/src/uop/constructors/hardware.rs` | Add semantic `Matmul` beside the advanced/hardware operations and update `children()` with the full ordered child list; include it in common value-op traversal with exact reconstruction in `with_sources`; add a fallible/validated constructor and do not reuse the physical `wmma` constructor at `:27-34`. |
| `ir/src/types.rs` | Move `MatmulSpec` and its small axis/map/numeric types here with deterministic `Eq + Hash + Serialize + Deserialize`. Keep physical `WmmaMetadata` unchanged at `:1489-1510`. |
| `ir/src/shape.rs:853-864`; `ir/src/dtype_rule.rs:125`; `ir/src/uop/cost.rs:91-100`; `ir/src/uop/tree.rs:95-96` | Shape only from `OutputMap` (not WMMA's broadcast-prefix-plus-vector-width rule); dtype exactly `accumulator_dtype`; one logical matmul work term with no double counting against a later physical op; readable role/K-order diagnostics. |
| `schedule/src/spec.rs:543` | Validate the semantic op while it is a legal pre-lowering value op, but reject it in final `spec_program` input. |
| `ir/src/uop/wire.rs:19`, `:82`, `:251`, `:453-460` | Add reversible `Matmul(MatmulSpec)` encoding/decoding that stores children by position with exact arity checks. Bump `OPTIMIZER_WIRE_SCHEMA_VERSION`. |
| `ir/src/uop/canonical.rs:16-17`, `:176-185`, `:661-670`, `:808` | Add canonical axis/map/dtype/numeric fields and operation name. Bump `CANONICAL_SCHEMA_VERSION`; do not silently add it to the pinned Tinygrad parity vocabulary. |

Use clean schema and identity version bumps for the new operation. Do not add readers for hypothetical old Matmul artifacts. Existing non-Matmul artifacts need no artificial churn unless their actual encoding changes.

## 5. Claim protocol and scheduler contracts

```rust
struct PlanContext<'a> {
    profile: &'a TargetProfile,       // exact target, capabilities, planner fingerprint
    worker: Option<&'a WorkerContext>, // persistent-worker context; later. Initially None.
}

struct KernelPlanRequest<'a> {
    sink: &'a Arc<UOp>,
    context: &'a PlanContext<'a>,
}

struct ClaimedKernel {
    // Intermediate target-lowered pre-PROGRAM sink; no semantic Matmul remains.
    sink: Arc<UOp>,
    // Target choices that await post; Some only for targets that own a
    // PhysicalProgramPlan. NVIDIA: None.
    pending: Option<Arc<dyn PhysicalPlan>>,
}

trait KernelPlanning {
    fn plan_kernel(&self, request: KernelPlanRequest<'_>)
        -> Result<Option<ClaimedKernel>>;

    // Artifact-owning targets only. Called once with the claimed-post sink.
    fn finalize_execution(
        &self,
        post_sink: Arc<UOp>,
        pending: Arc<dyn PhysicalPlan>,
    ) -> Result<Arc<PhysicalProgramPlan>>;
}
```

This trait is exposed through the device/renderer planning boundary, with default `Ok(None)`. Existing targets can initially retain no plan. Neither request type carries candidates; the backend calls the analyzer on the sink when it needs them and discards the result before returning.

The target planner performs all trials on owned scheduler/graph clones. On success it commits only the `ClaimedKernel`: the intermediate sink and, where applicable, its pending choices. No partially rewritten scheduler is ever visible, and no candidate or sidecar survives the call.

NVIDIA's target planner invokes the existing TensorCore/range transformation and returns a sink containing physical `Op::Wmma` with `pending = None`; its artifact-free path ends at the ordinary PROGRAM construction. Ascend's planner returns a sink with its Cube physical operations and a pending `CubePlan`; the pipeline finalizes the execution artifact after post. An Apple AMX planner would do the same with a pending `AppleAmxPlan`. None writes a semantic-to-generic expansion, and none constructs `Op::Matmul` for a single-kernel claim.

## 6. Target-owned physical plan and the optional execution artifact

### 6.1 When the artifact exists

`PhysicalProgramPlan` is an **optional** target execution artifact. It is introduced only for a target whose execution depends on state that is not visible in the lowered IR: hidden launch geometry or runtime launch configuration, memory layouts and staging regions, synchronization/event order, or runtime setup/teardown state. NVIDIA does not need it: physical `Op::Wmma` plus the scheduler axes already determine source and launch, so Milestone 1 uses the existing PROGRAM/SOURCE/BINARY identities unchanged. A target that does not need it must not be forced to adopt it, and SOURCE/BINARY identities are not bumped globally before a real consumer exists. There is one claim protocol regardless of whether the artifact is used.

For targets that need it:

```rust
struct PlanIdentity {
    backend: BackendId,
    schema: u32,
    choices: StageDigest, // complete target encoding of all plan choices
    planned_program: StageDigest,
    launch: StageDigest,
}

struct LaunchProjection {
    global_size: [Arc<UOp>; 3],
    local_size: Option<[Arc<UOp>; 3]>,
}

struct PhysicalProgramPlan {
    identity: PlanIdentity,
    program: Arc<UOp>, // immutable claimed-post SINK after all post passes
    launch: LaunchProjection,
    physical: Arc<dyn PhysicalPlan>,
}

trait PhysicalPlan: Send + Sync {
    fn identity(&self) -> &PlanIdentity;
    fn as_any(&self) -> &dyn std::any::Any;
}
```

Only the owning renderer/codegen factory knows the concrete plan type and performs the downcast. Generic core code never inspects tiles, layouts, resources, operations, effects, numerics, or backend launch settings. `finalize_execution` validates that the post passes left every target invariant intact (target-owned nodes, their order, effects, and operands), that `physical.identity()` matches the wrapper, and that both planned-program and launch digests recompute exactly from the claimed-post sink. Additional target launch configuration stays in the concrete plan; the common `LaunchProjection` supplies only the existing generic launch dimensions. Construction is typed and target-validated before source encoding or identity minting. Rendering consumes the finalized artifact; it does not re-run planning.

`choices` is a SHA-256 digest over the backend's versioned, deterministic encoding of the accepted original semantic computation (bound through source graph/spec content), the planner/schema identity, the exact SoC/target and OS/toolchain identity the plan was proven for, and **all** choices that can affect source, launch, resources, effects, or numerics: tiles, block mapping, layouts, workspace sizes/offsets, buffer lifetimes, instruction forms, synchronization, K order, rounding/reassociation, padding, and pipeline depth. `Debug` strings, hashmap iteration, object addresses, and thread scheduling are forbidden identity inputs. This binding of the accepted computation is part of the physical plan; there is no separate durable candidate object.

### 6.2 Launch and PROGRAM construction

Two validation regimes coexist:

- **Legacy programs** (plan `None`): the canonical path is unchanged. `ProgramInfo::from_sink` derives vars and launch from the sink's `SPECIAL` bindings, renderer matchers run, and `validate_program_info` requires the renderer's reported launch, vars, ABI, and target to equal `ProgramInfo`.
- **Planned programs** (artifact present): the pipeline's planned entry in `codegen/src/program_pipeline.rs`:
  1. Verifies that the post-pass sink equals the artifact's immutable program and contains no `Op::Matmul`.
  2. Verifies backend/target/schema identity and that every launch UOp is a member of that program's dependency graph (so it is numbered and optimized with it, never a detached expression).
  3. Performs the same deterministic finalization as the legacy path (control flow, CFG, PARAM numbering) on the program **and its launch expressions together**, so a launch UOp that names a `PARAM` names the final numbered node. No plan choice changes here.
  4. Constructs `ProgramInfo` from `LaunchProjection`, final ABI, and target device. Existing `ProgramInfo::from_sink` remains the path for legacy programs.
  5. Linearizes and calls `Renderer::render` with a request containing the finalized `PhysicalProgramPlan`.
  6. Runs the **planned-program validator**: it checks launch membership (every launch UOp belongs to the program), vars (the launch's variable set equals the program's declared vars), bounds (sizes are positive where required and within target limits), ABI, and device against `ProgramInfo`. It does **not** require the projected launch to equal the launch that canonical SPECIAL discovery would have derived from the sink; a planned program legitimately launches with geometry the sink does not express. Any renderer-reported disagreement with `ProgramInfo` on ABI, name, device, launch, or variables is still an error, and a renderer cannot replace the projection with its own preference.

The device `Renderer::render` signature at `device/src/device.rs:1218-1234` and the codegen convenience trait at `codegen/src/traits.rs:13-27` must both be made planned-entry-aware when the first artifact consumer lands, so there is no unplanned bypass for an artifact program. Existing targets with plan `None` retain their present behavior; no universal backend migration is required.

Ascend's current independent launch discovery at `codegen/src/ascend/mod.rs:399-412` is not sufficient for planned Cube. It remains for legacy vector behavior; planned Ascend rendering uses the launch projection finalized by the pipeline.

### 6.3 Identity propagation and replay

Where the artifact is used, add `plan: Option<PlanIdentity>` to `ProgramInfo` and `SourceStageIdentity`, and retain the actual `Arc<PhysicalProgramPlan>` in `ProgramSpec` and `CompiledSpec`. Bump `SOURCE_STAGE_IDENTITY_VERSION` and, because the nested source contract changes, `BINARY_STAGE_IDENTITY_VERSION` deliberately, in the same change that introduces the first consumer. The existing SOURCE digest covers LINEAR at `device/src/device.rs:480-506`; it does not replace plan identity because equal linear text can still imply different resources, numerics, or launch requirements.

Preserve identity and ownership as follows:

- `ProgramSpec` and `CompiledSpec` clone the same immutable `Arc`, not a reconstructed mutable copy. `Device::new`'s runtime wrapper (`device/src/device.rs:1366-1381`) checks plan identity against the bound SOURCE/BINARY identity before calling a backend loader.
- The backend `Program` retains its concrete plan clone when needed for launch/replay. Generic execution continues to receive buffers, vars, and resolved launch dimensions; it never downcasts the plan.
- `runtime/src/kernel_cache.rs:29-54` and tensor's `CachedKernel` retain the artifact/identity where used. Cache keys include complete plan identity, not only `UOp::content_hash` and a compiler family.
- Ascend's compiler identity at `runtime/src/devices/ascend.rs:60-80` currently includes only `PHYSICAL_PLAN_VERSION`. Include the full per-program plan identity in the object-cache source digest or key. Bump `OBJECT_CACHE_SCHEMA` only if its envelope changes; changed source/identity bytes naturally miss without a pointless envelope bump.
- Loading a bare binary whose SOURCE identity requires a plan, without the corresponding reconstructed artifact, is an error. Process restart re-runs deterministic planning before compiled-object cache lookup, so this does not require serializing Rust trait objects or persisting recognition results.
- **Replay.** Prepared execution keeps workspaces as ordinary schedule buffers whose extents are **prepare-time constants**. Dynamic replay re-evaluates only the launch expressions from the same artifact with the new variable values; it never recomputes a tile plan, never resizes a workspace, and never changes resource offsets. A future contract for dynamic allocation, lifetime, and in-flight reuse would be a separate design; it is not implied here.

BEAM `WorkerArtifact` (`tensor/src/beam_worker.rs:264-277`) gains a planned-program record and an optional backend plan record only when the first **BEAM-tuned** target actually needs artifact reconstruction; it carries no recognition output. An execution artifact by itself does not trigger BEAM schema changes, and the early target slices leave explicit BEAM unchanged. The planned-program record uses the existing UOp wire mechanism for the origin-free claimed-post SINK; nonsemantic metadata is stripped as for schedule-cache normalization, deferred naming remains separate, and type-erased metadata is rejected. Executable PROGRAM/LINEAR/SOURCE/BINARY stages are not wire-encoded. The backend plan record contains `PlanIdentity` plus opaque target-owned deterministic bytes. The parent decodes through the same registered backend, verifies both digests, and only then constructs `CompiledSpec` or loads/times the candidate. No `dyn Trait` is serialized. `BEAM_WORKER_PROTOCOL_VERSION` and its schema tests are bumped in that change, not before.

### 6.4 Target physical operations must survive post

A claimed sink is traversed by the same post passes as any other kernel, and `CALL` does not hide its body from them (section 2). Target physical operations therefore take one of these forms:

- **Existing physical IR** that post passes already handle, such as `Op::Wmma` with its metadata; or
- **Post-compatible target-owned nodes** built from `Custom`/`CustomI`/`Ins` with explicit dependency lists and declared effects (reads, writes, ordering, non-reentrancy), placed so that expansion, residual reduction lowering, and decomposition neither reorder nor duplicate them; or
- **A target-owned physical region** whose body is composed of such nodes and whose ordering is asserted by `finalize_execution`.

`finalize_execution` verifies the invariant set after post: node presence and order, effect flags, operand identity, and the absence of any duplicated or reordered region. A post pass that would break a target region is a compilation error at that point, not something the planner works around by running post itself.

## 7. Backend capability and registration generalizations

### 7.1 `TargetProfile`

Move ownership of optimizer-visible target capabilities from tensor/device-string matches to the backend. Initially, the existing `OptimizerRenderer` value can serve as the built-in adapter, but construction and policy ownership move behind `Renderer::target_profile` (or an equivalent renderer-owned profile object).

The profile supplies:

- stable backend identity, the **exact target** (SoC or CPU model, plus OS and toolchain identity where they gate a capability), and the full **planner fingerprint**;
- the current capabilities at `schedule/src/optimizer/renderer.rs:117-198`: local/shared/thread support, shared/local/global limits, vectorization, buffer limit, supported dtypes/operations, decomposition/rewrite behavior, and matrix planning policy;
- explicit wave size when meaningful, rather than requiring a new `RendererDevice` variant;
- `plan_graph` and `plan_kernel` through the renderer boundary, each receiving sink plus context and defaulting to no-op decline;
- backend BEAM worker policy, benchmark clock/cache behavior, and registered codegen reconstruction. In particular, `runtime/src/execution_plan.rs:1591-1601` must stop inferring clock behavior from `device != CPU`, and `tensor/src/realize.rs:2094-2096` must obtain benchmark behavior from the profile rather than a closed `RendererDevice`.

Closed built-in adapters may remain for existing targets. Generic code must not require a new backend to add a `GpuArch`, `RendererDevice`, `AddrSpace`, or `DeviceSpec` variant: `tensor/src/realize.rs:1878-1912` becomes profile retrieval rather than a device match; `schedule/src/optimizer/renderer.rs:740-747` stops deriving target identity solely from `gpu_arch()`; `RendererDevice` remains an adapter for existing physical WMMA policy rather than a prerequisite for matmul planning; and existing target-specific dtype checks such as `supports_alu_dtype` at `schedule/src/optimizer/renderer.rs:853-863` move into explicit backend capabilities.

### 7.2 Open device identity and limits

Introduce a registered form such as `DeviceSpec::Registered { backend: BackendId, device_id: usize }`. Keep established built-in variants initially to avoid churn. `BackendId` is a validated, stable, serializable backend identifier; reserved built-in names prevent collisions.

Update the closed identity paths:

- `dtype/src/lib.rs:94-116`, `:130-139`, and `:175-184`: canonicalize and identify registered devices. `base_type` can no longer promise a `&'static str` for every backend; return the stable `BackendId`/borrowed string view instead.
- `device/src/registry.rs:26-55`: built-in parsing stays local; unknown names consult registered backend names rather than immediately failing. `:95-115`: add allocator-factory registration keyed by `BackendId`; the registered branch constructs through that factory and retains normal `BufferPool` behavior.
- `runtime/src/device_registry.rs:150-160`: retain full device-factory registration, but require one application/backend registration operation to install matching allocator, codegen, device, and worker factories.
- `dtype/src/lib.rs:142-158`: `DeviceSpec::max_buffers` is no longer a universal source of truth. Move buffer_max to `TargetProfile` (already present as optimizer `buffer_max` at `schedule/src/optimizer/renderer.rs:163-167`) and make generic validation query that. Thread that value through a small `RangeifyOptions` argument to `rangeify_with_map`: the closed consumer is `schedule/src/rangeify/transforms.rs:390-400`. Update both tensor calls and direct callers in the same generalization; do not add a new match arm for each backend.
- `tensor/src/config.rs:188-204`: replace the closed optimizer-profile construction in `device_supports_storage_dtype` with registered profile lookup. The existing `DeviceResolver` at `tensor/src/config.rs:18-20` remains useful for per-call backend injection, but it does not replace allocator, rangeify-limit, benchmark, or BEAM registration.
- Keep `dtype/src/default_device.rs` free of registry dependencies. External applications can select a registered device explicitly or through `with_default_device` (`dtype/src/default_device.rs:58-65`); built-in-only simple environment parsing at `:94-112` is not extended by adding backend names to core.

Vendor SDK dynamic loading remains inside the backend's device/codegen factories. It has no bearing on the Rust trait boundary.

### 7.3 Registration lifetime, atomicity, and worker entry

- **Process-lifetime and append-only.** A registration installs factories for `BackendId` for the life of the process. It cannot be removed or replaced. Duplicate registration of the same identifier is an error, not a silent overwrite; a second registration that conflicts with the first (same allocator/codegen/device identity but different planner fingerprint) is also an error.
- **Transactional across registries.** One operation installs allocator (`device/src/registry.rs`), codegen/profile, device (`runtime/src/device_registry.rs`), and worker factories together. Either every registry accepts the entry or none does; a half-registered backend is never observable. Construction of devices remains lazy and cached (`runtime/src/device_registry.rs:179-209`).
- **Worker entry.** The BEAM worker constructor at `tensor/src/beam_worker.rs:46-71` runs before `main` and a spawned worker never reaches `main`, so an application's `main`-time registration is not available in spawned workers. Exactly one of two solutions is chosen in Milestone 4:
  - **Pre-main registration:** the backend crate exposes a constructor with the same linkage discipline as `WORKER_ENTRY` (`#[used]`, `__mod_init_func` on macOS, `.init_array` elsewhere), so registration runs in every process that links the executable. Registration order relative to `WORKER_ENTRY` must be guaranteed by the worker entry: if registration is not yet visible when the socket is present, the worker fails fatally with an explicit "unregistered worker" error rather than serving with built-in factories only. Constructors in a library that is linked but unused are not sufficient; the application executable must link the registration.
  - **Explicit post-registration worker entry:** the worker constructor only arms the entry; the application calls a `serve_beam_worker_if_requested()` after registration in `main`, which serves and exits when the socket environment is present, and is a no-op otherwise. This keeps registration in ordinary code but requires every application that spawns workers to call it.

Either way, `WorkerInit` contains `BackendId`, a serializable exact-target snapshot, compiler/planner identities, and serializable graph/plan records; it never contains a renderer, planner, allocator, or other Rust trait object. Worker construction replaces the device matches at `tensor/src/beam_worker.rs:320-409` with registered codegen/profile factories and verifies protocol/schema versions, exact target snapshot, compiler key, and complete optimizer/planner fingerprint before any candidate is compiled. A backend that cannot reproduce these identities fails before candidate compilation.

## 8. Hardware capabilities

### 8.1 Capabilities are planner inputs, not universal renderer features

No hardware matrix or vector capability is a universal renderer feature. The renderer/device boundary exposes what the target *is*; the planner decides what it *can do for this claim*. Before claiming, every planner evaluates:

- **Exact hardware:** the specific SoC or CPU model and revision, not a family name. A feature present on one generation may be absent or behave differently on the next.
- **OS and toolchain support:** whether the OS exposes the feature to user code, whether the compiler/assembler can emit it, and whether the required runtime setup is available.
- **Operation domain:** dtypes, shapes, layouts, alignment, numerics (rounding, reassociation, special values), and alias eligibility that the target has proven.

A planner that cannot prove every item for the current claim returns `Ok(None)` before claim; the original graph keeps the canonical generic execution (section 9.5). This is a normal selection outcome, not an error. `TargetProfile` carries the exact target and planner fingerprint so that planning, scheduling, compilation, and cache lookup all agree on which planner produced a result. Because compiled and cache identities include the exact target and the full plan choices, a binary or prepared plan produced for one target fails identity validation before loader or cache use on another; nothing is "tried" on unsupported hardware.

### 8.2 CPU SIMD stays general

CPU vector extensions are handled through the same principle and nothing ISA-specific is planned in this document. A CPU planner that wants to use vector units evaluates, from the `TargetProfile`: vector register width and count, available lane types, whether fused multiply-add is available and how it rounds, alignment and unaligned load/store behavior, mask or predication support, gather/scatter availability, and which of these the OS and compiler enable. Numeric policy (FMA contraction, reassociation, denormal and flush-to-zero modes) is recorded in the target's numeric identity.

Consequences that hold for any vector ISA:

- Vector width and lane count are physical choices in the plan identity, never semantic content.
- Lane masking on arithmetic does not make a memory tail safe. A planner either proves the tail's memory accesses in bounds, emits a scalar remainder, or declines tails before claim.
- The generic lowering is the yardstick at the same thread count; a vector path is enabled by default only with measured benefit.
- The vector path is a direct single-kernel lowering with existing identities unless the target demonstrates hidden runtime state that requires the execution artifact.

### 8.3 Why Ascend needs a target physical planner

The default Svod lowering model is SIMT: warp/thread fragments, LOCAL/workgroup barriers, and launch geometry discovered late from the sink. On Ascend that model cannot express what a Cube kernel actually is:

- **AIC/AIV block mapping:** which AI Core handles which output tile, and how vector cores relate to cube cores, is a program-level decision, not a thread index.
- **GM/L1/L0 staging:** inputs move GM -> L1 -> L0A/L0B through explicit transfers with capacities, offsets, and valid regions; there is no generic "shared memory" tier that maps onto this.
- **Mmad/L0C/Fixpipe:** the matrix instruction accumulates into a dedicated L0C buffer that is initialized once per tile and drained once by a Fixpipe unit; this is not a register accumulator and not a generic reduction.
- **DMA/event order:** data movement and compute are ordered by events and waits, not by warp-synchronous barriers.
- **Generic reduction destruction and late launch discovery:** by the time generic reduction lowering has scalarized the matmul, the pattern is gone (`ascend_hardware_notes.md:251-258`); and a launch discovered after rendering cannot carry the block mapping the plan chose.

Hence Ascend owns a physical planner and the execution artifact of section 6. It reuses Svod's IR, shared analysis, post passes, PROGRAM pipeline, toolchain, loader, and runtime; no second compiler and no vendor operator stack are introduced.

### 8.4 What remains universal

The claim protocol, the shared analyzer, the post passes and PROGRAM pipeline, caches and identity validation, BEAM failure classes, and registration are the same for every target. Only the physical lowering, the capability evaluation, and (where needed) the execution artifact are target-owned.

## 9. Target lifecycles

### 9.1 NVIDIA, AMD, and Metal

For each migrated Wmma-capable target the single-kernel flow is direct and artifact-free:

```text
pre-post-optimization kernel AST
  -> plan_kernel: shared analyzer on the sink (transient candidates)
  -> target selects a candidate and its MatmulSpec
  -> existing target-owned TensorCore/range transformation, driven by the
     selected candidate root (never scheduler.reduceop())
  -> physical Wmma (including existing target instruction selection); candidate discarded
  -> claimed sink (pending = None)
  -> existing post passes, once
  -> existing PROGRAM construction, render, compile, load
```

No `Op::Matmul` is constructed and no plan identity is introduced. Existing `TensorCore` configurations become the target's physical menu over time. Wmma stays physical; its threads, fragments, upcast axes, and reduce axes never enter `MatmulSpec`. Improvements are welcome but require correctness and benchmark evidence. Targets that have not adopted the planner retain plan `None`; migration of every backend is not a prerequisite.

NVIDIA WGMMA demonstrates why the lowering is opaque to the core: A may be registers or shared memory, B may use shared descriptors or MN-major transposition, fences/commit/wait may be async, and a chain is emitted as inline PTX (`codegen/src/llvm/nvptx/wgmma.rs:151-278`). The target lowering records these choices in `WmmaMetadata` and its own selection code without any common “threads/shared/async” taxonomy.

### 9.2 Ascend Cube vertical slice

Implement only a restricted static, aligned, 2-D f32 matmul first:

- positive static M, N, K; no batch, dynamic shapes, tails, or symbolic bounds;
- contiguous, proven-aligned input/output views and layouts explicitly accepted by the planner;
- `Zero` initialization initially; no C epilogue, mixed Vector/Cube engine, split-K, f16/bf16, or double buffering;
- one AIC-only synchronous kernel and one block-to-output-tile mapping chosen from measured native references;
- M/N/K tile sizes and fractal/layout requirements validated against installed CANN 9.1 helpers before claim.

The generated dataflow is exactly:

```text
GM -> L1 -> L0A/L0B -> Mmad -> L0C accumulation -> Fixpipe -> GM
```

`CubePlan` is Ascend-owned and includes the actual tiles, ND/NZ/fractal layouts, L1/L0 capacities and offsets, valid regions, block mapping, AIC launch, buffer lifetimes, event/synchronization order, K tile order, and numeric policy. `Mmad` is called as a CANN intrinsic in generated Ascend C; no GE, `aclnn`, OPP, TBE host tiling JSON, or vendor graph executor is introduced. The direct toolchain/loader route remains the one documented at `ascend_hardware_notes.md:21-85`.

L0C starts at positive zero once per output tile. K advances in the recorded tile order, every Mmad accumulates into the same L0C state, and one Fixpipe drain writes each valid output element once. There is no global floating atomic reduction and no hidden workspace in `AscendProgram`.

The single-kernel slice uses only `plan_kernel`: analyzer on the sink -> `MatmulSpec` -> Cube physical nodes + pending `CubePlan` -> candidate discarded -> post passes once -> `finalize_execution` -> `PhysicalProgramPlan` -> PROGRAM. `plan_graph` and the optional `Op::Matmul` are added together only when a real extension requires layout-conversion CALLs, GM partials, or split-K; that extension is the first real consumer of both. Those resources and dependencies are introduced after rangeification and before `create_pre_schedule`, so ordinary allocation, liveness, prepared-plan binding, and replay own them. Final global reads/writes remain visible in ordinary SINK effects.

Dynamic shapes, alternate layouts, double buffering, mixed engines, and split-K are later measured extensions, each with its own schema/identity and hardware tests. Same-dtype f16/bf16 with f32 accumulation is now separately validated as described below. Validated K8 M/N/K tails now use target-owned local padding; larger-K tails remain declined.

The current schema-v8 Cube extension also supports canonical batch prefixes, explicit broadcast zero strides, and independently owned M/N output slices with parent `ldc`. Semantic analysis supplies ordered batch roles and broadcast markers; the target proves exact affine addresses and allocation extents. Each physical Cube program has one output owner, so independent owners remain ordinary separate kernels. Split-K partials and noncanonical output orders still require future restructuring and decline.

### 9.3 Cross-stage graph flow (optional)

When a real multi-kernel consumer exists:

```text
rangeified graph
  -> plan_graph: analyzer on the sink; accept claims; prove every projected kernel/resource on owned clones
  -> insert Op::Matmul per accepted claim (or a target physical region; section 4.4)
     + conversion CALLs / GM workspaces / ordinary dependencies
  -> try_get_kernel_graph / create_pre_schedule (ordinary graph content)
  -> per kernel: plan_kernel lowers the claim directly (no rediscovery, cannot decline)
  -> post passes once per kernel; artifact finalized per kernel where owned
  -> final PROGRAM contains no Op::Matmul
```

Analysis runs once inside `plan_graph` on the incoming snapshot and is not reused after the graph is rewritten; the inserted nodes carry the accepted spec so per-kernel planning needs no rediscovery or sidecar.

### 9.4 Apple AMX

The Apple AMX target is specified in section 10. It follows the same lifecycle as Ascend (direct single-kernel lowering, pending `AppleAmxPlan`, artifact finalized after post), in an external application-linked crate.

### 9.5 Canonical generic path

When every target planner declines before claim, no `Op::Matmul` is introduced. The original graph proceeds through existing scheduling, generic reduction lowering, rendering, compilation, and launch. This is the canonical generic path, not error recovery.

## 10. Apple AMX target extension

This section is the only CPU-specific matrix extension in the plan. It replaces the former sketch with a model, local evidence, ownership, eligibility, a first slice, and exit criteria. Confidence labels used below:

- **[RE]** reverse-engineered from public work (corsix/amx at commit `483714b`, “Updates for M4”), not documented by the vendor.
- **[Local]** measured on the host in section C; see that section for scope.
- **[Design]** proposed plan contract, not yet implemented.
- **[Unverified]** explicitly not established; the slice must not rely on it.

### A. Status and evidence

Apple AMX is an undocumented, reverse-engineered CPU matrix interface on Apple silicon, issued from A64 code and executed by a dedicated unit. It is distinct from the Metal `simdgroup_matrix` GPU feature, and despite the shared name it is unrelated to Intel's AMX. There is no official forward or backward compatibility guarantee: instruction encodings, register views, and per-generation behavior are known only from reverse engineering ([corsix/amx](https://github.com/corsix/amx) and [Contrasting Intel AMX and Apple AMX](https://www.corsix.org/content/contrasting-intel-amx-and-apple-amx)). Findings labeled [RE] are evidence, not vendor commitments; the planner treats them as hypotheses that must be re-proven on the exact target (section E).

### B. Reverse-engineered model relevant to the first slice

- **State [RE]:** 8 X registers and 8 Y registers, each a 64-byte vector; 64 Z rows of 64 bytes; 5 KiB total architectural state.
- **f32 outer product [RE]:** `fma32` in matrix mode computes `Z[4·j + p][i] += X[i] · Y[j]` for lanes `i, j` in 0..15, where `p` is the Z row phase selected by the instruction (rows `p, p+4, …, p+60`). The four phases 0–3 give up to four independent 16×16 f32 accumulators in the 64 Z rows.
- **Memory [RE]:** a single-register load or store moves 64 bytes and the memory need not be aligned. A pair load or store moves 128 bytes into two consecutive registers with a fixed 64-byte stride and requires a 128-byte aligned base. There is no direct movement between AMX registers and A64 general-purpose or SIMD registers; data goes through memory.
- **Masks [RE]:** per-lane write masks exist on compute instructions, per dimension, per instruction; they do not exist on loads or stores. A masked lane therefore does not make an out-of-bounds memory tail safe.
- **Enable/disable [RE]:** `set` zeroes X, Y, and Z and enables AMX for the issuing thread; it raises an invalid-instruction exception if AMX is already enabled, so it is non-reentrant. `clr` marks all registers uninitialized (no save/restore on context switch) and returns the thread to the disabled state. The implied ABI is: AMX disabled on function entry, disabled again before return, and no foreign calls or nesting while enabled.
- **Encoding [RE]:** instructions are emitted as direct words `0x201000 | (opcode << 5) | operand`. For `ldx`/`ldy`/`stx`/`sty`/`ldz`/`stz` and the arithmetic instructions, the low 5-bit field is a GPR index and the 64-bit **contents** of that GPR are the instruction operand: a pointer (low 56 bits) with register/Z-row fields in the top bits for loads/stores, or the operand bitfield for arithmetic. For `set`/`clr` the low field is an immediate (0 or 1). There is no writeback: load/store pointers advance only through explicit A64 adds.
- **Region discipline [Design]:** the complete ordered sequence (pointer setup, `set`, loads, `fma32`, stores, `clr`) lives in one target-owned physical region with declared memory effects and ordering, in the sense of section 6.4.
- **Verification [Design]:** correctness of emission is checked by inspecting the Mach-O object's words and the surrounding A64 code (`otool`/`objdump` of the compiled object), not by an AMX-unaware disassembler alone, which renders the words as uninterpreted `.inst`/data.

### C. Verified local result (evidence only; separate from the proposed work)

**Host:** Apple M4 Max, Mac16,6; macOS 27.2.1 (build 26B131); Apple clang 21.0.0.

- **[Local] Reference suite.** Using corsix/amx at commit `483714b`, a reduced reference suite (25,000 random operands per instruction) was run with `AMX_VER=4` in an isolated child process. All 22 instructions passed in about 0.7 s with no signal.
- **[Local] f32 probe.** A focused f32 probe built from the reference macros passed 1024/1024 lanes bitwise against the emulator.
- **[Local] Harness note.** The first custom harness failed; subsequent source-controlled reference tests proved hardware execution. The exact original harness defect was not isolated, although store addressing, GPR operand handling, and output orientation were all checked during diagnosis.
- **[Compile-only]** A literal alternate-GPR corrected variant was compile-verified but not run.
- **[Unverified]** E-core behavior; dtypes other than f32; special values and non-default FPCR modes; concurrency; performance. No full GEMM was executed and no performance was measured.
- All probe artifacts were removed; nothing from these probes exists in the tree.

### D. `AppleAmxPlan` ownership

`AppleAmxPlan` is owned by the external target crate and records:

- exact SoC, encoding schema (the instruction-word layout it was proven against), OS, and toolchain identity;
- f32 microtile and Z phase assignment, X/Y operand mapping, loop and K order;
- alignment, bounds, and tail policy (tails rejected in the first slice);
- `set`/`clr` scope (one region, disabled on return), FPCR policy (the slice does not change FPCR and requires the default mode), memory effects, and address/row update discipline;
- one-thread launch initially; a future packing/workspace and thread policy (AMX state is per-thread, so multi-threading is a separate design).

`MatmulSpec` remains semantic; the candidate remains transient. The artifact is finalized after post, and `finalize_execution` validates that post did not alter the target invariants: the region's node order, effects, the `set`/`clr` pairing, pointer arithmetic, and the Z-phase assignment. `PlanContext` is used only later for persistent workers; the initial default is `None`. No `Op::Matmul` or `plan_graph` is used in the first single-kernel slice.

### E. Safe eligibility

A claim requires all of the following, evaluated before claim:

1. **Native aarch64 execution** on the exact host; no cross-compile or emulation claim.
2. **Exact supported encoding schema:** the host's SoC/revision is in the planner's proven table for the instruction-word layout in section B. An unknown SoC declines.
3. **Isolated probe:** a `fork`/`exec` child runs a fixed probe under a timeout, and its numerical output is validated by the parent. The probe performs `set`, X and Y loads, an f32 FMA, a Z store, and `clr`, and writes the Z rows to a pipe or file for comparison against the expected values. `set`/`clr` alone are insufficient: they prove only that the instructions do not fault, not that the operand layout is what the plan assumes. No random instruction probing is ever performed.
4. **Full pre-claim checks:** dtype, static shape, layout, alignment, alias eligibility, and numeric policy from section F.

A crash, timeout, or output mismatch in the probe means decline; the original graph keeps generic execution. `sysctl` model identifiers and observed Accelerate behavior are hints only and never authorize a claim. The probe result is cached in-process by exact target, encoding schema, OS, and compiler identity, and is part of the planner fingerprint. Persistent on-disk authorization is not used: each new process proves the capability before claiming.

### F. First restricted vertical slice

**Computation:** single-thread `C[32,32] = A[32,64] · B[64,32]`, all f32, contiguous row-major. `A` and `C` are 64-byte aligned; `B` is 128-byte aligned. `Zero` initialization. Ascending K = 0..63. Launch `[1,1,1]`.

**Register and loop structure [Design over the RE model]:**

- `set` once at region entry (zeroes all state).
- Four independent 16×16 f32 accumulators in the four Z phases: phase `p = 2·mb + nb` holds `C[16·mb .. 16·mb+16, 16·nb .. 16·nb+16]`, with Z row `4·r + p` holding output row `r` of that block.
- For each K: pair-load two B panels (`B[k, 0..16]` and `B[k, 16..32]`) into X0 and X1, pair-load two staged A panels (`A[0..16, k]` and `A[16..32, k]`) into Y0 and Y1, then issue four `fma32`: `(X0,Y0) -> phase 0`, `(X1,Y0) -> phase 1`, `(X0,Y1) -> phase 2`, `(X1,Y1) -> phase 3`. Since `fma32` computes `Z[4j+p][i] += X[i]·Y[j]`, X carries B columns and Y carries A rows, producing row-major C directly.
- Store all 64 Z rows with 64-byte `stz` to `C + (16·mb + r)·128 + nb·64`, with explicit address and Z-row updates between stores.
- `clr` on normal return; the region has no other exit.

**A-panel staging constraint [Design].** In row-major `A`, the panel `A[16·mb .. 16·mb+16, k]` is a 16-element gather with a 256-byte stride, not a contiguous 64-byte region, and AMX has no strided register load or register-to-register path from NEON. The first slice therefore stages each K's two A panels through a fixed 128-byte-aligned **kernel-local** scratch using A64/NEON loads and stores, followed by one pair `ldy`. The scratch's size and addressing are fixed by the plan and its memory effects are explicit; it is not a GLOBAL or prepared-plan workspace and requires no `plan_graph`. Pre-transposed packing of `A` is a later optimization, not part of this slice.

**Rejected before claim:** `PostAdd`, K = 0, dynamic shapes, tails, batch, other layouts, split-K, and other dtypes.

**Benchmarking:** only after correctness. The yardsticks are the generic SIMD lowering at the same single thread and Accelerate as an external reference; neither is a dependency of the target. Enablement by default requires a measured benefit that is reported with the costs in section G.

### G. Exit criteria

- Host/generic numeric policy correctness: bitwise against a local reference on the slice shape, and within the declared policy against the generic lowering (the slice changes K order relative to nothing; it is `SourceOrdered` ascending K with fused products).
- Changed-input sentinel replay: sentinel-filled `C`, two different `(A, B)` inputs, every element overwritten and correct on each call, proving `set` re-zeroes state and no result is cached.
- Special values and FPCR: either proven under the declared policy or the path is disabled when the FPCR is not in the default mode. Infinities, NaNs, and signed zeros are covered by tests or the input domain is restricted accordingly.
- AMX disabled on return from every call, including error paths; concurrent independent plans on different threads are safe (state is per-thread; no shared scratch).
- Mach-O encoding sequence verified against the words and surrounding A64 in the compiled object.
- Unsupported cases (every item in the reject list, plus an aliased output, misaligned operands, and an unknown SoC) preserve the original graph and run the canonical generic path.
- Post-claim errors are visible: a failed `finalize_execution`, render, compile, load, or launch propagates with no generic retry.
- No hidden GLOBAL workspace, candidate, `Op::Matmul`, or BEAM protocol change: the A-panel scratch is fixed kernel-local storage with declared effects; the candidate is discarded; the BEAM explicit path is unchanged.
- Plan, source, binary, and replay identity agreement, verified the same way as for Ascend.
- Performance reported with prepare time, first call, replay, packing/staging cost, and comparison against the two yardsticks at one thread.

## 11. Design rationale: transient recognition is sufficient for single-pass lowering

The simplification — no durable candidate object and no mandatory semantic op — was checked against how Tinygrad handles analogous recognition at commit `299f5a7560284fd2e8ef04746d53392e8a8808c2`:

- [`tinygrad/codegen/opt/postrange.py`](https://github.com/tinygrad/tinygrad/blob/299f5a7560284fd2e8ef04746d53392e8a8808c2/tinygrad/codegen/opt/postrange.py) represents vectorization as ordinary UPCAST ranges recorded in `KernelInfo.applied_opts`; there is no `VectorizationCandidate` type and no semantic vector op.
- [`tinygrad/codegen/__init__.py`](https://github.com/tinygrad/tinygrad/blob/299f5a7560284fd2e8ef04746d53392e8a8808c2/tinygrad/codegen/__init__.py) expands UPCAST ranges to shaped values and later devectorizes them.
- [`tinygrad/codegen/late/coalesce.py`](https://github.com/tinygrad/tinygrad/blob/299f5a7560284fd2e8ef04746d53392e8a8808c2/tinygrad/codegen/late/coalesce.py) keeps coalescing analysis in temporary maps keyed by renderer capabilities, rewrites accepted memory groups into SHRINK/STACK/width accesses, then discards the analysis.

Tinygrad does not use backend claim/decline or a separate physical-plan artifact; its vector choices persist in transformed IR and `applied_opts`. The analogy is limited to this: transient recognition followed by direct rewriting is sufficient when recognition and lowering happen in one pass and the lowered IR carries everything rendering needs. That is exactly the NVIDIA case: the claimed sink with physical `Op::Wmma` and its axes is self-describing, so no artifact is required. Svod additionally has targets whose execution depends on state the IR cannot carry (Cube block mapping and staging; AMX enable/disable and staging), which is why those targets own an execution artifact, and why a cross-stage claim needs the optional `Op::Matmul`. The plan does not depend on Tinygrad's architecture.

## 12. Out-of-tree registration

The following is **illustrative only**, not current API and not a commitment to future crate filenames:

```rust
struct ApplicationBackend;

impl svod_runtime::Backend for ApplicationBackend {
    fn id(&self) -> &BackendId { /* stable id */ }
    fn allocator_factory(&self) -> Arc<dyn AllocatorFactory> { /* real allocator */ }
    fn codegen_factory(&self) -> Arc<dyn CodegenFactory> { /* real Renderer + Compiler */ }
    fn device_factory(&self) -> Arc<dyn DeviceFactory> { /* Device::new with the real SDK loader */ }
    fn worker_registration(&self) -> WorkerRegistration { /* the same linked constructors in the BEAM worker */ }
}

fn main() {
    svod_runtime::register_backend(Arc::new(ApplicationBackend)).unwrap();
    // Application use of svod_tensor with DeviceSpec::Registered { ... }.
    // With the explicit-entry solution: svod_runtime::serve_beam_worker_if_requested();
}
```

The registration object contains Rust factories only for the lifetime of the process (section 7.3). `WorkerInit` contains `BackendId`, a serializable exact-target snapshot, compiler/planner identities, and serializable graph/plan records; it never contains a renderer, planner, allocator, or other Rust trait object.

Every BEAM worker must run the same application-linked registration constructors before serving jobs, through pre-main registration or the explicit worker entry of section 7.3. A worker that finds no registration for a requested backend fails fatally; it never falls back to built-in device matches.

The worker policy replaces the device match at `tensor/src/realize.rs:1930-1936`; it does not add a new `GpuArch` arm. A backend that cannot reproduce the parent's identities must fail before candidate compilation.

Milestone 4 proves this with a real backend registered outside the core target matches, not a toy that only prints a registration message. The Ascend implementation is the preferred proof because it exercises device factories, SDK loading, the execution artifact, and hardware artifacts; another real backend is acceptable if Ascend extraction would create avoidable disruption.

## 13. Implementation milestones

### Milestone 1 — Pure `MatmulSpec` analysis and the narrow NVIDIA second-reduction improvement

**Dependencies:** none beyond the baseline design agreement.

**Deliverable:**

- Add the pure shared analyzer (`MatmulSpec`, transient `MatmulCandidate`, structured decline diagnostics) under `schedule/src/optimizer/`, refactoring reusable range/cast logic from `tc.rs`. Candidates carry no digest, serialization, or identity.
- Add `plan_kernel(sink, context)` returning an intermediate `ClaimedKernel` with direct `MatmulSpec -> physical Wmma` lowering. Thread the selected candidate root (not `scheduler.reduceop()`) through every NVIDIA lowering stage: operand/cast peeling, range splitting, commute/pad, WMMA construction and substitution, and the post-TC finishing passes. Remove every implicit first-reduce lookup from that path.
- Route the claimed sink through the existing post passes once. Factor the Stage 9-onward finishing passes into the helper the pipeline calls.
- Keep explicit `Opt::TC` and BEAM `Opt::TC` unchanged.
- No `PhysicalProgramPlan`, `PlanIdentity`, plan schemas, PROGRAM/SOURCE/BINARY identity changes, BEAM protocol changes, or `Op::Matmul`.
- Keep generic behavior byte-for-byte equivalent at the planner boundary on decline.

**Proof of the problem first:** construct the fused kernel (an independent reduction combined with a standard f32/f16 GEMM inside one store) and show, via an IR dump at the optimizer entry, that the baseline presents both `REDUCE`s to a single optimizer call with the GEMM second in toposort, and that the baseline leaves it generic. Independent outputs may be split into separate kernels by `try_get_kernel_graph`; if the dump shows a split, the example is restructured until one call contains both, because otherwise the missed pattern is not reproduced.

**Real improvement and benchmark:** show that the new NVIDIA planner executes the GEMM through WMMA where the baseline leaves it generic. Validate against the generic result and host reference. Benchmark that affected case and ordinary 256/512/1024 GEMMs using the existing pattern at `tensor/benches/optimization.rs:51-114`; report hardware, dtype, prepare time, replay time, and any standard-GEMM regression. Do not declare success for enabling WMMA alone.

**Suggested ownership:** one agent owns the shared analyzer; one owns the NVIDIA target planner and direct lowering; the main agent owns integration and benchmark review.

**Exit criteria:**

- accepted and declined protocol tests pass; analyzer determinism and non-mutation tests pass;
- the IR dump proves the second-reduction example reaches one optimizer call and is claimed;
- the claimed sink's post passes run exactly once, and unrelated reductions in the same kernel are lowered generically;
- explicit `Opt::TC` tests are unchanged and pass;
- no `Op::Matmul`, `PhysicalProgramPlan`, plan identity, or schema change exists anywhere in the tree;
- the affected NVIDIA GEMM is correct and measurably uses the specialized path, with a reported before/after result;
- standard GEMM correctness/performance shows no unexplained regression;
- no runtime fallback path exists.

**Implementation status:** the shared analyzer, direct candidate-to-WMMA planner, exact-root rewrite tracking, and intermediate claimed-sink boundary are implemented and hardware-validated. Real rangeified `END` outputs, multi-output stores, ordinary value producers, empty-K recognition, and aliased-output/output-map safety declines are covered. Host verification passes 1,891 schedule tests and 36 focused tensor matmul tests, plus workspace clippy with warnings denied. Outer-reduced GEMMs still conservatively use the generic path at the analyzer's output-proof boundary.

CUDA validation used an NVIDIA GeForce RTX 3060 (SM 8.6), driver 620.85.02. The fused second-reduction case and the existing f16, bf16, and int8 tensor-core tests all match their host references. The fused case has f16 inputs, f32 accumulation, and an independent f32 reduction in the same kernel; its WMMA replay is 3.64x faster than generic execution. Preparation and replay are measured separately:

| Case | Numeric path | Prepare | Replay | Throughput |
| --- | --- | ---: | ---: | ---: |
| Fused 256³ + independent reduction, generic | f16 inputs / f32 accumulation | 162.859 ms | 41.724 µs | 804.2 GFLOP/s |
| Fused 256³ + independent reduction, WMMA | f16 inputs / f32 accumulation | 170.422 ms | 11.460 µs | 2,928.1 GFLOP/s |
| Ordinary 256³ heuristic GEMM | f32 | not sampled | 41.342 µs | 811.6 GFLOP/s |
| Ordinary 512³ heuristic GEMM | f32 | not sampled | 196.32 µs | 1,367.3 GFLOP/s |
| Ordinary 1024³ heuristic GEMM | f32 | not sampled | 1.5356 ms | 1,398.5 GFLOP/s |

### Milestone 2 — Optional target execution artifact, with its first real consumer

**Dependencies:** Milestone 1. Lands together with the first target that needs it (Ascend Cube in Milestone 3); it does not land as unused scaffolding, and NVIDIA does not adopt it.

**Deliverable:**

- Add `PhysicalProgramPlan`, `PlanIdentity`, `LaunchProjection`, `finalize_execution`, the planned PROGRAM entry, and the planned-program validator of section 6.2.
- Propagate plan identity through `ProgramInfo`, SOURCE/BINARY, `ProgramSpec`/`CompiledSpec`, caches, and prepared execution for artifact-owning targets only; bump the stage identity versions in this change.
- Leave explicit BEAM and its protocol unchanged. Target-owned tuning records are deferred until a real BEAM-tuned target needs them.
- Leave NVIDIA and other existing backends at plan `None`; do not implement `plan_graph` before something uses it.

**Suggested ownership:** device/codegen pipeline owner; tensor cache/BEAM owner; the consumer backend's owner for plan encoding and rendering.

**Exit criteria:**

- intermediate claimed sink -> post once -> artifact finalized, with an injected post-pass mutation of a target region caught by `finalize_execution`;
- source, launch, ABI, binary, loaded program, and replay all validate the same plan identity;
- the planned-program validator accepts a launch that canonical SPECIAL discovery would not derive, and rejects a launch UOp outside the program, a var mismatch, and an ABI/device mismatch;
- changing any tile/numeric/resource/launch choice changes identity and produces a cache miss;
- replay re-evaluates launch expressions while workspace extents stay at their prepare-time values;
- explicit BEAM and its protocol remain unchanged;
- injected post-claim render/compile/load/launch errors are visible with no generic retry;
- Milestone 1 benchmarks remain valid.

### Milestone 3 — Ascend Cube, restricted direct single-kernel

**Dependencies:** Milestones 1–2; native Ascend C Cube reference and hardware access.

**Deliverable:**

- Implement the restricted f32 Cube physical nodes, planner, source emitter, AIC launch projection, and plan identity through `plan_kernel` only: analyzer on the sink -> `MatmulSpec` -> Cube nodes + pending `CubePlan` -> candidate discarded -> post once -> artifact. No `Op::Matmul` is introduced.
- Add `plan_graph` together with the optional `Op::Matmul` (or the target-region alternative) and its IR/wire/canonical/spec/cost work (section 4.4) only alongside the first real split-K or layout-conversion consumer, as a follow-up to this milestone, not as unused scaffolding.
- Extend existing Ascend benchmark/native-reference harnesses and update `ascend_performance_plan.md` and `ascend_hardware_notes.md` with measured results, not predictions.

**Suggested ownership:** Ascend planner/emitter owner; native-reference/hardware verification owner; integration owner for schedule/BEAM/runtime.

**Exit criteria:**

- hardware parity with generic matmul and native Ascend C over supported K = 1/many cases and aligned rectangular shapes, using sentinel outputs, repeated changed-input replay, and stress iterations within the declared numeric policy;
- K = 0 and unsupported dynamic, layout, or aliased-output cases decline before claim and preserve the original IR, with K = 0 correctness checked through the canonical generic path; validated K8 N/K tails preserve logical extents and initialize local padding, while larger-K tails decline;
- source, plan, launch, ABI, object cache, and prepared replay agree;
- no `Op::Matmul` appears in the single-kernel slice's IR, artifacts, or PROGRAM;
- TFLOP/s and end-to-end time are reported against generic and native Cube with layout/copy costs identified;
- `msobjdump` ELF/section/resource inspection succeeds where supported, and any instruction-disassembly limitation is stated rather than inferred away.

**Implementation status:** the optional artifact, planned PROGRAM/SOURCE/BINARY/cache path, and restricted Ascend Cube planner/emitter are implemented and hardware-validated. The accepted domain is direct row-major f32 with zero initialization, plus same-dtype f16 and bf16 inputs/outputs with f32 accumulation on the conservative 16x16x16 plan. All five f32 K8 tiles support arbitrary positive M/N/K with valid output extents and target-owned zeroed L1 padding; f32 K16/K32 accept only aligned K>1 without the measured one-row M-tail restriction. Unit M/N output-axis provenance is preserved through production graph analysis, including rank-1 forms. The 16-bit path uses K0=16, typed zero padding, aligned 16-bit LoadData extents, and validated Fixpipe output conversion; mixed inputs, 16-bit accumulators, and implicit f32 outputs decline. Native no-host-padding and generated prepared-plan replay have passed changed-input, sentinel and alternating bit-exact stress checks on Ascend910B3/CANN 9.1.0, including unit, rectangular and combined M/N/K-tail shapes, numerical special cases, and f32 Cube->Vector composition. Sixteen-bit matmul->SiLU composition remains declined. Cube is opt-in with `SVOD_ASCEND_CUBE=1`, requires the exact opened SoC/CANN/BiSheng snapshot and `SVOD_ASCEND_DRIVER_VERSION=25.5.0`, and remains disabled by default. This remains a restricted physical planner, not general matmul support.

### Milestone 4 — Prove real out-of-tree operation

**Dependencies:** Milestones 1–3 or an equivalent real backend with a physical plan.

**Deliverable:**

- Add open registered device identity, allocator/codegen/device/worker factory generalizations, and profile-driven limits, including the rangeify buffer-limit consumer and benchmark/storage-dtype policy lookups.
- Implement process-lifetime, append-only, transactional registration across the allocator, codegen/profile, device, and worker registries, with duplicate and conflicting registration errors.
- Implement one of the two worker-entry solutions of section 7.3 and record which; verify that a spawned worker either has the backend registered before serving or fails with an explicit unregistered-worker error.
- Register the real Ascend backend (or another real backend) through application-linked Rust factories without target-specific core enum/match edits, and demonstrate full prepare, compile, load, changed-input replay, and process-spawned BEAM compilation from an application.

**Suggested ownership:** runtime/device registration owner; tensor BEAM owner; external backend integration owner.

**Exit criteria:**

- a new backend needs no core target enum or match arm for identity, optimizer profile, allocator, codegen, device, limits, or BEAM dispatch;
- the same binary and worker reproduce complete plan identities;
- a spawned worker never serves with partial registration; duplicate/conflicting/missing registrations fail visibly;
- no Rust trait object is serialized and no dynamic Rust ABI is assumed;
- real hardware/backend execution passes, not just factory unit tests.

### Milestone 5 — Apple AMX local vertical slice

**Dependencies:** Milestones 1–2 (claimed sink and the optional artifact, since AMX has hidden enable/disable and staging state) and Milestone 4 (the AMX backend is an external registered crate). Standalone local probes may proceed in parallel as evidence.

**Deliverable:** the slice of section 10.F in an external target crate: CPU storage allocator, LLVM/codegen factories, a CPU device factory, the eligibility probe of section 10.E, the target planner, and `AppleAmxPlan`. Reuse ordinary CPU storage and launch `[1,1,1]`.

**Exit criteria:** those of section 10.G.

No other CPU-ISA-specific milestone exists in this plan.

### Later extension — target-owned BEAM tuning

After Milestone 5, a target may expose deterministic tuning choices to BEAM under section 3.4: choices made on the symbolic graph, winner identity verified by parent and worker, no midpoint dynamic-shape specialization. If hidden physical state requires reconstruction, this extension also adds the planned-program and backend plan records of section 6.3 and bumps the worker protocol then. This is not a requirement of any milestone above.

## 14. Verification plan

### 14.1 Recognition and claim

Add tests outside implementation files under the existing test modules, following `CLAUDE.md`:

- `schedule/src/test/unit/optimizer/tc.rs`: enumerate multiple reductions; the matmul is second; ordinary first-reduce matmul; no reduce; wrong reduce op; cast/widening cases; shared ranges; K = 0/1/many; an outer reduction over an M/N result remains a semantic candidate while the current WMMA planner declines it; C inside/outside K; volatile/gated/write hazards; batch/broadcast permutations; aliased output declined; A/B alias accepted.
- Determinism property tests reorder graph construction/traversal inputs without changing semantic content and require identical candidate order and specs. Non-mutation tests snapshot scheduler content, applied opts, axes, and selected TC before/after analysis; decline preserves `Arc::ptr_eq` or the established canonical content identity at the planner boundary.
- Acceptance tests force failures after each trial phase and prove no partial commute/pad/shift/WMMA/Cube graph is visible, and that no recognition output survives the planner call.
- Post-pass counting tests on a claimed kernel that also contains an unrelated reduction and a scan: expansion, reduction lowering, and each final target pass run exactly once; the unrelated reduction is lowered generically; the claimed `REDUCE` is absent from the claimed sink.
- Explicit `Opt::TC` tests: `apply_opt` still mutates immediately, a following opt sees post-TC axes, and the double-application guard at `schedule/src/optimizer/opts.rs:159` still holds.
- Negative tests verify there is no Matmul-to-REDUCE/MUL rewrite, no semantic Matmul in final SINK/LINEAR/PROGRAM, no generic retry after accepted-plan errors, and (until the optional op lands) no `Op::Matmul` constructed anywhere. Planning request types contain only sink and context; a review/test guard ensures no candidate field is reintroduced.

### 14.2 IR and numeric contracts

- `schedule/src/test/unit/optimizer/mod.rs`: `MatmulSpec` shape/dtype/range invariants, alias eligibility, integer overflow policy (integer dtypes decline), and analyzer diagnostics. Existing WMMA-only cost tests at `ir/src/test/unit/uop/cost.rs` remain unchanged in Milestone 1.
- After `Op::Matmul` lands only: `ir/src/test/unit/wire.rs` and `canonical.rs` cover schema rejection, deterministic round trips, ordered-child reconstruction, axis-order preservation, output-map/provenance/dtype/K-policy preservation, rejection of a spec whose linked UOps are not children, and allocation-independent hashes; `ir/src/test/unit/uop/cost.rs` covers `2*B*M*N*K` logical work, PostAdd counted once, no double counting after physical lowering, and saturation; `schedule/src/spec.rs` tests cover pre-lowering acceptance and final `spec_program` rejection.
- Numeric cases cover positive/negative signed zero, empty K, infinities, NaNs, very small/large K, PostAdd, dtype casts, output bounds, output/input alias eligibility (aliased output declined or proven safe), and the integer overflow policy (wrap/saturate/decline, as declared; declined in the first slices).
- Each target records its product rounding, accumulator rounding, K order, FPCR or equivalent mode policy, and reassociation identity. NVIDIA results are compared with generic/source-order references under that policy; Ascend f32 `Mmad` is compared with both generic and native C rather than assumed TF32-equivalent.

### 14.3 Physical artifacts, replay, and errors

- Where the artifact is used: plan is typed and target-valid before encoding; identity is stable across processes and changes for every material tile/layout/resource/effect/numeric/launch/target choice.
- Legacy launch validation is unchanged; planned-program validation accepts non-canonical launch and rejects membership/vars/bounds/ABI/device violations. Mutating a renderer's reported launch is a test failure, not a mechanism for choosing launch.
- CFG/PARAM numbering tests: a launch expression naming a `PARAM` names the final numbered node.
- SOURCE/BINARY validation rejects missing, mismatched, or cross-program plan identity where a plan is required, and is unchanged for plan-`None` programs.
- Replay tests with changed variables: launch expressions re-evaluate; workspace extents and offsets are identical to prepare time; a prepare-time workspace is never resized.
- In-memory kernel cache, object cache, BEAM artifacts, prepared plans, and changed-input replay preserve identity.
- Fault injection covers target validation, source rendering, compiler rejection, binary validation, loader failure, launch failure, and synchronization failure. Only pre-claim `Ok(None)` may select generic execution.

### 14.4 External registration and BEAM

Use `device/src/test/unit/registry.rs`, `runtime/src/test/unit/device_registry.rs`, and `tensor/src/test/unit/beam_worker.rs` to verify:

- registered parsing, canonicalization, allocator pooling, buffer limits, device caching, and codegen reconstruction;
- duplicate, conflicting, and partial registration fail; a failing registration leaves no allocator/codegen/device/worker entry behind;
- a spawned worker with the chosen worker-entry solution registers before serving; a worker without registration fails with an explicit error;
- worker protocol/schema mismatch, planner fingerprint mismatch, exact-target mismatch, missing factory, incomplete registration, and plan-record corruption fail before execution;
- BEAM failure classes: protocol/setup/identity/final-winner errors are fatal; a failing tuning candidate is dropped without generic execution and the search continues; explicit BEAM is unchanged in the first slice;
- spawned and in-process workers use the same backend and planner identities;
- parent and worker agree on planned sink, physical choices, launch, SOURCE, and BINARY identities.

### 14.5 Backend and hardware gates

Run the project checks from `CLAUDE.md` at each integration point:

```bash
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- --deny warnings
SVOD_DEVICE=CPU cargo test --workspace
SVOD_DEVICE=CUDA cargo test -p svod-tk --release --lib
```

Use `SVOD_DEVICE=AMD` for the corresponding available backend, the focused Ascend suites on the 910B3, and the Apple AMX slice on the local M4 Max host. Include fresh-cache and warm-cache runs, first preparation versus replay, dynamic bindings where supported, and standard existing tensor/device tests. Record unrelated baseline failures rather than masking them.

Ascend hardware tests must include sentinel-filled outputs, tails outside the accepted domain, K = 0/1/many, rectangular M/N/K, repeated replay, stress, generic and native references, and artifact inspection. CPU simulation alone is not synchronization evidence. Compilation success alone is not correctness or performance evidence.

Apple AMX tests are those of section 10.G: the eligibility probe (pass, crash, timeout, and mismatch each mapped to claim or decline), Mach-O word inspection, sentinel replay, FPCR gating, disabled-on-return, and concurrent independent plans. Compilation success alone is not evidence that AMX executed.

## 15. Artifact/cache and replay acceptance matrix

There is no recognition artifact and no artifact for the intermediate claimed sink. Candidates are recomputed on every planner invocation and never persisted; the accepted computation is bound into the target's physical lowering and, where one exists, the execution artifact.

| Artifact | Must preserve | Acceptance check |
|---|---|---|
| Target execution artifact (only where used) | complete typed choices, the accepted semantic computation via source graph/spec content, exact target/schema identity, and the target-owned payload | validity and identity independent of source text; absent for NVIDIA and other plan-`None` targets |
| Claimed-post SINK | no Matmul; all global effects ordinary; target regions intact | planned-program digest and final-sink validation |
| Schedule cache / pre-schedule | normalized graph content, including any graph-claimed `Op::Matmul` once it exists | covered by the existing graph-content cache key; planner identity prevents cross-contract reuse |
| `ProgramInfo` | launch projection/ABI (legacy: SPECIAL-derived; planned: artifact projection) plus plan identity where used | launch derived before LINEAR/SOURCE; planned-program validator |
| SOURCE | linear/source digests, ABI, target, entry; plan identity where used | independent re-derivation |
| BINARY | exact SOURCE, compiler key, bytes; nested plan identity where used | validation before loader/object-cache use |
| Compiled/loaded Program | immutable artifact Arc or backend-decoded equivalent, where used | loader and runtime identity agreement |
| Cached/prepared plan | binary/source identity, launch UOps, prepare-time workspace extents | warm/cold equivalence; replay re-evaluates launch only |
| BEAM result | worker opts, planned sink, launch, stage identities; plan record where used | parent reproduction before publish |

## 16. Documentation updates required by implementation

Implementation must update the documents whose behavior it changes:

- `ascend_performance_plan.md`: replace the prospective Cube milestone with actual scope/results, and reconcile its broad physical-plan language with the optional, target-owned execution artifact.
- `ascend_hardware_notes.md`: record measured f32 `Mmad` numerics, alignment/layout proof, launch form, and inspection limitations.
- `ascend_backend_plan.md` if the validated backend/test baseline changes.
- Relevant READMEs only where public registration, artifact, or optimizer behavior changes; do not create parallel design documents.

This document remains the architecture plan until implementation status is explicitly added with verified results.

## 17. Ownership and sequencing summary

| Workstream | Primary files | Depends on |
|---|---|---|
| Transient analysis (`MatmulSpec`, `MatmulCandidate`) | new schedule matmul analysis module; `schedule/src/optimizer/tc.rs` refactor | M1 start |
| NVIDIA target plan (direct `MatmulSpec -> Wmma`, intermediate claimed sink) | `schedule/src/optimizer/{heuristics,opts,mod,renderer}.rs`; NVPTX WMMA/WGMMA selection; post-pass helper | Transient analysis |
| Optional execution artifact boundary | `codegen/src/program_pipeline.rs`, `device/src/device.rs`, `ir/src/types.rs` (`PlanIdentity`), BEAM plan records | Its first real consumer (M2, with M3) |
| Optional `Op::Matmul` IR/schema | `ir/src/{op,types,shape,dtype_rule}.rs`, `ir/src/uop/{core,tree,cost,wire,canonical}.rs`, `schedule/src/spec.rs` | First real graph-claim consumer only |
| Schedule/graph plan | `tensor/src/realize.rs`, schedule kernel splitting/pre-schedule | Same consumer as `Op::Matmul` |
| Ascend Cube (direct `MatmulSpec -> CubePlan`) | `codegen/src/ascend/{plan,mod}.rs`, focused Cube emitter, runtime Ascend factory | M2 + native reference |
| External registration and worker entry | `dtype/src/lib.rs`, device/runtime registries, tensor BEAM/realize | Real planned backend |
| Apple AMX slice | future external target crate | M1–M2, M4, local eligibility probe |

Shared IR, stage identity, and registration changes need one integration owner. Backend agents own physical policy and measurements. Each milestone must land as working functionality with tests and benchmarks, not as unused scaffolding.

## 18. Explicit non-goals

- No durable `MatmulCandidate` object: no candidate digest, serialization, canonical encoding, cache, BEAM record, artifact, or request field.
- No mandatory `Op::Matmul`; it is not introduced for single-kernel lowering on any target, nor before a real cross-stage consumer exists.
- No `PhysicalProgramPlan` for every accepted claim; NVIDIA and other plan-`None` targets keep the existing identities.
- No finished program at claim time; no skipping, pre-empting, or re-running of post passes for a claimed kernel.
- No changes to explicit `Opt::TC` or BEAM `Opt::TC` behavior in the first slice.
- No `MatrixExecution` taxonomy or universal execution enum.
- No Cube represented as `threads = 1` WMMA.
- No generic memory-space, layout, tile, instruction, event, or pipeline IR.
- No semantic Matmul expansion back to REDUCE/MUL and no runtime generic fallback.
- No dynamic workspace resizing or reallocation during replay.
- No mandatory migration of every existing backend in the first series.
- No mandatory compatibility shims for old Matmul artifacts; use clean schema/identity bumps when contracts change.
- No generic physical graph before a second real backend demonstrates shared semantics.
- No GE, `aclnn`, OPP, vendor graph executor, TBE host tiling JSON, or replacement of Svod's direct Ascend compile/load/launch path.
- No dynamic Rust plugin ABI or serialized trait objects.
- No CPU matrix extension other than Apple AMX in this plan, and no AMX work beyond section 10.F: no other dtype, batching, multi-threading, E-core claim, or default enablement without measured benefit.
- No performance claim based only on source inspection, compilation, intrinsic presence, or enabled flags.

## 19. Open decisions that genuinely remain

1. **Initial Cube tile/layout/launch calibration:** exact M/N/K tiles, accepted ND/NZ layout cases, block count, and AIC entry configuration must be selected against the installed CANN 9.1 helpers and native 910B3 reference. They are not universal Ascend constants.
2. **Ascend f32 numeric identity:** exact `Mmad` product/accumulator rounding, K reassociation, NaN/signed-zero behavior, and allowable difference from scalar accumulation require hardware measurement before the planner's accepted domain is final.
3. **First graph-plan consumer and `Op::Matmul` introduction:** split-K versus an explicit layout-conversion kernel should be chosen only after the single-kernel Cube slice identifies a measured need. Whether that consumer uses `Op::Matmul` with ordered spec children or a target physical region is decided then. The hook location is settled; the first payload is not.
4. **NVIDIA affected-case tuning:** the exact fused two-reduction benchmark shape and dtype are selected to exercise the real missed pattern on available hardware, subject to the one-optimizer-call proof. A speedup threshold is not invented in advance; the exit requirement is measured specialized execution plus a reported before/after comparison and no unexplained ordinary-GEMM regression.
5. **Worker entry solution:** pre-main registration versus explicit post-registration worker entry (section 7.3) is chosen in Milestone 4 after measuring linkage behavior on supported platforms.
6. **Apple AMX A-panel staging:** the first slice stages row-major A panels through a fixed scratch; whether pre-transposed packing or a different operand layout replaces it is a measured follow-up, not a first-slice decision.
7. **Apple AMX numeric and FPCR policy:** behavior under non-default FPCR modes, with special values, on E-cores, and under concurrency is unverified (section 10.C). Until measured, the path is restricted to the default mode and one thread, and disabled otherwise.
8. **Apple AMX enablement:** default enablement requires the measured comparison of section 10.G against the generic SIMD lowering and Accelerate at one thread.
9. **External crate packaging:** repository/path/crate names and whether Ascend itself moves out of tree are deferred until the registration seam is proven. No future filename is treated as already decided.

These open points do not reopen the settled claim protocol, intermediate claimed sink, post-pass-once rule, transient-candidate rule, canonical generic path, optional-op boundary, optional artifact boundary, identity requirements, or compile-time extension model.
