---
name: tk-kernels
description: Write, check, debug and profile tile kernels with the `svod-tk` crate (tk/src). Use when adding or changing a tile program (`build::Kernel`), wiring it into `svod_tk::ops` and the config lattice, running it in the host interpreter or on a GPU, reading a lowering/layout/admission rejection, dumping a tk kernel's instruction list, LLVM IR, PTX/SASS or AMDGCN for a card this machine does not have, comparing its main loop with cuBLAS/CUTLASS/ThunderKittens/HipKittens/AITER ISA, reading the planner log or the tune store (or the config a card's store chose, offline), running the device probes and gates, or checking a change for perf regressions or proving a refactor byte-identical. Covers SVOD_DEVICE for the device gate, the tk_dump example (--cfg tuned, --compare), the tk_digest example, SVOD_DUMP_AMD_ASM, RUST_LOG=svod_tk::plan, TK_DUMP_LIST, SVOD_TK_TUNE, SVOD_TK_TUNE_DIR, device_costs_are_physical, families_match_the_interpreter_on_the_device, the tk_bench example, its `sqtt` thread-trace report (SVOD_SQTT, SVOD_SQTT_DIR) and the *_probe tests.
---

# tk tile kernels

Reader docs (link, do not duplicate): `website/docs/tile-kernels/{overview,first-kernel,layouts-and-lowering,op-layer,kernel-library,tuning,testing-and-debugging,portability}.md`.
Design: `tk3_design.md`; per-GPU numbers and the commands behind them: `tk3_pr.md` (Tables A/B, "How to add a column").
Both sit untracked at the root of the integrator's checkout. Graph-side debugging is `/svod-debug`.
References here: [new-kernel.md](new-kernel.md) (wiring a kernel end to end).

## Quick start

Always `--release` (~45 s host suite in release, ~14 min in debug). Every device test goes through one gate,
`device_target()` (`tk/src/test/unit/mod.rs`): it **fails** when a GPU tk supports is attached and `SVOD_DEVICE` is
unset, skips (`skipped: …`, test passes) under `SVOD_DEVICE=CPU` or where there is no supported GPU. So: `SVOD_DEVICE=CPU`
for host work, `SVOD_DEVICE=CUDA` / `AMD` (or `CUDA:0`, `AMD:1`) for device work. One timed process per GPU.

| Question | Command |
|----------|---------|
| Host suite (no GPU touched) | `SVOD_DEVICE=CPU cargo test -p svod-tk --release --lib` (no device needed) |
| Host gate: every family lowers on sm_86/sm_90/gfx1201/gfx1151/gfx1100/gfx942, keeps its interpreted numbers, compiles | `SVOD_DEVICE=CPU cargo test -p svod-tk --release --lib every_family_lowers_keeps_its_numbers_and_compiles` (39 s; no clang AMDGPU / NVPTX → `skipped:`; no `ptxas` → PTX not assembled) |
| One `test_case` variant | filter on the generated suffix: `…compiles::test_case_3_gfx1201` |
| Device gate: each family vs the interpreter | `SVOD_DEVICE=CUDA cargo test -p svod-tk --release --lib families_match_the_interpreter_on_the_device -- --nocapture` |
| Cost probes on a fresh store (alone, first) | `SVOD_DEVICE=… cargo test -p svod-tk --release --lib device_costs_are_physical -- --nocapture` |
| What would tk run on an H100 / MI300X I don't have? | `cargo run -p svod-tk --release --example tk_dump -- --card h100-sxm --op gemm --shape 4096x4096x4096` (see Offline) |
| What did the tuner pick on that card? | the same with `--cfg tuned --store <its tune store>` (read-only replay) |
| Main loop beside cuBLAS/TK/HK/AITER | the same with `--compare <.cubin/.co/.s/.sass> [--fun NAME]` |
| Did a refactor change any emitted kernel? | `tk_digest --out A` at base and change, `tk_digest --diff A B` (see Performance-regression protocol) |
| Kernel or graph for a shape, and why | `RUST_LOG=svod_tk::plan=debug` (`graph … why=Shape`, `ranking`, `ranked`, `compiled`, `admitted`, `choice`, `tuned`); after the call, `ops::chosen()` gives the last op's `Chosen` (family + pick's Debug text, or why graph) |
| Emitted instruction list | `TK_DUMP_LIST=1` (stderr, every `emit` call); pin one config with `SVOD_TK_TUNE=0` or use `tk_dump` |
| LLVM IR / AMDGCN as compiled on a device | `SVOD_DUMP_NVPTX_IR=<dir>` / `SVOD_DUMP_AMD_IR=<dir>` → `<arch>_<kernel>_<ir digest>.ll`, `SVOD_DUMP_AMD_ASM=<dir>` → `.s` |
| Tuning off | `SVOD_TK_TUNE=0` (process) or `tune::scoped(false, f)` (this thread): the first clean ranked config runs; probes still measure |
| GEMM TFLOP/s of the tuner's pick and the ranked configs | `SVOD_DEVICE=… cargo run --release -p svod-tk --example tk_bench -- gemm --top 8` (see Measuring) |

Not for tk kernels: `SVOD_DUMP_STAGE`, `SVOD_PER_STAGE_UOPS`, `SVOD_DUMP_LINEAR`, `BEAM`, `SVOD_NOOPT`. A tk body is a
pre-linearized PROGRAM (`UOp::linear_program`): the optimizer skips it (`schedule/src/optimizer/mod.rs`, "A PROGRAM is past
optimization"), `do_linearize` returns before the `SVOD_DUMP_LINEAR` dump (`codegen/src/program_pipeline.rs`), and
`adopt_program` only verifies it (`SVOD_SPEC`/`SVOD_SPEC_DEBUG` apply).

## Mental model

1. **Tile program** (`ir.rs`, recorded by `build::Kernel::record(name, |k| …)`; every handle and `Sc` carries the kernel's brand `'k`; `Sc`'s terms, `Kernel::intern` and the arena ids are crate-private, and a recorded `Program` is read-only outside the crate: `name()`, `params()`, `body()`): statements in program order
   (`Stmt::{Let, Copy, Loop, Pipeline, Warps, If, Sync}`) over typed tiles `Gmem<T>`/`Shared<T>`/`Regs<T>`, shared
   allocations as `SmemRef<T>`; comparisons are `k.compare(a, b, CmpOp::{Lt,Le,Eq,Ne})` → `Regs<Bool>`. No DAG.
2. **`lower::lower`** (`lower/mod.rs`): grid check → scope check (a tile read past the scope that defines it:
   `Error::Escaped`) → shared bounds (a view past its allocation, a ring holding fewer slots than its pipeline runs:
   `Error::SharedPast`) → `materialize_operands` (non-register `mma` operands become loads;
   on `Core::Group` shared operands stay in place) → `sync::insert_barriers` (fences from shared-memory effects) →
   `schedule::expand` (each `Pipeline`'s `Schedule` under the target's `Fill`; on the warpgroup
   core a `cp.async` ring of ≥ 3 slots whose consume only chains products leaves them in flight; `Schedule::Bulk`
   fills a ring (GEMM's, attention's) by TMA on slot barriers where `SyncCaps::slot_barrier`, sm_90, each fill
   `lower::bulk::frame` takes, else `NotBulk`, the threads' chunks; filled in bulk alone, its products drop the proxy
   fence and, where the schedule asks (`Schedule::leaving`, a twin the tuner times against the block-barrier ring), a block of several warpgroups
   leaves its slots (`Sync::SlotLeave`/`SlotVacant`) for the trip's barrier; a shared tile leaves whole by `Kernel::flush`, one thread's TMA store
   through the output's tensor map, `lower::bulk::stored`) → `layouts::infer`
   (F2 `TileLayout` per register tile, priced relayouts; a product whose result is dealt issues the narrow way,
   `MmaAtom::narrow`; each shared allocation's `Storage`, its axis and bank halves) → `emit::emit` (`lower/emit/{mod,address,
   copy,compute,nvptx,amdgpu}.rs`; vendor intrinsics only in the last two). A program's phase is its type
   (`ir::Phase`): `Program` is authored, `expand` returns `Program<Expanded>` (no `Stmt::Pipeline`), `infer` returns
   `Program<Laid>` (every product's `Orient`, every deal's order, `Storage`, `layouts`); `interp::run` takes any.
   `Lowering { device, core }`
   (`Lowering::new(device)` on the warp-level core); the warp grid is the program's (`Kernel::warps`,
   `Program::warp_grid`); `layouts::Swizzle::{None,B32,B64,B128}`.
3. **Target** (`atoms.rs`): matrix cores (`mma: Vec<MmaAtom>`, `group_mma`; `geometry()` the 16-bit atom the
   planner prices, `geometry_of(Int8)` the 8-bit one into i32: NVIDIA m16n8k32, CDNA 16×16×32, RDNA `iu8` 16×16×16), `fill: Fill::{CpAsync, Staged}`
   (`Fill::stages` clamps a staged ring to 1–2), `ldmatrix`, `tr_load`, `sync: SyncCaps { warp_barrier, commit_fence,
   priority }`, `occupancy`, `crews`, `sms`, `xcds`. Built by `Target::for_device(&spec)`, `for_arch(arch)`,
   `offline(arch, sms, xcds)` or `card(name)` from `atoms::CARDS` (rtx3060, h100-pcie, h100-sxm, h200-sxm, h200-nvl, rtx5070, rtx5090,
   mi300x, mi355x, rx9070xt, strix-halo). Kernels never name an instruction.
4. **Costs** (`atoms::Costs`, ns of SM time per unit): `probe::costs(&target)` measures them on the device as
   `[baseline, probe]` pairs stored as `value|probe:<field>|…` lines; `probe::GUESSED` where nothing measured;
   `probe::stored(dir, &target)` reads a store copied from a card; `Costs::trip(fill, stages, unroll)` picks
   `trip`/`trip_rolled`/`trip_one`. `Planner::new(Device)` / `Planner::measured(target, measured)` (both `Option`:
   `None` without an SM count).
5. **Op layer** (`ops/`): `linear`, `attention`, `heads`, `layer_norm`/`rms_norm`/`add_*`, `conv2d` always return a
   Tensor. `ops/shape.rs` gates kernel vs graph (`Plan::Kernel(ranked)` / `Plan::Graph(Fallback::{Target, Dtype,
   Symbolic, Shape, Config})`); `ops/config/` ranks a lattice (`GemmProblem::admit`, `AttentionProblem::admit`, `NearestProblem::admit` →
   `Result<(ns, regs), Rejected>`); a kernel runs only from `kernels::Admitted<'t, S>`, a cfg-free spec with the config
   admitted for it (`spec.admitted(&planner, cfg)`, or `unsafe Admitted::assume(spec, cfg)`; the ops' `tuned`/`probed`
   take the spec and return one); `ops::Tuner` admits the shortlist (compiles: the clean tiles, then the spilling
   ones; a program past `Target::most_instructions` is refused by the lowering) and times it once per
   device × shape (`tune.rs`).
6. **Launch** (`launch.rs`): `graph_launch[_all]` wraps the body in a custom kernel, lowered bodies memoized.
7. **Interpreter** (`interp.rs`): f64, rounded to each element type; a pipeline runs serially, `Sync` is a no-op.
   Catches numerics, indexing (`Error::OutOfBounds`), undefined scalar ops (`Error::Division`); never races or fences.

## Writing a kernel

Smallest real kernel: `kernels/rows.rs::norm` (one warp per row, no matrix core). Pipeline + `mma`: `kernels/gemm.rs`.
Masks, `select_if`, `each_warp`, `ring_scratch`, `load_scalar` (integer params only: `I8`, `I32`), `where_`, `mul_add`: `kernels/attention.rs`. Row-mapped
gathers (`Kernel::gather`): `kernels/conv.rs`. Builder call table: `first-kernel.md`. Full wiring: [new-kernel.md](new-kernel.md).

Rules the code enforces:
- Split `XSpec` (shapes, options; a ranked family's spec holds no config) / `Lowering::new(&device)` (or
  `GemmCfg`/`FaCfg::lowering`) / `pub fn x<T: MmaIn>(&Admitted<XSpec>) -> Program` (`spec.cfg()`; the norms and heads,
  which rank nothing, take `&XSpec` with its `cfg`), dispatched on bf16/f16 by `ops::typed!` (`typed!(…, int8)` adds
  `I8`). `Kernel::mma` takes `T: MmaIn` (bf16/f16 → f32, `I8` → i32 exact; `MmaIn::widened` to f32) and an `Acc` it
  consumes and returns; `loop_`/`pipeline` carry `Acc`s (`*acc` reads one, `.into()` makes one from a `Regs`), the
  `_vec` forms plain `Regs`. `Acc` is a lint, not an ownership guarantee: not `Copy`, so handing on a consumed
  accumulator fails to compile, but a `*acc` copy made an `Acc` again carries a stale value unrefused, and the
  lowering does not check it. `gemm` and `nearest` run over `I8`, the rest 16-bit
  only; f32 stays on the graph except `k_nearest_reranked` (8-bit or f16 search, f32 pass by `nearest_rescore`).
- Effects are not declared by hand: async stages inside a `pipeline` belong to the template, `Sync` copies and shared
  stores are fenced by `sync::insert_barriers`; `k.barrier()` is the only hand-placed sync. A block barrier under a
  branch on the warp (`where_any`, `if_any`), inserted or hand-placed, is `lower::Error::DivergentBarrier`.
- A ring is `k.ring(name, slot, schedule)` (`schedule.stages()` slots; a count is a rolled ring) or `k.ring_runs(…,
  runs)` (one run per warp running its own pipeline); `k.pipeline(extent, ring, init, produce, consume)` and
  `pipeline_vec` run as that ring's schedule says. `k.var(name, min, max)` panics on an empty range (`min > max`).
- `pin` and `mma_oriented` are for probes/tests; layouts come from inference.
- `k.warps(grid)` declares every warp of the block; `k.lone_warps(n)` adds whole copies of the grid that run only in `each_warp` bodies (`warps` after `lone_warps` panics).

## Checking correctness

Tests live in `tk/src/test/unit/<topic>.rs` (never in-place; `test_case` tables, `proptest` shapes). Shared helpers in
`mod.rs`: `device_target()`, `device_planner()`, `cp_async_target()`, `group_target()`, `tuned_on_device`, `measure`,
`first_eight`, `costs()` (`sweep::costs`, GUESSED), `gfx1151_costs()`, `gfx1151_store_costs()`, `sm86_costs()`, `h200_costs()`, `gfx1201_costs()`, `gfx942_costs()` (declared from each device's probes), `declared`, `planner`, `rounded`, `decode`,
`assert_rel_close`, `Scratch` (a temp directory a test drops, for a tune store), `self_join` (a nearest problem). Targets: `atoms::sm86()`, `targets::hopper()`, `targets::amd(AmdArch::Gfx1201, 64)`.

| Level | Example |
|---|---|
| Program vs f64 reference | `rows::norm_interpreter_matches_the_reference` (proptest), `attention::attention_matches_a_direct_softmax` |
| Every family, every target, host | `targets::every_family_lowers_keeps_its_numbers_and_compiles` (interp before/after lowering, idempotent barriers, no crop at an offset, per-target facts, clang/ptxas); `targets::each` collects every failure |
| Every candidate lowers | `targets::every_candidate_lowers` |
| Kernel vs interpreter on device | `rows::norms_match_on_device`, `device::gemm_matches_the_interpreter`, `heads::kernel_matches_the_program` |
| Every admitted config on device | `device::every_gemm_candidate_matches_the_interpreter` (via `tuned_on_device`) |
| Op vs graph fallback | `ops::linear_matches_the_graph` (`untuned` = `tune::scoped(false, …)`, `assert_kernel(&y, "gemm")`) |
| Plan per shape (host) | `ops_plan::linear_plans` (`want: Result<(), Fallback>`) |
| Split plans vs probed device times (host) | `tail::the_model_orders_the_probed_plans_as_the_device_did` (`gemm_tail_probe` rows per card: add a card's rows there) |
| Offline card planning | `offline::a_planner_plans_for_a_card_without_it`, `offline::costs_read_from_a_copied_store` |
| Sync pass | `sync::shipped_kernels_need_no_barriers`, `sync::a_block_barrier_under_a_branch_on_the_warp_is_refused` |

## Debugging

**Planner log.** `RUST_LOG=svod_tk::plan=debug` (`ops::PLAN`): `graph op why` (the silent fallback),
`ranking problem admitted rejected`, the first 16 `ranked rank ns regs cfg`, on a store miss `compiled cfg verdict
registers scratch`, then each stage's configs as Debug text (the store's lines hold indices only): `first cfg stored`,
`admitted configs stored` (`stored=false`: nothing compiled, the untested shortlist), `choice timed=[(cfg, ns)…]`,
`twins admitted compiled`, then `tuned op shape pick` / `attention tuned`; a replay adds `replayed lookup`, a config
that does not lower `does not lower` with the error. `RUST_LOG=svod_tk=debug` adds `tuner's first
round`/`leaders`/`rounds`/`twins` and `probe pair timed`/`resolved`; `svod_tk::layouts=debug` adds `oriented` per
lowered program (its free and dealt products, how many issue swapped, the cost). Device tests install the subscriber (`traced()` inside `device_target()`); `tk_dump` installs its own.

**Dumps.** `TK_DUMP_LIST` (`lower/emit/mod.rs`) prints `[i] id=N "Op" dtype <- [src ids]`; the tuner lowers every
candidate and `launch.rs` memoizes, so pin one config (`SVOD_TK_TUNE=0`, one test, or `tk_dump --cfg N|tuned`).
`SVOD_DUMP_{NVPTX,AMD}_IR` and `SVOD_DUMP_AMD_ASM` write on an object-cache hit too, one file per IR
(`<arch>_<kernel name>_<ir digest>.{ll,s}`): every config of `gemm` the tuner compiles gets its own. Host IR for
any target: `lower::render(prog, &lowering)` or `lower::standalone(prog, &lowering)?.text(&target)`.

| Message / symptom | Source and meaning |
|---|---|
| `layout inference: …` | `lower::Error::Layout` (`layouts::Error`): no atom for the dtype pair, a tile that does not tile the warp grid, a carried value that changes layout in a loop |
| `N warps over a grid of M: …` | `lower::Error::Grid` (`targets::a_grid_takes_every_warp_or_whole_grids_run_alone`) |
| `<what> is not lowered yet` | `lower::Error::Unsupported`: cross-warp reductions, a cross-thread transpose, column-major chunk fills, odd warpgroup operands |
| `… is a block barrier under a branch on the warp, which some warps skip` | `lower::Error::DivergentBarrier` (sync pass, a hand-placed `k.barrier()` under `where_any`/`if_any`, or a relayout through shared memory) |
| `a view of NAME reaches elements A..B, which holds N` | `lower::Error::SharedPast`: a shared view past its allocation, e.g. a ring with fewer slots than the pipeline's schedule runs (`emit::a_ring_shallower_than_its_pipeline_is_refused`) |
| `tile V of SCOPE is read in SCOPE, which its definition does not dominate` | `lower::Error::Escaped`: a tile kept out of a loop body, branch or `each_warp` body and read past it |
| `NAME emits N instructions, past the M a kernel may` | `lower::Error::TooLarge` (`Target::most_instructions`: 2^18 AMD, 2^19 CUDA): refused before any compiler sees it; the tuner rejects the config as failed |
| `program assembly: …` / `rendering <name>: …` | `svod_ir::Error` from `UOp::linear_program` / the LLVM renderer; rerun with `SVOD_SPEC_DEBUG=1 TK_DUMP_LIST=1` |
| `element I of NAME is accessed, which holds N` / `scalar A Div B is undefined` (also `Rem`) | `interp::Error::{OutOfBounds, Division}`; also `UnboundVar`, `ParamSize` |
| `Rejected::Target(TargetRejected::{Lowers, Smem, Layout, Registers, TopK})` (settled once per family statics) and `Rejected::Shape(ShapeRejected::{Shallow, Divides, Padding, Tail, Partials})` (`Partials`: a tail split whose f32 partials outgrow an eighth of device memory) | why `admit` left a lattice config out (`tk_dump` counts them, `plan.txt` lists each) |
| op silently runs graph kernels (`E_…`, `r_…` in a profile) | `Plan::Graph(Fallback::…)`: the `graph` line of the planner log says which |
| RDNA4 reads past a view's bounds | transposing loads read a zero run there (`emit::a_transposed_element_past_the_bounds_reads_zero`) |

**Device gate failure**: `check_on_device` prints `<family>: output i max abs diff X` and panics on the first element past
`2e-2·max(|w|,1)`; rerun the family's own device test with `TK_DUMP_LIST=1`. `register_staged_families_match_on_cuda`
runs the AMD data path on NVIDIA. A target counts as measured only once its gate passes.

## Offline: plan and ISA for a card you don't have

`cargo run -p svod-tk --release --example tk_dump -- (--card NAME | --arch sm_90a|gfx942|… [--sms N] [--xcds N])
--op OP --shape S [--dtype bf16|f16] [--cfg I|tuned] [--top N] [--store DIR] [--out DIR] [--compare FILE [--fun NAME]]`
(`tk/examples/tk_dump.rs`; `--out` defaults to `./tk_dump`). `OP`/`S`: `gemm MxNxK` (`--bias --residual --gated
--act silu|gelu`), `attention BxHxTxD` (`--causal`), `norm RxD` (`--norm rms|layer --residual --bias`), `conv
BxHxWxCINxCOUT` (`--kernel --stride --pad --dilation`, epilogue flags), `heads BxTxHxKVxD` (`--qk-norm --rope`), each
through `ops::shape` and `ops::tuned` as the op runs. Prints the costs used (`GUESSED fixture` unless `--store` holds
that card's `<arch>_<sms>sm` file), the top configs with predicted ns and registers, rejection counts by `Rejected`
reason, then writes `plan.txt`, `kernel.ll`, and on CUDA `kernel.ptx`, `ptxas.txt` (`ptxas -v -warn-spills`),
`kernel.cubin`, `kernel.sass` (`nvdisasm -c`; tools from `PATH` or `/opt/cuda/bin`), on AMD `kernel.s` with its
`; NumVgprs … Occupancy` line, and the **main-loop opcode histogram** (`svod_tk::isa::main_loop`: the innermost
back-edge holding a matrix instruction). A split conv/attention emits its first program only.

`--cfg I` is the ranking's `I`th config (`0` is not the tuner's pick: a guessed gfx1201 4096³ ranking leads with a
spilling 256×256 tile). `--cfg tuned` replays the op's tuning through `TuneStore::replay(--store)`, which never
writes (no line, no `emitted/` memo): a line matches by `kind|op|device|dtype|shape|candidates` (`candidates` digests
the salt and the config list's Debug text, so the ranking must be the card's: its stored probes), any compiler
digest (no device here); among several, this build's programs fingerprint (`Own`), else other builds' (`Built`, or
`Disagree`: first taken). Each key read is printed; a `Missing` key is an error with the shape's other lines counted.
A GEMM reads `linear`'s lines, else the device tests'/GEMM probes' (`gemm`, `ops::DEVICE_TEST`); with
`SVOD_TK_TUNE=0` the `first` lines. `TK_DUMP_LIST` and `SVOD_DUMP_NVPTX_IR` work under it too.

## Comparing with vendor kernels offline

Build the reference side, then `tk_dump … --compare <file> [--fun NAME]` prints both main loops per opcode side by
side (`isa::table`; a `.cubin` through `nvdisasm -c`, a `.co`/`.hsaco` through `llvm-objdump -d --symbolize-operands`,
anything else as SASS/PTX/AMDGCN text; `--fun` is required when the file holds several kernels, the error lists them;
`reference.*` keeps the text). Compare per main-loop step: matrix
instructions, global/shared loads and stores, waits and barriers, address arithmetic; plus registers, spills, LDS/smem,
occupancy. Local toolchains: CUDA 13.4 in `/opt/cuda/bin` (`nvcc`, `ptxas`, `nvdisasm`, `cuobjdump`; `/usr/local/cuda/bin` on the H200 box), ROCm in
`/opt/rocm` (`hipcc`, `roc-obj-ls`/`roc-obj-extract`; `llvm-objdump`, `llvm-readelf`, `llvm-mca` in `/opt/rocm/llvm/bin`).
Reference sources are local checkouts under `submodules/` (untracked; may be absent on a fresh clone).

| Reference | How |
|---|---|
| cuBLASLt | `cuobjdump -lelf /opt/cuda/lib64/libcublasLt.so.13.8.0.4` lists the embedded cubins by arch (1376 `sm_90a`, 1608 `sm_120`, 118 `sm_86`); in an empty dir `cuobjdump -arch sm_90a -xelf all <lib>` extracts them (0.4 s, 396 MB), `grep -l -a -F <kernel> *.cubin` finds the one holding a kernel (names read like `sm90_xmma_gemm_bf16bf16_bf16f32_f32_nt_n_tilesize64x256x64_…`), then `cuobjdump -sass -fun <kernel> <cubin>` and `-res-usage` (registers, shared). Which kernel cuBLAS picks for a shape needs the card (`nsys` there). `-fun` over the whole 545 MB library visits every cubin (> 5 min) |
| CUTLASS / ThunderKittens / FA3 | one instantiation, compiled only: `nvcc -std=c++20 -O3 --use_fast_math --expt-extended-lambda --expt-relaxed-constexpr -DNDEBUG -arch=sm_90a -DKITTENS_HOPPER -I…/include -I…/prototype -cubin -Xptxas -v x.cu -o x.cubin` (TK `kernels/gemm/bf16_h100`: 1 s, `matmul_template<2,4,8>` 168 regs, a 170-instruction main loop of 8 `HGMMA.64x256x16`; without `--expt-relaxed-constexpr` CUDA 13 refuses `bit_cast`); `--keep` leaves the PTX. FA3: one file such as `submodules/flash-attention/hopper/instantiations/flash_fwd_hdim128_bf16_sm90.cu` (not built here; the whole extension takes ~1 h) |
| HipKittens / CK | `hipcc -std=c++20 -O3 --offload-arch=gfx942 --offload-device-only -S -Rpass-analysis=kernel-resource-usage -I<hk>/include -I<hk>/prototype -I/opt/rocm/include -I/opt/rocm/include/hip $(python3 -m pybind11 --includes) …/256_256_64_16.cpp -o hk.s` (2 s; remarks give VGPR/AGPR/SGPR/LDS/scratch/occupancy; `-save-temps` keeps every stage); `-c --no-gpu-bundle-output` instead of `-S` gives the ELF `.co` (without it, an offload bundle `llvm-objdump` cannot read). CK: one `example/ck_tile/01_fmha` instance the same way |
| hipBLASLt / AITER | prebuilt `.co` (hipBLASLt's are not installed here: take them from a ROCm wheel or image; AITER ships `hsa/gfx942/*.co`): `llvm-objdump -d --mcpu=gfx942`, `llvm-readelf --notes` for `.vgpr_count`/`.group_segment_fixed_size` |

What a static comparison cannot tell: stall reasons, achieved overlap of copies and products, L2/MALL hit rates and
bank conflicts as they happen, clocks and power. It answers "what does each step issue" (an extra `s_waitcnt`/`BAR.SYNC`,
a spill, address math per `LDGSTS`, an MMA count off the tile/atom ratio); timing needs the card (Nsight Compute,
rocprof, or tk's probes). `llvm-mca` on AMDGPU is a one-wave, no-memory model and prices RDNA WMMA as one VALU cycle.

## Tune store

`$SVOD_TK_TUNE_DIR`, else `$XDG_CACHE_HOME/svod/tk_tune`, else `~/.cache/svod/tk_tune`; one file per device
`<arch>_<sms>sm[_<model>]-v<crate version>.txt` (`sm_90_132sm_h200_nvl-v<crate version>.txt`; `tune::device`: the model is the CUDA driver's name for the card, `atoms::model_of`, so an H200 and an H100 SXM keep separate stores; AMD names none) under a `format 11` line (`tune::FORMAT`); lines
`choice|…` (`idx:code ns` pairs, fastest first, each candidate's config as its family's compact code —
`Tiled::code`, a GEMM's `w,128,256,64,2,4,r3u,g8,~` ending in its raster and tail split, `~` or `t4`, a nearest's list `~` in registers, `q16` queued or `m,4,2,0` a score matrix), `admitted|…`/`first|…` (`idx:code`), `value|…` (one number; probes in femtoseconds) keyed by op,
device, dtype, shape, candidate digest, compiler digest and the
fingerprint of the **emitted kernels** (lowered program + LLVM text), so only a change in what a kernel emits re-measures.
The emitted fingerprints are memoized per build in `emitted/<build>.txt` (dropped after 7 days unused). A new FORMAT
orphans every file: the next run re-probes and re-tunes every shape (budget the cold run). Read the probes without
re-running: `grep '^value|probe:' <file>`; indices point into the ranked list: the planner log names their configs,
`tk_dump --cfg tuned` follows them offline.

## Measuring

Benchmarks run as the `tk_bench` example on the default device, one at a time on an idle GPU:
`SVOD_DEVICE=… cargo run --release -p svod-tk --example tk_bench -- <command> [flags]`. Every command times as the tuner
does (`tune::measure`: a config's programs from `ops::candidates`, its merge or tail included); `RUST_LOG=svod_tk=debug` adds the tuner's picks and round times.

| Command | Prints |
|---|---|
| `gemm [--shape MxNxK,…] [--top N]` | bf16 TFLOP/s of the tuner's pick, marked, and of the planner's first `N` ranked configs; 4096³ by default |
| `attention [--shape BxHxTxD,…] [--causal] [--bias] [--top N]` | FA TFLOP/s of what the op launches and of the first `N` ranked configs; by default B 4, H 8, T 2048 at d64 (plain, causal, a per-batch bias, both) and d128 (plain, causal) |
| `nearest [--rows N] [--depths D,…] [--k K] [--metric squared-l2\|l2\|neg-dot]` | a self-join's Gpairs/s and TFLOP/s through the op, with `ops::chosen()`; by default 65536 rows at depths 16–128, k 1: SquaredL2, the same under 64 groups, L2 above both floors (`--metric` that one alone) |
| `rerank [--rows N] [--candidates M] [--depths D,…] [--ks K,…] [--metric M]` | `k_nearest_reranked` over its 8-bit and its f16 search against the plain f16 `k_nearest`, Gpairs/s and × f16; by default 16384 rows, depths 128–768, k 1/16/64, NegDot |
| `raster [--shape MxNxK,…]` | every raster (`TileOrder`, groups of 1, 2, 4, … tile rows and column-major) of the tuner's pick and the planner's first, × the default's beside the model's ×, on 4096³, 4096×1024×4096, 8192²×1024 by default |
| `fit [--only LABEL,…] [--picks]` | the cost model against the device on a few GEMM (4096³, Nemotron, Qwen3, Whisper projections), attention and nearest shapes: `costs\|…`, a `fit\|label\|rank\|verdict\|ns predicted\|ns measured\|cfg` line a ranked config, `pick\|label\|ns\|cfg` and `tune\|label\|s` (the tuner's wall time; cold on a store of the device's probes alone); `--picks` times the picks alone, an A/B across builds |
| `trips` | `residency\|op\|blocks\|trip\|wall\|spread\|base\|measurable` of the trip probes at 1–48 blocks an SM (`probe::trip_at`): what `TRIP_HIDING` is fitted to |
| `pin --cfg BMxBNxBK:S:WRxWC[:rolled][:group][:bulk][:staged|:flushed],… [--shape MxNxK,…] [--residual] [--gated]` | `pin\|shape\|cfg\|blocks\|measured\|model\|less latency\|less lone trip\|less step` a pinned GEMM config (3-part code unrolled; Whisper's fc2 1500×1280×5120 by default, `--gated` a SwiGLU epilogue): the model's ns with each term zeroed beside the measured ns |
| `sqtt gemm M N K [--cfg I\|tuned\|CODE,…] [--top N] [--out DIR] [--json] [--attribute]`, `sqtt attention B H T D`, `sqtt nearest N D K`, `sqtt conv H W CIN COUT KERNEL STRIDE`, `sqtt --load DIR`, `sqtt --compare DIR_A DIR_B [--json] [--top N]` | AMD RDNA3/RDNA4 thread trace of each config; see [Thread trace (SQTT)](#thread-trace-sqtt) |
| `trace gemm M N K [--cfg …] [--residual] [--gated] [--out DIR]`, `trace attention B H T D [--causal]`, `trace --compare A B` | NVIDIA: each config's time by tile statement from `%clock64` stamps (`svod_tk::trace`, `tune::trace`); rows are a warp's wall time, `… stmt` rows hold the register statements before them; `stamped` far above `bare` or a low `at once` means the stamps' registers cost a block an SM (check `ptxas -v`) |

The `#[ignore]` probe tests left print and never assert:
`-- --ignored --nocapture --test-threads=1`.

| Probe test | Prints |
|---|---|
| `device::gemm_tail_probe` | data-parallel vs the model's cheapest whole split-K vs its cheapest tail split (full waves data-parallel, the last partial wave split along K), µs, TFLOP/s and × DP beside the model's ×, two passes in opposite orders, the planner's pick marked; 8192×4096×4096, 4096³, 8192²×1024, 6144×4096×8192 (`TAIL_SHAPES=MxNxK;…`) |
| `probe::probe_signals_are_strong` | every probe pair's signal (run alone) |
| `nearest::knn_probe` | k-nearest lists: the tuned pick's Gpairs/s per `KNN_ROWS`/`KNN_DEPTHS`/`KNN_KS` (f16, NegDot and SquaredL2) and its share of k=1's (register lists to 64, queued into the outputs and score-matrix lists past 32; a score matrix splits over candidates as a least does and, `SelectCfg { filter }`, lists only the steps its trips' leasts bound, in shares merged by `nearest_merge`); `KNN_CANDIDATES` for a search instead of a self-join, `KNN_METRICS` one metric, `KNN_GRAPH`/`KNN_GRAPH_K` the graph fallback beside, `KNN_ALL` times every admitted config |

Ad hoc timing in a test: `super::measure(candidates)` (compile + time, ns per candidate on scratch buffers). Models:
`tk3_pr.md` Table B gives each row's command and line (e.g. `--example nemotron_diarize -- <wav> --dtype bf16 --profile`;
tk kernels appear as `gemm`, `flash_attention`, `heads`, `layer_norm`/`rms_norm`, `conv`).

**RDNA ceilings (measured 2026-10-23, HIP probes of chained `v_wmma` on registers).** gfx1201 (RX 9070 XT): 201 TOPS
f16/bf16 and 408 int8 with nothing else in the loop; one raw `ds_load_b128` a product (no wait on it) leaves 129
TOPS, one a two products 147, two a product 101, and the same bytes as `ds_load_b64` cost the same: an LDS byte
into registers costs the matrix pipe ~1/64 cycle a SIMD. A 64×64 warp tile reads half a fragment a product
(A+B frags over M·N products), which bounds an LDS-fed GEMM near 157 TF; tk's 4096³ bf16 runs 153 and hipBLASLt
142 (`hipblasLtMatmulAlgoGetHeuristic`'s 32 algos, best; rocBLAS 95). Barriers, a `global_load_b128` a 4 products
(−14 %) and VALU moves (~1 cycle each) cost less. gfx1151 (Strix Halo): 46–49 TOPS f16 = bf16 = int8 (the `iu8`
WMMA runs at the 16-bit rate there, so 8-bit search gains only operand bytes), a `ds_load_b128` a product −12 %,
two −16 %: its GEMM (31 TF tk, 26 hipBLASLt) is bound by memory, not the loop.

**Hopper ceilings (H200 NVL, 132 SMs, 600 W cap, CUDA 13.4; measured 2026-11-19).** `scripts/tk_ceilings`:
`cublaslt_bench.cu` (`nvcc -O3 -std=c++17 -arch=sm_90a cublaslt_bench.cu -lcublasLt`; every heuristic algorithm, tk's
operand layout) and `attn_bench.py` (torch + FA3 `hopper/` built with only the bf16 forward hdim64/128
instantiations, 50 s; ThunderKittens `mha_h100` through `TK_ATTN_DIR`, its grid's `seq_len/192` made a ceil or it
skips the last rows of T 2048). bf16 TFLOP/s, a kernel's device time alone (CUPTI), tk from `tk_bench`:

| GEMM M×N×K | tk | cuBLASLt | ThunderKittens | tk / best |
|---|---|---|---|---|
| 4096³ | 587 | 743 | 706 | 79 % |
| 8192³ | 639 | 658 | 710 | 90 % |
| 4096×1024×4096 | 579 | 711 | 683 | 81 % |
| 8192×8192×1024 | 443 | 669 | 604 | 66 % |
| 1500×1280×5120 | 413 | 652 | — (needs M % 128) | 63 % |

| Attention H 8, T 2048 | tk | FA3 | cuDNN 9.26 | ThunderKittens | tk / best |
|---|---|---|---|---|---|
| B 4, d 64 | 305 | 395 | 407 | 342 | 75 % |
| B 4, d 64 causal | 196 | 331 | 279 | 210 | 59 % |
| B 4, d 128 | 354 | 547 | 522 | 495 | 65 % |
| B 4, d 128 causal | 241 | 471 | 386 | 278 | 51 % |
| B 16, d 64 | 327 | 425 | 403 | 378 | 77 % |
| B 16, d 64 causal | 243 | 360 | 340 | 260 | 68 % |
| B 16, d 128 | 382 | 581 | 538 | 526 | 66 % |
| B 16, d 128 causal | 286 | 475 | 429 | 354 | 60 % |

The card sits at its power cap under GEMM (SM clock 1215–1500 of 1785 MHz): a GEMM minimum moves ±5–10 % between
runs and sustained cuBLASLt is ~620–635 TF; attention repeats within ~1 %. ThunderKittens' GEMM takes B as `[K, N]`
and cuDNN/ThunderKittens attention `[B, H, T, D]` (transposed before timing). tk's 4096³ pick is
`[128, 256, 64] s4 [8, 1]` on `Core::Group`, behind the ranking's first (`[256, 128, 64] s4 [16, 1]`, 492–544 TF).

## Thread trace (SQTT)

AMD RDNA3/RDNA4 only (gfx11, gfx12; no CDNA). `runtime/src/sqtt.rs` reads a trace through `svod_device::sqtt` (a port
of AMD's rocprof-trace-decoder, checked against its control CSVs) over `llvm-objdump -d` of the kernel's ELF.

- **Capture a tk GEMM**: `SVOD_DEVICE=AMD cargo run --release -p svod-tk --example tk_bench -- sqtt gemm 1500 1280 5120
  --cfg tuned,0 --attribute` (`--cfg` takes `tuned`, a rank `I` into `gemm_ranked`, or a `pin` code; `--residual`,
  `--gated` as `pin`). It times the config untraced (`tune::measure`), then `tune::profile` runs
  `ExecutionPlan::profile` with `ProfileOptions::sqtt`: one more pass with `set_sqtt` armed. Each kernel lands in
  `<out>/gemm_MxNxK_<i>/p<program>/<index>_<entry>/`, its path printed (`saved …`). `sqtt attention`, `sqtt nearest`
  and `sqtt conv` trace those ops the same way (their flags: the module doc of `tk/examples/tk_bench.rs`).
- **Any plan**: `ProfileOptions { sqtt: Some(SqttOptions::default()), .. }` adds Tier 5 (`SqttOptions::from_env()?` reads
  `SVOD_SQTT=1`); the profile report then ends with one summary line a kernel, the dirs under `Sink::Disk` (`./sqtt`,
  `SVOD_SQTT_DIR`), or each capture held with `Sink::Memory`. The traced pass syncs after each kernel and frees its `64 MiB × SEs` before the next.
- **Offline replay**: a dir holds `se<N>.att` (raw), `kernel.co` (a tk kernel's with its line table and `kernel.tk`
  listing in its DWARF), `kernel.s`, `meta.json` (`format` 2, which a load checks; arch, load base, untraced and
  traced ns, labels: cfg, shape; `model`: the trip's reduction, the price terms). `tk_bench sqtt --load DIR [--json]
  [--attribute]` or `svod_runtime::sqtt::Analysis::load(dir)` re-analyze with no GPU (`llvm-objdump` only if
  `kernel.s` is gone; the statements are read again from `kernel.co`, in-process with gimli).
- **Reading the report** (`Analysis::text`, fixed format, `== ` a section; `--json` is one line):
  `!! TRUNCATED` (buffer filled: totals undercount) or `!! UNSTITCHED` first; `verdict`: `ceiling` (matrix pipe busy
  over the steady window, so removing every stall gains at most 1/busy; idle queued for the matrix pipe), `demand`
  (global bytes a trip × resident waves ÷ trip time, GB/s), `bound` lines (`matrix_bound`/`issue_bound`/
  `occupancy_limited`: pipe-busy shares of the window), then the loop's findings
  `load_exposed`/`lds_exposed`/`barrier`/`loop_overhead` ranked by exposed share (raw less what other pipes' work hid,
  AMD's hidden latency), each with evidence (binding load or store, its wait and the instruction after it, cover vs
  latency; LDS load waits apart from the store flush before a barrier; who arrived last at each barrier and after
  what; VALU/SALU issue beside the matrix issue, divergent branches) and knob; `approx` = perturbed (traced > 1.2×
  untraced), untimed_matrix (gfx11: raw shares, no ceiling or pipe-share class), approx_bindings; thresholds are
  consts in `runtime/src/sqtt/verdict.rs`); `kernel`
  untraced/traced ns and ratio, wave span, sclk (span over the traced ns), pstate; `traced` each SE's SIMD; `waves`; `time by class` (cycles summed over the
  traced SIMD's waves, `stall` the wait before issue, `exec` the rest: a barrier's or waitcnt's wait sits in `exec`
  where AMD's model books it as latency); `main loop` (innermost backward branch holding a `v_wmma`/`v_mfma`, else the
  hottest; iterations a wave = back-edge executions, cycles/iteration = gaps between them; trips an iteration = the
  largest unroll copy among the loop's statements (`Trips::counted`), else per-iteration units and `approx:
  per_iteration`; the loop's wave-cycles a trip, raw and exposed, split exactly into
  issue/stall by class, waits by what bound them, barrier and idle by the class after it, per SE) with its top rows by stall;
  `hottest` by cycles. PCs are ELF addresses, as in `kernel.s`.
- **`--compare DIR_A DIR_B`** (`Diff::load(a, b)`, `Analysis::compare`; Δ = B − A): header with both cfg/shape,
  untraced ns and Δ%, traced/untraced ratios, sclk, pstate, `!! PSTATE`/`!! PERTURBATION` (ratios >10% apart: shares
  compare less)/`!! TRIPS` (different K a trip: read the `Δ/k exp` column); occupancy, ceiling and bound A → B;
  findings appearing/gone/changed; loop buckets a trip (each side's own trips; per iteration where a side has no statements)
  by |Δ exposed|; loop rows aligned by mnemonic (LCS): inserted/removed grouped by mnemonic with ops, cycles, exposed
  a trip, then matched rows by |Δ exposed|. Golden: `runtime/src/test/fixtures/sqtt_compare_v1_v3.txt`.
- **Statements** (every tk kernel launched on AMD): the launch hands the graph its SOURCE stage (`launch::body`,
  `Lowered::source`: the device's renderer, `svod_runtime::amd::LocatedAmd`, with a line table over
  `Lowered::listing` and the listing as `kernel.tk`'s DWARF 5 source), so the traced code object carries them;
  `Capture::new`/`load` read them (`Statements::of`: `sqtt::line_table` over the disassembly's PCs). `kernel.tk`
  is a line a statement in `Program::walk` order (`fill a staged issue`, `lds read a_s`, `mma a_s·b_s`, `store c`,
  with `[prologue|head|steady|drain|epilogue]`); a row's `stmt` is `[line, unroll copy]`. The report adds
  `== statements` (the loop's cycles a trip by line, a wait on its binding load's statement, unattributed last),
  evidence lines end in `@line text`, and `--compare` pairs rows within one statement text and diffs statements by
  text. `lines::a_line_table_leaves_the_code_alone` gates the line table (`.text` unchanged, coverage floors); its
  `#[ignore]`d sweep `a_line_table_leaves_every_kernel_alone` (~20 min) allows a pinned few head-dim-48 attention
  kernels whose schedule clang 23 picks by heap address (their bare build varies run to run too).
- **`--attribute`** (report only; GEMM captures alone carry the `model.price` it reads): each `Planner::price` term as `price − price with its costs zeroed` (`steps`,
  `reads`, `fill`, `wait`, `lone_trip`, `trip`; they overlap, so they need not sum) beside the traced cycles of its
  counterpart: steps ↔ matrix issue less stall, reads ↔ `ds_*` + lgkm/ds waits, fill ↔ global memory + vm/load waits,
  wait ↔ barrier + message; then model ns a trip vs a wave's cycles an iteration. Model ns is the busiest SM's time;
  measured cycles are one SIMD's summed over its waves: compare shares and the per-iteration pace, not totals.
- **Caveats**: instruction tokens come from SE0 and SE1 (`SqttConfig::se_mask`), one SIMD of WGP 0, SA 0 each
  (`SqttConfig::simds`, default SIMD 0 on SE0 and 1 on SE1, `SVOD_SQTT_SIMD`), so a grid that misses them traces
  nothing there (`limit_cu`); arming leaves the clock to the device unless `SVOD_SQTT_PSTATE=standard|peak` (or
  `SqttConfig::pstate`) pins one through a DRM context, which lowers the shader clock and distorts what the trace
  shows: pin only to match an older pinned capture (`meta.json` records `pstate`); tracing perturbs timing: never
  compare a traced ns with an untraced one.

## Performance-regression protocol

For a change under `ops/config.rs`, `probe.rs`, `tune.rs`, `schedule.rs`, `layouts.rs`, `layout/`, `atoms.rs`, `lower/`:

1. **What changed in the code emitted**: `cargo run -p svod-tk --release --example tk_digest -- --out <dir>` in a
   worktree at the base and at the change (≈45 s each: ~600 kernels × ten targets, `sweep::digested` under the declared
   costs: families, shortlists, attention/conv/norm/heads/probe variants; `--targets sm_86,gfx942`, `--full` keeps the
   `.ll`), then `tk_digest --diff <a> <b>`: kernels changed/removed/added per target and whether `rankings.txt`
   moved; exit 1 on any. Byte-identical output needs no device run; a refactor meant to be neutral proves it this way.
2. **Host**: `cargo fmt`, `cargo clippy --workspace --all-targets`, `SVOD_DEVICE=CPU cargo test -p svod-tk --release
   --lib`, then the workspace: `cargo test --workspace --no-run` and the `svod-codegen`, `svod-tensor`, `svod-model` lib
   tests (model builds tk configs, codegen renders tk kernels; two regressions passed every tk suite and broke them).
3. **Device suite per vendor**, from a detached worktree at the commit (never a checkout others edit mid-run), one
   GPU job per machine: fresh `SVOD_TK_TUNE_DIR`, `device_costs_are_physical` alone first (the suite's parallel tests
   inflate the probes and the store keeps the first measurement), then the suite, each with `SVOD_DEVICE` set.
4. **Probes and models** of what changed, per `tk3_pr.md` "How to add a column", against that GPU's Table A/B column.
5. **A/B across builds on one box**: build both commits in their own worktrees, alternate them ≥2–3 times
   (A B A B …), and compare kernels with tuning off (`tune::scoped(false, …)` / `SVOD_TK_TUNE=0`): a re-tune can pick
   another config from a near-tie (on gfx1201 the 4096³ best tile's standing drifted 4th–10th across processes), which reads as a
   regression of the change. Compare picks separately, through the planner log.

## Key files

| File | Purpose |
|------|---------|
| `tk/src/ir.rs`, `build.rs` | statement tree, `Kernel` builder, `Sc` scalars, `CopyMode::{Sync,Async,Staged,Bulk}`, `SmemRef`, `CmpOp` |
| `tk/src/kernels/{gemm,attention,conv,heads,rows,mod}.rs` | the kernels; `Batch`, `Act`, `bound`, `batch_offset` |
| `tk/src/lower/{mod,sync}.rs`, `lower/emit/*.rs` | `lower`, `standalone`, `render`, errors; barrier pass; emitter (`TK_DUMP_LIST`) |
| `tk/src/schedule.rs`, `layouts.rs`, `layout/`, `atoms.rs` | templates; inference, `Swizzle`; F2 algebra; `Target`, `CARDS`, `Costs` |
| `tk/src/ops/{mod,shape,config,linear,attention,heads,norm,conv}.rs` | op layer, `PLAN`, plan gate, lattice, `Planner`, `Rejected`, `Tuner` |
| `tk/src/tune.rs`, `probe.rs`, `launch.rs`, `interp.rs` | store, `scoped`, timing; probes, `stored`, `GUESSED`; launch memo; interpreter |
| `tk/src/test/unit/{mod,targets,device,offline,ops,ops_plan,probe,tune,replay,isa,sweep,emit,sync}.rs` | gate, sweep, device tests, probes, store replay, ISA reader |
| `tk/src/isa.rs`, `tk/src/sweep.rs` (`#[doc(hidden)]`) | main loop, functions, side-by-side table; the sweep's targets, families, digest set |
| `tk/examples/tk_dump.rs`, `tk_digest.rs` | offline plan + IR + ISA + `--cfg tuned` + `--compare`; render digests + `--diff` |
| `runtime/src/sqtt.rs`, `device/src/sqtt/` | SQTT `Capture` (save/load), `Analysis` (classes, main loop, text/JSON); decoder, wave model, stitcher |
