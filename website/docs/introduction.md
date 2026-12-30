---
sidebar_label: Introduction
---

<div align="center">

# Svod

**A deep learning compiler and inference engine written in Rust.**

[![CI](https://github.com/npatsakula/svod/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/npatsakula/svod/actions/workflows/ci.yml)
[![Docs](https://img.shields.io/badge/docs-svod.vpermilp.online-blue)](https://svod.vpermilp.online/docs/introduction)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](https://github.com/npatsakula/svod/tree/main/LICENSE)

[Documentation](https://svod.vpermilp.online/docs/introduction) ·
[Models](https://github.com/npatsakula/svod/tree/main/#models-and-pipelines) ·
[Architecture](https://svod.vpermilp.online/docs/architecture/pipeline) ·
[Talks](https://github.com/npatsakula/svod/tree/main/#talks-and-writing) ·
[Roadmap](https://github.com/npatsakula/svod/tree/main/#roadmap)

</div>

Svod compiles lazy tensor graphs into fused kernels for CPUs, AMD, NVIDIA and
Apple GPUs—and offloads static subgraphs onto the Apple Neural Engine—with no
vendor ML runtime in the loop: no PyTorch, no ROCm/HIP, no CUDA toolkit. It
follows [Tinygrad](https://github.com/tinygrad/tinygrad)'s design: a small,
verifiable IR (UOps), pattern-driven rewrites, and a straight pipeline from
tensors to machine code.

Svod ships with speech, text and vision models that are checked against their
PyTorch references, plus an ONNX importer for everything else.

## Why Svod

- **One representation, end to end.** PyTorch moves a model through seven or
  more IRs, and every boundary is a bridge a vendor has to build and a break in
  the debugging context. In Svod a single UOp graph is built, optimized,
  scheduled and rendered. Every hardware backend lives in its own pluggable
  crate—either a kernel backend (renderer, compiler, program loader, allocator)
  or a graph-offload backend (graph planner, graph compiler, compiled graph,
  allocator).
- **Production Rust.** Static types and native concurrency instead of Python
  glue around the GIL. Deployment is one binary, with no LibTorch or ONNX
  Runtime bindings and no vendor SDKs.
- **A familiar API.** The tensor API mirrors PyTorch, down to named arguments,
  so a model port reads like the reference, and porting it is mostly mechanical.
- **Speed where it counts.** When the compiler is not enough, the `tk` tile
  language gives you hand-written kernels in the same IR. They stay visible to the
  profiler and the origin tracker instead of living off to the side as opaque
  binaries.

The motivation and design are covered in
[Developing Svod](https://blog.vpermilp.online/en/blog/svod-intro/).

## Models and pipelines

| Domain | Models |
|---|---|
| Speech recognition | Whisper, GigaAM v4 (CTC or RN-T, an `e2e` and a `raw` head), GigaAM Multilingual v2 |
| Voice activity | FireRedVAD, Silero VAD |
| Speech enhancement | GTCRN |
| Speaker analysis | Nemotron-3-Diarization, DiariZen, WeSpeaker |
| Text embeddings and reranking | BGE-M3, BGE-reranker-v2-m3, Qwen3-Embedding, Qwen3-Reranker, ModernBERT |
| Text classification | ModernBERT and XLM-RoBERTa, each for whole texts and for single tokens |
| Sentence segmentation | SaT |
| Vision | YOLO26, ResNet |
| Anything else | [ONNX importer](https://github.com/npatsakula/svod/tree/main/crates/onnx/) ([op coverage](https://github.com/npatsakula/svod/tree/main/crates/onnx/PARITY.md)) |

Weights come straight from the Hugging Face Hub, and outputs are checked
against the reference implementations. [`crates/model/`](https://github.com/npatsakula/svod/tree/main/crates/model/) lists variants,
upstream links and runnable examples; [`arch`](https://github.com/npatsakula/svod/tree/main/crates/arch/) holds the CTC and RNN-T decoders, the long-form audio pipeline, and the text pipeline. The text pipeline cuts long texts into windows, encodes the windows in batches and merges their results, so an embedding, a score or a labelling covers the text as a whole.

## Engine

### Graph capture: compile once, replay many times

A model is traced once into an execution plan, and each call after that only
replays it. Symbolic dimensions (batch, sequence length) are bound per call
without recompiling. Recurrent state stays on the device between calls, and a
memory planner reuses intermediate buffers through a TLSF arena. Static chains
are replayed as one hardware graph: **CUDA Graphs** on NVIDIA, a doorbell-per-replay
AQL/PM4 graph on AMD (as in HCQGraph), and indirect command buffers on Metal.
See [JIT graphs](https://svod.vpermilp.online/docs/architecture/jit-graphs).

```rust
jit_wrapper! {
    GigaAmEncoderJit(GigaAm) {
        inputs {
            mel: Tensor,     // [B, n_mels, T]
            lengths: Tensor, // [B] valid mel-frame counts, i32
        }
        batch_var b: (1, model.config.max_batch_size),
        vars {
            t_q: (1, (model.config.max_mel_frames / model.time_quantum()).max(1)),
        }

        outputs { frames },

        build(mel, lengths, t_q) {
            // The encoder's frames [B, T, E] in f32, as the heads read them.
            let mel = shrink_mel_to_quanta(model, mel, &t_q)?;
            Ok::<_, super::error::Error>(model.encode(&mel, lengths)?.try_transpose(1, 2)?)
        }
    }
}
// let mut jit = GigaAmEncoderJit::prepare(model, ..)?;  // trace, schedule and compile once
// jit.execute_bound(batch, t_q)?;                       // replay on every chunk
```

### Rewrites checked with Z3

Graph transformations are written as declarative rules in the `patterns!` DSL.
Core symbolic simplification rules are pinned by **Z3** equivalence proofs, and
property tests use Z3 as an oracle on random expressions: the solver proves that
the simplified expression equals the original or returns a counterexample. These
checks run in CI (`--features z3`), not at runtime.
See [Pattern system](https://svod.vpermilp.online/docs/architecture/optimizations/pattern-system).

### Platform-specific code generation

- **Tensor cores** are chosen per architecture: NVIDIA sm_75/80/89, AMD RDNA3,
  RDNA4 and CDNA3/4, plus Apple Metal. fp8 is available on sm_89 and CDNA3.
- **Tile kernels (`tk`)**: GEMM, flash attention, attention prologue, norms
  and implicit-GEMM convolution written once as structured tile programs over
  linear layouts, lowered to `mma.sync`/`wgmma` on CUDA sm_80+ and to WMMA/MFMA
  on AMD RDNA3/3.5/4 and CDNA3, interpreted on the host for tests, and tuned
  per shape and device on first use with an on-disk store. Measured on sm_86,
  sm_90, sm_120, gfx1151, gfx1201 and gfx942. Models call them through an op
  layer that always returns a tensor and builds the graph where no kernel
  applies. See
  [Tile kernels](https://svod.vpermilp.online/docs/tile-kernels/overview).
- **Kernel search**: hand-written heuristics, or BEAM search over the
  optimization space with a persistent on-disk cache. See
  [Kernel search](https://svod.vpermilp.online/docs/architecture/optimizations/kernel-search).
- **CPU**: vectorized LLVM IR compiled in-process, a custom ELF loader for
  x86_64, aarch64, riscv64, loongarch64 and ppc64le, and multi-threaded
  kernels.

### Zero-copy data paths

ONNX initializers and `Tensor::from_path` tensors are memory-mapped lazily from disk. Device buffers
support sub-views. Host code reads realized tensors through borrowed `ndarray` views
(`array_view`) and writes them through a host write guard (`with_host_write`)
that stores straight into the buffer, so feeding a captured plan needs no
staging copy.

### Kernel fusion and attribution

The RANGEIFY scheduler fuses elementwise, reduction and movement ops into as
few kernels as possible. Each kernel records where it came from (module path,
ONNX node or source line), so the profiler can attribute device time, roofline
GFLOP/s and GB/s, occupancy and hardware counters (AMD SQ, NVIDIA CUPTI) back to
the model code. See [Kernel origins](https://svod.vpermilp.online/docs/architecture/kernel-origins).

## Backends

| Device | Selector | Crate | Compilation | Runtime |
|---|---|---|---|---|
| CPU | `CPU` (default) | [`svod-cpu`](https://github.com/npatsakula/svod/tree/main/backends/svod-cpu/) | LLVM IR via `libLLVM` loaded at runtime, falling back to `clang`; Clang C backend | Own ELF JIT loader, multi-threaded |
| AMD GPU | `AMD:N` | [`svod-amd`](https://github.com/npatsakula/svod/tree/main/backends/svod-amd/) | `clang --target=amdgcn-amd-amdhsa` | Direct KFD queues (AQL/PM4), no HIP or ROCm runtime |
| NVIDIA GPU | `CUDA:N` | [`svod-cuda`](https://github.com/npatsakula/svod/tree/main/backends/svod-cuda/) | `clang` NVPTX → PTX → `ptxas` or the driver JIT | `libcuda.so.1` loaded at runtime, no CUDA toolkit |
| Apple GPU | `METAL:N` | [`svod-metal`](https://github.com/npatsakula/svod/tree/main/backends/svod-metal/) | MSL → metallib | Metal frameworks loaded at runtime |
| Apple Neural Engine | `ANE:0` | [`svod-ane`](https://github.com/npatsakula/svod/tree/main/backends/svod-ane/) | CoreML MIL `ios18` + `BLOBFILE` weights via Espresso `e5rt` | `IOSurface` storage, `e5rt` stream batching, companion CPU fallback |

Each backend is an independent pluggable crate under
[`backends/`](https://github.com/npatsakula/svod/tree/main/backends/) that
registers its `DeviceClass`, device factory, and (where applicable) BEAM
codegen factory or pre-rangeify `GraphPlanner` via `register()`. Hardware
factories register only when runtime detection (`has_devices()`) finds the
accelerator. To pick a device, set `SVOD_DEVICE` or call `Tensor::to(device)`.

CPU code is tested on x86_64, aarch64, riscv64 and ppc64le, on Linux and
macOS. GPUs and NPUs: AMD RDNA 3.5, RDNA 4 and CDNA 3, NVIDIA sm_80 and newer,
and Apple Silicon M3 and newer (Metal and ANE).

## Talks and writing

[Developing Svod](https://blog.vpermilp.online/en/blog/svod-intro/), a blog
post (August 2026) on why Svod exists, its architecture and the roadmap.

| Event | Talk | Language |
|---|---|---|
| [Data Fest 2026](https://ods.ai/events/df2026-31-may-online) (online, 31 May 2026) | Writing the fastest Sber GigaAM inference on Svod | Russian |
| [RustCon 2025](https://rustcon.ru/morok-minimalistichnyy-deep-learning-freymvork-na-rust) (Moscow, November 2025) | Morok: a minimalist deep learning framework in Rust | Russian |
| [Stereo Data Ёлка 2025](https://ods.ai/events/data-elka-2025-vk-offline-spb) (St. Petersburg, January 2026) | ML in Rust | Russian |

Morok was Svod's earlier name.

## Workspace

| Crate | Role |
|---|---|
| [`dtype`](https://github.com/npatsakula/svod/tree/main/crates/dtype/) | Scalar, vector, pointer and image types (including bf16 and fp8), open `DeviceId`/`DeviceSpec` |
| [`ir`](https://github.com/npatsakula/svod/tree/main/crates/ir/) | UOp graph IR with hash-consing, symbolic integers, `OpaqueGraph` and origins |
| [`macros`](https://github.com/npatsakula/svod/tree/main/crates/macros/) | `patterns!` rewrite DSL and `jit_wrapper!` |
| [`schedule`](https://github.com/npatsakula/svod/tree/main/crates/schedule/) | RANGEIFY, pre-rangeify graph-planner hook, rewrite passes, heuristics and BEAM, Z3 verification |
| [`codegen`](https://github.com/npatsakula/svod/tree/main/crates/codegen/) | Generic LLVM IR and C renderers with open `LlvmTargetHooks` and `CDialectHooks` extension points |
| [`device`](https://github.com/npatsakula/svod/tree/main/crates/device/) | Buffers, capability-based `Storage`/`Allocator`, `DeviceClass` registry, composable `Device` and graph-offload traits |
| [`runtime`](https://github.com/npatsakula/svod/tree/main/crates/runtime/) | Open `DEVICE_FACTORIES` registry, object cache, `ExecutionPlan` (kernels, copies, `CompiledGraph`) and profiler |
| [`backends/svod-{cpu,metal,cuda,amd,ane}`](https://github.com/npatsakula/svod/tree/main/backends/) | Pluggable backend crates: CPU, Metal, CUDA, AMD (KFD/AQL/PM4) and Apple Neural Engine (MIL/`e5rt`) |
| [`tensor`](https://github.com/npatsakula/svod/tree/main/crates/tensor/) | Lazy tensor API, `nn` modules and memory planner (`--no-default-features` is backend-free) |
| [`tk`](https://github.com/npatsakula/svod/tree/main/crates/tk/) | Tile language, kernel library, planner and tuner behind the op layer |
| [`onnx`](https://github.com/npatsakula/svod/tree/main/crates/onnx/) | ONNX importer and reusable conformance runner |
| [`arch`](https://github.com/npatsakula/svod/tree/main/crates/arch/) | Host-side decoders, VAD segmentation, audio and text pipelines |
| [`model`](https://github.com/npatsakula/svod/tree/main/crates/model/) | Pretrained models and Hugging Face Hub loaders |
| [`conformance`](https://github.com/npatsakula/svod/tree/main/crates/conformance/) | Capability-driven backend and ONNX conformance suite (`svod-conformance`) |
| [`examples`](https://github.com/npatsakula/svod/tree/main/examples/) | Runnable model and benchmark binaries (`svod-examples`) with feature-gated backends |

## Using the library

Models chain into pipelines. Here is long-form Russian speech recognition with
GigaAM, segmented by FireRedVAD:

```rust
let model = GigaAm::from_hub_with_revision("ai-sage/GigaAM-v4", "rnnt")?;   // "ctc" for the CTC revision
let bounds = model.encoder_bounds();
let splitter = FireRedVadSplitter::from_hub(&bounds)?;
let mut asr = Asr::assemble(splitter, |max_chunk| GigaAmTranscriber::new(model, opts, max_chunk))?;
let result = asr.transcribe(&waveform, RunOptions::default())?;
// result.text() is the `e2e` head; result.alternatives() holds the `raw` one.
```

Any ONNX model can be compiled once and replayed. The graph is traced on your
input tensor, so new data written into it is seen by every replay:

```rust
let proto = ModelProto::decode(std::fs::read("model.onnx")?.as_slice())?;
let input = Tensor::from_ndarray(&first_batch); // [1, 3, 224, 224] f32

let OnnxModel { outputs, .. } = OnnxImporter::new().import_model_with_inputs(
    proto,
    HashMap::from([("input".to_string(), input.clone())]),
    &[("batch", 1)],
)?;

let plan = Tensor::prepare_batch(outputs.values())?; // compile once
plan.execute()?;

for batch in batches {
    input.with_host_write::<f32, _>(|w| w.copy_from(&batch))?;
    plan.execute()?; // replay: no tracing, no compilation, no allocation
}
```

## Building

The Nix flake pins every compiler and library, and CI uses the same flake:

```bash
nix develop      # development shell
nix flake check  # the CI suite: clippy, nextest (with Z3 and proptest), fmt
```

Without Nix you need the following:

| Dependency | Version | Required | Purpose |
|---|---|---|---|
| Rust | 1.88+ | yes | Edition 2024 |
| LLVM | ≥ 16 | yes | CPU code generation; `libLLVM` is loaded at runtime |
| Clang | — | yes | GPU kernel compilation, C backend, fallback when `libLLVM` is missing |
| protobuf, pkgconf, zlib, libffi, libxml2 | — | yes | ONNX protos and the LLVM toolchain |
| Z3 | ≥ 4.15 | no | Rewrite verification (`--features z3`) |
| NVIDIA driver | CUDA ≥ 12.0 (R525) | no | CUDA backend |
| amdgpu kernel driver (KFD) | — | no | AMD backend |

```bash
cargo test --workspace
cargo test --workspace --features z3,proptest
```

`SVOD_THREADS` sets the single thread budget used to compile kernels and run
CPU kernels.

## Roadmap

- **AOT compilation:** serialize optimized graphs and compiled kernels, so a
  model starts instantly and runs where no compiler is available (e.g. WASM).
- **Data analysis primitives:** FlashAttention-style GPU kernels for k-means,
  kNN, PCA, SVD, (H)DBSCAN, UMAP and t-SNE on every backend.
- **Formal verification of generated code:** annotated C output that proves
  the absence of out-of-bounds accesses and lossy casts.
- **More hardware:** server (MI300–MI450, H100–B200), consumer (Ryzen AI,
  Apple M3–M5, RTX 30–50) and embedded (Snapdragon X, RK3588) targets behind
  one tensor API, plus a userspace AMD driver with no dependency on the AMD software stack.

## License

[MIT](https://github.com/npatsakula/svod/tree/main/LICENSE)
