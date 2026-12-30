# svod-codegen

Backend-agnostic code generation for the Svod ML compiler. It takes an
optimized kernel AST through the staged `PROGRAM` pipeline
(`program_pipeline::program_from_sink`, then `get_program` up to the `LINEAR`,
`SOURCE`, or `BINARY` stage) and renders the linearized instruction list into
source text.

`svod-codegen` ships the generic LLVM IR (`llvm::LlvmTextRenderer`) and C
(`c::CRenderer`) renderers with built-in CPU targets, plus two open hook traits
that pluggable backend crates use to specialize code generation without
modifying core crates:

| Renderer / Hook | Provided by | Output |
|---|---|---|
| `llvm::LlvmTextRenderer::new()` | `svod-codegen` (used by `svod-cpu`) | CPU LLVM IR (default) |
| `c::CRenderer::new()` | `svod-codegen` (used by `svod-cpu`) | CPU C (`SVOD_CPU_BACKEND=clang`) |
| `LlvmTargetHooks` (`LlvmTextRenderer::with_hooks`) | `svod-amd`, `svod-cuda`, or out-of-tree crates | AMDGPU / NVPTX / custom LLVM IR |
| `CDialectHooks` (`CRenderer::with_hooks`) | `svod-metal`, or out-of-tree crates | Metal Shading Language / custom C dialects |

Every renderer implements the `Renderer` trait
(`render(&uop, name) -> Result<RenderedKernel>`). It expects a `LINEAR`-stage
UOp: the staged entry points in `program_pipeline` run the required cleanup
pass themselves; direct callers must run
`svod_schedule::linearize::line_rewrite_cleanups` first.

Documentation:

- Codegen pipeline: <https://svod.vpermilp.online/docs/architecture/codegen/overview>
- Backends: <https://svod.vpermilp.online/docs/backends/overview>
