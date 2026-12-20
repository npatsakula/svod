# svod-jit

JIT compilation, object loading and object caching for the Svod ML compiler.
It is the layer under `svod-runtime`: it turns a CPU backend's source into
relocatable ELF (in-process libLLVM, else `clang -x ir`; or `clang -c` for C),
validates and persists the compiled objects, loads them into executable memory
and calls them through libffi.

| Module | Role |
|--------|------|
| `object_cache` | Persistent, content-addressed store of compiled objects keyed by `CompilerIdentity`; every store-side failure degrades to a miss |
| `clang` | `clang` discovery and identity, deadline-aware compiler subprocesses, object validation, the `dlopen-fallback` shared-library kernel |
| `llvm_inprocess` | libLLVM bound at runtime through `libloading`; IR → relocatable object without a subprocess |
| `llvm` | The LLVM kernel: picks the object producer, loads the object, dispatches |
| `jit_loader` | The CPU loader: ELF sections into an anonymous mmap, relocations applied, pages flipped executable |
| `dispatch` | libffi call interface for a kernel ABI (`KernelCif`) |
| `kernel_cache` | Process-wide deduplication of compiled kernels by (program hash, compiler key) |

`svod-runtime` still owns the GPU compile drivers (`clang --target=amdgcn…`,
`nvptx…`, `ptxas`) and the device factories, and depends on this crate for
them; its AMD, CUDA and Metal compile helpers and validators return
`svod_jit::Result` too, so the whole path from toolchain discovery through
compilation, object-cache validation and loading reports `svod_jit::Error`.
Runtime re-exports the modules here directly (`svod_runtime::{clang, llvm,
jit_loader, object_cache, kernel_cache}`). Their APIs are this crate's APIs:
call them with `svod_jit::Result`; runtime code propagates a failure once,
through `?`, into `svod_runtime::Error::Compiler { source: svod_jit::Error }`,
and the device factories convert into `svod_device::Error` at the `Compiler`
trait boundary. `dispatch` and `llvm_inprocess` are hidden implementation
surface that runtime imports directly.

## Scope

The reusable compilation and cache utilities are this crate's long-term
scope: the object cache, compiler discovery and identity, subprocess
deadlines, and the kernel cache. `jit_loader` is the CPU backend's own linking
policy (ELF relocation, mmap, symbol resolution, architecture specifics), not
a device-neutral linker; it lives here as staging to break the
runtime/JIT dependency cycle and is expected to move with the CPU backend
when the backends are extracted from `svod-runtime`. `dispatch` and
`llvm_inprocess` are cross-crate implementation surface and hidden from the
docs.

## Features

- `dlopen-fallback`: the C path emits a shared object (`-shared`) and loads it
  with `dlopen` instead of the in-memory ELF loader. The LLVM path always
  goes through the loader. The object-format identity of the C path
  (`clang::C_OBJECT_FORMAT`) is selected in this crate, next to the flags and
  validator the same cfg selects, so the emitted object and its cache identity
  cannot disagree. `svod-runtime` forwards this feature.

Environment variables: `SVOD_LLVM_LIB`, `SVOD_LLVM_INPROCESS`, `SVOD_OBJECT_CACHE`,
`SVOD_OBJECT_CACHE_DIR`, `SVOD_OBJECT_CACHE_MAX_BYTES`, `SVOD_DUMP_LLVM_IR`,
`SVOD_DUMP_POST_O2_IR` (see the CPU backend documentation).

Documentation:

- CPU backend: <https://svod.vpermilp.online/docs/backends/cpu>
- JIT loader: <https://svod.vpermilp.online/docs/backends/jit-loader>
