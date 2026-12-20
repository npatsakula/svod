# svod-runtime

The execution layer of the Svod ML compiler. It builds a `Device` per
`DeviceSpec` (renderer, compiler, program loader, allocator), compiles rendered
kernels, loads them, and runs prepared kernels and copies in dependency order
through `ExecutionPlan`. JIT compilation, object loading and the on-disk
object cache live in `svod-jit`; the runtime owns the GPU compile drivers,
BEAM benchmarking and the kernel profiler. Most users reach it through
`svod-tensor`.

## Example

```rust
use svod_dtype::DeviceSpec;
use svod_runtime::DEVICE_FACTORIES;

// One `Device` per spec, created on first request and cached.
let cpu = DEVICE_FACTORIES.device(&DeviceSpec::Cpu, svod_device::registry::registry())?;
assert_eq!(cpu.device.canonicalize(), "CPU");
```

## Backends

| Device | Compile | Dispatch |
|--------|---------|----------|
| `CPU` | LLVM IR through in-process libLLVM (default), else `clang -x ir`; `SVOD_CPU_BACKEND=clang` renders C for `clang -c` | in-memory ELF loader, libffi call; `core_id`-split kernels run on rayon |
| `AMD:N` | `clang --target=amdgcn-amd-amdhsa` → ELF code object | KFD queues |
| `CUDA:N` | `clang --target=nvptx64-nvidia-cuda` → PTX, `ptxas` when installed, else driver JIT | runtime-loaded `libcuda.so.1`, streams and CUDA graphs |
| `METAL:N` | MSL → metallib through `MTLCodeGenService` | `MTLCommandQueue` |

The CPU factory is always registered; the GPU factories are registered only
when the hardware is present. `SVOD_DEVICE` selects the default device;
without it the default is `METAL:0` on macOS and `CPU` elsewhere.

## Environment variables

| Variable | Effect |
|----------|--------|
| `SVOD_CPU_BACKEND` | `llvm` (default) or `clang` |
| `SVOD_LLVM_LIB` | path of the libLLVM to bind; otherwise `llvm-config --libdir`, the loader path, then Homebrew kegs |
| `SVOD_LLVM_INPROCESS=0` | always compile LLVM IR with the `clang` subprocess |
| `SVOD_THREADS` | thread budget and default CPU kernel split (default: host parallelism) |
| `SVOD_OBJECT_CACHE=0` / `SVOD_OBJECT_CACHE_DIR` | disable / relocate the on-disk object cache |
| `SVOD_CUDA_PTXAS=0` | hand PTX to the driver JIT even when `ptxas` is installed |
| `SVOD_DUMP_AMD_IR` / `SVOD_DUMP_NVPTX_IR` | directory that receives each kernel's LLVM IR as `<arch>_<kernel>_<ir digest>.ll`, cached or compiled |
| `SVOD_DUMP_AMD_ASM` | directory that receives each AMD kernel's AMDGCN assembly under the same stem, `.s` |

The `dlopen-fallback` feature (forwarded to `svod-jit`) loads C-path kernels
as shared libraries through `dlopen` instead of the in-memory ELF loader.

## JIT boundary

JIT compilation, object loading and the object cache are implemented in
`svod-jit` and re-exported from here (`svod_runtime::{clang, llvm, jit_loader,
object_cache, kernel_cache}`). Everything on that path — toolchain discovery,
compilation, object-cache validation and loading — returns
`svod_jit::Result`; the loaders parse untrusted object bytes before a kernel
exists, so a failure never surfaces as a half-loaded kernel. Runtime code
propagates such a failure once, through `?`, into the single
`svod_runtime::Error::Compiler { source: svod_jit::Error }` variant (no
message of its own); the device factories convert it at the `Compiler` trait
boundary into `svod_device::Error::Runtime`. Execution errors stay in the
other `svod_runtime::Error` variants.

Documentation:

- CPU backend: <https://svod.vpermilp.online/docs/backends/cpu>
- Backends: <https://svod.vpermilp.online/docs/backends/overview>
- JIT loader: <https://svod.vpermilp.online/docs/backends/jit-loader>
