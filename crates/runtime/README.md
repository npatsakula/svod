# svod-runtime

The backend-agnostic execution layer of the Svod ML compiler. It provides the
open `DEVICE_FACTORIES` registry (`DeviceFactory`, `CodegenFactory`,
`GraphPlanner`, and BEAM worker-init symbol hooks), executes prepared kernels,
copies, custom functions, and offloaded `CompiledGraph` / `GraphStreamExecutor`
batches in dependency order through `ExecutionPlan`, and owns the on-disk
`ObjectCache`, BEAM benchmarking, and the kernel profiler. Most users reach it
through `svod-tensor`.

Concrete backends live in separate crates under
`backends/svod-{cpu,amd,cuda,metal,ane}` and register themselves into
`DEVICE_FACTORIES` via their `register()` entry point.

## Example

```rust
use svod_dtype::DeviceSpec;
use svod_runtime::DEVICE_FACTORIES;

svod_cpu::register();

// One `Device` per spec, created on first request and cached.
let cpu = DEVICE_FACTORIES.device(&DeviceSpec::cpu(), svod_device::registry::registry())?;
assert_eq!(cpu.device.canonicalize(), "CPU:0");
```

## Registered backends

| Device | Crate | Compile | Dispatch |
|--------|-------|---------|----------|
| `CPU` | `svod-cpu` | LLVM IR through in-process `libLLVM` (default), else `clang -x ir`; `SVOD_CPU_BACKEND=clang` renders C for `clang -c` | in-memory ELF loader, `libffi` call; `core_id`-split kernels run on rayon (`dlopen-fallback` feature on `svod-cpu`) |
| `AMD:N` | `svod-amd` | `clang --target=amdgcn-amd-amdhsa` → ELF code object | KFD queues (AQL/PM4) |
| `CUDA:N` | `svod-cuda` | `clang --target=nvptx64-nvidia-cuda` → PTX, `ptxas` when installed, else driver JIT | runtime-loaded `libcuda.so.1`, streams and CUDA graphs |
| `METAL:N` | `svod-metal` | MSL → metallib through `MTLCodeGenService` | `MTLCommandQueue` and indirect command buffers |
| `ANE:0` | `svod-ane` | CoreML MIL `ios18` + `BLOBFILE` weights via Espresso `e5rt` | `e5rt_execution_stream` (`GraphStreamExecutor`), companion CPU fallback |

Hardware backends register their device factory only when runtime detection
(`has_devices()`) finds the accelerator. `SVOD_DEVICE` selects the default
device (parsed against registered `DeviceClass`es; errors loudly if unknown or
malformed); without it the default is `CPU` unless overridden via
`set_platform_default`.

## Environment variables

| Variable | Effect |
|----------|--------|
| `SVOD_DEVICE` | Default device (`CPU`, `CUDA:0`, `AMD:0`, `METAL:0`, `ANE:0`, …) |
| `SVOD_CPU_BACKEND` | `llvm` (default) or `clang` (`svod-cpu`) |
| `SVOD_LLVM_LIB` | Path of `libLLVM` to bind; otherwise `llvm-config --libdir`, the loader path, then Homebrew kegs |
| `SVOD_LLVM_INPROCESS=0` | Always compile LLVM IR with the `clang` subprocess |
| `SVOD_THREADS` | Thread budget and default CPU kernel split (default: host parallelism) |
| `SVOD_OBJECT_CACHE=0` / `SVOD_OBJECT_CACHE_DIR` / `SVOD_OBJECT_CACHE_MAX_BYTES` | Disable / relocate / size-cap the on-disk object cache |
| `SVOD_CUDA_PTXAS=0` | Hand PTX to the driver JIT even when `ptxas` is installed (`svod-cuda`) |
| `SVOD_DUMP_AMD_IR` / `SVOD_DUMP_NVPTX_IR` | Directory receiving each GPU kernel's LLVM IR as `<arch>_<kernel>_<ir digest>.ll` |
| `SVOD_DUMP_AMD_ASM` | Directory receiving each AMD kernel's AMDGCN assembly (`.s`) |
| `SVOD_ANE_CACHE_DIR` | Relocate the `svod-ane` MIL artifact and `e5rt` compiled-bundle cache |

Documentation:

- Backends: <https://svod.vpermilp.online/docs/backends/overview>
- CPU backend: <https://svod.vpermilp.online/docs/backends/cpu>
- JIT loader: <https://svod.vpermilp.online/docs/backends/jit-loader>
- ANE backend: <https://svod.vpermilp.online/docs/backends/ane>
