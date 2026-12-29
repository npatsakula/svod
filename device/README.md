# svod-device

The backend-agnostic device abstraction layer of the Svod ML compiler: buffers
with lazy allocation, zero-copy views (`Buffer::view`), external storage
wrapping (`Buffer::from_storage`), and immutability sealing
(`Buffer::mark_immutable`); capability-based `Storage` and `HostMapped` traits;
`Allocator` and `BufferPool`; the open `DeviceClass` registry; and the
composable `Device` (`KernelBackend`, `GraphPlanner`, `GraphCompiler`,
`CompiledGraph`, `GraphStreamExecutor`) and HCQ/graph traits.

Hardware drivers and allocators live in separate pluggable backend crates under
`backends/svod-{cpu,metal,cuda,amd,ane}` and register through
`svod_device::register_device_class`. `svod-device` itself ships only the
host-neutral `CPU` and `DISK` classes (plus the `WEBGPU` placeholder).

## Example

```rust
use svod_device::{Buffer, BufferSpec, registry};
use svod_dtype::DType;

// Allocated on first use.
let cpu = registry::cpu()?;
let mut dst = Buffer::new(cpu.clone(), DType::Float32, vec![1024], BufferSpec::default());
let src = Buffer::allocate(cpu, DType::Float32, vec![1024], BufferSpec::default())?;

// A view shares storage with its parent; offset and size are in bytes.
let half = src.view(0, 512 * 4)?;
assert_eq!(half.size(), 2048);

dst.copy_from(&src)?;

// External backend crates register their DeviceClass before lookup
// (e.g., `svod_amd::register()`, `svod_cuda::register()`, `svod_metal::register()`, `svod_ane::register()`).
// Device strings are case-insensitive `NAME[:N]` (or `DISK:<path>`).
// `cpu_access: false` asks for device-only memory, e.g. VRAM without a host mapping.
let amd = registry::get_device("amd:0")?;
let vram = Buffer::allocate(amd, DType::Float32, vec![1024], BufferSpec { cpu_access: false, ..Default::default() })?;
```

## Allocators

| Device | Crate | Allocator | Backing |
|--------|-------|-----------|---------|
| `CPU` | `svod-device` (built-in) | `CpuAllocator` | 64-byte aligned host memory (`HostMapped`) |
| `DISK:path` | `svod-device` (built-in) | `DiskAllocator` | read-only mmap (`HostMapped`), cannot run kernels |
| `AMD:N` | `svod-amd` | `AmdAllocator` | KFD VRAM or GTT, optional host BAR mapping |
| `CUDA:N` | `svod-cuda` | `CudaAllocator` | device memory; managed or pinned host memory when host-visible |
| `METAL:N` | `svod-metal` | `MetalAllocator` | `MTLBuffer` in shared storage mode (`HostMapped`) |
| `ANE:0` | `svod-ane` | `AneAllocator` | handle-only `IOSurfaceRef` (`!supports_views()`, direct foreign copy with `CPU`/`METAL`) |

Every compute allocator with `DeviceClass::use_buffer_pool = true` is wrapped
in `BufferPool`, which recycles freed storage under `SVOD_POOL_BUDGET_MB`
(default 1 GiB) and matches exact `(spec, size, shape, dtype)` for non-viewable
handle allocators.

Documentation: <https://svod.vpermilp.online/docs/backends/overview>
