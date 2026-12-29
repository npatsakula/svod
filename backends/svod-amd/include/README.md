# Vendored headers

`build.rs` runs `bindgen` over these on every host, so the build needs no ROCm,
KFD or kernel headers. Each is an upstream file vendored verbatim, its license
kept in place, or a shim of svod's own:

| File | Source | License |
|---|---|---|
| `kfd_ioctl.h` | the Linux kernel's `kfd_ioctl.h` (ABI minor 18) | MIT, Advanced Micro Devices, Inc. |
| `drm/amdgpu_drm.h` | the `DRM_IOCTL_AMDGPU_CTX` subset of Linux 7.3's `include/uapi/drm/amdgpu_drm.h` | MIT, Precision Insight / VA Linux / Tungsten Graphics / AMD |
| `hsa/*.h` | ROCm 7.2.0's `/opt/rocm/include/hsa` | University of Illinois/NCSA, AMD 2014–2020 |
| `drm/drm.h`, `linux/ioctl.h`, `linux/types.h` | svod's shims: the two `drm.h` ioctl bases, the asm-generic `_IOC` macros, the `__uNN`/`__sNN` aliases | svod |
| `amd_hsa_wrapper.h` | svod's four `#include`s over `hsa/` | svod |

The AMD bindings are documented in `website/docs/backends/amd/kfd-bindings.md`.

`cuda.h` is deliberately not among them. It is NVIDIA proprietary ("PROPRIETARY
and CONFIDENTIAL"; its EULA's redistributable list is libraries only), unlike
the MIT and NCSA headers above. The hand-written `backends/svod-cuda/src/sys.rs`
is checked against an installed toolkit instead: where a `cuda.h` is found —
under `CUDA_PATH`, `/opt/cuda` or `/usr/local/cuda` — `backends/svod-cuda/build.rs`
bindgens it, and `backends/svod-cuda/src/test/unit/sys.rs` asserts every value
and layout in `sys.rs` against
the header's, and `_Alignof(CUtensorMap)` through a C compiler.
