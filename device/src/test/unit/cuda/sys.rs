use std::collections::HashSet;
use std::mem::{offset_of, size_of};

use test_case::test_case;

use crate::cuda::sys::{CUdeviceptr, CUresult, CUstream, CUtensorMap, CudaKernelNodeParams, SYMBOLS, api};

/// The toolkit header's declarations, bindgen'd by `build.rs` where a CUDA
/// toolkit is installed; the module is absent elsewhere.
#[cfg(svod_cuda_toolkit)]
mod toolkit {
    #![allow(non_upper_case_globals, non_camel_case_types, non_snake_case, dead_code, unused_imports)]
    include!(concat!(env!("OUT_DIR"), "/cuda_sys.rs"));
}

/// `CUDA_KERNEL_NODE_PARAMS_v2` as `cuda.h` lays it out on LP64.
#[test]
fn kernel_node_params_matches_cuda_h() {
    assert_eq!(size_of::<CudaKernelNodeParams>(), 72);
    assert_eq!(offset_of!(CudaKernelNodeParams, func), 0);
    assert_eq!(offset_of!(CudaKernelNodeParams, grid_dim_x), 8);
    assert_eq!(offset_of!(CudaKernelNodeParams, block_dim_z), 28);
    assert_eq!(offset_of!(CudaKernelNodeParams, shared_mem_bytes), 32);
    assert_eq!(offset_of!(CudaKernelNodeParams, kernel_params), 40);
    assert_eq!(offset_of!(CudaKernelNodeParams, extra), 48);
    assert_eq!(offset_of!(CudaKernelNodeParams, kern), 56);
    assert_eq!(offset_of!(CudaKernelNodeParams, ctx), 64);
    assert_eq!(size_of::<CUdeviceptr>(), 8);
    assert_eq!(size_of::<CUstream>(), size_of::<*mut ()>());
    assert_eq!(size_of::<CUresult>(), 4);
    assert_eq!((size_of::<CUtensorMap>(), std::mem::align_of::<CUtensorMap>()), (128, 128));
}

/// Every NVIDIA-defined value hand-written into `cuda::sys` equals the toolkit
/// header's, and the two structs agree in size, alignment and every offset.
/// The header's names are reached by path, never glob-imported: its
/// `CUresult` is the enum's `c_uint`, not the newtype — and its tag is
/// `cudaError_enum`; the `CU_MEMHOSTALLOC_*` flags are macros, so bindgen
/// emits them at the module root.
#[cfg(svod_cuda_toolkit)]
#[test]
fn hand_written_cuda_values_match_the_toolkit_header() {
    use crate::cuda::sys;
    use sys::{CU_EVENT_DEFAULT, CU_EVENT_DISABLE_TIMING, CU_MEMHOSTALLOC_DEVICEMAP, CU_MEMHOSTALLOC_PORTABLE};
    use sys::{CU_MEM_ATTACH_GLOBAL, CU_POINTER_ATTRIBUTE_MEMORY_TYPE, CU_STREAM_NON_BLOCKING};

    macro_rules! same {
        ($($hand:expr => $header:path),* $(,)?) => {$(
            assert_eq!($hand as i64, $header as i64, stringify!($header));
        )*};
    }
    same! {
        sys::CUresult::SUCCESS.0 => toolkit::cudaError_enum::CUDA_SUCCESS,
        sys::CUresult::INVALID_VALUE.0 => toolkit::cudaError_enum::CUDA_ERROR_INVALID_VALUE,
        sys::CUresult::OUT_OF_MEMORY.0 => toolkit::cudaError_enum::CUDA_ERROR_OUT_OF_MEMORY,
        sys::CUresult::DEINITIALIZED.0 => toolkit::cudaError_enum::CUDA_ERROR_DEINITIALIZED,
        sys::CUresult::ECC_UNCORRECTABLE.0 => toolkit::cudaError_enum::CUDA_ERROR_ECC_UNCORRECTABLE,
        sys::CUresult::NOT_FOUND.0 => toolkit::cudaError_enum::CUDA_ERROR_NOT_FOUND,
        sys::CUresult::NOT_READY.0 => toolkit::cudaError_enum::CUDA_ERROR_NOT_READY,
        sys::CUresult::ILLEGAL_ADDRESS.0 => toolkit::cudaError_enum::CUDA_ERROR_ILLEGAL_ADDRESS,
        sys::CUresult::LAUNCH_OUT_OF_RESOURCES.0 => toolkit::cudaError_enum::CUDA_ERROR_LAUNCH_OUT_OF_RESOURCES,
        sys::CUresult::LAUNCH_TIMEOUT.0 => toolkit::cudaError_enum::CUDA_ERROR_LAUNCH_TIMEOUT,
        sys::CUresult::ASSERT.0 => toolkit::cudaError_enum::CUDA_ERROR_ASSERT,
        sys::CUresult::HARDWARE_STACK_ERROR.0 => toolkit::cudaError_enum::CUDA_ERROR_HARDWARE_STACK_ERROR,
        sys::CUresult::ILLEGAL_INSTRUCTION.0 => toolkit::cudaError_enum::CUDA_ERROR_ILLEGAL_INSTRUCTION,
        sys::CUresult::MISALIGNED_ADDRESS.0 => toolkit::cudaError_enum::CUDA_ERROR_MISALIGNED_ADDRESS,
        sys::CUresult::INVALID_ADDRESS_SPACE.0 => toolkit::cudaError_enum::CUDA_ERROR_INVALID_ADDRESS_SPACE,
        sys::CUresult::INVALID_PC.0 => toolkit::cudaError_enum::CUDA_ERROR_INVALID_PC,
        sys::CUresult::LAUNCH_FAILED.0 => toolkit::cudaError_enum::CUDA_ERROR_LAUNCH_FAILED,
        sys::CUresult::UNKNOWN.0 => toolkit::cudaError_enum::CUDA_ERROR_UNKNOWN,
        sys::attribute::MAX_THREADS_PER_BLOCK => toolkit::CUdevice_attribute_enum::CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK,
        sys::attribute::MAX_SHARED_MEMORY_PER_BLOCK => toolkit::CUdevice_attribute_enum::CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK,
        sys::attribute::WARP_SIZE => toolkit::CUdevice_attribute_enum::CU_DEVICE_ATTRIBUTE_WARP_SIZE,
        sys::attribute::MULTIPROCESSOR_COUNT => toolkit::CUdevice_attribute_enum::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT,
        sys::attribute::MAX_THREADS_PER_MULTIPROCESSOR => toolkit::CUdevice_attribute_enum::CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_MULTIPROCESSOR,
        sys::attribute::MAX_SHARED_MEMORY_PER_BLOCK_OPTIN => toolkit::CUdevice_attribute_enum::CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN,
        sys::attribute::MAX_BLOCKS_PER_MULTIPROCESSOR => toolkit::CUdevice_attribute_enum::CU_DEVICE_ATTRIBUTE_MAX_BLOCKS_PER_MULTIPROCESSOR,
        sys::attribute::MAX_SHARED_MEMORY_PER_MULTIPROCESSOR => toolkit::CUdevice_attribute_enum::CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_MULTIPROCESSOR,
        sys::attribute::MAX_REGISTERS_PER_MULTIPROCESSOR => toolkit::CUdevice_attribute_enum::CU_DEVICE_ATTRIBUTE_MAX_REGISTERS_PER_MULTIPROCESSOR,
        sys::attribute::COMPUTE_CAPABILITY_MAJOR => toolkit::CUdevice_attribute_enum::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,
        sys::attribute::COMPUTE_CAPABILITY_MINOR => toolkit::CUdevice_attribute_enum::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,
        sys::attribute::MANAGED_MEMORY => toolkit::CUdevice_attribute_enum::CU_DEVICE_ATTRIBUTE_MANAGED_MEMORY,
        sys::attribute::CONCURRENT_MANAGED_ACCESS => toolkit::CUdevice_attribute_enum::CU_DEVICE_ATTRIBUTE_CONCURRENT_MANAGED_ACCESS,
        sys::attribute::MAX_REGISTERS_PER_BLOCK => toolkit::CUdevice_attribute_enum::CU_DEVICE_ATTRIBUTE_MAX_REGISTERS_PER_BLOCK,
        sys::attribute::CLOCK_RATE => toolkit::CUdevice_attribute_enum::CU_DEVICE_ATTRIBUTE_CLOCK_RATE,
        sys::attribute::MEMORY_CLOCK_RATE => toolkit::CUdevice_attribute_enum::CU_DEVICE_ATTRIBUTE_MEMORY_CLOCK_RATE,
        sys::attribute::GLOBAL_MEMORY_BUS_WIDTH => toolkit::CUdevice_attribute_enum::CU_DEVICE_ATTRIBUTE_GLOBAL_MEMORY_BUS_WIDTH,
        sys::attribute::L2_CACHE_SIZE => toolkit::CUdevice_attribute_enum::CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE,
        sys::attribute::ASYNC_ENGINE_COUNT => toolkit::CUdevice_attribute_enum::CU_DEVICE_ATTRIBUTE_ASYNC_ENGINE_COUNT,
        sys::attribute::SINGLE_TO_DOUBLE_PRECISION_PERF_RATIO => toolkit::CUdevice_attribute_enum::CU_DEVICE_ATTRIBUTE_SINGLE_TO_DOUBLE_PRECISION_PERF_RATIO,
        sys::attribute::MAX_PERSISTING_L2_CACHE_SIZE => toolkit::CUdevice_attribute_enum::CU_DEVICE_ATTRIBUTE_MAX_PERSISTING_L2_CACHE_SIZE,
        sys::attribute::RESERVED_SHARED_MEMORY_PER_BLOCK => toolkit::CUdevice_attribute_enum::CU_DEVICE_ATTRIBUTE_RESERVED_SHARED_MEMORY_PER_BLOCK,
        sys::attribute::CLUSTER_LAUNCH => toolkit::CUdevice_attribute_enum::CU_DEVICE_ATTRIBUTE_CLUSTER_LAUNCH,
        sys::attribute::TENSOR_MAP_ACCESS_SUPPORTED => toolkit::CUdevice_attribute_enum::CU_DEVICE_ATTRIBUTE_TENSOR_MAP_ACCESS_SUPPORTED,
        sys::attribute::MULTICAST_SUPPORTED => toolkit::CUdevice_attribute_enum::CU_DEVICE_ATTRIBUTE_MULTICAST_SUPPORTED,
        sys::func_attribute::MAX_THREADS_PER_BLOCK => toolkit::CUfunction_attribute_enum::CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK,
        sys::func_attribute::SHARED_SIZE_BYTES => toolkit::CUfunction_attribute_enum::CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES,
        sys::func_attribute::LOCAL_SIZE_BYTES => toolkit::CUfunction_attribute_enum::CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES,
        sys::func_attribute::NUM_REGS => toolkit::CUfunction_attribute_enum::CU_FUNC_ATTRIBUTE_NUM_REGS,
        sys::func_attribute::MAX_DYNAMIC_SHARED_SIZE_BYTES => toolkit::CUfunction_attribute_enum::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
        sys::jit_option::INFO_LOG_BUFFER => toolkit::CUjit_option_enum::CU_JIT_INFO_LOG_BUFFER,
        sys::jit_option::INFO_LOG_BUFFER_SIZE_BYTES => toolkit::CUjit_option_enum::CU_JIT_INFO_LOG_BUFFER_SIZE_BYTES,
        sys::jit_option::ERROR_LOG_BUFFER => toolkit::CUjit_option_enum::CU_JIT_ERROR_LOG_BUFFER,
        sys::jit_option::ERROR_LOG_BUFFER_SIZE_BYTES => toolkit::CUjit_option_enum::CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES,
        sys::tensor_map::DATA_TYPE_UINT8 => toolkit::CUtensorMapDataType_enum::CU_TENSOR_MAP_DATA_TYPE_UINT8,
        sys::tensor_map::DATA_TYPE_UINT16 => toolkit::CUtensorMapDataType_enum::CU_TENSOR_MAP_DATA_TYPE_UINT16,
        sys::tensor_map::DATA_TYPE_UINT32 => toolkit::CUtensorMapDataType_enum::CU_TENSOR_MAP_DATA_TYPE_UINT32,
        sys::tensor_map::DATA_TYPE_INT32 => toolkit::CUtensorMapDataType_enum::CU_TENSOR_MAP_DATA_TYPE_INT32,
        sys::tensor_map::DATA_TYPE_UINT64 => toolkit::CUtensorMapDataType_enum::CU_TENSOR_MAP_DATA_TYPE_UINT64,
        sys::tensor_map::DATA_TYPE_INT64 => toolkit::CUtensorMapDataType_enum::CU_TENSOR_MAP_DATA_TYPE_INT64,
        sys::tensor_map::DATA_TYPE_FLOAT16 => toolkit::CUtensorMapDataType_enum::CU_TENSOR_MAP_DATA_TYPE_FLOAT16,
        sys::tensor_map::DATA_TYPE_FLOAT32 => toolkit::CUtensorMapDataType_enum::CU_TENSOR_MAP_DATA_TYPE_FLOAT32,
        sys::tensor_map::DATA_TYPE_FLOAT64 => toolkit::CUtensorMapDataType_enum::CU_TENSOR_MAP_DATA_TYPE_FLOAT64,
        sys::tensor_map::DATA_TYPE_BFLOAT16 => toolkit::CUtensorMapDataType_enum::CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,
        sys::tensor_map::SWIZZLE_NONE => toolkit::CUtensorMapSwizzle_enum::CU_TENSOR_MAP_SWIZZLE_NONE,
        sys::tensor_map::SWIZZLE_32B => toolkit::CUtensorMapSwizzle_enum::CU_TENSOR_MAP_SWIZZLE_32B,
        sys::tensor_map::SWIZZLE_64B => toolkit::CUtensorMapSwizzle_enum::CU_TENSOR_MAP_SWIZZLE_64B,
        sys::tensor_map::SWIZZLE_128B => toolkit::CUtensorMapSwizzle_enum::CU_TENSOR_MAP_SWIZZLE_128B,
        sys::tensor_map::INTERLEAVE_NONE => toolkit::CUtensorMapInterleave_enum::CU_TENSOR_MAP_INTERLEAVE_NONE,
        sys::tensor_map::L2_PROMOTION_NONE => toolkit::CUtensorMapL2promotion_enum::CU_TENSOR_MAP_L2_PROMOTION_NONE,
        sys::tensor_map::FLOAT_OOB_FILL_NONE => toolkit::CUtensorMapFloatOOBfill_enum::CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE,
        CU_STREAM_NON_BLOCKING => toolkit::CUstream_flags_enum::CU_STREAM_NON_BLOCKING,
        CU_EVENT_DEFAULT => toolkit::CUevent_flags_enum::CU_EVENT_DEFAULT,
        CU_EVENT_DISABLE_TIMING => toolkit::CUevent_flags_enum::CU_EVENT_DISABLE_TIMING,
        CU_MEMHOSTALLOC_PORTABLE => toolkit::CU_MEMHOSTALLOC_PORTABLE,
        CU_MEMHOSTALLOC_DEVICEMAP => toolkit::CU_MEMHOSTALLOC_DEVICEMAP,
        CU_MEM_ATTACH_GLOBAL => toolkit::CUmemAttach_flags_enum::CU_MEM_ATTACH_GLOBAL,
        CU_POINTER_ATTRIBUTE_MEMORY_TYPE => toolkit::CUpointer_attribute_enum::CU_POINTER_ATTRIBUTE_MEMORY_TYPE,
    }
    assert_eq!(size_of::<toolkit::CUtensorMap>(), size_of::<CUtensorMap>());
    assert_eq!(size_of::<toolkit::CUDA_KERNEL_NODE_PARAMS_v2>(), size_of::<CudaKernelNodeParams>());
    assert_eq!(
        std::mem::align_of::<toolkit::CUDA_KERNEL_NODE_PARAMS_v2>(),
        std::mem::align_of::<CudaKernelNodeParams>()
    );
    macro_rules! same_offset {
        ($($header:ident => $hand:ident),* $(,)?) => {$(
            assert_eq!(
                offset_of!(toolkit::CUDA_KERNEL_NODE_PARAMS_v2, $header),
                offset_of!(CudaKernelNodeParams, $hand),
                stringify!($header)
            );
        )*};
    }
    same_offset! {
        func => func, gridDimX => grid_dim_x, gridDimY => grid_dim_y, gridDimZ => grid_dim_z,
        blockDimX => block_dim_x, blockDimY => block_dim_y, blockDimZ => block_dim_z,
        sharedMemBytes => shared_mem_bytes, kernelParams => kernel_params, extra => extra,
        kern => kern, ctx => ctx,
    }
}

/// The C compiler's `_Alignof(CUtensorMap)`, the one header fact bindgen
/// cannot be relied on for: `cuda.h` puts the 128-byte alignment either on
/// the *typedef*, which bindgen does not model (it reports the struct's own
/// 8), or — as 13.0 does — on the first member, which it does.
#[cfg(svod_cuda_toolkit)]
#[test]
fn tensor_map_alignment_matches_the_c_compiler() {
    let dir = std::env::temp_dir().join(format!("svod-cuda-align-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let source = dir.join("align.c");
    std::fs::write(
        &source,
        "#include <cuda.h>\n#include <stdio.h>\nint main(void){printf(\"%zu %zu\\n\", sizeof(CUtensorMap), _Alignof(CUtensorMap));return 0;}\n",
    )
    .unwrap();
    let binary = dir.join("align");
    let compiled = std::process::Command::new("cc")
        .arg(format!("-I{}", env!("SVOD_CUDA_INCLUDE")))
        .arg(&source)
        .arg("-o")
        .arg(&binary)
        .status();
    assert!(compiled.is_ok_and(|status| status.success()), "cc must compile the cuda.h alignment probe");
    let output = std::process::Command::new(&binary).output().unwrap();
    let _ = std::fs::remove_dir_all(&dir);
    let text = String::from_utf8_lossy(&output.stdout);
    assert_eq!(text.trim(), "128 128", "{text}");
}

#[test]
fn symbol_table_is_unique_and_versioned() {
    let rust: HashSet<_> = SYMBOLS.iter().map(|(name, _)| *name).collect();
    let dlsym: HashSet<_> = SYMBOLS.iter().map(|(_, symbol)| *symbol).collect();
    assert_eq!((rust.len(), dlsym.len()), (SYMBOLS.len(), SYMBOLS.len()));
    assert!(dlsym.iter().all(|symbol| symbol.starts_with("cu")));
    // The plain names that `cuda.h` remaps must never be resolved.
    for legacy in [
        "cuMemAlloc",
        "cuMemFree",
        "cuMemGetInfo",
        "cuMemcpyHtoDAsync",
        "cuMemcpyDtoHAsync",
        "cuMemcpyDtoDAsync",
        "cuStreamDestroy",
        "cuEventDestroy",
        "cuGraphInstantiate",
        "cuGraphAddKernelNode",
        "cuGraphExecKernelNodeSetParams",
        "cuDevicePrimaryCtxRelease",
        "cuMemHostGetDevicePointer",
    ] {
        assert!(!dlsym.contains(legacy), "{legacy} must be bound by its versioned name");
    }
}

#[test_case("mem_alloc", "cuMemAlloc_v2")]
#[test_case("mem_free", "cuMemFree_v2")]
#[test_case("memcpy_htod_async", "cuMemcpyHtoDAsync_v2")]
#[test_case("event_elapsed_time", "cuEventElapsedTime")]
#[test_case("graph_instantiate_with_flags", "cuGraphInstantiateWithFlags")]
#[test_case("graph_add_kernel_node", "cuGraphAddKernelNode_v2")]
#[test_case("graph_exec_kernel_node_set_params", "cuGraphExecKernelNodeSetParams_v2")]
#[test_case("device_primary_ctx_release", "cuDevicePrimaryCtxRelease_v2")]
#[test_case("init", "cuInit")]
#[test_case("launch_kernel", "cuLaunchKernel")]
fn rust_names_map_to_exact_exports(rust: &str, symbol: &str) {
    assert!(SYMBOLS.contains(&(rust, symbol)), "{rust} -> {symbol}");
}

#[test_case(CUresult::SUCCESS, false; "success")]
#[test_case(CUresult::NOT_READY, false; "not ready")]
#[test_case(CUresult::INVALID_VALUE, false; "invalid value")]
#[test_case(CUresult::OUT_OF_MEMORY, false; "oom")]
#[test_case(CUresult::LAUNCH_OUT_OF_RESOURCES, false; "launch out of resources")]
#[test_case(CUresult::ILLEGAL_ADDRESS, true; "illegal address")]
#[test_case(CUresult::LAUNCH_FAILED, true; "launch failed")]
#[test_case(CUresult::LAUNCH_TIMEOUT, true; "launch timeout")]
#[test_case(CUresult::UNKNOWN, true; "unknown")]
fn sticky_errors_are_the_context_killing_ones(result: CUresult, sticky: bool) {
    assert_eq!(result.is_sticky(), sticky);
}

/// Without a driver the binding is unavailable with a typed error naming the
/// library and `has_devices` is false; with one, `check` speaks the driver's
/// own error vocabulary.
#[test]
fn driver_availability_is_consistent() {
    match api() {
        Ok(api) => {
            assert!(CUresult::SUCCESS.check("noop").is_ok());
            let error = CUresult::INVALID_VALUE.check("cuProbe").expect_err("nonzero code");
            let crate::Error::CudaDriver { call, code, name, message } = &error else { panic!("{error:?}") };
            assert_eq!((*call, *code, name.as_str()), ("cuProbe", 1, "CUDA_ERROR_INVALID_VALUE"));
            assert!(message.contains("invalid"), "{message}");
            assert!(format!("{error}").contains("CUDA cuProbe failed: CUDA_ERROR_INVALID_VALUE (1)"), "{error}");
            let (name, message) = CUresult(123_456).describe();
            assert_eq!((name.as_str(), message.as_str()), ("CUDA_ERROR_UNKNOWN", "unrecognized error code"));
            let (major, _) = api.driver_version().unwrap();
            assert!(major >= 11, "driver {major}");
        }
        Err(error) => {
            assert!(matches!(error, crate::Error::DeviceUnavailable { .. }), "{error:?}");
            assert!(format!("{error}").contains("cannot load"), "{error}");
            assert!(!crate::cuda::has_devices());
            let (name, message) = CUresult::INVALID_VALUE.describe();
            assert_eq!((name.as_str(), message.as_str()), ("CUDA_ERROR_UNKNOWN", "driver not loaded"));
        }
    }
}

/// Every declared export resolves against the real driver, and the binding
/// is consistent with `has_devices`.
#[test]
fn every_symbol_resolves_on_the_driver() {
    let Ok(api) = api() else { return };
    // SAFETY: the driver library is already resident.
    let library = unsafe { libloading::Library::new("libcuda.so.1") }.unwrap();
    for (rust, symbol) in SYMBOLS {
        // SAFETY: only the address is taken.
        let resolved = unsafe { library.get::<*const ()>(symbol.as_bytes()) };
        assert!(resolved.is_ok(), "{rust} -> {symbol} missing: {:?}", resolved.err());
    }
    assert_eq!(crate::cuda::has_devices(), api.init().and_then(|()| api.device_count()).unwrap_or(0) > 0);
}
