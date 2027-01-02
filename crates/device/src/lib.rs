//! Device abstraction layer for tensor operations.
//!
//! This module provides a clean abstraction over different compute devices (CPU, AMD, CUDA, Metal, DISK)
//! with support for:
//! - Lazy buffer allocation
//! - Buffer views with zero-copy slicing
//! - LRU caching of allocations for performance
//! - Device-agnostic copy operations
//!
//! # Examples
//!
//! ```no_run
//! use svod_device::allocator::BufferSpec;
//! use svod_device::{Buffer, registry};
//! use svod_dtype::DType;
//!
//! // Get a CPU device
//! let cpu = registry::cpu().unwrap();
//!
//! // Create a buffer with lazy allocation
//! let buffer = Buffer::new(cpu, DType::Float32, vec![10, 10], BufferSpec::default());
//!
//! // Allocation happens on first use
//! buffer.ensure_allocated().unwrap();
//! ```
//!
//! The pre-HCQ queue API is intentionally absent:
//! ```compile_fail
//! use svod_device::{DynQueue, HardwareQueue};
//! ```

pub mod allocator;
pub mod buffer;
pub mod cpu_profile;
pub mod device;
pub mod error;
pub mod graph_offload;
pub mod hcq;
pub mod inprocess;
pub mod isa;
pub mod profile;
pub mod registry;
pub mod sqtt;
pub mod sync;
#[cfg(any(test, feature = "testing"))]
pub mod testing;

pub use buffer::{Buffer, BufferId, HostWrite, StorageWeak};
pub use cpu_profile::{CpuArchKind, CpuIsa, CpuMatrixIsa, CpuNodeProfile};
pub use device::{
    CopyEndpoint, Graph, GraphFactory, GraphKernel, KernelBackend, NativeReplayDecline, NativeReplayOutcome,
    OptimizerProfile, OptimizerSpec, PlanCall, PlanContext, Program, SwizzleAxis, TcOpt, TcTilePolicy, TensorCoreSpec,
};
pub use error::{Error, Result};
pub use graph_offload::{
    CompiledGraph, EmptyGraphReplayState, GraphBatchItem, GraphCompileRequest, GraphCompileSession, GraphCompiler,
    GraphPlanContext, GraphPlanner, GraphReplayState, GraphStreamExecutor, PLANNER_LOCAL_BUFFER_SLOT_BASE,
};
pub use inprocess::claim_inprocess_llvm;
pub use profile::{AmdCounter, CounterSet, CudaCounter, KernelResources, PmcCounter};
pub use sync::{CompletionToken, CpuTimelineSignal, DispatchTimestamps, TimelineSignal};

#[cfg(test)]
mod test;

// Re-export commonly used types
pub use allocator::{
    AllocSpec, Allocator, BufferSpec, CpuAllocator, CpuStorage, HostMapped, MmapStorage, NumaCpuAllocator, Storage,
};
pub use registry::{
    AllocatorFactory, DeviceClass, DeviceSpec, DeviceSpecExt, InstanceParser, PreferredComputeDTypeHook,
    StorageDTypesHook, cpu, device_class, get_device, has_kernel_backend, preferred_compute_dtype, register_allocator,
    register_device_class, supported_storage_dtypes,
};
