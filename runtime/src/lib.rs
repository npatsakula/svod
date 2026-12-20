//! Runtime execution for svod kernels.
//!
//! Provides generic kernel execution interface with backend-specific implementations
//! (LLVM JIT, native shared libraries, CUDA, etc.).
//!
//! # Execution Model
//!
//! `execution_plan` is the canonical runtime path and executes prepared
//! operations in dependency order with hazard-aware host parallelism.
//! The `executor` module remains available for explicit parallel scheduling
//! scenarios.
//!
//! JIT compilation, object loading and the object cache live in `svod-jit`
//! and are re-exported from here; they report `svod_jit::Result`, which `?`
//! converts into this crate's single JIT subsystem variant.
//!
//! CPU work is submitted through `svod_device::hcq`; the compatibility queue
//! type is intentionally absent:
//! ```compile_fail
//! use svod_runtime::CpuQueue;
//! ```
//!
//! # Benchmarking
//!
//! The `benchmark` module provides timing utilities for measuring kernel
//! execution performance, used by beam search auto-tuning.

pub mod amd;
pub mod benchmark;
pub mod cuda;
pub mod custom_function;
pub mod device_registry;
pub mod devices;
pub mod error;
pub mod execution_plan;
pub mod executor;
pub mod leveling;
pub mod profiler;
pub mod sqtt;

pub use svod_jit::{clang, jit_loader, kernel_cache, llvm, object_cache};

#[cfg(test)]
pub mod test;

pub use benchmark::{time_kernel, warmup_thread_pool};
pub use custom_function::run_custom_function;
pub use device_registry::DEVICE_FACTORIES;
pub use devices::{
    cpu::{
        CpuBackend, cpu_device_with_backend, create_cpu_codegen, create_cpu_device, create_cpu_device_with_backend,
        ensure_thread_pool,
    },
    create_amd_codegen, create_cuda_codegen, create_cuda_device, create_cuda_program, create_metal_codegen,
    create_metal_device,
};
pub use error::*;
pub use execution_plan::{
    ExecutionPlan, ExecutionPlanBuilder, PreparedCopy, PreparedCustomFunction, PreparedKernel, PreparedOp,
};
pub use executor::{
    DeviceContext, ExecutionGraph, ExecutionNode, KernelBufferAccess, SyncStrategy, UnifiedExecutor, global_executor,
};
pub use leveling::{compute_topological_levels, compute_topological_order};
pub use profiler::{
    KernelAggregate, KernelExport, KernelProfile, KernelShareExport, KernelStaticInfo, OriginAggregate, OriginExport,
    OriginNodeExport, OriginView, PmcSelection, ProfileExport, ProfileOptions, Raw, RunProfile, Sink, SqttOptions,
    StageExport, StageProfile, Traced, UNATTRIBUTED, aggregate_origins, aggregate_profiles, has_origins,
    render_histogram, render_origins,
};
pub use svod_device::{AmdCounter, CounterSet, CudaCounter, KernelResources, PmcCounter};
pub use svod_jit::{kernel_cache::*, llvm::*};
