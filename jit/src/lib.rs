//! JIT compilation, object loading and object caching for svod kernels.
//!
//! The crate is the lower layer under `svod-runtime`: it turns the CPU
//! backends' source into relocatable ELF (in-process libLLVM, `clang -x ir`,
//! `clang -c`), validates and persists compiled objects (`object_cache`), loads
//! them into executable memory (`jit_loader`) and calls them through libffi
//! (`dispatch`). `svod-runtime` still decides *which* backend compiles a
//! program and owns the GPU compile drivers; it re-exports the public modules
//! here and, where its own code propagates a failure, wraps
//! [`error::Error`] in one runtime variant.
//!
//! `jit_loader` is the CPU loader's linking policy (ELF relocation, mmap,
//! symbol resolution, architecture); it is expected to move with the CPU
//! backend when the backends leave `svod-runtime`. The reusable compilation
//! and cache utilities are this crate's long-term scope.

pub mod clang;
#[doc(hidden)]
pub mod dispatch;
pub mod error;
pub mod jit_loader;
pub mod kernel_cache;
pub mod llvm;
#[doc(hidden)]
pub mod llvm_inprocess;
pub mod object_cache;

#[cfg(test)]
mod test;

pub use error::*;
pub use kernel_cache::*;
pub use llvm::*;
