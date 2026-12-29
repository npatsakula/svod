//! Non-hardware AMD unit tests — every test in this tree runs on every host
//! with zero AMD GPU hardware, zero `clang --target=amdgcn`, and zero silent skips.
//!
//! Live AMD GPU and `clang --target=amdgcn` tests live in
//! `tests/amd_hardware.rs` and `tests/conformance.rs` behind `hw-tests`.

mod codegen;
mod codegen_tr;
mod codegen_wmma;
mod compile;
mod matmul_tc;
mod occupancy;
mod registry;
mod renderer;
mod sys;
mod topology;

#[cfg(unix)]
mod test_support;

#[cfg(unix)]
mod allocator;
#[cfg(unix)]
mod am;
#[cfg(unix)]
mod connector;
#[cfg(unix)]
mod device;
#[cfg(unix)]
mod kernarg;
#[cfg(unix)]
mod linked_plan;
#[cfg(unix)]
mod pmc;
#[cfg(unix)]
mod program;
#[cfg(unix)]
mod program_abi;
#[cfg(unix)]
mod queue;
#[cfg(unix)]
mod signal;
#[cfg(unix)]
mod sqtt;
#[cfg(unix)]
mod va_registry;
