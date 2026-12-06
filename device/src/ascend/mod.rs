//! Ascend 910B support through CANN's runtime API.
//!
//! CANN is loaded dynamically on every host. One opened device owns one
//! in-order stream for kernels, copies and memsets. Device storage has no host
//! mapping: host transfers use a pinned staging allocation and a checked
//! stream wait before staging reuse or host consumption. Frees and binary
//! unloads synchronize first; failed waits quarantine the resource.

pub mod allocator;
pub mod device;
pub mod program;
#[doc(hidden)]
pub mod sys;

pub use allocator::AscendAllocator;
pub use device::{AscendDevice, has_devices};
pub use program::AscendProgram;
