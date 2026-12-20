//! Error types for runtime execution.

use snafu::Snafu;

/// Result type for runtime operations.
pub type Result<T, E = Error> = std::result::Result<T, E>;

/// Errors that can occur during runtime execution.
#[derive(Debug, Snafu)]
#[snafu(visibility(pub))]
pub enum Error {
    /// Codegen error occurred.
    #[snafu(display("Codegen error: {source}"))]
    Codegen { source: svod_codegen::Error },

    /// A failure in the JIT subsystem (`svod-jit`): toolchain discovery,
    /// compilation, object-cache validation or loading. Its own `Display` is
    /// the message; the underlying chain stays reachable through it.
    #[snafu(display("{source}"))]
    #[snafu(context(false))]
    Compiler { source: svod_jit::Error },

    /// Buffer allocation failed.
    #[snafu(display("Buffer allocation failed: {reason}"))]
    BufferAllocation { reason: String },

    /// Invalid buffer size.
    #[snafu(display("Invalid buffer size: {size}"))]
    InvalidBufferSize { size: usize },

    /// Execution error with no recoverable underlying error (pure message:
    /// validation failures, out-of-range indices, var-bounds violations, …).
    #[snafu(display("Execution error: {reason}"))]
    Execution { reason: String },

    /// A prior committed HCQ epoch failed after reserving timeline values.
    /// Retrying could wait forever on a completion that was never published.
    #[snafu(display("Execution plan is poisoned after a failed HCQ epoch: {reason}"))]
    PlanPoisoned { reason: String },

    /// Execution failed while dispatching a specific operation; carries the
    /// underlying device error and the offending op for context.
    #[snafu(display("Execution failed ({context}): {source}"))]
    Exec { source: svod_device::Error, context: String },

    /// Unsupported device type.
    #[snafu(display("Unsupported device type: {device}"))]
    UnsupportedDevice { device: String },

    /// Reserved-but-unsupported runtime feature.
    #[snafu(display("Unsupported runtime feature {kind}: {reason}"))]
    Unsupported { kind: String, reason: String },

    /// A thread trace could not be read back or analyzed.
    #[snafu(display("SQTT: {source}"))]
    #[snafu(context(false))]
    Sqtt { source: crate::sqtt::Error },

    /// Device error (from svod_device crate).
    #[snafu(display("Device error: {source}"))]
    #[snafu(context(false))]
    Device { source: svod_device::Error },
}
