//! Pluggable capability-driven backend conformance suite for Svod.
//!
//! Backends (in-tree or external crates) implement [`ConformanceTarget`] and
//! invoke [`run`] (or [`run_onnx`] with feature `onnx`) from a `harness = false`
//! integration test binary. Cases whose [`Requirements`] are not satisfied by
//! the target's [`BackendCapabilities`] (or listed in
//! [`BackendCapabilities::unsupported_cases`]) are emitted as `ignored` with an
//! explicit failure message if forced via `--ignored`, rather than silently
//! passing as `ok`.

pub mod capabilities;
#[cfg(feature = "onnx")]
pub mod onnx;
pub mod runner;
pub mod suites;

#[cfg(test)]
mod test;

pub use capabilities::{
    BackendCapabilities, ConformanceTarget, DTypeSet, FeatureFlags, Requirements, default_atol, default_rtol,
};
#[cfg(feature = "onnx")]
pub use onnx::run_onnx;
pub use runner::{ConformanceCase, all_cases, list_trial, run};
