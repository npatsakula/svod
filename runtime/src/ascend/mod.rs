//! Ascend C compilation through CANN's deployed CMake fatbin workflow.

pub mod compile;

pub use compile::{compile_ascend_fatbin, has_ascend_toolchain};
