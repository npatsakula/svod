//! Pluggable ONNX `svod-conformance` target for Apple Neural Engine (`ANE:0`).
//!
//! Run on Apple Silicon macOS via:
//!   cargo test -p svod-ane --features onnx-conformance --test onnx_conformance

mod common;

use std::process::ExitCode;

fn main() -> ExitCode {
    svod_conformance::run_onnx(common::AneTarget)
}
