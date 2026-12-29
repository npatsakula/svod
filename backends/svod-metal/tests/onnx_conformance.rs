mod common;

use std::process::ExitCode;

fn main() -> ExitCode {
    svod_conformance::run_onnx(common::MetalTarget)
}
