//! Pluggable `svod-conformance` target for Apple Neural Engine (`ANE:0`).
//!
//! Run on Apple Silicon macOS via:
//!   cargo test -p svod-ane --features hw-tests --test conformance

mod common;

use std::process::ExitCode;

fn main() -> ExitCode {
    svod_conformance::run(common::AneTarget)
}
