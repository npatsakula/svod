//! Shared backend initialization for Svod's runnable examples.
//!
//! Call [`init`] at the start of `main()` in every binary under `examples/src/bin/`
//! so all feature-enabled backends (`cpu`, `metal`, `cuda`, `amd`, `ane`) register
//! cleanly after `main()` starts (avoiding pre-`main` dynamic-loader lock hazards
//! on Linux) and the linker retains the library.

use std::sync::Once;

static INIT: Once = Once::new();

/// Idempotently register every backend enabled by `svod-examples` Cargo features.
pub fn init() {
    INIT.call_once(|| {
        #[cfg(feature = "cpu")]
        svod_cpu::register();
        #[cfg(feature = "metal")]
        svod_metal::register();
        #[cfg(feature = "cuda")]
        svod_cuda::register();
        #[cfg(feature = "amd")]
        svod_amd::register();
        #[cfg(feature = "ane")]
        svod_ane::register();
    });
}
