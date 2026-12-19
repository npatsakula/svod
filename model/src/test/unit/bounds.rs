//! Unit tests for [`EncoderBounds`](crate::audio::EncoderBounds) getters.
//!
//! Chunking now lives in the arch `pipelines::audio` layer (tested there); only
//! the model-config → sizing derivations are exercised here.

use std::num::{NonZeroU32, NonZeroUsize};

use crate::audio::EncoderBounds;

/// 16 kHz / hop=160 / subsampling=4 → align_to = 640 samples (40 ms),
/// max_mel_frames=2_080 → max_samples = (2080 - 8) * 160 = 331_520 samples
/// (~20.7 s).
fn bounds_realistic() -> EncoderBounds {
    EncoderBounds::new(
        NonZeroU32::new(16_000).unwrap(),
        NonZeroUsize::new(160).unwrap(),
        NonZeroUsize::new(4).unwrap(),
        NonZeroUsize::new(2_080).unwrap(),
    )
}

#[test]
fn encoder_bounds_getters() {
    let b = bounds_realistic();
    assert_eq!(b.align_to_samples(), 640);
    assert_eq!(b.max_samples(), 331_520);
    let secs = b.encoder_capacity_secs();
    assert!((secs - 20.72).abs() < 0.01, "got {secs}");
}

#[test]
fn encoder_bounds_underflow_safe() {
    // max_mel_frames < 2 * subsampling_factor → saturating_sub clamps to 0.
    let b = EncoderBounds::new(
        NonZeroU32::new(16_000).unwrap(),
        NonZeroUsize::new(160).unwrap(),
        NonZeroUsize::new(8).unwrap(),
        NonZeroUsize::new(4).unwrap(),
    );
    assert_eq!(b.max_samples(), 0);
    assert_eq!(b.encoder_capacity_secs(), 0.0);
}
