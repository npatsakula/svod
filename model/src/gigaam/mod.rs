//! GigaAM ASR: the Zapformer encoder of the v4 checkpoints under two heads,
//! `e2e` (a formatted transcript) and `raw` (a normalised one). A Multilingual
//! checkpoint conditions the encoder on a language.
//!
//! One [`GigaAm`] wraps the encoder and a [`Heads`] pair that carries either two
//! CTC projections or two RNN-T predictor + joint pairs; the kind follows the
//! checkpoint. The `e2e` head is a pipeline's primary transcript and the `raw`
//! head an alternative beside it.
//!
//! Submodules:
//! - `model` — `GigaAm` + `Heads` + the loaders.
//! - `zapformer` — the encoder.
//! - `config` — `GigaAmConfig` JSON parsing.
//! - `language` — language tags, their embedding, the FiLM layers and the late fusion.
//! - `remap` — checkpoint keys to the model's layout.
//! - `jit` — `GigaAmEncoderJit` (the encoder alone, f32 frames).
//! - `ctc` — `CTCHead` + `GigaAmCtcJit` (the encoder and both CTC heads in one plan).
//! - `rnnt` — `RnntHead`, the per-head block decode and its JITs.
//! - `transcribe` — `GigaAmTranscriber`.
//! - `error` — `Error` / `Result`.
//!
//! Every projection of a raw `(weight, bias)` pair goes through `affine`.

use svod_tensor::Tensor;
use svod_tk::ops;

mod config;
pub(crate) mod ctc;
mod error;
mod jit;
mod language;
mod model;
pub(crate) mod remap;
pub(crate) mod rnnt;
pub(crate) mod transcribe;
pub(crate) mod zapformer;

pub(crate) use config::subsampled_len;
pub use config::{
    Activation, FrontendConfig, GigaAmConfig, HeadName, HeadsConfig, LanguageConfig, StackConfig, TransducerConfig,
    VocabSource, ZapformerConfig,
};
pub use ctc::CTCHead;
pub use error::{Error, Result};
pub use jit::{GigaAmEncoderJit, GigaAmEncoderJitBuilder};
pub use language::{Language, LanguageTag};
pub use model::{Checkpoint, EncoderDtype, GigaAm, Heads, LoadOpts, TUNED_TARGET_SECS, Tokenizers};
pub use rnnt::RnntHead;
pub use transcribe::{CtcDecodeStrategy, GigaAmTranscriber, TranscribeError, TranscribeOpts, Word};

/// `x·wᵀ + b` for a `[out, in]` weight: the bias in the GEMM's epilogue.
pub(crate) fn affine(x: &Tensor, weight: &Tensor, bias: &Tensor) -> Result<Tensor> {
    Ok(ops::linear(x, weight, ops::Linear { bias: Some(bias), ..ops::Linear::default() })?)
}
