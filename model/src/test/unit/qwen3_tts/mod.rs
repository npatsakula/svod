//! Golden parity tests for Qwen3-TTS against the fixtures
//! `scripts/generate_qwen3_tts_golden.py` writes under `data/qwen3_tts`
//! (`SVOD_QWEN3_TTS` overrides the directory). The goldens need the
//! reference's Python environment, so the tests are `#[ignore]`d:
//!
//! ```text
//! SVOD_DEVICE=CPU cargo test -p svod-model --release --lib qwen3_tts:: -- --ignored --test-threads=1
//! SVOD_DEVICE=CUDA cargo test -p svod-model --release --lib -- --ignored --test-threads=1 qwen3_tts::generate::bf16 qwen3_tts::decoder::bf16
//! ```

mod decoder;
mod generate;
mod talker;
mod tokenizer;

use std::path::PathBuf;

use svod_tensor::Tensor;

use crate::qwen3_tts::{
    Talker, Utterance,
    prompt::{self, Prompt, ids_row},
};
use crate::state::{self, StateDict};

fn prompt_embeds(talker: &Talker, u: &Utterance) -> Tensor {
    let language = u.language.map(|id| ids_row(&[id]));
    let prompt = Prompt {
        lead_ids: &ids_row(&u.lead),
        body_ids: &ids_row(&u.body),
        speaker: &ids_row(&[u.speaker]),
        language: language.as_ref(),
    };
    prompt::embeds(talker, &prompt).unwrap()
}

fn golden_path(name: &str) -> PathBuf {
    std::env::var_os("SVOD_QWEN3_TTS")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../data/qwen3_tts"))
        .join(name)
}

pub(crate) fn golden(name: &str) -> StateDict {
    let path = golden_path(name);
    state::load_safetensors(&path).unwrap_or_else(|e| panic!("load golden {}: {e}", path.display()))
}

/// The golden's `key`, realized.
pub(crate) fn tensor(sd: &StateDict, key: &str) -> Tensor {
    let t = sd.get(key).unwrap_or_else(|| panic!("golden key {key}")).clone();
    t.realize().unwrap_or_else(|e| panic!("realize golden {key}: {e}"));
    t
}

/// The golden's `key`, realized and read out flat.
pub(crate) fn realized<T: svod_dtype::ext::HasDType + Default + Clone>(sd: &StateDict, key: &str) -> Vec<T> {
    tensor(sd, key).as_vec::<T>().unwrap_or_else(|e| panic!("read golden {key}: {e}"))
}

fn error_maxima((num, den): (f32, f32), (&x, &y): (&f32, &f32)) -> (f32, f32) {
    assert!(x.is_finite() && y.is_finite(), "non-finite comparison: {x} vs {y}");
    (num.max((x - y).abs()), den.max(x.abs().max(y.abs())))
}

fn max_abs(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).fold((0.0, 0.0), error_maxima).0
}

/// `|a - b| / max(|a|, |b|)` over the element-wise maxima: the usual relative
/// error of two tensors of one scale.
pub(crate) fn relative_error(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "compared tensors differ in length");
    let (num, den) = a.iter().zip(b).fold((0.0, 0.0), error_maxima);
    num / den.max(f32::EPSILON)
}

/// Root mean square of `a - b` over the root mean square of `a`.
pub(crate) fn relative_rms(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "compared tensors differ in length");
    assert!(a.iter().chain(b).all(|s| s.is_finite()), "non-finite RMS input");
    let (err, ref_) = a
        .iter()
        .zip(b)
        .fold((0.0f64, 0.0f64), |(e, r), (x, y)| (e + (*x as f64 - *y as f64).powi(2), r + (*x as f64).powi(2)));
    (err / ref_.max(f64::EPSILON)).sqrt() as f32
}
