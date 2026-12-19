//! The encoder alone as one JIT plan: mel → frames `[B, T, d_model]` in f32,
//! whatever dtype the encoder computed in. The frame-major layout is what the
//! RNN-T path's projections read; the CTC path fuses its heads into the plan
//! instead (`GigaAmCtcJit`).

use std::num::NonZeroUsize;

use svod_macros::jit_wrapper;
use svod_tensor::PrepareConfig;
use svod_tensor::jit::InputSpec;

use super::error::Error;
use super::model::GigaAm;

pub(super) fn mel_cap_for_quanta(
    model: &GigaAm,
    max_batch: usize,
    max_t_q: usize,
) -> crate::jit::Result<(NonZeroUsize, NonZeroUsize, usize)> {
    let (Some(max_batch_nz), Some(max_t_q_nz)) = (NonZeroUsize::new(max_batch), NonZeroUsize::new(max_t_q)) else {
        return Err(crate::jit::JitError::Build {
            source: Box::new(Error::EncoderConfig {
                message: format!("max_batch ({max_batch}) and max_t_q ({max_t_q}) must be > 0"),
            }),
        });
    };
    let quantum = model.time_quantum();
    let mel_cap = max_t_q.checked_mul(quantum).ok_or_else(|| crate::jit::JitError::Build {
        source: Box::new(Error::EncoderConfig {
            message: format!("mel capacity overflows usize: max_t_q ({max_t_q}) * time_quantum ({quantum})"),
        }),
    })?;
    Ok((max_batch_nz, max_t_q_nz, mel_cap))
}

pub(super) fn shrink_mel_to_quanta(
    model: &GigaAm,
    mel: &svod_tensor::Tensor,
    t_q: &svod_tensor::BoundVariable,
) -> super::Result<svod_tensor::Tensor> {
    let quantum = model.time_quantum();
    let mel_cap = mel.dim_const(2)?;
    let (_, t_q_max_i64) = t_q.variable().bounds();
    let t_q_max = usize::try_from(t_q_max_i64).map_err(|_| Error::EncoderConfig {
        message: format!("t_q upper bound {t_q_max_i64} cannot be represented as usize"),
    })?;
    if t_q_max.checked_mul(quantum) != Some(mel_cap) {
        return Err(Error::EncoderConfig {
            message: format!("mel capacity {mel_cap} != t_q max {t_q_max} * time_quantum {quantum}"),
        });
    }
    Ok(mel.narrow(2, 0usize, t_q.as_sint() * quantum)?)
}

jit_wrapper! {
    GigaAmEncoderJit(GigaAm) {
        inputs {
            mel: Tensor,
            lengths: Tensor,
        }
        batch_var b: (1, model.config.max_batch_size),
        vars {
            t_q: (1, (model.config.max_mel_frames / model.time_quantum()).max(1)),
        }

        outputs { frames },

        build(mel, lengths, t_q) {
            let out: super::Result<_> = (|| {
                let mel = shrink_mel_to_quanta(model, mel, &t_q)?;
                Ok(model.encode(&mel, lengths)?.try_transpose(1, 2)?)
            })();
            out
        }
    }
}

jit_wrapper! {
    GigaAmLangEncoderJit(GigaAm) {
        inputs {
            mel: Tensor,
            lengths: Tensor,
            #[unbatched] language: Tensor,
        }
        batch_var b: (1, model.config.max_batch_size),
        vars {
            t_q: (1, (model.config.max_mel_frames / model.time_quantum()).max(1)),
        }

        outputs { frames },

        build(mel, lengths, language, t_q) {
            let out: super::Result<_> = (|| {
                let mel = shrink_mel_to_quanta(model, mel, &t_q)?;
                Ok(model.encode_with_embedding(&mel, lengths, Some(language))?.try_transpose(1, 2)?)
            })();
            out
        }
    }
}

impl GigaAmEncoderJit {
    /// Create and prepare the encoder JIT with `mel_cap = max_t_q * model.time_quantum()`,
    /// keeping `b` and `t_q` bounds synchronized with the prepared input shapes.
    pub fn prepare_for_quanta(
        model: GigaAm,
        max_batch: usize,
        max_t_q: usize,
        config: &PrepareConfig,
    ) -> crate::jit::Result<Self> {
        let (max_batch_nz, max_t_q_nz, mel_cap) = mel_cap_for_quanta(&model, max_batch, max_t_q)?;
        let n_mels = model.config.n_mels;
        Self::builder(model).with_b_bound(max_batch_nz).with_t_q_bound(max_t_q_nz).prepare_with_config(
            InputSpec::f32(&[max_batch, n_mels, mel_cap]).device_local(),
            InputSpec::i32(&[max_batch]),
            config,
        )
    }
}

impl GigaAmLangEncoderJit {
    /// Create and prepare the language-conditioned encoder JIT with
    /// `mel_cap = max_t_q * model.time_quantum()`, keeping `b` and `t_q` bounds
    /// synchronized with the prepared input shapes.
    pub fn prepare_for_quanta(
        model: GigaAm,
        max_batch: usize,
        max_t_q: usize,
        lang_dim: usize,
        config: &PrepareConfig,
    ) -> crate::jit::Result<Self> {
        let (max_batch_nz, max_t_q_nz, mel_cap) = mel_cap_for_quanta(&model, max_batch, max_t_q)?;
        let n_mels = model.config.n_mels;
        Self::builder(model).with_b_bound(max_batch_nz).with_t_q_bound(max_t_q_nz).prepare_with_config(
            InputSpec::f32(&[max_batch, n_mels, mel_cap]).device_local(),
            InputSpec::i32(&[max_batch]),
            InputSpec::f32(&[1, lang_dim]),
            config,
        )
    }
}
