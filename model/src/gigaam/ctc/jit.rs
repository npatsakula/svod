//! The encoder and both CTC heads as ONE JIT plan, mel → two `[B, T, V]`
//! log-probability outputs. One plan keeps the encoder's activations on the
//! device; only the small log-probs are read back. (The RNN-T path instead
//! runs the encoder alone and its heads' projections in their own plans.)

use svod_macros::jit_wrapper;
use svod_tensor::PrepareConfig;
use svod_tensor::jit::InputSpec;

use super::super::Result;
use super::super::jit::{mel_cap_for_quanta, shrink_mel_to_quanta};
use super::super::model::GigaAm;

jit_wrapper! {
    GigaAmCtcJit(GigaAm) {
        inputs {
            mel: Tensor,
            lengths: Tensor,
        }
        batch_var b: (1, model.config.max_batch_size),
        vars {
            t_q: (1, (model.config.max_mel_frames / model.time_quantum()).max(1)),
        }

        outputs { e2e, raw },

        build(mel, lengths, t_q) {
            let out: Result<_> = (|| {
                let mel = shrink_mel_to_quanta(model, mel, &t_q)?;
                let frames = model.encode(&mel, lengths)?.try_transpose(1, 2)?;
                model.heads.forward_ctc(&frames)
            })();
            out
        }
    }
}

jit_wrapper! {
    GigaAmLangCtcJit(GigaAm) {
        inputs {
            mel: Tensor,
            lengths: Tensor,
            #[unbatched] language: Tensor,
        }
        batch_var b: (1, model.config.max_batch_size),
        vars {
            t_q: (1, (model.config.max_mel_frames / model.time_quantum()).max(1)),
        }

        outputs { e2e, raw },

        build(mel, lengths, language, t_q) {
            let out: Result<_> = (|| {
                let mel = shrink_mel_to_quanta(model, mel, &t_q)?;
                let frames = model.encode_with_embedding(&mel, lengths, Some(language))?.try_transpose(1, 2)?;
                model.heads.forward_ctc(&frames)
            })();
            out
        }
    }
}

impl GigaAmCtcJit {
    /// Create and prepare the CTC JIT with `mel_cap = max_t_q * model.time_quantum()`,
    /// keeping `b` and `t_q` bounds synchronized with the prepared input shapes.
    pub fn prepare_for_quanta(
        model: GigaAm,
        max_batch: usize,
        max_t_q: usize,
        config: &PrepareConfig,
    ) -> crate::jit::Result<Self> {
        let mel_cap = mel_cap_for_quanta(&model, max_batch, max_t_q)?;
        let n_mels = model.config.n_mels;
        let mut jit = Self::new(model).with_b_bound(max_batch).with_t_q_bound(max_t_q);
        jit.prepare_with_config(
            InputSpec::f32(&[max_batch, n_mels, mel_cap]).device_local(),
            InputSpec::i32(&[max_batch]),
            config,
        )?;
        Ok(jit)
    }
}

impl GigaAmLangCtcJit {
    /// Create and prepare the language-conditioned CTC JIT with
    /// `mel_cap = max_t_q * model.time_quantum()`, keeping `b` and `t_q` bounds
    /// synchronized with the prepared input shapes.
    pub fn prepare_for_quanta(
        model: GigaAm,
        max_batch: usize,
        max_t_q: usize,
        lang_dim: usize,
        config: &PrepareConfig,
    ) -> crate::jit::Result<Self> {
        let mel_cap = mel_cap_for_quanta(&model, max_batch, max_t_q)?;
        let n_mels = model.config.n_mels;
        let mut jit = Self::new(model).with_b_bound(max_batch).with_t_q_bound(max_t_q);
        jit.prepare_with_config(
            InputSpec::f32(&[max_batch, n_mels, mel_cap]).device_local(),
            InputSpec::i32(&[max_batch]),
            InputSpec::f32(&[1, lang_dim]),
            config,
        )?;
        Ok(jit)
    }
}
