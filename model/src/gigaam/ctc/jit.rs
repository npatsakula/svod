//! The encoder and both CTC heads as ONE JIT plan, mel → two `[B, T, V]`
//! log-probability outputs. One plan keeps the encoder's activations on the
//! device; only the small log-probs are read back. (The RNN-T path instead
//! runs the encoder alone and its heads' projections in their own plans.)

use svod_macros::jit_wrapper;

use super::super::Result;
use super::super::error::Error;
use super::super::model::GigaAm;

fn shrink_mel_to_quanta(
    model: &GigaAm,
    mel: &svod_tensor::Tensor,
    t_q: &svod_tensor::BoundVariable,
) -> Result<svod_tensor::Tensor> {
    let quantum = model.time_quantum();
    let mel_cap = mel.dim_const(2)?;
    let t_q_max = usize::try_from(t_q.variable().bounds().1).unwrap_or(0);
    if t_q_max * quantum != mel_cap {
        return Err(Error::DecoderConfig {
            message: format!("mel capacity {mel_cap} != t_q max {t_q_max} * time_quantum {quantum}"),
        });
    }
    Ok(mel.narrow(2, 0usize, t_q.as_sint() * quantum)?)
}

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
