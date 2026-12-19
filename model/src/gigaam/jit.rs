//! The encoder alone as one JIT plan: mel → frames `[B, T, d_model]` in f32,
//! whatever dtype the encoder computed in. The frame-major layout is what the
//! RNN-T path's projections read; the CTC path fuses its heads into the plan
//! instead (`GigaAmCtcJit`).

use svod_macros::jit_wrapper;

use super::error::Error;
use super::model::GigaAm;

fn shrink_mel_to_quanta(
    model: &GigaAm,
    mel: &svod_tensor::Tensor,
    t_q: &svod_tensor::BoundVariable,
) -> super::Result<svod_tensor::Tensor> {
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
