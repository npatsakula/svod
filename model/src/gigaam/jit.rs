//! The encoder alone as one JIT plan: mel → frames `[B, T, d_model]` in f32,
//! whatever dtype the encoder computed in. The frame-major layout is what the
//! RNN-T path's projections read; the CTC path fuses its heads into the plan
//! instead (`GigaAmCtcJit`).

use svod_macros::jit_wrapper;

use super::model::GigaAm;

jit_wrapper! {
    GigaAmEncoderJit(GigaAm) {
        mel: Tensor,
        lengths: Tensor,

        outputs { frames },

        build(mel, lengths) {
            let out: super::Result<_> = Ok(model.encode(mel, lengths)?.try_transpose(1, 2)?);
            out
        }
    }
}

jit_wrapper! {
    GigaAmLangEncoderJit(GigaAm) {
        mel: Tensor,
        lengths: Tensor,
        language: Tensor,

        outputs { frames },

        build(mel, lengths, language) {
            let out: super::Result<_> =
                Ok(model.encode_with_embedding(mel, lengths, Some(language))?.try_transpose(1, 2)?);
            out
        }
    }
}
