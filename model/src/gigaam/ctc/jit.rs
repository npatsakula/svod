//! The encoder and both CTC heads as ONE JIT plan, mel → two `[B, T, V]`
//! log-probability outputs. One plan keeps the encoder's activations on the
//! device; only the small log-probs are read back. (The RNN-T path instead
//! runs the encoder alone and its heads' projections in their own plans.)

use svod_macros::jit_wrapper;

use super::super::Result;
use super::super::model::GigaAm;

jit_wrapper! {
    GigaAmCtcJit(GigaAm) {
        mel: Tensor,
        lengths: Tensor,

        outputs { e2e, raw },

        build(mel, lengths) {
            let out: Result<_> = (|| {
                let frames = model.encode(mel, lengths)?.try_transpose(1, 2)?;
                model.heads.forward_ctc(&frames)
            })();
            out
        }
    }
}

jit_wrapper! {
    GigaAmLangCtcJit(GigaAm) {
        mel: Tensor,
        lengths: Tensor,
        language: Tensor,

        outputs { e2e, raw },

        build(mel, lengths, language) {
            let out: Result<_> = (|| {
                let frames = model.encode_with_embedding(mel, lengths, Some(language))?.try_transpose(1, 2)?;
                model.heads.forward_ctc(&frames)
            })();
            out
        }
    }
}
