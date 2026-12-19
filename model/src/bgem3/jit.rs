//! JIT wrapper for BGE-M3's ColBERT vectors; its dense vector is
//! [`XlmRobertaEmbedder`](crate::xlm_roberta::XlmRobertaEmbedder)'s.
//! Exposes rebindable `b` (batch) and `l` (sequence length, `>= 2` because
//! ColBERT drops CLS leaving `l - 1 >= 1`).

use svod_macros::jit_wrapper;
use svod_tensor::jit::shrink_axis;

use super::embedder::BgeM3;

jit_wrapper! {
    BgeM3ColbertJit(BgeM3) {
        input_ids: Tensor,
        attention_mask: Tensor,

        batch_var b: (1, model.model.config.max_batch_size),
        vars {
            l: (2, model.model.config.max_sequence_length()),
        }
        outputs { colbert }

        build(input_ids, attention_mask, l) {
            let ids = shrink_axis(input_ids, 1, &l)?;
            let mask = shrink_axis(attention_mask, 1, &l)?;
            model.encode_colbert(&ids, &mask)
        }
    }
}
