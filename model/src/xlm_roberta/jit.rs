//! JIT wrappers for [`super::model::XlmRobertaModel`] and its heads.
//! `XlmRobertaJit` returns the `(b, l, D)` last-hidden-state under rebindable
//! batch and sequence-length variables; the head wrappers fuse the backbone and
//! a head into one symbolic `(b, l)` plan (bounds overridden by
//! [`HeadPlans`](crate::encoder_head::HeadPlans) before `prepare`), reading back
//! only its live output: `(b, D)` embeddings, `(b, num_labels)` or
//! `(b, l, num_labels)` logits.

use svod_macros::jit_wrapper;
use svod_tensor::jit::shrink_axis;

use super::classifier::XlmRobertaClassificationModel;
use super::embedder::XlmRobertaEmbeddingModel;
use super::model::XlmRobertaModel;
use super::token_classifier::XlmRobertaTokenClassificationModel;
use crate::encoder_head::head_jit;

jit_wrapper! {
    XlmRobertaJit(XlmRobertaModel) {
        input_ids: Tensor,
        attention_mask: Tensor,

        batch_var b: (1, model.config.max_batch_size),
        vars {
            l: (1, model.config.max_sequence_length()),
        }
        outputs { hidden }

        build(input_ids, attention_mask, l) {
            let ids = shrink_axis(input_ids, 1, &l)?;
            let mask = shrink_axis(attention_mask, 1, &l)?;
            model.forward(&ids, Some(&mask))
        }
    }
}

jit_wrapper! {
    XlmRobertaTokenClassifierJit(XlmRobertaTokenClassificationModel) {
        input_ids: Tensor,
        attention_mask: Tensor,

        batch_var b: (1, 1),
        vars {
            l: (1, 1),
        }
        outputs { logits }

        build(input_ids, attention_mask, l) {
            let ids = shrink_axis(input_ids, 1, &l)?;
            let mask = shrink_axis(attention_mask, 1, &l)?;
            model.forward(&ids, &mask)
        }
    }
}

head_jit!(XlmRobertaTokenClassifierJit, XlmRobertaTokenClassificationModel, logits_to_vec);

jit_wrapper! {
    XlmRobertaEmbedderJit(XlmRobertaEmbeddingModel) {
        input_ids: Tensor,
        attention_mask: Tensor,

        batch_var b: (1, 1),
        vars {
            l: (1, 1),
        }
        outputs { embeddings }

        build(input_ids, attention_mask, l) {
            let ids = shrink_axis(input_ids, 1, &l)?;
            let mask = shrink_axis(attention_mask, 1, &l)?;
            model.forward(&ids, &mask)
        }
    }
}

head_jit!(XlmRobertaEmbedderJit, XlmRobertaEmbeddingModel, embeddings_to_vec);

jit_wrapper! {
    XlmRobertaClassifierJit(XlmRobertaClassificationModel) {
        input_ids: Tensor,
        attention_mask: Tensor,

        batch_var b: (1, 1),
        vars {
            l: (1, 1),
        }
        outputs { logits }

        build(input_ids, attention_mask, l) {
            let ids = shrink_axis(input_ids, 1, &l)?;
            let mask = shrink_axis(attention_mask, 1, &l)?;
            model.forward(&ids, &mask)
        }
    }
}

head_jit!(XlmRobertaClassifierJit, XlmRobertaClassificationModel, logits_to_vec);
