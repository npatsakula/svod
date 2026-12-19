//! JIT wrapper for the ModernBERT **token classifier**: backbone forward (with
//! the padding mask) + fused token head (the prediction head over the full
//! `(b, l, D)` state — no pooling), compiled as ONE symbolic `(b, l)` JIT plan
//! (bounds overridden by [`HeadPlans`](crate::encoder_head::HeadPlans) before
//! `prepare`). `input_ids` `(B, L)` int64 + `attention_mask` `(B, L)` int64 →
//! per-token logits `(b, l, num_labels)` (f32).
//!
//! Mirrors [`super::classifier_jit::ModernBertClassifierJit`] (which fuses
//! backbone + pool + head). The mask is numerically load-bearing for backbone
//! attention; the head itself never pools. Fusing keeps the `(b, l, D)`
//! activations on-device; only the `(b, l, num_labels)` logits are read back.

use svod_macros::jit_wrapper;
use svod_tensor::jit::shrink_axis;

use crate::encoder_head::head_jit;

use super::token_classifier::ModernBertTokenClassificationModel;

jit_wrapper! {
    ModernBertTokenClassifierJit(ModernBertTokenClassificationModel) {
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

head_jit!(ModernBertTokenClassifierJit, ModernBertTokenClassificationModel, logits_to_vec);
