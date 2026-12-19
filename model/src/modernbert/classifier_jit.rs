//! JIT wrapper for the ModernBERT **classifier**: backbone forward (with the
//! padding mask) + fused classification head (pool → dense → GELU → norm →
//! classifier linear), compiled as ONE symbolic `(b, l)` JIT plan (bounds
//! overridden by [`HeadPlans`](crate::encoder_head::HeadPlans) before
//! `prepare`). `input_ids` `(B, L)` int64 + `attention_mask` `(B, L)` int64 →
//! raw logits `(b, num_labels)` (f32).
//!
//! Mirrors [`super::embedder_jit::ModernBertEmbedderJit`] (which fuses
//! backbone + pool + L2-norm). The mask is numerically load-bearing for the
//! same reason — masked attention keeps pad tokens out of real-token
//! representations. Fusing the head keeps the `(b, l, D)` activations
//! on-device; only the small `(b, num_labels)` logits are read back.

use svod_macros::jit_wrapper;
use svod_tensor::jit::shrink_axis;

use crate::encoder_head::head_jit;

use super::classifier::ModernBertClassificationModel;

jit_wrapper! {
    ModernBertClassifierJit(ModernBertClassificationModel) {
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

head_jit!(ModernBertClassifierJit, ModernBertClassificationModel, logits_to_vec);
