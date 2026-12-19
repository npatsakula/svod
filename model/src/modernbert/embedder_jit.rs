//! JIT wrapper for the ModernBERT **embedder**: backbone forward (with the
//! padding mask) + fused pooling (and L2-normalize, when the checkpoint asks),
//! compiled as ONE symbolic `(b, l)` JIT plan (bounds overridden by
//! [`HeadPlans`](crate::encoder_head::HeadPlans) before `prepare`). `input_ids`
//! `(B, L)` int64 + `attention_mask` `(B, L)` int64 → finished `(b, D)` f32
//! embeddings.
//!
//! Distinct from [`super::jit::ModernBertJit`] (the bare backbone JIT, which
//! returns the `(b, l, D)` last-hidden-state). The mask is numerically
//! load-bearing for embeddings — masked attention is what keeps pad tokens out
//! of real-token representations (see the backbone parity test). Fusing
//! pool+norm in the same plan keeps the `(b, l, D)` activations on-device; only
//! the small `(b, D)` embeddings are read back (same rationale as gigaam's fused
//! encoder+head JIT).

use svod_macros::jit_wrapper;
use svod_tensor::jit::shrink_axis;

use crate::encoder_head::head_jit;

use super::embedder::ModernBertEmbeddingModel;

jit_wrapper! {
    ModernBertEmbedderJit(ModernBertEmbeddingModel) {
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

head_jit!(ModernBertEmbedderJit, ModernBertEmbeddingModel, embeddings_to_vec);
