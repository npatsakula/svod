//! JIT wrappers for [`ModernBert`] and [`ModernBertForMaskedLm`]. Both bake the
//! `input_ids` / `attention_mask` capacity shapes into the plan and expose `b`
//! and `l` as rebindable batch and sequence-length variables. `ModernBertJit`
//! returns the `(b, l, D)` last-hidden-state; `ModernBertMlmJit` fuses the
//! backbone + MLM head into one plan (like `GigaAmCtcJit`), keeping activations
//! on-device and reading back only the `(b, l, V)` logits.

use svod_macros::jit_wrapper;
use svod_tensor::jit::shrink_axis;

use super::head::ModernBertForMaskedLm;
use super::model::ModernBert;

jit_wrapper! {
    ModernBertJit(ModernBert) {
        input_ids: Tensor,
        attention_mask: Tensor,

        batch_var b: (1, model.config.max_batch_size),
        vars {
            l: (1, model.config.max_position_embeddings),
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
    ModernBertMlmJit(ModernBertForMaskedLm) {
        input_ids: Tensor,
        attention_mask: Tensor,

        batch_var b: (1, model.bert.config.max_batch_size),
        vars {
            l: (1, model.bert.config.max_position_embeddings),
        }
        outputs { logits }

        build(input_ids, attention_mask, l) {
            let ids = shrink_axis(input_ids, 1, &l)?;
            let mask = shrink_axis(attention_mask, 1, &l)?;
            model.forward(&ids, Some(&mask))
        }
    }
}
