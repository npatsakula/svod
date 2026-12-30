//! JIT wrappers for the Qwen3 heads. Each wrapper binds batch (`b`) and
//! sequence length (`l`) — plus pooled slots (`s`) for embeddings — so one
//! compiled plan serves every live shape up to the prepared capacity.

use svod_macros::jit_wrapper;
use svod_tensor::jit::shrink_axis;

use super::embedder::Qwen3Embedding;
use super::reranker::Qwen3Reranker;

jit_wrapper! {
    Qwen3EmbeddingJit(Qwen3Embedding) {
        input_ids: Tensor,
        positions: Tensor,
        seg_start: Tensor,
        pool_idx: Tensor,
        batch_var b: (1, 1),
        vars {
            l: (1, model.model.config.max_position_embeddings),
            s: (1, model.model.config.max_position_embeddings),
        },

        outputs { embeddings }

        build(input_ids, positions, seg_start, pool_idx, l, s) {
            let input_ids = shrink_axis(input_ids, 1, &l)?;
            let positions = shrink_axis(positions, 1, &l)?;
            let seg_start = shrink_axis(seg_start, 1, &l)?;
            let pool_idx = shrink_axis(pool_idx, 1, &s)?;
            model.encode_packed(
                &input_ids,
                &super::model::Packing { positions: &positions, seg_start: &seg_start },
                &pool_idx,
            )
        }
    }
}

jit_wrapper! {
    Qwen3RerankerJit(Qwen3Reranker) {
        input_ids: Tensor,
        lengths: Tensor,
        batch_var b: (1, 1),
        vars {
            l: (1, model.model.config.max_position_embeddings),
        },

        outputs { scores }

        build(input_ids, lengths, l) {
            let input_ids = shrink_axis(input_ids, 1, &l)?;
            model.forward(&input_ids, lengths)
        }
    }
}
