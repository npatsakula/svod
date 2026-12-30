use svod_dtype::DType;
use svod_tensor::Tensor;
use svod_tensor::nn::Module;

use crate::qwen3::{Qwen3Config, Qwen3Reranker};

fn tiny_cfg() -> Qwen3Config {
    Qwen3Config {
        vocab_size: 100,
        hidden_size: 64,
        num_hidden_layers: 2,
        num_attention_heads: 4,
        num_key_value_heads: 2,
        head_dim: 32,
        intermediate_size: 128,
        max_position_embeddings: 64,
        rms_norm_eps: 1e-5,
        rope_theta: 10000.0,
        attention_bias: false,
        tie_word_embeddings: true,
        pad_token_id: 0,
        dtype: DType::Float32,
    }
}

#[test]
fn forward_output_shape() {
    let mut reranker = Qwen3Reranker::empty(tiny_cfg()).unwrap();
    reranker.yes_loc = 5; // within tiny vocab_size=100
    let ids = Tensor::from_slice([0i32, 1, 2, 3, 4, 5, 6, 7]).try_reshape([1isize, 8]).unwrap();
    let lengths = Tensor::from_slice([8i32]);

    let out = reranker.forward(&ids, &lengths).unwrap();
    out.realize().unwrap();
    let s = out.dims().unwrap();
    // (B,) scalar score per row (after sigmoid)
    assert_eq!(s.len(), 1);
    assert_eq!(s[0], 1);

    let v = out.as_vec::<f32>().unwrap();
    assert!(v.iter().all(|x| x.is_finite()));
    // sigmoid output must be in (0, 1)
    assert!(v[0] > 0.0 && v[0] < 1.0);
}

#[test]
fn lm_head_tied_to_embeddings() {
    let reranker = Qwen3Reranker::empty(tiny_cfg()).unwrap();
    // The lm_head_weight should have the same shape as embed_tokens.weight
    let lm_shape = reranker.lm_head_weight.dims().unwrap();
    assert_eq!(lm_shape[0], 100); // vocab_size
    assert_eq!(lm_shape[1], 64); // hidden_size
}

/// The reranker nests the backbone under `model.` — the published
/// `Qwen3ForCausalLM` layout — and stores no LM head of its own (it is tied to
/// `embed_tokens.weight` and resolved on load).
#[test]
fn state_dict_nests_backbone_under_model_prefix() {
    let reranker = Qwen3Reranker::empty(tiny_cfg()).unwrap();
    let sd = reranker.state_dict("");
    assert!(sd.contains_key("model.embed_tokens.weight"));
    assert!(sd.contains_key("model.layers.0.self_attn.q_proj.weight"));
    assert!(sd.contains_key("model.norm.weight"));
    assert!(!sd.contains_key("lm_head.weight"), "the LM head is tied, never stored");

    // The tie is resolved on load: a fresh reranker picks the embedding table up.
    let mut reloaded = Qwen3Reranker::empty(tiny_cfg()).unwrap();
    reloaded.load_state_dict(&sd, "").unwrap();
    let want = sd["model.embed_tokens.weight"].clone();
    want.realize().unwrap();
    reloaded.lm_head_weight.realize().unwrap();
    assert_eq!(reloaded.lm_head_weight.as_vec::<f32>().unwrap(), want.as_vec::<f32>().unwrap());

    // A non-empty prefix nests every key under it, with no leading dot.
    let mut got: Vec<String> = reranker.state_dict("m").keys().cloned().collect();
    let mut want: Vec<String> = sd.keys().map(|k| format!("m.{k}")).collect();
    got.sort();
    want.sort();
    assert_eq!(got, want);
}

#[test]
fn reranker_jit_rebinds_batch_and_length() {
    use crate::jit::InputSpec;
    use crate::qwen3::Qwen3RerankerJit;
    use svod_tensor::PrepareConfig;

    let cfg = tiny_cfg();
    let mut reranker = Qwen3Reranker::empty(cfg.clone()).unwrap();
    reranker.yes_loc = 5;

    let (b_cap, l_cap) = (4usize, 16usize);
    let mut jit = Qwen3RerankerJit::builder(reranker.clone())
        .with_b_bound(std::num::NonZeroUsize::new(b_cap).unwrap())
        .with_l_bound(std::num::NonZeroUsize::new(l_cap).unwrap())
        .prepare_with_config(InputSpec::i32(&[b_cap, l_cap]), InputSpec::i32(&[b_cap]), &PrepareConfig::default())
        .expect("prepare");

    let ids_cap: Vec<i32> = (0..b_cap * l_cap).map(|i| ((i * 7 + 3) % cfg.vocab_size) as i32).collect();
    for (b_live, l_live) in [(4usize, 16usize), (2, 10), (1, 5), (3, 7)] {
        let lens_live: Vec<i32> = (0..b_live).map(|r| ((r * 3 + 2) % l_live + 1) as i32).collect();
        let mut lens_cap = vec![1i32; b_cap];
        lens_cap[..b_live].copy_from_slice(&lens_live);

        jit.input_ids_host_write::<i32>().unwrap().copy_from(&ids_cap).unwrap();
        jit.lengths_host_write::<i32>().unwrap().copy_from(&lens_cap).unwrap();
        jit.execute_bound(b_live as i64, l_live as i64).expect("execute_bound");

        let got = jit.scores_to_vec::<f32>().unwrap();
        assert_eq!(got.len(), b_live);

        let mut ids_live = Vec::with_capacity(b_live * l_live);
        for r in 0..b_live {
            ids_live.extend_from_slice(&ids_cap[r * l_cap..r * l_cap + l_live]);
        }
        let ids_t = Tensor::from_slice(ids_live).try_reshape([b_live as isize, l_live as isize]).unwrap();
        let lens_t = Tensor::from_slice(lens_live);
        let want_t = reranker.forward(&ids_t, &lens_t).unwrap().contiguous();
        want_t.realize().unwrap();
        let want = want_t.as_vec::<f32>().unwrap();

        let max_diff = got.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_diff < 1e-4, "({b_live}, {l_live}) max_diff {max_diff}");
    }
}
