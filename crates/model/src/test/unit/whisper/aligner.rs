//! Alignment lane construction and DTW word-timing tests.

use std::num::NonZeroUsize;

use svod_dtype::DType;
use svod_tensor::{PrepareConfig, Tensor};

use crate::jit::InputSpec;
use crate::whisper::aligner::{WhisperAligner, lane_text_tokens};
use crate::whisper::dtw;
use crate::whisper::{ModelDimensions, Whisper, WhisperAlignmentJit, WhisperAlignmentModel, WhisperSize};

#[test]
fn probabilities_follow_their_tokens_through_timestamp_filtering() {
    // 50364 is a timestamp token: dropping it must drop its probability too.
    let (tokens, probabilities) = lane_text_tokens(&[10, 11, 50364, 12], &[0.9, 0.8, 0.7, 0.6], 50256, 8).unwrap();
    assert_eq!(tokens, [10, 11, 12]);
    assert_eq!(probabilities, [0.9, 0.8, 0.6]);

    let timings = dtw::path_to_word_timings(
        &[0, 1, 2],
        &[0, 1, 2],
        &[0, 2, 3],
        &["ab".to_string(), "c".to_string()],
        &[vec![10, 11], vec![12]],
        &probabilities,
        50.0,
    );
    assert_eq!(timings.len(), 2);
    assert!((timings[0].probability - 0.85).abs() < 1e-6);
    assert!((timings[1].probability - 0.6).abs() < 1e-6);
}

#[test]
fn a_lane_longer_than_the_prepared_context_is_an_error() {
    assert!(lane_text_tokens(&[10, 11, 12], &[0.9, 0.8, 0.7], 50256, 2).is_err());
    // Timestamp tokens do not consume the text context.
    assert!(lane_text_tokens(&[10, 50364, 11], &[0.9, 0.8, 0.7], 50256, 2).is_ok());
}

#[test]
fn missing_decoder_probabilities_become_zero() {
    let (tokens, probabilities) = lane_text_tokens(&[10, 11], &[0.9], 50256, 8).unwrap();
    assert_eq!(tokens, [10, 11]);
    assert_eq!(probabilities, [0.9, 0.0]);
}

#[test]
fn a_size_preset_that_does_not_match_the_model_is_rejected() {
    let model = Whisper::empty(ModelDimensions::for_size(WhisperSize::Tiny));
    assert!(WhisperAligner::new(model, WhisperSize::Base, 1, 16).is_err());
}

#[test]
fn alignment_jit_rebinds_batch_and_sequence_length_matching_eager() {
    let dims = ModelDimensions {
        n_mels: 4,
        n_audio_ctx: 5,
        n_audio_state: 8,
        n_audio_head: 2,
        n_audio_layer: 1,
        n_vocab: 16,
        n_text_ctx: 16,
        n_text_state: 8,
        n_text_head: 2,
        n_text_layer: 2,
        dtype: DType::Float32,
    };
    let (b_cap, l_cap) = (2usize, dims.n_text_ctx);
    let layer_heads = dims.n_text_layer * dims.n_text_head;
    let d_head = dims.n_text_state / dims.n_text_head;
    let heads = vec![(0, 1), (1, 0)];

    let model = Whisper::empty(dims.clone());
    let cross_spec = InputSpec::new(&[b_cap, dims.n_audio_ctx, layer_heads, d_head], dims.cache_dtype());
    let mut jit = WhisperAlignmentJit::builder(WhisperAlignmentModel::new(model.clone(), heads.clone()))
        .with_b_bound(NonZeroUsize::new(b_cap).unwrap())
        .with_l_bound(NonZeroUsize::new(l_cap).unwrap())
        .prepare_with_config(cross_spec.clone(), cross_spec, InputSpec::i32(&[b_cap, l_cap]), &PrepareConfig::default())
        .unwrap();

    let kv_elems = b_cap * dims.n_audio_ctx * layer_heads * d_head;
    let cross_k_data: Vec<f32> = (0..kv_elems).map(|i| ((i as f32) - 13.0) * 0.017).collect();
    let cross_v_data: Vec<f32> = (0..kv_elems).map(|i| ((i as f32) - 29.0) * 0.011).collect();
    let tokens_cap: Vec<i32> = (0..b_cap * l_cap).map(|i| (i % dims.n_vocab) as i32).collect();

    jit.cross_k_host_write::<f32>().unwrap().copy_from(&cross_k_data).unwrap();
    jit.cross_v_host_write::<f32>().unwrap().copy_from(&cross_v_data).unwrap();

    for (b_live, l_live) in [(1usize, 5usize), (2, 11), (2, 16)] {
        jit.tokens_host_write::<i32>().unwrap().copy_from(&tokens_cap).unwrap();
        jit.execute_bound(b_live as i64, l_live as i64).unwrap();
        let actual = jit.qk_to_vec::<f32>().unwrap();
        assert_eq!(actual.len(), b_live * heads.len() * l_live * dims.n_audio_ctx);

        let ck = Tensor::from_slice(&cross_k_data[..b_live * dims.n_audio_ctx * layer_heads * d_head])
            .try_reshape([b_live, dims.n_audio_ctx, layer_heads, d_head])
            .unwrap();
        let cv = Tensor::from_slice(&cross_v_data[..b_live * dims.n_audio_ctx * layer_heads * d_head])
            .try_reshape([b_live, dims.n_audio_ctx, layer_heads, d_head])
            .unwrap();
        let mut toks_live = Vec::with_capacity(b_live * l_live);
        for row in 0..b_live {
            toks_live.extend_from_slice(&tokens_cap[row * l_cap..row * l_cap + l_live]);
        }
        let toks = Tensor::from_slice(toks_live).try_reshape([b_live, l_live]).unwrap();

        let expected = model.decoder.forward_alignment(&toks, &ck, &cv, &heads).unwrap();
        expected.realize().unwrap();
        let expected = expected.as_vec::<f32>().unwrap();
        assert_eq!(actual.len(), expected.len());
        let max_delta = actual.iter().zip(&expected).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_delta < 1e-5, "(b={b_live}, l={l_live}) drifted by {max_delta}");
    }
}
