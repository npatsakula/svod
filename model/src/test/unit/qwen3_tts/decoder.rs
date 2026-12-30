//! The decoder's tests: its building blocks against hand-computed values, the
//! chunk arithmetic, the causality fixed-size plans can rely on, and — against
//! the goldens, `#[ignore]`d since they need the HF cache — the reference
//! parity:
//!
//! ```text
//! SVOD_QWEN3_TTS=$PWD/data/qwen3_tts cargo test -p svod-model --lib qwen3_tts::decoder -- --ignored
//! ```

use std::collections::BTreeSet;

use proptest::prelude::*;
use svod_dtype::DType;
use svod_tensor::Tensor;
use svod_tensor::nn::Module;
use test_case::test_case;

use super::{golden, realized, relative_error, relative_rms, tensor};
use crate::qwen3_tts::{
    CHUNK_SIZE, CausalConvNet, CausalTransConvNet, Decoder, DecoderConfig, HUB_REPO, LEFT_CONTEXT, SnakeBeta,
    SpeechDecoder, chunks, sum_codebooks,
};
use crate::state::{self, StateDict};

/// The parity bound: both sides run f32, so the error is rounding alone.
const MAX_ABS_ERROR: f32 = 1e-4;

/// The published decoder's samples per codec frame.
const UPSAMPLE: usize = 1920;

/// The decoder at PyTorch's initial weights, small enough to run many times.
fn tiny_config() -> DecoderConfig {
    DecoderConfig {
        latent_dim: 8,
        codebook_dim: 8,
        codebook_size: 7,
        decoder_dim: 16,
        hidden_size: 8,
        intermediate_size: 12,
        head_dim: 4,
        num_attention_heads: 2,
        num_key_value_heads: 2,
        num_hidden_layers: 1,
        num_quantizers: 2,
        num_semantic_quantizers: 1,
        rms_norm_eps: 1e-5,
        rope_theta: 10000.0,
        sliding_window: 3,
        upsample_rates: vec![2, 2],
        upsampling_ratios: vec![2],
    }
}

/// `tiny_config`'s samples per codec frame.
const TINY_UPSAMPLE: usize = 8;

/// A chunk of codes as `(start, context, end)`.
type Span = (usize, usize, usize);

/// `values` in `shape`.
fn t(values: &[f32], shape: &[usize]) -> Tensor {
    Tensor::from_slice(values).try_reshape(shape.iter().map(|&d| d as isize)).expect("the shape fits")
}

/// The tensor read out flat.
fn samples(t: &Tensor) -> Vec<f32> {
    t.to_vec::<f32>().expect("readout")
}

/// `codes` — per codebook, `frames` codes — as the `[1, codebooks, frames]` the decoder takes.
fn frames_of(codes: &[i64], frames: usize) -> Tensor {
    let codebooks = codes.len() / frames;
    Tensor::from_slice(codes).try_reshape([1, codebooks as isize, frames as isize]).expect("the codes")
}

// ------------------------------------------------------------------------- //
// Building blocks
// ------------------------------------------------------------------------- //

/// `(B, in, out, k, s)`, the input `[B, in, T]`, the weight `[in, out, k]`, the
/// bias `[out]`, and the expected `[B, out, T·s]`: hand-computed from
/// `out[b, o, n] = Σ x[b, c, (n − j) / s]·w[c, o, j]` over the taps `j` with
/// `n − j` a non-negative multiple of `s`, the last `k − s` samples dropped.
#[test_case(
    (1, 1, 1, 3, 2),
    &[1.0f32, 2.0, 3.0],
    &[1.0, 2.0, 3.0],
    &[0.5],
    &[1.5, 2.5, 5.5, 4.5, 9.5, 6.5];
    "k3 s2: seven samples, the last cropped, the bias added"
)]
#[test_case(
    (1, 2, 1, 3, 2),
    &[1.0f32, 2.0, 3.0, 4.0],
    &[1.0, 0.0, 1.0, 0.0, 1.0, -1.0],
    &[0.0],
    &[1.0, 3.0, 0.0, 4.0];
    "two inputs into one output"
)]
#[test_case(
    (1, 1, 2, 3, 2),
    &[1.0f32, 2.0, 3.0],
    &[1.0, 2.0, 3.0, 0.0, 1.0, 0.0],
    &[10.0, 20.0],
    &[11.0, 12.0, 15.0, 14.0, 19.0, 16.0, 20.0, 21.0, 20.0, 22.0, 20.0, 23.0];
    "two outputs side by side"
)]
#[test_case(
    (1, 1, 1, 2, 2),
    &[1.0f32, 2.0, 3.0],
    &[1.0, 2.0],
    &[0.0],
    &[1.0, 2.0, 2.0, 4.0, 3.0, 6.0];
    "k == s: nothing cropped"
)]
#[test_case(
    (1, 1, 1, 5, 2),
    &[1.0f32, 2.0, 3.0],
    &[1.0, 2.0, 3.0, 4.0, 5.0],
    &[0.0],
    &[1.0, 2.0, 5.0, 8.0, 14.0, 14.0];
    "k5 s2: odd residues lack a third tap, which the load zero-pads"
)]
#[test_case(
    (2, 1, 1, 3, 2),
    &[1.0f32, 2.0, 3.0, 10.0, 20.0, 30.0],
    &[1.0, 2.0, 3.0],
    &[0.5],
    &[1.5, 2.5, 5.5, 4.5, 9.5, 6.5, 10.5, 20.5, 50.5, 40.5, 90.5, 60.5];
    "two batch rows"
)]
fn transposed_convolution_keeps_the_first_t_times_stride_samples(
    (batch, in_channels, out_channels, kernel, stride): (usize, usize, usize, usize, usize),
    input: &[f32],
    weight: &[f32],
    bias: &[f32],
    expected: &[f32],
) {
    // The weights go in as the checkpoint holds them: the block reorients them at load.
    let mut conv = CausalTransConvNet::new(in_channels, out_channels, kernel, stride, DType::Float32);
    let checkpoint = StateDict::from([
        ("block.conv.weight".to_string(), t(weight, &[in_channels, out_channels, kernel])),
        ("block.conv.bias".to_string(), t(bias, &[out_channels])),
    ]);
    conv.load_state_dict(&checkpoint, "block").expect("load");
    let frames = input.len() / (batch * in_channels);
    let out = conv.forward(&t(input, &[batch, in_channels, frames])).expect("the transposed convolution");
    assert_eq!(out.dims().expect("concrete"), vec![batch, out_channels, frames * stride]);
    assert_eq!(samples(&out), expected);
}

#[test]
fn causal_convolution_pads_on_the_left_only() {
    // One input channel, two output ones, k = 3: taps x[t − 2] and x[t].
    let mut conv = CausalConvNet::new(1, 2, 3, 1, 1, DType::Float32);
    conv.conv.weight = t(&[1.0, 0.0, 0.0, 0.0, 0.0, 1.0], &[2, 1, 3]);
    conv.conv.bias = None;
    let out = conv.forward(&t(&[1.0, 2.0, 3.0, 4.0], &[1, 1, 4])).expect("the convolution");
    assert_eq!(out.dims().expect("concrete"), vec![1, 2, 4]);
    assert_eq!(samples(&out), vec![0.0, 0.0, 1.0, 2.0, 1.0, 2.0, 3.0, 4.0]);
}

#[test]
fn depthwise_dilated_causal_convolution_reads_every_dilation_th_input() {
    // Two channels, k = 3, dilation 2: output t reads x[t − 4], x[t − 2] and
    // x[t] of its own channel.
    let mut conv = CausalConvNet::new(2, 2, 3, 2, 2, DType::Float32);
    conv.conv.weight = t(&[1.0, 10.0, 100.0, 2.0, 20.0, 200.0], &[2, 1, 3]);
    conv.conv.bias = Some(t(&[0.1, 0.2], &[2]));
    let out = conv.forward(&t(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[1, 2, 3])).expect("the convolution");
    assert_eq!(out.dims().expect("concrete"), vec![1, 2, 3]);
    let expected = [100.1, 200.1, 310.1, 800.2, 1000.2, 1280.2];
    for (got, expected) in samples(&out).iter().zip(expected) {
        assert!((got - expected).abs() < 1e-3, "{got} vs {expected}");
    }
}

#[test]
fn pointwise_causal_convolution_mixes_channels_per_sample() {
    let mut conv = CausalConvNet::new(2, 2, 1, 1, 1, DType::Float32);
    conv.conv.weight = t(&[1.0, 2.0, -1.0, 1.0], &[2, 2, 1]);
    conv.conv.bias = Some(t(&[1.0, -1.0], &[2]));
    let out = conv.forward(&t(&[1.0, 2.0, 3.0, 4.0], &[1, 2, 2])).expect("the convolution");
    assert_eq!(out.dims().expect("concrete"), vec![1, 2, 2]);
    assert_eq!(samples(&out), vec![8.0, 11.0, 1.0, 1.0]);
}

#[test]
fn snake_beta_is_x_plus_a_scaled_sine_squared() {
    // Channel 0: e^α = 1, e^β = 3; channel 1: e^α = 2, e^β = 1.
    let snake = SnakeBeta { alpha: t(&[0.0, 2.0f32.ln()], &[2]), beta: t(&[3.0f32.ln(), 0.0], &[2]) };
    let out = snake.forward(&t(&[0.5, -1.25, 0.0, 0.5, -1.25, 0.0], &[1, 2, 3])).expect("SnakeBeta");
    // x + sin(x·e^α)² / (e^β + 1e-9), in f64.
    let expected = [0.576_616_282, -0.949_809_372, 0.0, 1.208_073_378, -0.891_831_160, 0.0];
    for (got, expected) in samples(&out).iter().zip(expected) {
        assert!((got - expected as f32).abs() < 1e-6, "{got} vs {expected}");
    }
}

#[test]
fn snake_beta_lifts_its_input_by_at_most_its_amplitude() {
    // sin² ∈ [0, 1]: x ≤ SnakeBeta(x) ≤ x + 1 / e^β, whatever α.
    let alpha = [0.3f32, -0.7, 2.1];
    let amplitude = [-1.5f32, 0.2, 3.3].map(|beta| 1.0 / (beta.exp() + 1e-9));
    let channel = |c: f32| t(&(-40..=40).map(|i| i as f32 * 0.37 + c).collect::<Vec<_>>(), &[1, 1, 81]);
    let x = Tensor::cat(&[&channel(0.0), &channel(1.0), &channel(2.0)], 1).expect("the channels");
    let snake = SnakeBeta { alpha: t(&alpha, &[3]), beta: t(&[-1.5, 0.2, 3.3], &[3]) };
    let out = snake.forward(&x).expect("SnakeBeta");
    for (idx, (x, got)) in samples(&x).iter().zip(samples(&out)).enumerate() {
        let (x, amplitude) = (*x, amplitude[idx / 81]);
        assert!(got >= x && got <= x + amplitude, "SnakeBeta({x}) = {got}, amplitude {amplitude}");
    }
}

// ------------------------------------------------------------------------- //
// Chunking
// ------------------------------------------------------------------------- //

#[test]
fn chunks_take_the_reference_s_left_context() {
    let cases: &[(usize, &[Span])] = &[
        (1, &[(0, 0, 1)]),
        (25, &[(0, 0, 25)]),
        (300, &[(0, 0, 300)]),
        (301, &[(0, 0, 300), (300, 25, 301)]),
        (325, &[(0, 0, 300), (300, 25, 325)]),
        (600, &[(0, 0, 300), (300, 25, 600)]),
        (700, &[(0, 0, 300), (300, 25, 600), (600, 25, 700)]),
    ];
    for &(frames, expected) in cases {
        let got: Vec<_> = chunks(frames).map(|c| (c.start, c.context, c.end)).collect();
        assert_eq!(got, expected, "{frames} frames");
    }
}

#[test]
fn chunks_keep_disjoint_frames_covering_the_codes() {
    for frames in [1, 29, 300, 301, 649, 1000, 2048] {
        let mut next = 0;
        let mut count = 0;
        for chunk in chunks(frames) {
            let (start, context, end) = (chunk.start, chunk.context, chunk.end);
            assert_eq!(start, next, "{frames} frames: chunk {count} follows the one before");
            assert!(
                context <= LEFT_CONTEXT && context <= start,
                "{frames} frames: chunk {count}'s context {context} at {start}"
            );
            assert!(
                start < end && end <= frames && end - start <= CHUNK_SIZE,
                "{frames} frames: chunk {count} spans {start}..{end}"
            );
            next = end;
            count += 1;
        }
        assert_eq!(next, frames, "{frames} frames: the chunks cover them all");
        assert_eq!(count, frames.div_ceil(CHUNK_SIZE), "{frames} frames: one chunk per {CHUNK_SIZE} frames");
    }
}

// ------------------------------------------------------------------------- //
// The decoder at random weights
// ------------------------------------------------------------------------- //

proptest! {
    // Each case decodes five shapes of a fresh random decoder: 64 cases, about half a minute unoptimized.
    #![proptest_config(ProptestConfig::with_cases(64))]

    /// The property fixed-size, right-padded plans rely on: the waveform of
    /// `t` frames is the first `t·upsample` samples of the waveform of more.
    #[test]
    fn a_prefix_of_the_codes_decodes_to_the_prefix_of_the_waveform(
        frames in prop_oneof![Just(12usize), Just(20), Just(33)],
        values in prop::collection::vec(0i64..7, 2 * 33),
    ) {
        let decoder = SpeechDecoder::empty(&tiny_config(), DType::Float32).expect("the decoder");
        let all = frames_of(&values, 33);
        let full = decoder.forward(&all.narrow(2, 0, frames).expect("the frames")).expect("the waveform");
        prop_assert_eq!(full.dims().expect("concrete"), vec![1, 1, frames * TINY_UPSAMPLE]);
        let full = samples(&full);
        for prefix in [1, frames / 2, frames - 1, frames] {
            let head = decoder.forward(&all.narrow(2, 0, prefix).expect("the prefix")).expect("the prefix's waveform");
            prop_assert_eq!(head.dims().expect("concrete"), vec![1, 1, prefix * TINY_UPSAMPLE]);
            let error = relative_error(&samples(&head), &full[..prefix * TINY_UPSAMPLE]);
            prop_assert!(error <= 1e-5, "{prefix} of {frames} frames: relative error {error}");
        }
    }
}

#[test]
fn codes_of_any_integer_dtype_decode_alike_in_every_batch_row() {
    let decoder = SpeechDecoder::empty(&tiny_config(), DType::Float32).expect("the decoder");
    let row: Vec<i64> = (0..14).map(|i| (i * 5 + 3) % 7).collect();
    // The second row is the first one's codes backwards.
    let both = Tensor::from_slice(row.iter().rev().chain(row.iter()).copied().collect::<Vec<_>>())
        .try_reshape([2, 2, 7])
        .expect("the codes");
    let wav = decoder.forward(&both).expect("the waveform");
    assert_eq!(wav.dims().expect("concrete"), vec![2, 1, 7 * TINY_UPSAMPLE]);
    let wav = samples(&wav);
    // A row decodes alone as it does beside another: here the first one.
    let alone = samples(&decoder.forward(&both.narrow(0, 0, 1).expect("a row")).expect("the waveform"));
    assert!(relative_error(&wav[..7 * TINY_UPSAMPLE], &alone) <= 1e-6);
    // The codes' integer width does not matter.
    for dtype in [DType::Int32, DType::Int16, DType::UInt8] {
        let typed = both.cast(dtype.clone()).contiguous();
        assert_eq!(typed.dtype(), dtype);
        assert_eq!(samples(&decoder.forward(&typed).expect("the waveform")), wav, "{dtype:?} codes");
    }
}

#[test]
fn decoder_replays_with_a_smaller_batch() {
    use svod_tensor::Variable;
    use svod_tensor::jit::{OutputShape, shrink_batch, to_vec_layout};

    let decoder = SpeechDecoder::empty(&tiny_config(), DType::Float32).unwrap();
    let codes = Tensor::from_slice((0..20i64).map(|i| i % 7).collect::<Vec<_>>()).try_reshape([2, 2, 5]).unwrap();
    let reference = samples(&decoder.forward(&codes).unwrap());
    let batch = Variable::new("batch", 1, 2).bind(2).unwrap();
    let wav = decoder.forward(&shrink_batch(&codes, &batch).unwrap()).unwrap();
    let shape = OutputShape::capture(&wav, &[&batch]).unwrap();
    let mut plan = wav.prepare().unwrap();
    for b in [2, 1] {
        plan.execute_with_vars(&[("batch", b)]).unwrap();
        let layout = shape.layout(&[b]).unwrap();
        let got = to_vec_layout::<f32>(plan.output_buffer_at(0).unwrap(), &layout).unwrap();
        assert!(relative_error(&got, &reference[..b as usize * 5 * TINY_UPSAMPLE]) < 1e-5);
    }
}

#[test_case(|c| c.num_semantic_quantizers = 0; "no semantic codebook")]
#[test_case(|c| c.num_semantic_quantizers = c.num_quantizers; "no residual codebook")]
#[test_case(|c| c.codebook_size = 0; "no codebook rows")]
#[test_case(|c| c.codebook_dim = 1; "zero width codebook rows")]
#[test_case(|c| c.latent_dim = 0; "no depthwise convolution groups")]
#[test_case(|c| c.upsampling_ratios[0] = 0; "zero ConvNeXt stride")]
#[test_case(|c| c.upsample_rates[1] = 0; "zero decoder stride")]
#[test_case(|c| c.decoder_dim = 2; "no channels after halving")]
fn decoder_rejects_empty_codebooks_and_upsampling_stages(invalidate: fn(&mut DecoderConfig)) {
    let mut config = tiny_config();
    invalidate(&mut config);
    assert!(matches!(SpeechDecoder::empty(&config, DType::Float32), Err(crate::qwen3_tts::Error::Config { .. })));
}

#[test]
fn forward_rejects_codes_that_are_not_frames_of_every_codebook() {
    let decoder = SpeechDecoder::empty(&tiny_config(), DType::Float32).expect("the decoder");
    let malformed = [
        frames_of(&[1; 10], 5).cast(DType::Float32),
        frames_of(&[1; 5], 5).try_reshape([1, 1, 5]).expect("one codebook"),
        frames_of(&[1; 10], 5).try_reshape([2, 5]).expect("no batch"),
        frames_of(&[1; 10], 5).narrow(2, 0, 0).expect("no frames"),
    ];
    let expected = "expected an integer [B, 2, T ≥ 1] tensor of codec frames";
    for malformed in &malformed {
        let err = decoder.forward(malformed).expect_err("malformed codes");
        assert!(err.to_string().contains(expected), "{err}");
        let err = decoder.chunked_decode(malformed).expect_err("malformed codes");
        assert!(err.to_string().contains(expected), "{err}");
    }
}

#[test]
fn residual_codebooks_round_after_each_addition() {
    // At 1, each 1/256 is a half-ulp in bf16. Adding them together first
    // would preserve a full ulp, unlike the reference's running sum.
    let x = t(&[1., 1. / 256., 1. / 256.], &[1, 3, 1, 1]);
    let bf16 = sum_codebooks(&x.cast(DType::BFloat16)).unwrap();
    assert_eq!(bf16.dims().unwrap(), [1, 1, 1]);
    assert_eq!(samples(&bf16.cast(DType::Float32)), [1.]);
    assert_eq!(samples(&sum_codebooks(&x).unwrap()), [1. + 1. / 128.]);
}

#[test]
fn codec_ids_must_belong_to_their_own_codebook() {
    let config = DecoderConfig { num_quantizers: 3, ..tiny_config() };
    let decoder = SpeechDecoder::empty(&config, DType::Float32).expect("the decoder");
    let valid = frames_of(&[0, 6, 6, 0, 0, 6], 2);
    decoder.forward(&valid).expect("both boundaries");
    decoder.chunked_decode(&valid).expect("both boundaries");
    // Codebooks 1 and 2 share a table: 7 in the first and -1 in the
    // second would silently select a valid row of the other codebook.
    for (book, id) in [(0, -1), (1, 7), (2, -1), (2, i64::MAX), (1, i64::MIN)] {
        let mut ids = [0; 6];
        ids[2 * book + 1] = id;
        let codes = frames_of(&ids, 2);
        for result in [decoder.forward(&codes), decoder.chunked_decode(&codes)] {
            let err = result.expect_err("invalid codec id");
            assert!(err.to_string().contains(&format!("codec id {id} outside 0..7")), "{err}");
        }
    }
}

#[test]
fn prepared_decoder_rejects_empty_padded_and_out_of_range_frames() {
    let config = DecoderConfig { num_quantizers: 16, ..tiny_config() };
    let decoder = SpeechDecoder::empty(&config, DType::Float32).expect("the decoder");
    let mut prepared = Decoder::new(&decoder).expect("the chunk graph");
    assert!(prepared.decode(&[]).is_err());
    for id in [-1, 7] {
        let mut frames = [[0; 16], [6; 16]];
        frames[1][15] = id;
        let err = prepared.decode(&frames).expect_err("invalid codec id");
        assert!(err.to_string().contains(&format!("codec id {id} outside 0..7")), "{err}");
    }
}

/// Check the actual graphs used at the bucket boundaries. A tail of 8
/// frames, for instance, needs the 64-frame graph once it takes 25 of context.
#[test]
fn prepared_decoder_buckets_include_context_and_trim_padding() {
    let config = DecoderConfig { num_quantizers: 16, ..tiny_config() };
    let decoder = SpeechDecoder::empty(&config, DType::Float32).unwrap();
    let mut prepared = Decoder::new(&decoder).unwrap();
    assert!(prepared.prepared_capacities().is_empty());

    let frames: Vec<[i64; 16]> = (0..372).map(|t| std::array::from_fn(|k| ((t * 3 + k * 5) % 7) as i64)).collect();
    let codes: Vec<_> = (0..16).flat_map(|k| frames.iter().map(move |f| f[k])).collect();
    let reference = samples(&decoder.chunked_decode(&frames_of(&codes, frames.len())).unwrap());
    // The chunk boundaries are the same for every prefix, and the decoder is causal.
    let mut check = |n: usize, capacities: &[usize]| {
        let got = prepared.decode(&frames[..n]).unwrap();
        assert_eq!(prepared.prepared_capacities(), capacities, "{n} frames");
        let err = relative_error(&got, &reference[..n * TINY_UPSAMPLE]);
        assert!(err < 1e-5, "{n} frames: relative error {err}");
    };
    check(97, &[325]);
    check(340, &[96, 325]);
    check(308, &[64, 96, 325]);
    for n in [307, 301, 1, 32, 33, 64, 65, 96, 300, 339, 371, 372] {
        check(n, &[32, 64, 96, 325]);
    }
}

#[test]
fn a_written_state_dict_loads_to_the_same_decoder() {
    let decoder = SpeechDecoder::empty(&tiny_config(), DType::Float32).expect("the decoder");
    let frames = 9;
    let values: Vec<i64> = (0..2 * frames).map(|i| ((i * 3 + 1) % 7) as i64).collect();
    let wav = samples(&decoder.forward(&frames_of(&values, frames)).expect("the waveform"));
    let sd = decoder.state_dict("decoder");
    assert!(sd.keys().all(|key| key.starts_with("decoder.")), "{:?}", sd.keys());
    // The written dict is the checkpoint's layout: loading it under its prefix rebuilds the decoder.
    let reloaded = SpeechDecoder::from_state_dict(&sd, &tiny_config(), DType::Float32).expect("the reloaded decoder");
    assert_eq!(sd.len(), reloaded.state_dict("decoder").len());
    assert_eq!(samples(&reloaded.forward(&frames_of(&values, frames)).expect("the waveform")), wav);
}

// ------------------------------------------------------------------------- //
// The published decoder against the goldens
// ------------------------------------------------------------------------- //

/// The published decoder in f32 and the decoder goldens.
fn reference_decoder() -> (SpeechDecoder, StateDict) {
    (SpeechDecoder::from_hub("main", DType::Float32).expect("the published decoder"), golden("decoder.safetensors"))
}

/// `[name]`'s samples against the golden's, printing the error.
#[track_caller]
fn assert_parity(name: &str, got: &[f32], want: &[f32]) {
    assert_eq!(got.len(), want.len(), "{name}: sample count");
    let max_abs = super::max_abs(got, want);
    println!("{name}: max abs error {max_abs:e}, relative RMS {}", relative_rms(got, want));
    assert!(max_abs <= MAX_ABS_ERROR, "{name}: max abs error {max_abs:e} > {MAX_ABS_ERROR}");
}

#[test]
#[should_panic(expected = "non-finite comparison")]
fn assert_parity_rejects_nan() {
    assert_parity("wav", &[0.0, f32::NAN], &[0.0, 0.0]);
}

/// The fixture stores unbatched codes, [16, T].
fn golden_codes(goldens: &StateDict) -> Tensor {
    tensor(goldens, "codes").try_unsqueeze(0).expect("batch of one")
}

#[test]
#[ignore = "needs the HF cache and the goldens"]
fn short_forward_matches_the_reference() {
    let (decoder, goldens) = reference_decoder();
    let reference = realized::<f32>(&goldens, "wav_short");
    let frames = reference.len() / UPSAMPLE;
    let wav = decoder.forward(&golden_codes(&goldens).narrow(2, 0, frames).expect("the frames")).expect("the waveform");
    assert_eq!(wav.dims().expect("concrete"), vec![1, 1, frames * UPSAMPLE]);
    assert_parity("wav_short", &samples(&wav), &reference);
}

#[test]
#[ignore = "needs the HF cache and the goldens"]
fn full_forward_matches_the_reference() {
    let (decoder, goldens) = reference_decoder();
    let codes = golden_codes(&goldens);
    let wav = decoder.forward(&codes).expect("the waveform");
    assert_eq!(wav.dims().unwrap(), [1, 1, codes.dim_const(2).unwrap() * UPSAMPLE]);
    let got = samples(&wav);
    assert_parity("wav_long_full", &got, &realized::<f32>(&goldens, "wav_long_full"));
}

#[test]
#[ignore = "needs the HF cache and the goldens"]
fn chunked_decode_matches_the_reference() {
    let (decoder, goldens) = reference_decoder();
    let codes = golden_codes(&goldens);
    let wav = decoder.chunked_decode(&codes).expect("the waveform");
    assert_eq!(wav.dims().unwrap(), [1, 1, codes.dim_const(2).unwrap() * UPSAMPLE]);
    let got = samples(&wav);
    assert_parity("wav_long_chunked", &got, &realized::<f32>(&goldens, "wav_long_chunked"));
}

#[test]
#[ignore = "needs SVOD_DEVICE=CUDA|AMD, the HF cache and decoder goldens generated with CUDA"]
fn bf16_chunked_decode_stays_within_reference_rounding() {
    let device = svod_dtype::default_device::default_device();
    if !svod_tk::ops::supported(&device) {
        eprintln!("skipped: {device:?} has no tk kernels");
        return;
    }
    let decoder = SpeechDecoder::from_hub("main", DType::BFloat16).expect("the published decoder");
    let goldens = golden("decoder.safetensors");
    let codes = realized::<i64>(&goldens, "codes");
    let frames = codes.len() / 16;
    let frames: Vec<_> = (0..frames).map(|t| std::array::from_fn(|k| codes[k * frames + t])).collect();
    let mut prepared = Decoder::new(&decoder).unwrap();
    let f32_ref = realized::<f32>(&goldens, "wav_long_chunked");
    let bf16_ref = realized::<f32>(&goldens, "wav_long_chunked_bf16");
    // The same reference covers the full utterance and a prefix in each smaller bucket.
    for n in [frames.len(), 23, 45, 80] {
        let got = prepared.decode(&frames[..n]).expect("the waveform");
        assert_eq!(got.len(), n * UPSAMPLE);
        let (f32_ref, bf16_ref) = (&f32_ref[..got.len()], &bf16_ref[..got.len()]);
        // Allow some headroom for different reduction orders across devices.
        let drift = relative_rms(f32_ref, bf16_ref);
        for (name, reference) in [("f32", f32_ref), ("bf16", bf16_ref)] {
            let error = relative_rms(reference, &got);
            println!("{n} frames, bf16 decoder vs {name}: relative RMS {error:e}, reference drift {drift:e}");
            assert!(error <= 1.25 * drift, "{n} frames vs {name}: relative RMS {error:e}, reference drift {drift:e}");
        }
    }
}

#[test]
#[ignore = "needs the HF cache"]
fn every_checkpoint_key_but_the_input_projections_is_consumed() {
    let decoder = SpeechDecoder::from_hub("main", DType::Float32).expect("the published decoder");
    let repo = crate::hub::HubRepo::open(HUB_REPO, "main").expect("the hub");
    let checkpoint = state::load_safetensors(&repo.get("speech_tokenizer/model.safetensors").expect("the checkpoint"))
        .expect("the weights");
    // The checkpoint stores 271 decoder keys, the encoder's `input_proj` of either quantizer among them.
    let of_checkpoint =
        |sd: &StateDict| sd.keys().filter(|key| key.starts_with("decoder.")).cloned().collect::<BTreeSet<_>>();
    let (published, loaded) = (of_checkpoint(&checkpoint), of_checkpoint(&decoder.state_dict("decoder")));
    assert_eq!(published.len(), 271);
    assert_eq!(
        published.difference(&loaded).collect::<Vec<_>>(),
        ["decoder.quantizer.rvq_first.input_proj.weight", "decoder.quantizer.rvq_rest.input_proj.weight"]
    );
    assert_eq!(loaded.difference(&published).collect::<Vec<_>>(), Vec::<&String>::new(), "keys the checkpoint lacks");
}
