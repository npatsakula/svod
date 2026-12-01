//! The Zapformer encoder on random weights, on the CPU: its frame count, what
//! a lane's padding may and may not change, and how far a 16-bit encoder
//! drifts from the f32 one.

use test_case::test_case;

use super::*;
use crate::gigaam::subsampled_len;

/// How far a frame of a batched lane may drift from the lane encoded alone.
///
/// Measured on the CPU: 1.2e-7, one `f32` ulp of the output's scale. A
/// different batch extent lets the scheduler tile a GEMM differently, which
/// reassociates its reduction, and a GPU tiles harder than a host — room the
/// bound leaves. A leak is not small: a longer lane's padding, or a lane's
/// own, moves a frame by the output's own scale (an RMS of 0.2).
const BATCH_DRIFT: f32 = 1e-4;

/// Every frame of a lane is finite, and normalized: the output norm scales a
/// frame to an RMS of at most its `scale`, strictly, by its epsilon.
fn assert_frames_normalized(model: &GigaAm, what: &str, lane: &[f32]) {
    let d = model.config.d_model;
    assert_eq!(lane.len() % d, 0, "{what}: a partial frame");
    for (frame, values) in lane.chunks_exact(d).enumerate() {
        assert!(values.iter().all(|value| value.is_finite()), "{what}, frame {frame}: a non-finite value");
        let rms = (values.iter().map(|value| value * value).sum::<f32>() / d as f32).sqrt();
        assert!(
            rms <= model.encoder.out_norm.scale,
            "{what}, frame {frame}: RMS {rms} is past the output norm's scale"
        );
    }
}

/// The encoder emits one frame per four mel frames — a sub-frame window
/// rounds up to one — of finite, normalized, non-constant values.
#[test_case(1; "one mel frame")]
#[test_case(2; "two mel frames")]
#[test_case(3; "three mel frames")]
#[test_case(4; "four mel frames")]
#[test_case(5; "five mel frames")]
#[test_case(9; "nine mel frames")]
#[test_case(16; "sixteen mel frames")]
#[test_case(64; "sixty-four mel frames")]
#[test_case(256; "the config's bound")]
fn the_output_has_a_frame_per_four_mel_frames(mel_frames: usize) {
    let config = test_config();
    let model = random_model(&config);
    let frames = subsampled_len(3, mel_frames);

    let encoded = model
        .encode(&mel_tensor(&[signal(1, config.n_mels, mel_frames)], config.n_mels, mel_frames), &lens(&[mel_frames]))
        .expect("encode");
    assert_eq!(encoded.dims().unwrap(), vec![1, config.d_model, frames]);
    let lane = &lanes(&encoded)[0];
    assert_eq!(lane.len(), config.d_model * frames);
    assert_frames_normalized(&model, "a whole utterance", lane);
    // Signal, not a collapsed output: a frame is not the one before it.
    let first = &lane[..config.d_model];
    assert!(
        frames == 1 || lane.chunks_exact(config.d_model).skip(1).any(|frame| max_abs_delta(frame, first) > 1e-2),
        "every frame is the first"
    );
}

/// The rotary tables hold `max_encoder_frames` positions: an utterance at the
/// bound encodes, and one mel frame past it is refused, not wrapped onto the
/// first positions.
#[test]
fn an_utterance_past_the_rotary_tables_is_refused() {
    let config = test_config();
    let model = random_model(&config);
    let bound = config.max_mel_frames;
    assert_eq!(subsampled_len(3, bound), config.max_encoder_frames);
    let utterance = |mel_frames| mel_tensor(&[signal(1, config.n_mels, mel_frames)], config.n_mels, mel_frames);

    assert!(model.encode(&utterance(bound), &lens(&[bound])).is_ok(), "an utterance at the bound was refused");
    let past = bound + 1;
    assert!(model.encode(&utterance(past), &lens(&[past])).is_err(), "an utterance past the rotary tables encoded");
}

/// A batch of ragged lanes is each lane encoded alone, over the valid frames:
/// neither a longer lane nor the batch's padding reaches a lane's frames,
/// whichever slot the lane sits in.
#[test_case([0, 1]; "a long and a short lane")]
#[test_case([1, 0]; "a short and a long lane")]
#[test_case([2, 0]; "nine frames beside a long lane")]
#[test_case([0, 2]; "a long lane beside nine frames")]
#[test_case([2, 1]; "the two short lanes")]
fn a_ragged_batch_is_each_lane_encoded_alone(batch: [usize; 2]) {
    let config = test_config();
    let model = random_model(&config);
    let n_mels = config.n_mels;
    let alone: Vec<Vec<f32>> = (0..SIGNALS.len())
        .map(|which| encode(&model, &[signal_of(which, n_mels)], &[SIGNALS[which]], SIGNALS[which]).remove(0))
        .collect();
    let rows = batch.map(|which| lane(&signal_of(which, n_mels), n_mels, 0, SIGNALS[0]));
    let lengths = batch.map(|which| SIGNALS[which]);
    let encoded = encode(&model, &rows, &lengths, SIGNALS[0]);

    for (slot, which) in batch.into_iter().enumerate() {
        let valid = config.d_model * subsampled_len(3, SIGNALS[which]);
        let drift = max_abs_delta(&encoded[slot][..valid], &alone[which]);
        eprintln!("lane of {} mel frames in slot {slot}: max |drift| {drift:.3e}", SIGNALS[which]);
        assert!(drift <= BATCH_DRIFT, "lane of {} mel frames in slot {slot}: {drift}", SIGNALS[which]);
        assert_frames_normalized(
            &model,
            &format!("lane of {} mel frames in slot {slot}", SIGNALS[which]),
            &encoded[slot],
        );
    }
}

/// A lane without frames: the others encode as they did without it, whatever
/// its mel holds, and its own frames stay finite — the attention gives its
/// queries no key.
#[test]
fn a_lane_without_frames_leaves_the_others_unchanged() {
    let config = test_config();
    let model = random_model(&config);
    let n_mels = config.n_mels;
    let alone = encode(&model, &[signal_of(0, n_mels)], &[SIGNALS[0]], SIGNALS[0]).remove(0);

    for (what, empty) in [
        ("zeros", vec![0.0; n_mels * SIGNALS[0]]),
        ("a signal", lane(&signal_of(1, n_mels), n_mels, 0, SIGNALS[0])),
        ("a large constant", vec![1.0e3; n_mels * SIGNALS[0]]),
    ] {
        let encoded = encode(&model, &[signal_of(0, n_mels), empty], &[SIGNALS[0], 0], SIGNALS[0]);
        let drift = max_abs_delta(&encoded[0], &alone);
        assert!(drift <= BATCH_DRIFT, "a lane without frames, holding {what}, moved its neighbour: {drift}");
        assert_frames_normalized(&model, &format!("a lane without frames, holding {what}"), &encoded[1]);
    }
}

/// What a lane's mel may hold past its length.
#[derive(Clone, Copy, Debug)]
enum Padding {
    Zeros,
    Signal,
    Large,
}

/// What a lane's mel holds past its length never reaches its valid frames:
/// the front end zeroes a padded frame before anything reads it, so the two
/// encodings are the same graph on the same input.
#[test_case(Padding::Zeros; "zeros")]
#[test_case(Padding::Signal; "another signal")]
#[test_case(Padding::Large; "a large constant")]
fn the_mel_past_a_length_never_reaches_the_valid_frames(padding: Padding) {
    let config = test_config();
    let model = random_model(&config);
    let n_mels = config.n_mels;
    let [long, short] = [signal_of(0, n_mels), signal_of(1, n_mels)];
    let reference =
        encode(&model, &[long.clone(), lane(&short, n_mels, 0, SIGNALS[0])], &[SIGNALS[0], SIGNALS[1]], SIGNALS[0])
            .remove(1);
    let padded = match padding {
        // The short lane's valid frames, then the padding where its own would end.
        Padding::Zeros => lane(&short, n_mels, 0, SIGNALS[0]),
        Padding::Signal => {
            let mut rows = lane(&short, n_mels, 0, SIGNALS[0]);
            let other = signal(9, n_mels, SIGNALS[0]);
            for (mel, row) in rows.chunks_mut(SIGNALS[0]).enumerate() {
                row[SIGNALS[1]..].copy_from_slice(&other[mel * SIGNALS[0] + SIGNALS[1]..][..SIGNALS[0] - SIGNALS[1]]);
            }
            rows
        }
        Padding::Large => {
            let mut rows = lane(&short, n_mels, 0, SIGNALS[0]);
            for row in rows.chunks_mut(SIGNALS[0]) {
                row[SIGNALS[1]..].fill(1.0e3);
            }
            rows
        }
    };
    let encoded = encode(&model, &[long, padded], &[SIGNALS[0], SIGNALS[1]], SIGNALS[0]).remove(1);

    let valid = config.d_model * subsampled_len(3, SIGNALS[1]);
    assert_eq!(
        max_abs_delta(&encoded[..valid], &reference[..valid]),
        0.0,
        "{padding:?} past the length reached the valid frames"
    );
    assert_frames_normalized(&model, &format!("{padding:?} past the length"), &encoded);
}

/// An odd frame count is padded, inside the encoder, to a multiple of its
/// widest downsampling. The output keeps the odd count, and its frames are
/// those of the same lane in a tensor already that wide — where the encoder
/// pads nothing — alone and beside a lane of that width.
#[test_case(test_config(), &[10, 18, 22]; "a stack that halves the frame rate")]
#[test_case(wide_downsampling_config(), &[10, 18, 22, 26]; "a stack that quarters it")]
fn an_odd_frame_count_pads_like_its_even_neighbour(config: GigaAmConfig, utterances: &'static [usize]) {
    let model = random_model(&config);
    let n_mels = config.n_mels;
    let widest = config.encoder.stacks.iter().map(|stack| stack.downsample).max().unwrap();
    for &mel_frames in utterances {
        let frames = subsampled_len(3, mel_frames);
        let wide_mel = 4 * frames.div_ceil(widest) * widest;
        let utterance = signal(5, n_mels, mel_frames);
        let odd = encode(&model, std::slice::from_ref(&utterance), &[mel_frames], mel_frames).remove(0);
        let wide = encode(&model, &[lane(&utterance, n_mels, 0, wide_mel)], &[mel_frames], wide_mel).remove(0);
        let beside = encode(
            &model,
            &[lane(&utterance, n_mels, 0, wide_mel), signal(6, n_mels, wide_mel)],
            &[mel_frames, wide_mel],
            wide_mel,
        );

        let valid = config.d_model * frames;
        assert_eq!(odd.len(), valid, "{mel_frames} mel frames: the output was padded");
        assert_eq!(
            wide.len(),
            config.d_model * (wide_mel / 4),
            "{mel_frames} mel frames: the neighbour is not of an even width"
        );
        for (what, lane) in [("alone", &odd), ("beside a lane of an even width", &beside[0])] {
            let drift = max_abs_delta(&lane[..valid], &wide[..valid]);
            assert!(drift <= BATCH_DRIFT, "{mel_frames} mel frames, {what}: {drift}");
        }
    }
}

/// The same encoder with a stack that merges four frames: whatever the stacks
/// merge, time is padded to a multiple of the widest.
fn wide_downsampling_config() -> GigaAmConfig {
    GigaAmConfig {
        encoder: ZapformerConfig {
            stacks: vec![
                StackConfig {
                    downsample: 1,
                    dim: 32,
                    layers: 1,
                    heads: 2,
                    head_dim: 16,
                    ffn_multiple: 4,
                    conv_kernel: 5,
                },
                StackConfig {
                    downsample: 4,
                    dim: 32,
                    layers: 1,
                    heads: 2,
                    head_dim: 16,
                    ffn_multiple: 4,
                    conv_kernel: 3,
                },
                StackConfig {
                    downsample: 2,
                    dim: 32,
                    layers: 1,
                    heads: 2,
                    head_dim: 16,
                    ffn_multiple: 4,
                    conv_kernel: 5,
                },
            ],
            ..test_config().encoder
        },
        ..test_config()
    }
}

/// A 16-bit encoder against the f32 one, on the same weights and input, over
/// the valid frames of two ragged lanes.
///
/// The f16 bounds are the old suite's: measured here at 1.1e-3 max and 2.3e-4
/// mean, they leave 27x and 13x headroom, and sit two decades under the O(1)
/// gap a lost mask or a wrong fusion leaves. bf16 keeps three fewer mantissa
/// bits, so its drift is the f16 one times eight — measured at 9.9e-3 and
/// 1.9e-3 — and so are its bounds.
#[test_case(DType::Float16, 3e-2, 3e-3; "f16")]
#[test_case(DType::BFloat16, 2.4e-1, 2.4e-2; "bf16")]
fn a_16_bit_encoder_tracks_the_f32_reference(dtype: DType, max_bound: f32, mean_bound: f32) {
    let config = test_config();
    let n_mels = config.n_mels;
    let sd = random_state_dict(&config);
    let narrow_model = from_state_dict(&sd, &config, dtype.clone());
    assert_eq!(narrow_model.encoder.input_dtype(), dtype);
    let rows = [signal_of(0, n_mels), lane(&signal_of(1, n_mels), n_mels, 0, SIGNALS[0])];
    let lengths = [SIGNALS[0], SIGNALS[1]];
    let full = encode(&from_state_dict(&sd, &config, DType::Float32), &rows, &lengths, SIGNALS[0]);
    let narrow = encode(&narrow_model, &rows, &lengths, SIGNALS[0]);

    let (mut max_drift, mut sum, mut count) = (0f32, 0f32, 0usize);
    for ((lane, full), &mel_frames) in narrow.iter().zip(&full).zip(&lengths) {
        assert_frames_normalized(&narrow_model, &format!("{dtype:?}, lane of {mel_frames} mel frames"), lane);
        let valid = config.d_model * subsampled_len(3, mel_frames);
        for (&a, &b) in full[..valid].iter().zip(&lane[..valid]) {
            let drift = (a - b).abs();
            max_drift = max_drift.max(drift);
            sum += drift;
            count += 1;
        }
    }
    let mean_drift = sum / count as f32;
    let spread = full.iter().flat_map(|lane| lane.iter().copied()).fold(0f32, |max, value| max.max(value.abs()));
    assert!(spread > 0.1, "the f32 frames carry no signal to drift from: max |frame| {spread}");
    assert!(max_drift <= max_bound, "{dtype:?}: max |16-bit - f32| = {max_drift}");
    assert!(mean_drift <= mean_bound, "{dtype:?}: mean |16-bit - f32| = {mean_drift}");
}

/// The Multilingual checkpoints' shape in miniature — Swish, and a kernel-3
/// convolution in the downsampling stack — runs, and does not run as SiLU:
/// on the same weights the two activations give different frames.
#[test]
fn swish_activation_runs() {
    let mut config = test_config();
    config.encoder = multilingual_test_config().encoder;
    assert_eq!(config.encoder.activation, Activation::Swish);
    let (model, mel) =
        (random_model(&config), mel_tensor(&[signal(2, config.n_mels, SIGNALS[0])], config.n_mels, SIGNALS[0]));
    config.encoder.activation = Activation::Silu;
    let silu = random_model(&config);

    let swish = lanes(&model.encode(&mel, &lens(&[SIGNALS[0]])).expect("encode")).remove(0);
    let silu = lanes(&silu.encode(&mel, &lens(&[SIGNALS[0]])).expect("encode")).remove(0);
    assert_frames_normalized(&model, "Swish", &swish);
    assert!(max_abs_delta(&swish, &silu) > 0.1, "Swish gave the SiLU frames");
}

/// Upstream's default frontend is not causal: its first convolution and its
/// ConvNeXt block see ahead, which a causal frontend pads — most visibly in
/// the first frame.
#[test]
fn a_non_causal_frontend_runs() {
    let mut config = test_config();
    config.encoder.frontend.causal = false;
    let (model, mel) =
        (random_model(&config), mel_tensor(&[signal(2, config.n_mels, SIGNALS[0])], config.n_mels, SIGNALS[0]));
    let causal = random_model(&test_config());
    let encode = |model: &GigaAm| lanes(&model.encode(&mel, &lens(&[SIGNALS[0]])).expect("encode")).remove(0);

    let (open, causal) = (encode(&model), encode(&causal));
    assert_frames_normalized(&model, "a non-causal frontend", &open);
    let first = max_abs_delta(&open[..config.d_model], &causal[..config.d_model]);
    assert!(first > 1e-2, "a non-causal frontend's first frame is the causal one's");
}

/// The front end hands the stacks `[B, T/4, E]` frames and `[B]` lengths: a
/// lane's frames past its length are zero — what a stack's downsampling
/// relies on to keep a lane's padding at zero — and its length is the frame
/// count.
#[test]
fn the_frontend_zeroes_a_lanes_frames_past_its_length() {
    let config = test_config();
    let model = random_model(&config);
    let n_mels = config.n_mels;
    let mel =
        mel_tensor(&[signal_of(0, n_mels), lane(&signal_of(1, n_mels), n_mels, 0, SIGNALS[0])], n_mels, SIGNALS[0]);
    let (frames, lengths) =
        model.encoder.frontend.forward(&mel, &lens(&[SIGNALS[0], SIGNALS[1]])).expect("the front end");

    let (b, t, e) = (frames.dim_const(0).unwrap(), frames.dim_const(1).unwrap(), frames.dim_const(2).unwrap());
    assert_eq!((b, t, e), (2, subsampled_len(3, SIGNALS[0]), config.d_model));
    assert_eq!(
        lengths.to_vec::<i32>().unwrap(),
        vec![subsampled_len(3, SIGNALS[0]) as i32, subsampled_len(3, SIGNALS[1]) as i32]
    );
    let short = &frames.cast(DType::Float32).to_vec::<f32>().unwrap()[t * e..];
    let valid = subsampled_len(3, SIGNALS[1]) * e;
    assert!(short[..valid].iter().any(|value| value.abs() > 1e-3), "the valid frames are empty");
    assert!(short[valid..].iter().all(|value| *value == 0.0), "a frame past the length reached the stacks");
}
