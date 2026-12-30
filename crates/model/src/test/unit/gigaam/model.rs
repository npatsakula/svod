//! The model's checkpoint contract: the keys and shapes `GigaAm::state_dict`
//! writes, a round trip through the loaders, the dtype policy, what a
//! checkpoint may not be, and the module scopes the encoder opens.

use std::collections::BTreeSet;

use svod_ir::origin;
use svod_tensor::Tensor;
use svod_tensor::nn::Module as _;
use test_case::test_case;

use super::*;
use crate::audio::{MelScale, PadMode};
use crate::gigaam::rnnt::{joint::RnntJoint, predictor::RnntPredictor};
use crate::gigaam::{Error, Heads, TUNED_TARGET_SECS};
use crate::state::StateDict;

use super::super::{assert_paths_are_state_dict_prefixes, keys, module_paths};

// ---------------------------------------------------------------------------
// The contract
// ---------------------------------------------------------------------------

fn add(keys: &mut BTreeSet<String>, prefix: impl AsRef<str>, leaves: &[&str]) {
    for leaf in leaves {
        keys.insert(format!("{}.{}", prefix.as_ref(), leaf));
    }
}

/// Every key the checkpoint contract names, built from the config alone.
fn expected_keys(config: &GigaAmConfig) -> BTreeSet<String> {
    let mut keys = BTreeSet::new();
    for conv in ["conv1", "conv2", "conv3"] {
        add(&mut keys, format!("encoder.frontend.{conv}"), &["weight", "bias"]);
    }
    for conv in ["depthwise_conv", "pointwise_conv1", "pointwise_conv2"] {
        add(&mut keys, format!("encoder.frontend.convnext.{conv}"), &["weight", "bias"]);
    }
    add(&mut keys, "encoder.frontend.out", &["weight", "bias"]);
    let film: Vec<usize> = config.language.iter().flat_map(|language| language.film_layers.iter().copied()).collect();
    let mut first = 0;
    for (s, stack) in config.encoder.stacks.iter().enumerate() {
        let prefix = format!("encoder.stacks.{s}");
        keys.insert(format!("{prefix}.proj.weight"));
        keys.insert(format!("{prefix}.input_scale"));
        keys.insert(format!("{prefix}.residual_scales"));
        for (l, global) in (first..first + stack.layers).enumerate() {
            let layer = format!("{prefix}.layers.{l}");
            if film.contains(&global) {
                add(&mut keys, format!("{prefix}.film.{l}"), &["weight", "bias"]);
            }
            for ffn in ["feed_forward1", "feed_forward2"] {
                if ffn == "feed_forward1" || stack.conv_kernel > 0 {
                    for proj in ["in_proj", "out_proj"] {
                        add(&mut keys, format!("{layer}.{ffn}.{proj}"), &["weight", "bias"]);
                    }
                }
            }
            add(&mut keys, format!("{layer}.self_attn.in_norm"), &["weight"]);
            for proj in ["qk_in_proj", "vg_in_proj", "out_proj"] {
                add(&mut keys, format!("{layer}.self_attn.{proj}"), &["weight", "bias"]);
            }
            if stack.conv_kernel > 0 {
                for proj in ["in_proj", "out_proj"] {
                    add(&mut keys, format!("{layer}.conv_module.{proj}"), &["weight", "bias"]);
                }
                add(&mut keys, format!("{layer}.conv_module.depthwise_conv"), &["weight", "bias"]);
                add(&mut keys, format!("{layer}.conv_module.weighted_mean"), &["weights"]);
            }
            add(&mut keys, format!("{layer}.norm"), &["weight"]);
        }
        first += stack.layers;
    }
    // The rotary tables: one per distinct head width, in the order the stacks
    // first name it.
    for r in 0..head_widths(config).len() {
        add(&mut keys, format!("encoder.rope.{r}"), &["cos", "sin"]);
    }
    add(&mut keys, "encoder.out_norm", &["scale", "eps"]);
    match &config.heads {
        HeadsConfig::Ctc { .. } => {
            for head in HeadName::ALL {
                add(&mut keys, format!("heads.{head}"), &["weight", "bias"]);
            }
        }
        HeadsConfig::Rnnt { e2e, raw } => {
            for (head, transducer) in [(HeadName::E2e, e2e), (HeadName::Raw, raw)] {
                keys.insert(format!("heads.{head}.predictor.embed"));
                for l in 0..transducer.pred_rnn_layers {
                    add(&mut keys, format!("heads.{head}.predictor.lstm.{l}"), &["w_ih", "w_hh", "b_ih", "b_hh"]);
                }
                add(
                    &mut keys,
                    format!("heads.{head}.joint"),
                    &["enc_w", "enc_b", "pred_w", "pred_b", "out_w", "out_b"],
                );
            }
        }
    }
    if let Some(language) = &config.language {
        keys.insert("language.embedding.weight".into());
        if language.fusion_hidden.is_some() {
            for proj in ["in_proj", "out_proj"] {
                add(&mut keys, format!("language.fusion.{proj}"), &["weight", "bias"]);
            }
        }
    }
    keys
}

/// `state_dict("")` holds exactly the contract's keys — nothing renamed,
/// nothing forgotten — and a prefix only prepends:
/// the encoder's own state dict is the model's encoder keys without `encoder.`,
/// and `state_dict("encoder")` the model's with it once more.
#[test_case(test_config(); "CTC")]
#[test_case(rnnt_test_config(); "RNN-T")]
#[test_case(multilingual_test_config(); "RNN-T with a language")]
fn the_state_dict_is_exactly_the_checkpoint_contract(config: GigaAmConfig) {
    let model = random_model(&config);
    let expected = expected_keys(&config);
    assert_eq!(keys(&model.state_dict("")), expected);
    let bare: BTreeSet<String> = expected
        .iter()
        .filter(|key| key.starts_with("encoder."))
        .map(|key| key.trim_start_matches("encoder.").to_string())
        .collect();
    assert_eq!(keys(&model.encoder.state_dict("")), bare);
    let twice: BTreeSet<String> = expected.iter().map(|key| format!("encoder.{key}")).collect();
    assert_eq!(keys(&model.state_dict("encoder")), twice);
}

fn assert_shape(sd: &StateDict, key: &str, shape: &[usize]) {
    assert_eq!(sd[key].dims().expect("concrete dims"), shape, "{key}");
}

/// The shapes the checkpoints carry: the frontend's 3×3 kernels and the
/// projection over its channels and bins, each stack's projection over the
/// frames it merges, the attention's packed projections, the convolution
/// module's depthwise kernel, and the heads'.
#[test]
fn encoder_and_ctc_shapes_are_the_checkpoints() {
    let config = test_config();
    let sd = random_model(&config).state_dict("");
    let (e, dim, wide) = (config.d_model, 32, 128);
    // Three stride-2 convolutions lose two mel bins each: `((64 - 1) / 2 - 1) / 2 = 15`.
    assert_shape(&sd, "encoder.frontend.conv1.weight", &[4, 1, 3, 3]);
    assert_shape(&sd, "encoder.frontend.conv2.weight", &[8, 4, 3, 3]);
    assert_shape(&sd, "encoder.frontend.conv3.weight", &[16, 8, 3, 3]);
    assert_shape(&sd, "encoder.frontend.convnext.depthwise_conv.weight", &[16, 1, 3, 3]);
    assert_shape(&sd, "encoder.frontend.convnext.pointwise_conv1.weight", &[48, 16, 1, 1]);
    assert_shape(&sd, "encoder.frontend.convnext.pointwise_conv2.weight", &[16, 48, 1, 1]);
    assert_shape(&sd, "encoder.frontend.out.weight", &[e, 16 * 15]);
    assert_shape(&sd, "encoder.stacks.0.proj.weight", &[dim, e]);
    assert_shape(&sd, "encoder.stacks.1.proj.weight", &[dim, e * 2]);
    assert_shape(&sd, "encoder.stacks.0.residual_scales", &[3]);
    assert_shape(&sd, "encoder.stacks.1.residual_scales", &[2]);
    assert_shape(&sd, "encoder.stacks.0.input_scale", &[1]);
    // The learned scalars of the output norm, as the checkpoint keeps them.
    assert_shape(&sd, "encoder.out_norm.scale", &[]);
    assert_shape(&sd, "encoder.out_norm.eps", &[]);
    // The rotary table: per position, a row of `head_dim / 2` cosines.
    let half = config.encoder.stacks[0].head_dim / 2;
    assert_shape(&sd, "encoder.rope.0.cos", &[1, 1, config.encoder.max_seq_len, half]);
    assert_shape(&sd, "encoder.rope.0.sin", &[1, 1, config.encoder.max_seq_len, half]);

    let layer = |s: usize, l: usize| format!("encoder.stacks.{s}.layers.{l}");
    for (key, shape) in [
        ("feed_forward1.in_proj.weight", vec![wide, dim]),
        ("feed_forward1.out_proj.weight", vec![dim, wide]),
        ("self_attn.in_norm.weight", vec![dim]),
        ("self_attn.qk_in_proj.weight", vec![64, dim]),
        ("self_attn.vg_in_proj.weight", vec![96, dim]),
        ("self_attn.out_proj.weight", vec![dim, 32]),
        ("conv_module.in_proj.weight", vec![64, dim]),
        ("conv_module.depthwise_conv.weight", vec![dim, 1, 5]),
        ("conv_module.weighted_mean.weights", vec![dim]),
        ("conv_module.out_proj.weight", vec![dim, dim]),
        ("feed_forward2.in_proj.weight", vec![wide, dim]),
        ("norm.weight", vec![dim]),
    ] {
        assert_shape(&sd, &format!("{}.{key}", layer(0, 0)), &shape);
        assert_shape(&sd, &format!("{}.{key}", layer(2, 1)), &shape);
    }
    // The downsampling stack's convolution is off: neither the module nor FFN2.
    for key in ["conv_module.in_proj.weight", "conv_module.weighted_mean.weights", "feed_forward2.in_proj.weight"] {
        assert!(!sd.contains_key(&format!("{}.{key}", layer(1, 0))), "{key} in a stack without a convolution");
    }
    assert_shape(&sd, &format!("{}.feed_forward1.in_proj.weight", layer(1, 0)), &[wide, dim]);
    assert_shape(&sd, &format!("{}.norm.weight", layer(1, 0)), &[dim]);

    // The heads: `Conv1d(d_model, vocab, 1)`, each over its own classes.
    assert_shape(&sd, "heads.e2e.weight", &[E2E_CLASSES, e, 1]);
    assert_shape(&sd, "heads.e2e.bias", &[E2E_CLASSES]);
    assert_shape(&sd, "heads.raw.weight", &[RAW_CLASSES, e, 1]);
    assert_shape(&sd, "heads.raw.bias", &[RAW_CLASSES]);
    for key in [
        "heads.e2e.predictor.embed",
        "heads.raw.joint.enc_w",
        "language.embedding.weight",
        "encoder.stacks.0.film.0.weight",
    ] {
        assert!(!sd.contains_key(key), "a single-language CTC model wrote {key}");
    }
}

#[test]
fn rnnt_head_shapes_are_the_checkpoints() {
    let sd = random_model(&rnnt_test_config()).state_dict("");
    let (e, p, j) = (32, RNNT_HIDDEN, RNNT_HIDDEN);
    for head in HeadName::ALL {
        let prefix = format!("heads.{head}");
        for (key, shape) in [
            ("predictor.embed", vec![RNNT_CLASSES, p]),
            ("predictor.lstm.0.w_ih", vec![4 * p, p]),
            ("predictor.lstm.0.w_hh", vec![4 * p, p]),
            ("predictor.lstm.0.b_ih", vec![4 * p]),
            ("predictor.lstm.0.b_hh", vec![4 * p]),
            ("joint.enc_w", vec![j, e]),
            ("joint.enc_b", vec![j]),
            ("joint.pred_w", vec![j, p]),
            ("joint.pred_b", vec![j]),
            ("joint.out_w", vec![RNNT_CLASSES, j]),
            ("joint.out_b", vec![RNNT_CLASSES]),
        ] {
            assert_shape(&sd, &format!("{prefix}.{key}"), &shape);
        }
        for key in ["weight", "bias"] {
            assert!(!sd.contains_key(&format!("{prefix}.{key}")), "an RNN-T head wrote a CTC projection's {key}");
        }
    }
    // `raw`'s predictor stacks a second LSTM layer; `e2e`'s does not.
    assert_shape(&sd, "heads.raw.predictor.lstm.1.w_ih", &[4 * p, p]);
    assert!(!sd.contains_key("heads.e2e.predictor.lstm.1.w_ih"));
}

// ---------------------------------------------------------------------------
// Round trip
// ---------------------------------------------------------------------------

fn joint(model: &GigaAm, head: HeadName) -> &RnntJoint {
    &model.heads.rnnt(head).expect("RNN-T heads").joint
}

fn predictor(model: &GigaAm, head: HeadName) -> &RnntPredictor {
    &model.heads.rnnt(head).expect("RNN-T heads").predictor
}

/// One RNN-T head's log-probabilities: of the first, middle and last frame of
/// every lane, against the predictor's output for the tokens `prev`.
fn rnnt_log_probs(model: &GigaAm, head: HeadName, frames: &Tensor, prev: &[i64]) -> Vec<f32> {
    let (b, t) = (frames.dim_const(0).expect("batch"), frames.dim_const(1).expect("frames"));
    let (layers, p) = (predictor(model, head).lstm.len(), predictor(model, head).pred_hidden);
    let (h, c) = (Tensor::zeros(&[layers, b, p], DType::Float32), Tensor::zeros(&[layers, b, p], DType::Float32));
    let prev = Tensor::from_slice(prev).try_reshape([b as isize, 1]).expect("[B, 1]");
    let (g, _, _) = predictor(model, head).forward_parts(&prev, &h, &c).expect("the predictor");
    let mut log_probs = Vec::new();
    for lane in 0..b {
        for frame in [0, t / 2, t - 1] {
            log_probs.extend(
                joint(model, head)
                    .forward(
                        &frames.narrow(0, lane, 1).expect("a lane").narrow(1, frame, 1).expect("a frame"),
                        &g.narrow(0, lane, 1).expect("a lane"),
                    )
                    .expect("the joint")
                    .to_vec::<f32>()
                    .expect("read"),
            );
        }
    }
    log_probs
}

/// A state dict in the model's own layout is what the model loads: a model
/// writes back what it was given value for value, and its state dict loaded
/// into a fresh model is written back the same, encodes the same frames to
/// the bit, and scores them alike.
#[test_case(test_config(); "CTC")]
#[test_case(rnnt_test_config(); "RNN-T")]
fn a_state_dict_loads_into_the_same_model(config: GigaAmConfig) {
    let sd = random_state_dict(&config);
    let source = from_state_dict(&sd, &config, DType::Float32);
    let written = source.state_dict("");
    // What was loaded is what was given, key for key — save the blank's
    // embedding row, which the loader zeroes.
    assert_eq!(keys(&sd), keys(&written));
    for (key, value) in &sd {
        if !key.ends_with("predictor.embed") {
            assert_eq!(value.to_vec::<f32>().expect("read"), written[key].to_vec::<f32>().expect("read"), "{key}");
        }
    }
    let loaded = from_state_dict(&written, &config, DType::Float32);
    assert_same_state(&written, &loaded.state_dict(""));

    let mel = mel_tensor(
        &[signal(2, config.n_mels, 100), lane(&signal(3, config.n_mels, 60), config.n_mels, 0, 100)],
        config.n_mels,
        100,
    );
    let (source_out, loaded_out) = (
        source.encode(&mel, &lens(&[100, 60])).expect("encode"),
        loaded.encode(&mel, &lens(&[100, 60])).expect("encode"),
    );
    for (source_lane, loaded_lane) in lanes(&source_out).iter().zip(lanes(&loaded_out)) {
        assert_eq!(max_abs_delta(source_lane, &loaded_lane), 0.0, "the reloaded encoder gave other frames");
    }
    // The heads, over the frames as the heads read them.
    let (frames, again) =
        (source_out.try_transpose(1, 2).expect("[B, T, d]"), loaded_out.try_transpose(1, 2).expect("[B, T, d]"));
    for head in HeadName::ALL {
        let (a, b) = match &source.heads {
            Heads::Ctc { .. } => (ctc_log_probs(&source, head, &frames), ctc_log_probs(&loaded, head, &again)),
            Heads::Rnnt { .. } => {
                (rnnt_log_probs(&source, head, &frames, &[4, 2]), rnnt_log_probs(&loaded, head, &again, &[4, 2]))
            }
        };
        assert_eq!(a, b, "{head}: the reloaded head scored the frames otherwise");
        assert!(a.iter().any(|value| *value != 0.0), "{head}: the head scored nothing");
    }
}

/// The parameters a stack and the output norm keep on the host, and the
/// projection it stores unscaled, are what was loaded — to the bit at either
/// dtype, the values being exact in f16 — and are written back that way.
#[test_case(DType::Float32; "f32")]
#[test_case(DType::Float16; "f16")]
fn the_written_scalars_are_the_loaded_ones(dtype: DType) {
    let config = test_config();
    let mut sd = random_state_dict(&config);
    let residual_scales: [&[f32]; 3] = [&[-1.0, 0.25, 0.75], &[-0.5, 1.5], &[-1.0, 0.125, 0.375]];
    let input_scales = [0.75, 1.0, 1.25];
    for (s, scales) in residual_scales.iter().enumerate() {
        sd.insert(format!("encoder.stacks.{s}.residual_scales"), Tensor::from_slice(scales));
        sd.insert(format!("encoder.stacks.{s}.input_scale"), Tensor::from_slice([input_scales[s]]));
    }
    let scalar = |value: f32| Tensor::from_slice([value]).try_squeeze(None).expect("a 0-d scalar");
    sd.insert("encoder.out_norm.scale".into(), scalar(1.5));
    sd.insert("encoder.out_norm.eps".into(), scalar(0.25));
    let projection: Vec<f32> = (0..32 * 64).map(|i| (i % 17) as f32 / 8.0 - 1.0).collect();
    sd.insert(
        "encoder.stacks.1.proj.weight".into(),
        Tensor::from_slice(projection.clone()).try_reshape([32isize, 64]).expect("[dim, E·ds]"),
    );
    let read = |tensor: &Tensor| tensor.cast(DType::Float32).to_vec::<f32>().expect("read");
    let as_loaded = |values: &[f32]| read(&Tensor::from_slice(values).cast(dtype.clone()));

    let model = from_state_dict(&sd, &config, dtype.clone());
    for (s, scales) in residual_scales.iter().enumerate() {
        assert_eq!(model.encoder.stacks[s].residual_scales, *scales, "stack {s}'s residual scales");
        assert_eq!(model.encoder.stacks[s].input_scale, input_scales[s], "stack {s}'s input scale");
    }
    assert_eq!((model.encoder.out_norm.scale, model.encoder.out_norm.eps), (1.5, 0.25));
    assert_eq!(
        read(&model.encoder.stacks[1].proj.weight),
        as_loaded(&projection),
        "the projection is not kept as it was loaded"
    );

    let written = model.state_dict("");
    for (s, scales) in residual_scales.iter().enumerate() {
        assert_eq!(read(&written[&format!("encoder.stacks.{s}.residual_scales")]), *scales);
        assert_eq!(read(&written[&format!("encoder.stacks.{s}.input_scale")]), &[input_scales[s]]);
    }
    assert_eq!(
        written["encoder.out_norm.scale"].dims().unwrap(),
        Vec::<usize>::new(),
        "the output norm's scalars are written 0-d, as the checkpoint keeps them"
    );
    assert_eq!(read(&written["encoder.out_norm.scale"]), &[1.5]);
    assert_eq!(read(&written["encoder.out_norm.eps"]), &[0.25]);
    assert_eq!(read(&written["encoder.stacks.1.proj.weight"]), as_loaded(&projection));
}

/// `zero_the_input_scale` and `negate_the_residual_scales` of one stack.
type Scalars = fn(&mut StateDict, usize);

fn zero_the_input_scale(sd: &mut StateDict, stack: usize) {
    sd.insert(format!("encoder.stacks.{stack}.input_scale"), Tensor::from_slice([0.0]));
}

fn negate_the_residual_scales(sd: &mut StateDict, stack: usize) {
    let key = format!("encoder.stacks.{stack}.residual_scales");
    let negated = sd[&key].to_vec::<f32>().expect("read").iter().map(|scale| -scale).collect::<Vec<_>>();
    sd.insert(key, Tensor::from_slice(negated));
}

/// `input_scale` and `residual_scales` reach the encoding: the same mel
/// under two state dicts that differ only in a stack's `input_scale` — 1
/// against 0 — or only in its negated `residual_scales` encodes differently,
/// whatever the stack. A frame's RMS is bounded by the output norm, so the
/// drift is read in its terms: measured at 0.22 at the smallest, a frame's
/// own scale.
#[test_case(zero_the_input_scale; "an input scale of 0")]
#[test_case(negate_the_residual_scales; "negated residual scales")]
fn input_scale_and_residual_scales_reach_the_encoding(change: Scalars) {
    /// An order under the smallest drift measured.
    const CHANGED: f32 = 2e-2;

    let config = test_config();
    let (mel, lengths) = one_utterance(config.n_mels, 2);
    let reference = from_state_dict(&random_state_dict(&config), &config, DType::Float32);
    let reference = lanes(&reference.encode(&mel, &lengths).expect("encode")).remove(0);

    for stack in 0..config.encoder.stacks.len() {
        let mut sd = random_state_dict(&config);
        change(&mut sd, stack);
        let model = from_state_dict(&sd, &config, DType::Float32);
        let drift = max_abs_delta(&reference, &lanes(&model.encode(&mel, &lengths).expect("encode")).remove(0));
        assert!(drift > CHANGED, "stack {stack}: the scalars did not move the encoding ({drift})");
    }
}

/// The default loader is the f16 one.
#[test]
fn the_default_loader_runs_the_encoder_in_f16() {
    let config = test_config();
    let model = GigaAm::from_state_dict(&random_state_dict(&config), config, &Tokenizers::default()).expect("load");
    assert_eq!(model.encoder.input_dtype(), DType::Float16);
}

// ---------------------------------------------------------------------------
// Dtype policy
// ---------------------------------------------------------------------------

/// Every encoder float — the rotary tables included — loads in the encoder
/// dtype, realized once, so no call re-casts it; and the heads and the
/// language conditioning stay in f32, whatever the encoder's dtype. (The
/// host scalars are `f32` by construction, and are written back as such.)
#[test_case(test_config(), DType::Float16; "a CTC model in f16")]
#[test_case(test_config(), DType::BFloat16; "a CTC model in bf16")]
#[test_case(multilingual_test_config(), DType::BFloat16; "a language model in bf16")]
fn every_encoder_float_loads_in_the_encoder_dtype_and_nothing_else_does(config: GigaAmConfig, dtype: DType) {
    let model = from_state_dict(&random_state_dict(&config), &config, dtype.clone());
    assert_eq!(model.encoder.input_dtype(), dtype);
    let mut groups = BTreeSet::new();
    for (key, value) in model.state_dict("") {
        let group = key.split('.').next().expect("a grouped key").to_string();
        let expected = match group.as_str() {
            "encoder" => dtype.clone(),
            "heads" | "language" => DType::Float32,
            other => panic!("{key} is under neither the encoder, the heads nor the language ({other})"),
        };
        groups.insert(group);
        if !is_host_scalar(&key) {
            assert_eq!(value.dtype(), expected, "{key}");
        }
        assert!(value.buffer().is_some(), "{key} is left lazy: every call would re-cast it");
    }
    let mut expected = BTreeSet::from(["encoder".to_string(), "heads".to_string()]);
    if config.language.is_some() {
        expected.insert("language".to_string());
    }
    assert_eq!(groups, expected);
}

/// An encoder dtype that is not f16, bf16 or f32 is refused by `EncoderDtype::try_from`.
#[test_case(DType::Int32; "i32")]
#[test_case(DType::Int8; "i8")]
fn an_encoder_dtype_that_is_not_a_float_is_refused(requested: DType) {
    let err = EncoderDtype::try_from(requested.clone()).expect_err("an integer encoder dtype converted");
    assert!(matches!(&err, Error::EncoderDtype { dtype } if *dtype == requested), "{err:?}");
    assert!(err.to_string().contains("expected f16, bf16, or f32"), "{err}");
}

// ---------------------------------------------------------------------------
// What a checkpoint may not be
// ---------------------------------------------------------------------------

/// A corruption of a state dict, one per row of the table below.
type Corrupt = fn(&mut StateDict);

fn full(shape: &[usize]) -> Tensor {
    Tensor::full(shape, 0.0f32, DType::Float32)
}

/// `sd[key]` in `dtype`, realized: as a checkpoint stores a reduced-precision
/// tensor.
fn recast(sd: &mut StateDict, key: &str, dtype: DType) {
    let cast = sd[key].cast(dtype.clone()).contiguous();
    cast.realize().expect("realize the cast");
    assert_eq!(cast.dtype(), dtype);
    sd.insert(key.into(), cast);
}

fn ctc_weight_a_class_short(sd: &mut StateDict) {
    sd.insert("heads.e2e.weight".into(), full(&[E2E_CLASSES - 1, 32, 1]));
}

fn ctc_weight_narrower_than_the_encoder(sd: &mut StateDict) {
    sd.insert("heads.e2e.weight".into(), full(&[E2E_CLASSES, 16, 1]));
}

fn ctc_bias_a_class_short(sd: &mut StateDict) {
    sd.insert("heads.e2e.bias".into(), full(&[E2E_CLASSES - 1]));
}

fn raw_ctc_weight_a_class_past(sd: &mut StateDict) {
    sd.insert("heads.raw.weight".into(), full(&[RAW_CLASSES + 1, 32, 1]));
}

fn an_encoder_weight_of_another_shape(sd: &mut StateDict) {
    sd.insert("encoder.stacks.0.proj.weight".into(), full(&[32, 16]));
}

fn a_rotary_table_of_another_length(sd: &mut StateDict) {
    sd.insert("encoder.rope.0.cos".into(), full(&[1, 1, 32, 8]));
}

fn a_scalar_as_a_vector(sd: &mut StateDict) {
    sd.insert("encoder.out_norm.scale".into(), full(&[1]));
}

fn a_ctc_head_in_f16(sd: &mut StateDict) {
    recast(sd, "heads.e2e.weight", DType::Float16);
}

fn an_rnnt_head_in_bf16(sd: &mut StateDict) {
    recast(sd, "heads.raw.predictor.embed", DType::BFloat16);
}

fn the_language_in_f16(sd: &mut StateDict) {
    recast(sd, "language.embedding.weight", DType::Float16);
}

fn a_film_projection_of_another_width(sd: &mut StateDict) {
    sd.insert("encoder.stacks.0.film.1.weight".into(), full(&[64, 32]));
}

fn an_unknown_key(sd: &mut StateDict) {
    sd.insert("foo.bar".into(), full(&[1]));
}

/// A key of the v3 model's own layout, which this one keeps nothing of.
fn a_key_of_another_layout(sd: &mut StateDict) {
    sd.insert("subsampling.conv1_weight".into(), full(&[1]));
}

fn a_missing_key(sd: &mut StateDict) {
    sd.remove("heads.raw.bias");
}

fn a_missing_rotary_table(sd: &mut StateDict) {
    sd.remove("encoder.rope.0.sin");
}

/// Nothing loads from a state dict that is not the model's: every key the
/// model keeps is looked for, with its shape and — outside the encoder, which
/// alone takes the encoder dtype — in f32; a key it does not keep refuses the
/// load as well. The refusal names the key and what is wrong with it, before
/// anything is read.
#[test_case(test_config(), ctc_weight_a_class_short, "heads.e2e.weight is [19, 32, 1] in the state dict and [20, 32, 1] in the model"; "a CTC weight a class short")]
#[test_case(test_config(), ctc_weight_narrower_than_the_encoder, "heads.e2e.weight is [20, 16, 1] in the state dict and [20, 32, 1] in the model"; "a CTC weight narrower than the encoder")]
#[test_case(test_config(), ctc_bias_a_class_short, "heads.e2e.bias is [19] in the state dict and [20] in the model"; "a CTC bias a class short")]
#[test_case(test_config(), raw_ctc_weight_a_class_past, "heads.raw.weight is [8, 32, 1] in the state dict and [7, 32, 1] in the model"; "the raw CTC weight a class past")]
#[test_case(test_config(), an_encoder_weight_of_another_shape, "encoder.stacks.0.proj.weight is [32, 16] in the state dict and [32, 32] in the model"; "an encoder weight of another shape")]
#[test_case(test_config(), a_rotary_table_of_another_length, "encoder.rope.0.cos is [1, 1, 32, 8] in the state dict and [1, 1, 64, 8] in the model"; "a rotary table of another length")]
#[test_case(test_config(), a_scalar_as_a_vector, "encoder.out_norm.scale is [1] in the state dict and [] in the model"; "a scalar given as a vector")]
#[test_case(test_config(), a_ctc_head_in_f16, "heads.e2e.weight is Scalar(Float16) in the state dict; outside the encoder computes f32"; "a CTC head in f16")]
#[test_case(rnnt_test_config(), an_rnnt_head_in_bf16, "heads.raw.predictor.embed is Scalar(BFloat16) in the state dict; outside the encoder computes f32"; "an RNN-T head in bf16")]
#[test_case(multilingual_test_config(), the_language_in_f16, "language.embedding.weight is Scalar(Float16) in the state dict; outside the encoder computes f32"; "the language embedding in f16")]
#[test_case(multilingual_test_config(), a_film_projection_of_another_width, "encoder.stacks.0.film.1.weight is [64, 32] in the state dict and [64, 16] in the model"; "a FiLM projection of another width")]
#[test_case(test_config(), an_unknown_key, "the state dict keeps \"foo.bar\", which this model does not"; "an unknown key")]
#[test_case(test_config(), a_key_of_another_layout, "the state dict keeps \"subsampling.conv1_weight\", which this model does not"; "a key of another layout")]
#[test_case(test_config(), a_missing_key, "the state dict keeps no \"heads.raw.bias\""; "a missing key")]
#[test_case(test_config(), a_missing_rotary_table, "the state dict keeps no \"encoder.rope.0.sin\""; "a missing rotary table")]
fn a_state_dict_that_is_not_the_models_is_refused_naming_what_is_wrong(
    config: GigaAmConfig,
    corrupt: Corrupt,
    message: &str,
) {
    let mut sd = random_state_dict(&config);
    corrupt(&mut sd);
    let err = GigaAm::from_state_dict(&sd, config, &Tokenizers::default())
        .err()
        .unwrap_or_else(|| panic!("{message} was accepted"));
    assert!(matches!(err, Error::CheckpointConfig { .. }), "{err:?}");
    assert_eq!(err.to_string(), format!("checkpoint/config mismatch: {message}"));
}

/// An encoder tensor in f16, as the checkpoints store the encoder, is no
/// corruption: the encoder takes the encoder dtype.
#[test]
fn an_f16_encoder_tensor_loads() {
    let config = test_config();
    let mut sd = random_state_dict(&config);
    recast(&mut sd, "encoder.stacks.0.proj.weight", DType::Float16);
    let model = GigaAm::from_state_dict(&sd, config, &Tokenizers::default()).expect("the encoder may come in f16");
    assert_eq!(model.encoder.input_dtype(), DType::Float16);
}

/// An RNN-T vocabulary must leave the blank the class after its last piece:
/// the config's own, where no SentencePiece model is read over it.
#[test_case(HeadName::E2e, 3, "heads.e2e: vocabulary length + 1 (4) != num_classes (5)"; "a piece short")]
#[test_case(HeadName::Raw, 5, "heads.raw: vocabulary length + 1 (6) != num_classes (5)"; "a piece past the blank")]
fn an_rnnt_vocabulary_must_leave_the_blank_a_class(head: HeadName, pieces: usize, needle: &str) {
    let mut config = rnnt_test_config();
    let sd = random_state_dict(&config);
    let (e2e, raw) = config.heads.rnnt_mut().expect("RNN-T heads");
    pick_mut(head, e2e, raw).vocab =
        VocabSource::Resolved((0..pieces).map(|piece| piece.to_string()).collect::<Vec<_>>().into());
    let err = GigaAm::from_state_dict(&sd, config, &Tokenizers::default())
        .err()
        .expect("a vocabulary of {pieces} pieces loaded");
    assert!(matches!(err, Error::DecoderConfig { .. }), "{err:?}");
    assert!(err.to_string().contains(needle), "{err}");
}

/// The v1–v3 checkpoints are not placed: their keys are named, so nobody
/// loads one and reads a missing key.
#[test_case("head.decoder_layers.0.weight"; "a v3 CTC head")]
#[test_case("encoder.layers.0.norm.weight"; "the v3 Conformer's layers")]
#[test_case("encoder.pre_encode.conv.0.weight"; "the v3 subsampling")]
fn v1_to_v3_checkpoint_keys_are_refused(key: &str) {
    let config = test_config();
    let mut sd = random_state_dict(&config);
    sd.insert(key.into(), Tensor::from_slice(vec![0.0f32; 4]));
    let err =
        GigaAm::from_state_dict(&sd, config, &Tokenizers::default()).err().unwrap_or_else(|| panic!("{key} loaded"));
    assert!(matches!(err, Error::CheckpointConfig { .. }), "{err:?}");
    let message = err.to_string();
    assert!(message.contains(key) && message.contains("v1–v3"), "{message}");
}

/// The heads are of one kind: a model's answer for that kind alone.
#[test]
fn a_models_heads_answer_for_their_kind_alone() {
    let (ctc, rnnt) = (random_model(&test_config()), random_model(&rnnt_test_config()));
    assert!(ctc.heads.as_ctc().is_some() && ctc.heads.as_rnnt().is_none());
    assert!(rnnt.heads.as_rnnt().is_some() && rnnt.heads.as_ctc().is_none());
    for head in HeadName::ALL {
        assert!(ctc.heads.ctc(head).is_some());
        assert!(ctc.heads.rnnt(head).is_none());
        assert!(rnnt.heads.rnnt(head).is_some());
        assert!(rnnt.heads.ctc(head).is_none());
    }
}

// ---------------------------------------------------------------------------
// Vocabularies
// ---------------------------------------------------------------------------

/// A SentencePiece model of `pieces`: the protobuf `ModelProto`, whose field
/// 1 repeats a `SentencePiece { string piece = 1; Type type = 3; }`. A type
/// of 1 is `NORMAL`, 2 `UNKNOWN`, 4 `USER_DEFINED`.
fn sentencepiece_model(pieces: &[(&str, u8)]) -> Vec<u8> {
    fn varint(mut value: usize, out: &mut Vec<u8>) {
        while value >= 0x80 {
            out.push((value as u8 & 0x7f) | 0x80);
            value >>= 7;
        }
        out.push(value as u8);
    }
    let mut model = Vec::new();
    for &(piece, kind) in pieces {
        let mut sentence_piece = vec![0x0a];
        varint(piece.len(), &mut sentence_piece);
        sentence_piece.extend_from_slice(piece.as_bytes());
        sentence_piece.extend_from_slice(&[0x18, kind]);
        model.push(0x0a);
        varint(sentence_piece.len(), &mut model);
        model.extend_from_slice(&sentence_piece);
    }
    model
}

/// The SentencePiece models' pieces and type metadata are read over the
/// config's vocabularies, head by head, into the loaded model's config.
#[test]
fn tokenizers_read_the_vocabularies_over_the_configs() {
    let (e2e_model, raw_model) = (temp_path("e2e", "model"), temp_path("raw", "model"));
    std::fs::write(&e2e_model, sentencepiece_model(&[("<0xC3>", 6), ("▁а", 1), ("▁б", 1), ("▁", 4)])).unwrap();
    std::fs::write(&raw_model, sentencepiece_model(&[("д", 1), ("е", 1), (" ", 1), ("ж", 1)])).unwrap();
    let mut config = rnnt_test_config();
    let (e2e, raw) = config.heads.rnnt_mut().expect("RNN-T heads");
    e2e.vocab = VocabSource::ModelFile("e2e.model".into());
    raw.vocab = VocabSource::ModelFile("raw.model".into());

    let model = GigaAm::from_state_dict(
        &random_state_dict(&config),
        config.clone(),
        &Tokenizers::new(Some(&e2e_model), Some(&raw_model)),
    )
    .expect("load");
    let (e2e, raw) = model.config.heads.rnnt().expect("RNN-T heads");
    let e2e_vocab = e2e.vocabulary().expect("resolved e2e vocab");
    let raw_vocab = raw.vocabulary().expect("resolved raw vocab");
    assert_eq!(e2e_vocab.get(0), Some(&svod_arch::rnnt::Piece::byte("<0xC3>")));
    assert_eq!(e2e_vocab.detokenize([0, 0]), "��");
    assert_eq!(
        e2e_vocab.pieces().iter().map(|piece| piece.text.as_str()).collect::<Vec<_>>(),
        ["<0xC3>", "▁а", "▁б", "▁"]
    );
    assert_eq!(raw_vocab.pieces().iter().map(|piece| piece.text.as_str()).collect::<Vec<_>>(), ["д", "е", " ", "ж"]);
    // The config handed in is not the one edited.
    assert!(config.heads.rnnt().expect("RNN-T heads").0.vocabulary().is_none());

    // A head without its model fails naming the missing model file.
    for (tokenizers, needle) in [
        (Tokenizers::new(Some(&e2e_model), None), "heads.raw: SentencePiece model \"raw.model\" was not provided"),
        (Tokenizers::new(None, Some(&raw_model)), "heads.e2e: SentencePiece model \"e2e.model\" was not provided"),
    ] {
        let err = GigaAm::from_state_dict(&random_state_dict(&config), config.clone(), &tokenizers)
            .err()
            .expect("a head without its model loaded");
        assert!(matches!(err, Error::DecoderConfig { .. }) && err.to_string().contains(needle), "{err:?}");
    }
    // A model a piece short of the classes.
    let short = temp_path("short", "model");
    std::fs::write(&short, sentencepiece_model(&[("д", 1), ("е", 1), (" ", 1)])).unwrap();
    let err = GigaAm::from_state_dict(
        &random_state_dict(&config),
        config.clone(),
        &Tokenizers::new(Some(&e2e_model), Some(&short)),
    )
    .err()
    .expect("a short model loaded");
    assert!(
        matches!(err, Error::DecoderConfig { .. })
            && err.to_string().contains("heads.raw: vocabulary length + 1 (4) != num_classes (5)"),
        "{err:?}"
    );
    // A model that is not there.
    let missing = temp_path("missing", "model");
    let err = GigaAm::from_state_dict(
        &random_state_dict(&config),
        config,
        &Tokenizers::new(Some(&e2e_model), Some(&missing)),
    )
    .err()
    .expect("a missing model loaded");
    assert!(
        matches!(err, Error::DecoderConfig { .. }) && err.to_string().contains(&missing.display().to_string()),
        "{err:?}"
    );
    for file in [e2e_model, raw_model, short] {
        std::fs::remove_file(file).unwrap();
    }
}

#[test]
fn checkpoint_dir_fails_naming_missing_sentencepiece_model() {
    let dir = temp_path("dir_missing_sp", "d");
    std::fs::create_dir_all(&dir).unwrap();
    let config_json = serde_json::json!({
        "cfg": {
            "preprocessor": { "features": 64, "sample_rate": 16000, "n_fft": 320, "hop_length": 160, "win_length": 320, "center": false },
            "encoder": {
                "_target_": "gigaam.encoder.ZapformerEncoder",
                "in_channels": 64,
                "embed_dim": 32,
                "frontend_channels": [4, 8, 16],
                "causal_frontend": true,
                "encoder_dim": [32],
                "num_encoder_layers": [1],
                "num_heads": [2],
                "query_head_dim": [16],
                "value_head_dim": [16],
                "feedforward_multiple": [4],
                "conv_params": [5],
                "downsampling_factor": [1],
                "activation": "silu",
                "max_seq_len": 64
            },
            "heads": {
                "e2e": { "_target_": "gigaam.decoder.RNNTHead", "decoder": { "pred_hidden": 8, "pred_rnn_layers": 1 }, "joint": { "enc_hidden": 32, "joint_hidden": 8, "num_classes": 5 } },
                "raw": { "_target_": "gigaam.decoder.RNNTHead", "decoder": { "pred_hidden": 8, "pred_rnn_layers": 1 }, "joint": { "enc_hidden": 32, "joint_hidden": 8, "num_classes": 5 } }
            },
            "decodings": {
                "e2e": { "_target_": "gigaam.decoding.RNNTGreedyDecoding", "model_path": "sub/e2e.model" },
                "raw": { "_target_": "gigaam.decoding.RNNTGreedyDecoding", "model_path": "raw.model" }
            }
        }
    });
    std::fs::write(dir.join("config.json"), config_json.to_string()).unwrap();
    let cfg = GigaAmConfig::from_json(&dir.join("config.json")).unwrap();
    let sd = random_state_dict(&cfg);
    let data: Vec<(String, Vec<usize>, Vec<u8>)> = sd
        .iter()
        .map(|(k, t)| {
            let dims = t.dims().unwrap();
            let vals = t.cast(DType::Float32).to_vec::<f32>().unwrap();
            let raw: Vec<u8> = bytemuck::cast_slice(&vals).to_vec();
            (k.clone(), dims, raw)
        })
        .collect();
    let views: std::collections::HashMap<String, safetensors::tensor::TensorView<'_>> = data
        .iter()
        .map(|(k, dims, raw)| {
            (k.clone(), safetensors::tensor::TensorView::new(safetensors::Dtype::F32, dims.clone(), raw).unwrap())
        })
        .collect();
    let bytes = safetensors::serialize(&views, None).unwrap();
    std::fs::write(dir.join(LoadOpts::WEIGHTS), bytes).unwrap();

    let err =
        GigaAm::load(Checkpoint::Dir(&dir), LoadOpts::default()).err().expect("missing SentencePiece model must fail");
    let expected_path = dir.join("e2e.model");
    assert!(
        matches!(err, Error::DecoderConfig { .. }) && err.to_string().contains(&expected_path.display().to_string()),
        "{err}"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

/// `Tokenizers::default` is no model for either head; `get` hands a head its own.
#[test]
fn tokenizers_default_to_no_model() {
    let (none, default) = (Tokenizers::new(None, None), Tokenizers::default());
    assert!(none.e2e.is_none() && none.raw.is_none());
    assert!(default.e2e.is_none() && default.raw.is_none());
    let path = PathBuf::from("e2e.model");
    let tokenizers = Tokenizers::new(Some(&path), None);
    assert_eq!(tokenizers.get(HeadName::E2e), Some(path.as_path()));
    assert_eq!(tokenizers.get(HeadName::Raw), None);
}

/// The blank's embedding row is what the predictor starts an utterance from,
/// as the empty prefix: zeroed at load, however the checkpoint has it, and
/// zero in a model of random weights.
#[test]
fn the_loaded_blank_embedding_row_is_zero() {
    let config = rnnt_test_config();
    let mut sd = random_state_dict(&config);
    for head in HeadName::ALL {
        let mut embed = sd[&format!("heads.{head}.predictor.embed")].to_vec::<f32>().expect("read");
        embed[(RNNT_CLASSES - 1) * RNNT_HIDDEN..].fill(7.0);
        sd.insert(
            format!("heads.{head}.predictor.embed"),
            Tensor::from_slice(embed)
                .try_reshape([RNNT_CLASSES as isize, RNNT_HIDDEN as isize])
                .expect("[classes, hidden]"),
        );
    }
    let check = |model: &GigaAm| {
        for head in HeadName::ALL {
            let embed = predictor(model, head).embed.to_vec::<f32>().expect("read");
            assert_eq!(predictor(model, head).blank_id, RNNT_CLASSES - 1);
            assert!(
                embed[(RNNT_CLASSES - 1) * RNNT_HIDDEN..].iter().all(|value| *value == 0.0),
                "{head}: the blank's row is not zero"
            );
            assert!(
                embed[..(RNNT_CLASSES - 1) * RNNT_HIDDEN].iter().any(|value| *value != 0.0),
                "{head}: every row is zero"
            );
        }
    };
    check(&from_state_dict(&sd, &config, DType::Float32));
    check(&GigaAm::with_random_weights(config).expect("random weights"));
}

// ---------------------------------------------------------------------------
// Chunking and the front end
// ---------------------------------------------------------------------------

/// RN-T benefits from the target-split and names its tuned target; CTC,
/// not autoregressive, does not.
#[test]
fn rnnt_recommends_a_chunk_target_and_ctc_none() {
    assert_eq!(random_model(&rnnt_test_config()).recommended_chunk_secs(), Some(TUNED_TARGET_SECS));
    assert_eq!(random_model(&test_config()).recommended_chunk_secs(), None);
}

/// The model's front end is the checkpoints': 16 kHz log-mel, 64 bins, a
/// 20 ms Hann window every 10 ms, uncentered, HTK, un-normalized.
#[test]
fn the_mel_front_end_is_the_checkpoints() {
    let mel = random_model(&test_config()).mel_spectrogram();
    let config = mel.config();
    assert_eq!(
        (config.sample_rate, config.n_mels, config.n_fft, config.hop_length, config.win_length),
        (16000, 64, 320, 160, 320)
    );
    assert!(!config.center, "NeMo's preprocessor does not center its windows");
    assert_eq!(config.mel_scale, MelScale::Htk);
    assert!(config.periodic);
    assert_eq!(config.pad_mode, PadMode::Reflect);
    assert_eq!(config.preemphasis, None);
}

// ---------------------------------------------------------------------------
// Module scopes
// ---------------------------------------------------------------------------

/// The encoder over one utterance under origin capture: its module paths and
/// the model that produced them.
fn captured(config: &GigaAmConfig) -> (BTreeSet<String>, GigaAm) {
    let _capture = origin::capture_for_thread(true);
    let model = random_model(config);
    let (mel, lengths) = one_utterance(config.n_mels, 2);
    let out = model.encoder.forward_batch(&mel, &lengths, None).expect("the encoder's forward");
    (module_paths(&out), model)
}

/// Every scope the encoder opens is a state-dict prefix of its own, and every
/// weight is built under the scope that owns it.
#[test]
fn encoder_scopes_mirror_the_state_dict() {
    let config = test_config();
    let (paths, model) = captured(&config);
    assert_paths_are_state_dict_prefixes(&paths, &keys(&model.encoder.state_dict("")));
    // The composite scopes are there, not only the leaves.
    for expected in [
        "frontend",
        "frontend.convnext",
        "frontend.convnext.depthwise_conv",
        "frontend.out",
        "stacks.0",
        "stacks.0.proj",
        "stacks.0.layers.0",
        "stacks.0.layers.0.feed_forward1",
        "stacks.0.layers.0.feed_forward1.in_proj",
        "stacks.0.layers.0.self_attn",
        "stacks.0.layers.0.self_attn.in_norm",
        "stacks.0.layers.0.conv_module",
        "stacks.0.layers.0.conv_module.depthwise_conv",
        "stacks.0.layers.0.norm",
        "stacks.1.layers.0.self_attn.qk_in_proj",
        "stacks.2.layers.1.feed_forward2.out_proj",
        "out_norm",
    ] {
        assert!(paths.contains(expected), "missing {expected} in {paths:?}");
    }
}

/// Structurally identical layers do not collapse onto one origin: every
/// layer opens its own scopes, of the same shape as its twins', and a layer
/// without a convolution opens none of the convolution's.
#[test]
fn layers_get_distinct_scopes() {
    let config = test_config();
    let (paths, _) = captured(&config);
    let scopes_of = |layer: &str| -> BTreeSet<String> {
        paths
            .iter()
            .filter(|path| path.starts_with(&format!("{layer}.")))
            .map(|path| path[layer.len() + 1..].to_string())
            .collect()
    };
    let layers: Vec<(String, BTreeSet<String>)> = (0..config.encoder.stacks.len())
        .flat_map(|s| (0..config.encoder.stacks[s].layers).map(move |l| format!("stacks.{s}.layers.{l}")))
        .map(|layer| {
            let scopes = scopes_of(&layer);
            (layer, scopes)
        })
        .collect();
    // Every path under a layer belongs to one of the layers.
    // Every path that names the layers names one of them.
    let stray: Vec<&String> = paths
        .iter()
        .filter(|path| {
            path.contains(".layers")
                && !layers.iter().any(|(layer, _)| {
                    path.as_str().strip_prefix(layer).is_some_and(|rest| rest.is_empty() || rest.starts_with('.'))
                })
        })
        .collect();
    assert!(stray.is_empty(), "paths under no layer: {stray:?}");
    for (layer, scopes) in &layers {
        assert!(!scopes.is_empty(), "{layer} opened no scope: {paths:?}");
    }

    // The two layers of the first stack, and the two of the last, which has its shape.
    let twins = [&layers[0], &layers[1], &layers[3], &layers[4]];
    for (a, b) in twins.iter().zip(twins.iter().skip(1)) {
        assert_eq!(a.1, b.1, "{} and {} are twins but open different scopes", a.0, b.0);
    }
    assert!(
        twins[0].1.iter().any(|scope| scope.starts_with("conv_module."))
            && twins[0].1.iter().any(|scope| scope.starts_with("feed_forward2."))
    );
    // The downsampling stack's layer has no convolution.
    let bare = &layers[2];
    assert!(!bare.1.is_empty());
    assert!(
        bare.1.iter().all(|scope| !scope.starts_with("conv_module") && !scope.starts_with("feed_forward2")),
        "{} opens a convolution's scopes: {:?}",
        bare.0,
        bare.1
    );
}

/// Off by default: an encoder built outside a capture carries no module path.
#[test]
fn capture_is_off_by_default() {
    assert!(!origin::enabled(), "origin capture is on by default: is SVOD_ORIGIN set?");
    let config = test_config();
    let model = random_model(&config);
    let (mel, lengths) = one_utterance(config.n_mels, 2);
    let out = model.encoder.forward_batch(&mel, &lengths, None).expect("the encoder's forward");
    assert!(module_paths(&out).is_empty());
}
