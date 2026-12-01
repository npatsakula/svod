//! Checkpoint keys to the model's layout: where every key a v4 checkpoint
//! carries lands, what is dropped as derived, what is refused, and that a
//! checkpoint laid out as the checkpoints are loads to the model's own state.

use std::collections::BTreeSet;

use svod_tensor::Tensor;
use svod_tensor::nn::Module as _;
use test_case::test_case;

use super::*;
use crate::gigaam::remap::remap_checkpoint;
use crate::state::StateDict;

fn fake() -> Tensor {
    Tensor::from_slice([0.0f32; 8])
}

/// A state dict over `keys`, every tensor the same.
fn checkpoint(keys: &[&str]) -> StateDict {
    keys.iter().map(|key| (key.to_string(), fake())).collect()
}

/// Where a checkpoint of `keys` lands under `config`.
fn placed(keys: &[&str], config: &GigaAmConfig) -> BTreeSet<String> {
    remap_checkpoint(checkpoint(keys), config).expect("the keys are placed").into_keys().collect()
}

/// The encoder's own bank of the rotary table of head width `width`, which
/// every stack reads.
fn rope_keys(width: usize) -> [String; 2] {
    ["cos", "sin"].map(|part| format!("model.encoder.encoder.rope_bank.tables.ed{width}_S10000_b10000.{part}"))
}

/// A stack's copy of the bank: the same table saved again.
fn stack_rope_key(stack: usize, width: usize, part: &str) -> String {
    format!("model.encoder.encoder.encoders.{stack}.rope_bank.tables.ed{width}_S10000_b10000.{part}")
}

/// The front end's filterbank and window, which the model derives itself.
fn featurizer_keys() -> [String; 2] {
    [
        "model.preprocessor.featurizer.0.mel_scale.fb".to_string(),
        "model.preprocessor.featurizer.0.spectrogram.window".to_string(),
    ]
}

/// A config whose stacks name the head widths `widths`, in that order. Only
/// the stacks' head widths and layer counts matter to the keys.
fn config_of_widths(widths: &[usize]) -> GigaAmConfig {
    let mut config = test_config();
    config.encoder.stacks = widths
        .iter()
        .map(|&head_dim| StackConfig {
            downsample: 1,
            dim: 32,
            layers: 1,
            heads: 2,
            head_dim,
            ffn_multiple: 4,
            conv_kernel: 0,
        })
        .collect();
    config
}

/// Every key of §2.4, to where the model keeps it.
#[test]
fn every_checkpoint_key_lands_in_the_models_layout() {
    let table = [
        ("model.encoder.encoder_embed.conv1.weight", "encoder.frontend.conv1.weight"),
        ("model.encoder.encoder_embed.conv2.bias", "encoder.frontend.conv2.bias"),
        ("model.encoder.encoder_embed.conv3.weight", "encoder.frontend.conv3.weight"),
        ("model.encoder.encoder_embed.convnext.depthwise_conv.bias", "encoder.frontend.convnext.depthwise_conv.bias"),
        (
            "model.encoder.encoder_embed.convnext.pointwise_conv1.weight",
            "encoder.frontend.convnext.pointwise_conv1.weight",
        ),
        (
            "model.encoder.encoder_embed.convnext.pointwise_conv2.weight",
            "encoder.frontend.convnext.pointwise_conv2.weight",
        ),
        ("model.encoder.encoder_embed.out.bias", "encoder.frontend.out.bias"),
        ("model.encoder.encoder.out_norm.scale", "encoder.out_norm.scale"),
        ("model.encoder.encoder.out_norm.eps", "encoder.out_norm.eps"),
        ("model.encoder.encoder.rope_bank.tables.ed16_S10000_b10000.cos", "encoder.rope.0.cos"),
        ("model.encoder.encoder.rope_bank.tables.ed16_S10000_b10000.sin", "encoder.rope.0.sin"),
        ("model.encoder.encoder.encoders.0.proj.weight", "encoder.stacks.0.proj.weight"),
        ("model.encoder.encoder.encoders.0.residual_scales", "encoder.stacks.0.residual_scales"),
        ("model.encoder.encoder.encoders.2.input_scale", "encoder.stacks.2.input_scale"),
        (
            "model.encoder.encoder.encoders.1.layers.0.feed_forward1.in_proj.bias",
            "encoder.stacks.1.layers.0.feed_forward1.in_proj.bias",
        ),
        (
            "model.encoder.encoder.encoders.0.layers.1.self_attn.in_norm.weight",
            "encoder.stacks.0.layers.1.self_attn.in_norm.weight",
        ),
        (
            "model.encoder.encoder.encoders.2.layers.1.self_attn.qk_in_proj.weight",
            "encoder.stacks.2.layers.1.self_attn.qk_in_proj.weight",
        ),
        (
            "model.encoder.encoder.encoders.0.layers.0.conv_module.weighted_mean.weights",
            "encoder.stacks.0.layers.0.conv_module.weighted_mean.weights",
        ),
        ("model.encoder.encoder.encoders.2.layers.1.norm.weight", "encoder.stacks.2.layers.1.norm.weight"),
        ("model.heads.e2e.decoder_layers.0.weight", "heads.e2e.weight"),
        ("model.heads.raw.decoder_layers.0.bias", "heads.raw.bias"),
        ("model.heads.e2e.decoder.embed.weight", "heads.e2e.predictor.embed"),
        ("model.heads.e2e.decoder.lstm.weight_ih_l0", "heads.e2e.predictor.lstm.0.w_ih"),
        ("model.heads.raw.decoder.lstm.weight_hh_l1", "heads.raw.predictor.lstm.1.w_hh"),
        ("model.heads.raw.decoder.lstm.bias_ih_l1", "heads.raw.predictor.lstm.1.b_ih"),
        ("model.heads.raw.decoder.lstm.bias_hh_l0", "heads.raw.predictor.lstm.0.b_hh"),
        ("model.heads.e2e.joint.enc.weight", "heads.e2e.joint.enc_w"),
        ("model.heads.e2e.joint.enc.bias", "heads.e2e.joint.enc_b"),
        ("model.heads.raw.joint.pred.weight", "heads.raw.joint.pred_w"),
        ("model.heads.raw.joint.pred.bias", "heads.raw.joint.pred_b"),
        ("model.heads.e2e.joint.joint_net.1.weight", "heads.e2e.joint.out_w"),
        ("model.heads.raw.joint.joint_net.1.bias", "heads.raw.joint.out_b"),
        ("model.language_embedding.weight", "language.embedding.weight"),
        ("model.language_fusion.kernel.0.weight", "language.fusion.in_proj.weight"),
        ("model.language_fusion.kernel.3.bias", "language.fusion.out_proj.bias"),
    ];
    let (source, expected): (Vec<&str>, BTreeSet<String>) =
        table.iter().map(|&(from, to)| (from, to.to_string())).unzip();
    assert_eq!(placed(&source, &test_config()), expected);
}

/// The FiLM projections are keyed by a layer's index over every stack in the
/// checkpoint, by its index in its own stack in the model.
#[test_case(0, "encoder.stacks.0.film.0"; "the first layer")]
#[test_case(1, "encoder.stacks.0.film.1"; "the last of the first stack")]
#[test_case(2, "encoder.stacks.1.film.0"; "the downsampling stack's only layer")]
#[test_case(3, "encoder.stacks.2.film.0"; "the first of the last stack")]
#[test_case(4, "encoder.stacks.2.film.1"; "the last layer")]
fn film_projections_are_keyed_by_their_stack(layer: usize, expected: &str) {
    let source: Vec<String> =
        ["weight", "bias"].map(|param| format!("model.encoder.language_film.projections.{layer}.{param}")).to_vec();
    let source: Vec<&str> = source.iter().map(String::as_str).collect();
    let expected: BTreeSet<String> = ["weight", "bias"].map(|param| format!("{expected}.{param}")).into();
    assert_eq!(placed(&source, &multilingual_test_config()), expected);
}

/// The front end's filterbank and window, which the model derives, are
/// dropped, and so is a stack's copy of the rotary tables, the encoder's own
/// bank saved again — of any width; the bank itself is placed.
#[test]
fn derived_tensors_are_dropped_and_the_rest_is_placed() {
    let mut source = featurizer_keys().to_vec();
    for stack in 0..3 {
        for part in ["cos", "sin"] {
            source.push(stack_rope_key(stack, 16, part));
            source.push(stack_rope_key(stack, 32, part));
        }
    }
    let kept = [rope_keys(16)[0].clone(), rope_keys(16)[1].clone(), "model.encoder.encoder.out_norm.eps".to_string()];
    source.extend(kept.iter().cloned());
    let source: Vec<&str> = source.iter().map(String::as_str).collect();
    let placed = placed(&source, &multilingual_test_config());
    assert_eq!(
        placed,
        BTreeSet::from([
            "encoder.rope.0.cos".to_string(),
            "encoder.rope.0.sin".to_string(),
            "encoder.out_norm.eps".to_string()
        ])
    );
}

/// The rotary tables are the encoder's own bank, one per head width, keyed
/// by the width's first appearance among the stacks.
#[test]
fn rotary_tables_land_by_head_width_in_the_stacks_order() {
    let config = config_of_widths(&[32, 16, 32, 64, 16]);
    for (width, rope) in [(32usize, 0usize), (16, 1), (64, 2)] {
        let keys = rope_keys(width);
        let source: Vec<&str> = keys.iter().map(String::as_str).collect();
        let expected = BTreeSet::from([format!("encoder.rope.{rope}.cos"), format!("encoder.rope.{rope}.sin")]);
        assert_eq!(placed(&source, &config), expected, "width {width}");
    }
}

/// A rotary table of a head width the encoder has no stack of is no key of
/// this model's, nor is a table the bank does not hold.
#[test_case("model.encoder.encoder.rope_bank.tables.ed32_S10000_b10000.cos"; "a wider head")]
#[test_case("model.encoder.encoder.rope_bank.tables.ed64_S10000_b10000.sin"; "a widest head")]
#[test_case("model.encoder.encoder.rope_bank.tables.ed8_S10000_b10000.cos"; "a narrower head")]
#[test_case("model.encoder.encoder.rope_bank.tables.edx16_S10000_b10000.cos"; "a width that is not a number")]
#[test_case("model.encoder.encoder.rope_bank.tables.ed16_S10000_b10000.tan"; "neither a cosine nor a sine")]
#[test_case("model.encoder.encoder.rope_bank.tables.ed16"; "a table without its part")]
#[test_case("model.encoder.encoder.rope_bank.tables"; "the bank without a table")]
#[test_case("model.encoder.encoder.rope_bank"; "the bank alone")]
#[test_case("model.encoder.encoder.rope_bank.tables.ed16_S10000_b10000.cos.extra"; "a table's part with a tail")]
fn a_rotary_table_the_encoder_does_not_hold_is_refused(key: &str) {
    assert_refused(key, &test_config());
}

/// A key this model does not know is refused, never skipped: a module of a
/// later checkpoint, a part that holds nothing, a key without the model's
/// prefix.
#[test_case("model.some_new_module.weight"; "a module of a later checkpoint")]
#[test_case("model.heads.e2e.joint.joint_net.0.weight"; "the joint's ReLU, which holds nothing")]
#[test_case("model.heads.e2e.joint.joint_net.2.weight"; "past the joint's output")]
#[test_case("model.heads.e2e.decoder"; "a module without a parameter")]
#[test_case("model.heads.e2e.decoder.lstm.weight_ih"; "an LSTM parameter without its layer")]
#[test_case("model.heads.e2e.decoder.lstm.weight_ih_lx"; "an LSTM parameter with a layer that is not a number")]
#[test_case("model.heads.e2e.decoder.lstm.weight_xh_l0"; "an LSTM parameter that is not one")]
#[test_case("model.language_fusion.kernel.1.weight"; "the fusion's ReLU")]
#[test_case("model.language_fusion.kernel.2.bias"; "past the fusion's output")]
#[test_case("model.language_fusion.kernel.0"; "the fusion's projection without a parameter")]
#[test_case("model.encoder.language_film"; "the FiLM without a layer")]
#[test_case("model.encoder.language_film.projections.x.weight"; "a FiLM layer that is not a number")]
#[test_case("model.encoder.language_film.projections.0.weight.extra"; "a FiLM parameter with a tail")]
#[test_case("model.encoder.encoder"; "the encoder without a part")]
#[test_case("encoder.encoder_embed.conv1.weight"; "a key without the model prefix")]
#[test_case("model"; "the prefix alone")]
#[test_case("model."; "the prefix and a dot")]
#[test_case("heads.e2e.decoder_layers.0.weight"; "a bare model key")]
fn an_unknown_key_is_refused(key: &str) {
    assert_refused(key, &multilingual_test_config());
}

fn assert_refused(key: &str, config: &GigaAmConfig) {
    let err = remap_checkpoint(checkpoint(&[key]), config).err().unwrap_or_else(|| panic!("{key} was placed"));
    assert!(matches!(err, crate::gigaam::Error::CheckpointConfig { .. }), "{err:?}");
    assert_eq!(
        err.to_string(),
        format!("checkpoint/config mismatch: checkpoint key {key:?} is no GigaAM one this model knows")
    );
}

/// An empty checkpoint is empty.
#[test]
fn an_empty_checkpoint_is_empty() {
    assert!(remap_checkpoint(StateDict::new(), &test_config()).unwrap().is_empty());
}

// ---------------------------------------------------------------------------
// A whole checkpoint
// ---------------------------------------------------------------------------

/// The head widths of the config's stacks, each once, in the order the stacks
/// first name them: the model's rotary tables are keyed by this index.
fn head_widths(config: &GigaAmConfig) -> Vec<usize> {
    let mut widths = Vec::new();
    for width in config.encoder.stacks.iter().map(|stack| stack.head_dim) {
        if !widths.contains(&width) {
            widths.push(width);
        }
    }
    widths
}

/// The layers before stack `s`, counted over every stack: the checkpoint's
/// FiLM keys are such indices.
fn layer_before(config: &GigaAmConfig, s: usize) -> usize {
    config.encoder.stacks[..s].iter().map(|stack| stack.layers).sum()
}

/// A model's own state dict, keyed as a v4 checkpoint carries it (§2.4), with
/// the derived tensors a checkpoint also holds.
fn checkpoint_of(own: &StateDict, config: &GigaAmConfig) -> StateDict {
    let widths = head_widths(config);
    let mut checkpoint = StateDict::new();
    for (key, value) in own {
        let parts: Vec<&str> = key.split('.').collect();
        let name = match parts.as_slice() {
            ["encoder", "frontend", rest @ ..] => format!("encoder.encoder_embed.{}", rest.join(".")),
            ["encoder", "out_norm", param] => format!("encoder.encoder.out_norm.{param}"),
            ["encoder", "rope", r, param] => format!(
                "encoder.encoder.rope_bank.tables.ed{}_S{}_b10000.{param}",
                widths[r.parse::<usize>().unwrap()],
                config.encoder.max_seq_len
            ),
            ["encoder", "stacks", s, "film", l, param] => format!(
                "encoder.language_film.projections.{}.{param}",
                layer_before(config, s.parse().unwrap()) + l.parse::<usize>().unwrap()
            ),
            ["encoder", "stacks", s, rest @ ..] => format!("encoder.encoder.encoders.{s}.{}", rest.join(".")),
            ["heads", head, param @ ("weight" | "bias")] => format!("heads.{head}.decoder_layers.0.{param}"),
            ["heads", head, "predictor", "embed"] => format!("heads.{head}.decoder.embed.weight"),
            ["heads", head, "predictor", "lstm", l, param] => {
                let (kind, gate) = param.split_once('_').expect("w_ih");
                format!("heads.{head}.decoder.lstm.{}_{}_l{l}", if kind == "w" { "weight" } else { "bias" }, gate)
            }
            ["heads", head, "joint", param @ ("enc_w" | "enc_b" | "pred_w" | "pred_b")] => {
                let (projection, kind) = param.split_once('_').expect("enc_w");
                format!("heads.{head}.joint.{projection}.{}", if kind == "w" { "weight" } else { "bias" })
            }
            ["heads", head, "joint", param @ ("out_w" | "out_b")] => {
                format!("heads.{head}.joint.joint_net.1.{}", if *param == "out_w" { "weight" } else { "bias" })
            }
            ["language", "embedding", "weight"] => "language_embedding.weight".to_string(),
            ["language", "fusion", "in_proj", param] => format!("language_fusion.kernel.0.{param}"),
            ["language", "fusion", "out_proj", param] => format!("language_fusion.kernel.3.{param}"),
            other => panic!("a key outside the checkpoint contract: {other:?}"),
        };
        checkpoint.insert(format!("model.{name}"), value.clone());
    }
    // What the checkpoint also holds and the model derives itself.
    for key in featurizer_keys() {
        checkpoint.insert(key, fake());
    }
    for stack in 0..config.encoder.stacks.len() {
        for width in [16, 32, 64] {
            for part in ["cos", "sin"] {
                checkpoint.insert(stack_rope_key(stack, width, part), fake());
            }
        }
    }
    checkpoint
}

/// Every key holds the same values in two state dicts.
fn assert_same_state(a: &StateDict, b: &StateDict) {
    assert_eq!(a.keys().collect::<BTreeSet<_>>(), b.keys().collect::<BTreeSet<_>>());
    let read = |value: &Tensor| value.cast(DType::Float32).to_vec::<f32>().expect("read");
    for (key, value) in a {
        assert_eq!(read(value), read(&b[key]), "{key}");
    }
}

/// A checkpoint laid out as the v4 checkpoints are — the `model.` prefix, the
/// redundant nesting, the derived tensors — loads to exactly the state a
/// dict in the model's own layout loads to, its rotary tables included.
#[test_case(test_config(); "CTC")]
#[test_case(rnnt_test_config(); "RNN-T")]
#[test_case(multilingual_test_config(); "RNN-T with a language")]
fn a_v4_checkpoint_loads_like_the_models_own_state(config: GigaAmConfig) {
    let own = random_state_dict(&config);
    let checkpoint = checkpoint_of(&own, &config);
    assert!(checkpoint.keys().any(|key| key.starts_with("model.")));
    let (from_checkpoint, from_own) =
        (from_state_dict(&checkpoint, &config, DType::Float32), from_state_dict(&own, &config, DType::Float32));
    assert_same_state(&from_own.state_dict(""), &from_checkpoint.state_dict(""));
}

/// A checkpoint's rotary tables are loaded as they are, not derived: tables
/// of other values than the model derives give another encoding, and the
/// model writes the checkpoint's back.
#[test]
fn a_checkpoints_rotary_tables_are_loaded() {
    let config = test_config();
    let own = random_state_dict(&config);
    // The checkpoint's bank, eight times the model's: rotations of eight times
    // the angle's cosines and sines sharpen every attention.
    let bank = |part: &str| {
        format!("model.encoder.encoder.rope_bank.tables.ed16_S{}_b10000.{part}", config.encoder.max_seq_len)
    };
    const AMPLITUDE: f32 = 8.0;
    let amplified =
        |part: &str| own[&format!("encoder.rope.0.{part}")].try_mul(AMPLITUDE).expect("amplify").contiguous();
    let mut checkpoint = checkpoint_of(&own, &config);
    for part in ["cos", "sin"] {
        assert!(checkpoint.contains_key(&bank(part)), "the checkpoint's bank is keyed by its length");
        checkpoint.insert(bank(part), amplified(part));
    }

    let (from_checkpoint, derived) =
        (from_state_dict(&checkpoint, &config, DType::Float32), from_state_dict(&own, &config, DType::Float32));
    let read = |sd: &StateDict, key: &str| sd[key].to_vec::<f32>().expect("read the table");
    for part in ["cos", "sin"] {
        assert_eq!(
            read(&from_checkpoint.state_dict(""), &format!("encoder.rope.0.{part}")),
            read(&own, &format!("encoder.rope.0.{part}")).iter().map(|value| AMPLITUDE * value).collect::<Vec<_>>(),
            "the model did not write the checkpoint's {part} back"
        );
    }

    let mel = mel_tensor(&[signal(2, config.n_mels, 100)], config.n_mels, 100);
    let encode = |model: &GigaAm| lanes(&model.encode(&mel, &lens(&[100])).expect("encode")).remove(0);
    let drift = max_abs_delta(&encode(&from_checkpoint), &encode(&derived));
    // Measured: 6e-3, and no more at higher amplitudes — the attention's share
    // of a frame on these weights. The floor leaves it six times over.
    assert!(drift > 1e-3, "the checkpoint's rotary tables are not what the encoder rotates by ({drift})");
}

/// The checkpoints store the encoder in f16 and the heads in f32: loaded at
/// f32, the encoder's weights are the f16 ones widened; at f16 and at bf16,
/// the model computes in its dtype either way.
#[test_case(DType::Float32; "loaded at f32")]
#[test_case(DType::Float16; "loaded at f16")]
#[test_case(DType::BFloat16; "loaded at bf16")]
fn a_checkpoints_f16_encoder_loads_at_any_dtype(dtype: DType) {
    let config = rnnt_test_config();
    let own = random_state_dict(&config);
    let mut checkpoint = checkpoint_of(&own, &config);
    for (key, value) in checkpoint.iter_mut() {
        if key.starts_with("model.encoder.") {
            *value = value.cast(DType::Float16).contiguous();
        }
    }
    let from_checkpoint = from_state_dict(&checkpoint, &config, dtype.clone());
    assert_eq!(from_checkpoint.encoder.input_dtype(), dtype);
    assert_eq!(from_checkpoint.heads.as_rnnt().unwrap().0.joint.enc_w.dtype(), DType::Float32, "the heads stay f32");
    let mut widened = own.clone();
    for (key, value) in widened.iter_mut() {
        if key.starts_with("encoder.") {
            *value = value.cast(DType::Float16).contiguous();
        }
    }
    assert_same_state(&from_state_dict(&widened, &config, dtype).state_dict(""), &from_checkpoint.state_dict(""));
}

/// Where `remap_checkpoint` places a key is where the loader reads it from:
/// a parameter's key misspelt under a module the checkpoint layout knows is
/// placed as misspelt, and the loader — which keeps no key of its own —
/// refuses it by name.
#[test]
fn a_misspelt_key_fails_the_load_by_name() {
    let config = test_config();
    let own = random_state_dict(&config);
    let (right, wrong) = ("encoder.stacks.0.layers.0.norm.weight", "encoder.stacks.0.layers.0.normn.weight");
    let mut drifted = own.clone();
    let value = drifted.remove(right).unwrap();
    drifted.insert(wrong.into(), value);
    let err = GigaAm::from_state_dict(&drifted, config, &Tokenizers::default())
        .err()
        .expect("a state dict with a misspelt key loaded");
    assert_eq!(
        err.to_string(),
        format!("checkpoint/config mismatch: the state dict keeps {wrong:?}, which this model does not")
    );

    let mut checkpoint = checkpoint_of(&own, &test_config());
    let value = checkpoint.remove("model.encoder.encoder.encoders.0.layers.0.norm.weight").unwrap();
    checkpoint.insert("model.encoder.encoder.encoders.0.layers.0.normn.weight".into(), value);
    let err = GigaAm::from_state_dict(&checkpoint, test_config(), &Tokenizers::default())
        .err()
        .expect("a checkpoint with a misspelt key loaded");
    assert_eq!(
        err.to_string(),
        format!("checkpoint/config mismatch: the state dict keeps {wrong:?}, which this model does not")
    );
}

/// A FiLM projection for a layer the encoder lacks — a checkpoint of another
/// layer count — is refused like any key this model does not know, by name: at
/// the remap, and so at the load.
#[test]
fn a_film_projection_of_a_layer_the_encoder_lacks_fails_the_load() {
    let config = multilingual_test_config();
    let mut checkpoint = checkpoint_of(&random_state_dict(&config), &config);
    for param in ["weight", "bias"] {
        checkpoint.insert(format!("model.encoder.language_film.projections.5.{param}"), fake());
    }
    for err in [
        remap_checkpoint(checkpoint.clone(), &config).expect_err("the keys are placed"),
        GigaAm::from_state_dict(&checkpoint, config, &Tokenizers::default())
            .err()
            .expect("a FiLM projection of a layer the encoder lacks loaded"),
    ] {
        let message = err.to_string();
        assert!(message.contains("\"model.encoder.language_film.projections.5."), "{message}");
    }
}
