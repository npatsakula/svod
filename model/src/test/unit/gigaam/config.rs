//! `config.json`: the three real checkpoints, the forms an encoder list may
//! take, the constructor defaults an absent field falls back to, the language
//! conditioning, and every configuration the loader refuses.

use std::path::Path;

use serde_json::{Value, json};
use svod_arch::ctc::CtcDecoder;
use test_case::test_case;

use super::temp_path;
use crate::gigaam::{
    Activation, Error, FrontendConfig, GigaAmConfig, HeadName, LanguageConfig, StackConfig, subsampled_len,
};

/// A fixture's config, as the three checkpoints ship it.
fn fixture(name: &str) -> GigaAmConfig {
    GigaAmConfig::from_json(Path::new(&format!("tests/gigaam/{name}"))).unwrap_or_else(|err| panic!("{name}: {err}"))
}

/// A fixture as JSON, to mutate before parsing.
fn fixture_json(name: &str) -> Value {
    let text = std::fs::read_to_string(format!("tests/gigaam/{name}")).unwrap();
    serde_json::from_str(&text).unwrap()
}

/// Parse `json` the way a checkpoint is parsed: written to a file first.
fn parse(json: &Value) -> Result<GigaAmConfig, Error> {
    parse_text(&json.to_string())
}

fn parse_text(json: &str) -> Result<GigaAmConfig, Error> {
    let path = temp_path("config", "json");
    std::fs::write(&path, json).unwrap();
    let config = GigaAmConfig::from_json(&path);
    let _ = std::fs::remove_file(&path);
    config
}

/// The `cfg` object of a config's root.
fn cfg(root: &mut Value) -> &mut Value {
    &mut root["cfg"]
}

// ---------------------------------------------------------------------------
// The fixtures
// ---------------------------------------------------------------------------

const V4_RNNT: &str = "v4_rnnt_config.json";
const V4_CTC: &str = "v4_ctc_config.json";
const MULTILINGUAL: &str = "multilingual_v2_rnnt_config.json";

/// A stack as the plan's table spells one: `(downsample, dim, layers, heads,
/// head_dim, ffn_multiple, conv_kernel)`.
fn stack(config: &StackConfig) -> [usize; 7] {
    [
        config.downsample,
        config.dim,
        config.layers,
        config.heads,
        config.head_dim,
        config.ffn_multiple,
        config.conv_kernel,
    ]
}

fn stacks(config: &GigaAmConfig) -> Vec<[usize; 7]> {
    config.encoder.stacks.iter().map(stack).collect()
}

/// The log-mel front end every checkpoint shares: 16 kHz, 64 mel bins, 20 ms
/// windows every 10 ms, uncentered.
fn assert_log_mel_front_end(config: &GigaAmConfig) {
    assert_eq!((config.sample_rate.get(), config.n_mels), (16000, 64));
    assert_eq!((config.n_fft, config.win_length, config.hop_length), (320, 320, 160));
    assert!(!config.mel_center, "NeMo's preprocessor does not center its windows");
    assert_eq!(config.subsampling_factor, 4, "an encoder frame is four mel frames");
    assert_eq!(config.max_batch_size, 32);
    // Both bounds come from the rotary tables' length: no config names them.
    assert_eq!(config.max_encoder_frames, config.encoder.max_seq_len);
    assert_eq!(config.max_mel_frames, config.max_encoder_frames * config.subsampling_factor);
    assert_eq!(subsampled_len(3, config.max_mel_frames), config.max_encoder_frames);
}

#[test]
fn v4_rnnt_fixture_parses() {
    let config = fixture(V4_RNNT);
    assert_log_mel_front_end(&config);
    assert_eq!(config.d_model, 768);
    assert_eq!(config.encoder.embed_dim, 768);
    assert_eq!(config.encoder.frontend, FrontendConfig { channels: [16, 32, 64], causal: true });
    assert_eq!(
        stacks(&config),
        vec![[1, 768, 4, 12, 32, 4, 5], [2, 1024, 11, 16, 32, 4, 0], [1, 768, 4, 12, 32, 4, 5]]
    );
    assert_eq!(config.encoder.activation, Activation::Silu);
    assert_eq!(config.encoder.max_seq_len, 10000);
    assert_eq!((config.max_encoder_frames, config.max_mel_frames), (10000, 40000));
    assert!(config.language.is_none(), "v4 is a single-language model");

    assert!(config.heads.ctc().is_none());
    let (e2e, raw) = config.heads.rnnt().expect("RNN-T heads");
    for (name, transducer, tokenizer) in
        [(HeadName::E2e, e2e, "e2e_tokenizer.model"), (HeadName::Raw, raw, "raw_tokenizer.model")]
    {
        assert_eq!(transducer.num_classes, 1025, "{name}: 1024 pieces and the blank");
        assert_eq!((transducer.pred_hidden, transducer.pred_rnn_layers, transducer.joint_hidden), (320, 1, 320));
        assert_eq!(transducer.max_symbols_per_step.get(), 10);
        assert!(transducer.vocabulary().is_none(), "{name}: the vocabulary is the SentencePiece model's, read at load");
        assert_eq!(transducer.tokenizer_file(), Some(tokenizer));
    }
}

#[test]
fn v4_ctc_fixture_parses() {
    let config = fixture(V4_CTC);
    assert_log_mel_front_end(&config);
    assert_eq!(config.d_model, 768);
    assert_eq!(
        stacks(&config),
        vec![[1, 768, 4, 12, 32, 4, 5], [2, 1024, 11, 16, 32, 4, 0], [1, 768, 4, 12, 32, 4, 5]]
    );
    assert_eq!(config.encoder.activation, Activation::Silu);
    assert!(config.language.is_none());

    assert!(config.heads.rnnt().is_none());
    for (name, classes) in [(HeadName::E2e, 146), (HeadName::Raw, 61)] {
        let decoder = config.heads.decoder(name).expect("CTC heads");
        assert!(matches!(decoder, CtcDecoder::Greedy(_)), "{name}: the checkpoint names a greedy decoding");
        assert_eq!(decoder.total_vocab(), classes, "{name}");
        assert_eq!(decoder.blank_id(), classes - 1, "{name}: the blank is the class after the vocabulary");
        // Char-wise: a space first, then single characters.
        assert_eq!(decoder.vocabulary()[0], " ");
        assert!(decoder.vocabulary().iter().all(|piece| piece.chars().count() == 1), "{name}");
    }
}

#[test]
fn multilingual_v2_fixture_parses() {
    let config = fixture(MULTILINGUAL);
    assert_log_mel_front_end(&config);
    assert_eq!(config.d_model, 1024, "no `embed_dim`: the first stack's width");
    assert_eq!(config.encoder.frontend, FrontendConfig { channels: [16, 64, 128], causal: true });
    assert_eq!(
        stacks(&config),
        vec![[1, 1024, 7, 16, 64, 4, 5], [2, 1280, 12, 20, 64, 3, 3], [1, 1024, 6, 16, 64, 4, 5]]
    );
    // The config names no activation: upstream's constructor default.
    assert_eq!(config.encoder.activation, Activation::Swish);

    let language = config.language.as_ref().expect("the Multilingual checkpoint conditions on a language");
    assert_eq!(language.default_tag, "auto");
    assert_eq!(language.num_slots, 32);
    assert_eq!(language.embedding_dim, 128);
    assert_eq!(language.fusion_hidden, Some(2048));
    // Every fourth layer's, counted over every stack: of 25 layers.
    assert_eq!(language.film_layers, vec![3, 7, 11, 15, 19, 23]);
    assert_eq!(
        language.languages,
        [
            "ru", "en", "kk", "ky", "uz", "be", "fr", "es", "ba", "ka", "hy", "ro", "tk", "az", "tg", "de", "it", "nl",
            "pl", "pt", "tt"
        ]
        .map(String::from)
    );

    let (e2e, raw) = config.heads.rnnt().expect("RNN-T heads");
    for (name, transducer, classes) in [(HeadName::E2e, e2e, 4027), (HeadName::Raw, raw, 2027)] {
        assert_eq!(transducer.num_classes, classes, "{name}");
        assert_eq!(transducer.max_symbols_per_step.get(), 3, "{name}");
    }
}

/// The encoder's sizes the transcriber sizes its buffers by, at the checkpoints' shapes.
#[test_case(V4_RNNT, 19, 120_000; "v4")]
#[test_case(MULTILINGUAL, 25, 160_000; "multilingual")]
fn encoder_counts_layers_and_attention_scores(name: &'static str, layers: usize, scores_of_100_frames: usize) {
    let encoder = &fixture(name).encoder;
    assert_eq!(encoder.layers(), layers);
    // The widest attention's scores: `heads × frames²` at a stack's own rate.
    assert_eq!(encoder.scores_len(100), scores_of_100_frames);
}

#[test]
fn head_names_spell_the_checkpoint_keys() {
    assert_eq!(HeadName::ALL, [HeadName::E2e, HeadName::Raw]);
    for (name, index, spelled) in [(HeadName::E2e, 0, "e2e"), (HeadName::Raw, 1, "raw")] {
        assert_eq!(name.as_str(), spelled);
        assert_eq!(name.to_string(), spelled);
        assert_eq!(name.index(), index);
    }
}

// ---------------------------------------------------------------------------
// Lists and defaults
// ---------------------------------------------------------------------------

/// Every field of an encoder list that a config may spell three ways.
const LISTS: [&str; 8] = [
    "encoder_dim",
    "num_encoder_layers",
    "num_heads",
    "query_head_dim",
    "value_head_dim",
    "feedforward_multiple",
    "conv_params",
    "downsampling_factor",
];

/// A config's encoder, as far as its lists and scalar fields go.
fn outline(config: &GigaAmConfig) -> (usize, FrontendConfig, Vec<[usize; 7]>, Activation, usize) {
    (
        config.encoder.embed_dim,
        config.encoder.frontend,
        stacks(config),
        config.encoder.activation,
        config.encoder.max_seq_len,
    )
}

#[test]
fn encoder_lists_take_a_string_a_list_or_one_number() {
    let spelled = fixture_json(V4_RNNT);
    let as_lists = {
        let mut json = spelled.clone();
        for field in LISTS {
            let numbers: Vec<Value> = spelled["cfg"]["encoder"][field]
                .as_str()
                .unwrap()
                .split(',')
                .map(|n| json!(n.trim().parse::<u64>().unwrap()))
                .collect();
            cfg(&mut json)["encoder"][field] = Value::Array(numbers);
        }
        json
    };
    let as_one_number = {
        let mut json = spelled.clone();
        // The fields every stack agrees on.
        for field in ["query_head_dim", "value_head_dim", "feedforward_multiple"] {
            let numbers: Vec<&str> = spelled["cfg"]["encoder"][field].as_str().unwrap().split(',').collect();
            assert!(
                numbers.windows(2).all(|pair| pair[0].trim() == pair[1].trim()),
                "{field}: one number cannot stand for {numbers:?}"
            );
            cfg(&mut json)["encoder"][field] = json!(numbers[0].trim().parse::<u64>().unwrap());
        }
        json
    };
    let as_loose_string = {
        let mut json = spelled.clone();
        cfg(&mut json)["encoder"]["encoder_dim"] = json!(" 768 ,1024,  768");
        cfg(&mut json)["encoder"]["activation"] = json!("SILU");
        json
    };
    let want = outline(&parse(&spelled).unwrap());
    for (what, json) in [("a JSON list", as_lists), ("one number", as_one_number), ("a padded string", as_loose_string)]
    {
        assert_eq!(outline(&parse(&json).unwrap_or_else(|err| panic!("{what}: {err}"))), want, "{what}");
    }
}

#[test]
fn activation_names_are_case_insensitive_and_absent_is_swish() {
    for (spelled, activation) in [
        (Some("SiLU"), Activation::Silu),
        (Some("silu"), Activation::Silu),
        (Some("Swish"), Activation::Swish),
        (None, Activation::Swish),
    ] {
        let mut json = fixture_json(V4_RNNT);
        match spelled {
            Some(spelled) => cfg(&mut json)["encoder"]["activation"] = json!(spelled),
            None => {
                cfg(&mut json)["encoder"].as_object_mut().unwrap().remove("activation");
            }
        }
        assert_eq!(parse(&json).unwrap().encoder.activation, activation, "{spelled:?}");
    }
}

/// A whole config around `encoder`: the front end and two CTC heads the
/// constructor-default sizes fit (320 features, `heads`, 2 for `raw`).
fn config_around(encoder: &str) -> String {
    format!(
        r#"{{ "cfg": {{
            "preprocessor": {{ "features": 64, "sample_rate": 16000, "n_fft": 320, "hop_length": 160, "win_length": 320 }},
            "encoder": {encoder},
            "heads": {{
                "e2e": {{ "_target_": "gigaam.decoder.CTCHead", "feat_in": 320, "num_classes": 3 }},
                "raw": {{ "_target_": "gigaam.decoder.CTCHead", "feat_in": 320, "num_classes": 2 }}
            }},
            "decodings": {{
                "e2e": {{ "_target_": "gigaam.decoding.CTCGreedyDecoding", "vocabulary": [" ", "а"] }},
                "raw": {{ "_target_": "gigaam.decoding.CTCGreedyDecoding", "vocabulary": [" "] }}
            }}
        }} }}"#
    )
}

/// Upstream's `ZapformerEncoder` constructor defaults, for a config that
/// names no size: four stacks of 320, 512, 768 and 512, six to fourteen
/// layers, four heads of value width 96, a frontend of 8, 32 and 128 channels
/// that is not causal, full-context, Swish, and rotary tables of 10 000
/// positions. (The query width is named, for the defaults' own disagrees with
/// their value width.)
#[test]
fn absent_encoder_fields_take_the_constructor_defaults() {
    let config =
        parse_text(&config_around(r#"{ "_target_": "gigaam.encoder.ZapformerEncoder", "query_head_dim": 96 }"#))
            .unwrap();
    assert_eq!(
        stacks(&config),
        vec![
            [1, 320, 6, 4, 96, 4, 31],
            [2, 512, 8, 4, 96, 4, 31],
            [4, 768, 14, 4, 96, 3, 15],
            [2, 512, 8, 4, 96, 4, 31]
        ]
    );
    assert_eq!(config.d_model, 320, "no `embed_dim`: the first stack's width");
    assert_eq!(config.encoder.frontend, FrontendConfig { channels: [8, 32, 128], causal: false });
    assert_eq!(config.encoder.activation, Activation::Swish);
    assert_eq!(config.encoder.max_seq_len, 10000);
    assert_eq!((config.max_encoder_frames, config.max_mel_frames), (10000, 40000));
    // `center` is NeMo's default too, whatever the checkpoints say.
    assert!(config.mel_center);
}

/// With no query width at all, it is the stack's width over its heads.
#[test]
fn an_absent_query_width_is_the_width_over_the_heads() {
    let mut json = fixture_json(V4_RNNT);
    let encoder = &mut cfg(&mut json)["encoder"];
    encoder.as_object_mut().unwrap().remove("query_head_dim");
    encoder["value_head_dim"] = json!(64);
    let derived = stacks(&parse(&json).unwrap()).iter().map(|stack| stack[4]).collect::<Vec<_>>();
    assert_eq!(derived, vec![64; 3], "768 / 12 and 1024 / 16");
}

/// The constructor defaults alone are no attention: the query width they
/// derive, 320 / 4, is not the value width they default to.
#[test]
fn the_constructor_defaults_alone_are_rejected() {
    let err = parse_text(&config_around(r#"{ "_target_": "gigaam.encoder.ZapformerEncoder" }"#)).unwrap_err();
    assert!(matches!(err, Error::DecoderConfig { .. }));
    assert!(err.to_string().contains("stack 0: query_head_dim 80 != value_head_dim 96"), "{err}");
}

/// A beam decoding block: the decoder is the block's own, over the head's classes.
#[test]
fn a_ctc_beam_decoding_block_builds_a_beam_decoder() {
    let mut json = fixture_json(V4_CTC);
    let decoding = &mut cfg(&mut json)["decodings"]["e2e"];
    decoding["_target_"] = json!("gigaam.decoding.CTCBeamDecoding");
    decoding["beam_size"] = json!(16);
    decoding["beam_size_token"] = json!(4);
    let config = parse(&json).unwrap();
    let CtcDecoder::Beam(beam) = config.heads.decoder(HeadName::E2e).unwrap() else {
        panic!("a beam decoding block builds a beam decoder");
    };
    assert_eq!((beam.total_vocab(), beam.opts().beam_size, beam.opts().beam_size_token), (146, 16, Some(4)));
}

// ---------------------------------------------------------------------------
// Language conditioning
// ---------------------------------------------------------------------------

fn language_of(json: &Value) -> LanguageConfig {
    parse(json).unwrap().language.expect("the Multilingual checkpoint conditions on a language")
}

#[test_case(None, "every_n", json!(null), vec![3, 7, 11, 15, 19, 23]; "every fourth layer")]
#[test_case(Some(5), "every_n", json!(null), vec![4, 9, 14, 19, 24]; "every fifth layer")]
#[test_case(None, "all", json!(null), (0..25).collect::<Vec<_>>(); "every layer")]
#[test_case(None, "custom", json!([0, 2, 24]), vec![0, 2, 24]; "the layers named")]
fn film_placement_places_the_projections(every_n: Option<u64>, placement: &str, layers: Value, expected: Vec<usize>) {
    let mut json = fixture_json(MULTILINGUAL);
    let film = &mut cfg(&mut json)["language_conditioning"]["film"];
    film["placement"] = json!(placement);
    film["layers"] = layers;
    match every_n {
        Some(every_n) => film["every_n"] = json!(every_n),
        None => {
            film.as_object_mut().unwrap().remove("every_n");
        }
    }
    assert_eq!(language_of(&json).film_layers, expected);
}

#[test_case(json!(null), "auto"; "a null tag is auto")]
#[test_case(json!("en"), "en"; "a named tag")]
#[test_case(json!("auto"), "auto"; "the tag spelled out")]
fn language_defaults_follow_the_config(default_tag: Value, tag: &str) {
    let mut json = fixture_json(MULTILINGUAL);
    cfg(&mut json)["language_conditioning"]["default_tag"] = default_tag;
    let language = language_of(&json);
    assert_eq!(language.default_tag, tag);
    assert_eq!(language.fusion_hidden, Some(2048));
}

#[test]
fn an_absent_default_tag_is_auto() {
    let mut json = fixture_json(MULTILINGUAL);
    cfg(&mut json)["language_conditioning"].as_object_mut().unwrap().remove("default_tag");
    assert_eq!(language_of(&json).default_tag, "auto");
}

#[test]
fn film_and_fusion_may_be_off_or_absent() {
    let mut off = fixture_json(MULTILINGUAL);
    cfg(&mut off)["language_conditioning"]["film"]["enabled"] = json!(false);
    cfg(&mut off)["language_conditioning"]["late_fusion"]["enabled"] = json!(false);
    let language = language_of(&off);
    assert_eq!((language.film_layers.clone(), language.fusion_hidden), (Vec::new(), None));

    let mut absent = fixture_json(MULTILINGUAL);
    let conditioning = cfg(&mut absent)["language_conditioning"].as_object_mut().unwrap();
    conditioning.remove("film");
    conditioning.remove("late_fusion");
    let language = language_of(&absent);
    assert_eq!((language.film_layers.clone(), language.fusion_hidden), (Vec::new(), None));

    // A fusion block without a width: upstream's default.
    let mut default_width = fixture_json(MULTILINGUAL);
    cfg(&mut default_width)["language_conditioning"]["late_fusion"].as_object_mut().unwrap().remove("hidden");
    assert_eq!(language_of(&default_width).fusion_hidden, Some(2048));
}

// ---------------------------------------------------------------------------
// Rejections
// ---------------------------------------------------------------------------

type Mutation = fn(&mut Value);

fn no_cfg(root: &mut Value) {
    root.as_object_mut().unwrap().remove("cfg");
}

fn no_heads(root: &mut Value) {
    cfg(root).as_object_mut().unwrap().remove("heads");
}

fn empty_heads(root: &mut Value) {
    cfg(root)["heads"] = json!({});
}

fn no_raw_head(root: &mut Value) {
    cfg(root)["heads"].as_object_mut().unwrap().remove("raw");
}

fn no_e2e_head(root: &mut Value) {
    cfg(root)["heads"].as_object_mut().unwrap().remove("e2e");
}

/// The v4 CTC checkpoint's own `raw` head and decoding, which parse on their own.
fn heads_of_two_kinds(root: &mut Value) {
    let ctc = fixture_json(V4_CTC);
    cfg(root)["heads"]["raw"] = ctc["cfg"]["heads"]["raw"].clone();
    cfg(root)["decodings"]["raw"] = ctc["cfg"]["decodings"]["raw"].clone();
}

fn conformer_encoder(root: &mut Value) {
    cfg(root)["encoder"]["_target_"] = json!("gigaam.encoder.ConformerEncoder");
}

fn zero_sample_rate(root: &mut Value) {
    cfg(root)["preprocessor"]["sample_rate"] = json!(0);
}

fn slaney_mel_scale(root: &mut Value) {
    cfg(root)["preprocessor"]["mel_scale"] = json!("slaney");
}

fn normalized_mel(root: &mut Value) {
    cfg(root)["preprocessor"]["mel_norm"] = json!("slaney");
}

fn short_window(root: &mut Value) {
    cfg(root)["preprocessor"]["n_fft"] = json!(256);
}

fn unequal_head_widths(root: &mut Value) {
    cfg(root)["encoder"]["query_head_dim"] = json!("32,31,32");
}

fn short_list(root: &mut Value) {
    cfg(root)["encoder"]["encoder_dim"] = json!("768,1024");
}

fn long_list(root: &mut Value) {
    cfg(root)["encoder"]["num_encoder_layers"] = json!([4, 11, 4, 4]);
}

fn two_frontend_channels(root: &mut Value) {
    cfg(root)["encoder"]["frontend_channels"] = json!([16, 32]);
}

fn zero_downsampling(root: &mut Value) {
    cfg(root)["encoder"]["downsampling_factor"] = json!("1,0,1");
}

fn streaming_only_encoder(root: &mut Value) {
    let encoder = &mut cfg(root)["encoder"];
    encoder["causal"] = json!(true);
    encoder["dual_mode"] = json!(false);
    encoder["chunk_size"] = json!(8);
}

fn chunk_list_without_full_context(root: &mut Value) {
    let encoder = &mut cfg(root)["encoder"];
    encoder["causal"] = json!(true);
    encoder["dual_mode"] = json!(false);
    encoder["chunk_size"] = json!([4, 8]);
}

fn mismatched_in_channels(root: &mut Value) {
    cfg(root)["encoder"]["in_channels"] = json!(32);
}

fn unknown_activation(root: &mut Value) {
    cfg(root)["encoder"]["activation"] = json!("gelu");
}

fn no_raw_decoding(root: &mut Value) {
    cfg(root)["decodings"].as_object_mut().unwrap().remove("raw");
}

fn greedy_decoding_for_an_rnnt_head(root: &mut Value) {
    cfg(root)["decodings"]["e2e"] = json!({ "_target_": "gigaam.decoding.CTCGreedyDecoding", "vocabulary": [" "] });
}

fn beam_decoding_for_an_rnnt_head(root: &mut Value) {
    cfg(root)["decodings"]["raw"] = json!({ "_target_": "gigaam.decoding.CTCBeamDecoding", "vocabulary": [" "] });
}

fn unknown_head(root: &mut Value) {
    cfg(root)["heads"]["e2e"]["_target_"] = json!("gigaam.decoder.TransformerHead");
}

fn no_head_target(root: &mut Value) {
    cfg(root)["heads"]["raw"].as_object_mut().unwrap().remove("_target_");
}

fn narrow_encoder_projection(root: &mut Value) {
    cfg(root)["heads"]["e2e"]["joint"]["enc_hidden"] = json!(512);
}

fn decoder_classes_differ_from_the_joint(root: &mut Value) {
    cfg(root)["heads"]["e2e"]["decoder"]["num_classes"] = json!(1000);
}

fn predictor_widths_disagree(root: &mut Value) {
    cfg(root)["heads"]["raw"]["joint"]["pred_hidden"] = json!(640);
}

fn rnnt_vocabulary_short_of_the_classes(root: &mut Value) {
    cfg(root)["decodings"]["e2e"]["vocabulary"] = json!(["а", "б"]);
}

fn ctc_classes_short_of_the_vocabulary(root: &mut Value) {
    cfg(root)["heads"]["e2e"]["num_classes"] = json!(145);
}

fn ctc_vocabulary_short_of_the_classes(root: &mut Value) {
    let vocabulary = cfg(root)["decodings"]["raw"]["vocabulary"].as_array_mut().unwrap();
    vocabulary.pop();
}

fn ctc_head_narrower_than_the_encoder(root: &mut Value) {
    cfg(root)["heads"]["raw"]["feat_in"] = json!(512);
}

fn film_past_the_encoder(root: &mut Value) {
    cfg(root)["language_conditioning"]["film"]["placement"] = json!("custom");
    cfg(root)["language_conditioning"]["film"]["layers"] = json!([3, 25]);
}

fn custom_film_without_layers(root: &mut Value) {
    cfg(root)["language_conditioning"]["film"]["placement"] = json!("custom");
}

fn no_free_slot(root: &mut Value) {
    cfg(root)["language_conditioning"]["num_slots"] = json!(21);
}

fn zero_num_heads(root: &mut Value) {
    let encoder = &mut cfg(root)["encoder"];
    encoder.as_object_mut().unwrap().remove("query_head_dim");
    encoder["num_heads"] = json!("0,16,12");
}

fn odd_head_dim(root: &mut Value) {
    let encoder = &mut cfg(root)["encoder"];
    encoder["query_head_dim"] = json!("31,32,32");
    encoder["value_head_dim"] = json!("31,32,32");
}

fn even_conv_kernel(root: &mut Value) {
    cfg(root)["encoder"]["conv_params"] = json!("4,0,5");
}

fn too_few_mels(root: &mut Value) {
    cfg(root)["preprocessor"]["features"] = json!(6);
    cfg(root)["encoder"]["in_channels"] = json!(6);
}

fn zero_hop_length(root: &mut Value) {
    cfg(root)["preprocessor"]["hop_length"] = json!(0);
}

fn zero_max_symbols_per_step(root: &mut Value) {
    cfg(root)["decodings"]["e2e"]["max_symbols_per_step"] = json!(0);
}

fn unknown_film_placement(root: &mut Value) {
    cfg(root)["language_conditioning"]["film"]["placement"] = json!("bogus");
}

fn invalid_default_tag(root: &mut Value) {
    cfg(root)["language_conditioning"]["default_tag"] = json!("xx");
}

#[test]
fn model_path_normalizes_to_file_name() {
    let mut json = fixture_json(V4_RNNT);
    cfg(&mut json)["decodings"]["e2e"]["model_path"] = json!("/workspace/tok/e2e_tokenizer.model");
    let config = parse(&json).expect("path-prefixed model_path should normalize");
    assert_eq!(config.heads.transducer(HeadName::E2e).unwrap().tokenizer_file(), Some("e2e_tokenizer.model"));
}

/// Every refusal is `Error::DecoderConfig`, naming what it refuses: a
/// checkpoint that would not run as it was trained must not load.
#[test_case(V4_RNNT, no_cfg, "no `cfg` object"; "no cfg object")]
#[test_case(V4_RNNT, no_heads, "needs the heads `e2e` and `raw`: an ssl checkpoint has none"; "an ssl config has no heads")]
#[test_case(V4_RNNT, empty_heads, "an ssl checkpoint has none"; "empty heads")]
#[test_case(V4_RNNT, no_raw_head, "needs the heads `e2e` and `raw`"; "only the e2e head")]
#[test_case(V4_RNNT, no_e2e_head, "needs the heads `e2e` and `raw`"; "only the raw head")]
#[test_case(V4_RNNT, heads_of_two_kinds, "the heads `e2e` and `raw` are not of one kind"; "heads of two kinds")]
#[test_case(V4_RNNT, conformer_encoder, "unsupported encoder \"gigaam.encoder.ConformerEncoder\": Svod implements the Zapformer"; "a v3 Conformer encoder")]
#[test_case(V4_RNNT, slaney_mel_scale, "unsupported mel_scale \"slaney\": the front end is HTK"; "slaney mel scale")]
#[test_case(V4_RNNT, normalized_mel, "unsupported mel_norm"; "a normalized mel filterbank")]
#[test_case(V4_RNNT, short_window, "unsupported n_fft (256) != win_length (320)"; "n_fft below win_length")]
#[test_case(V4_RNNT, unequal_head_widths, "stack 1: query_head_dim 31 != value_head_dim 32"; "query and value widths differ")]
#[test_case(V4_RNNT, short_list, "encoder_dim lists 2 values for 3 stacks"; "a list short of the stacks")]
#[test_case(V4_RNNT, long_list, "num_encoder_layers lists 4 values for 3 stacks"; "a list past the stacks")]
#[test_case(V4_RNNT, two_frontend_channels, "frontend_channels lists 2 values for 3 stacks"; "two frontend channels")]
#[test_case(V4_RNNT, zero_downsampling, "downsampling_factor needs a positive factor per stack"; "a zero downsampling factor")]
#[test_case(V4_RNNT, streaming_only_encoder, "a chunked, streaming-only encoder: streaming is not supported yet"; "a chunked causal encoder")]
#[test_case(V4_RNNT, chunk_list_without_full_context, "a chunked, streaming-only encoder"; "a chunk list without a full-context entry")]
#[test_case(V4_RNNT, mismatched_in_channels, "encoder in_channels (32) != preprocessor features (64)"; "in_channels below the mel bins")]
#[test_case(V4_RNNT, unknown_activation, "unsupported activation \"gelu\""; "an unknown activation")]
#[test_case(V4_RNNT, no_raw_decoding, "config has no `decodings.raw`"; "no raw decoding")]
#[test_case(V4_RNNT, greedy_decoding_for_an_rnnt_head, "decodings.e2e is \"gigaam.decoding.CTCGreedyDecoding\" for an RNN-T head"; "a greedy decoding for an RNN-T head")]
#[test_case(V4_RNNT, beam_decoding_for_an_rnnt_head, "decodings.raw is \"gigaam.decoding.CTCBeamDecoding\" for an RNN-T head"; "a beam decoding for an RNN-T head")]
#[test_case(V4_RNNT, unknown_head, "unsupported heads.e2e target \"gigaam.decoder.TransformerHead\""; "an unknown head")]
#[test_case(V4_RNNT, no_head_target, "unsupported heads.raw target \"\""; "a head without a target")]
#[test_case(V4_RNNT, narrow_encoder_projection, "heads.e2e.joint.enc_hidden (512) != the encoder width (768)"; "an RNN-T joint narrower than the encoder")]
#[test_case(V4_RNNT, decoder_classes_differ_from_the_joint, "heads.e2e: decoder.num_classes != joint.num_classes"; "RNN-T decoder and joint class counts differ")]
#[test_case(V4_RNNT, predictor_widths_disagree, "heads.raw: joint.pred_hidden != decoder.pred_hidden"; "RNN-T joint and predictor widths differ")]
#[test_case(V4_RNNT, rnnt_vocabulary_short_of_the_classes, "decodings.e2e: vocabulary length + 1 (3) != num_classes (1025)"; "an RNN-T vocabulary short of the classes")]
#[test_case(V4_CTC, ctc_classes_short_of_the_vocabulary, "decodings.e2e: vocabulary length + 1 (146) != num_classes (145)"; "CTC classes short of the vocabulary")]
#[test_case(V4_CTC, ctc_vocabulary_short_of_the_classes, "decodings.raw: vocabulary length + 1 (60) != num_classes (61)"; "a CTC vocabulary short of the classes")]
#[test_case(V4_CTC, ctc_head_narrower_than_the_encoder, "heads.raw.feat_in (512) != the encoder width (768)"; "a CTC head narrower than the encoder")]
#[test_case(MULTILINGUAL, film_past_the_encoder, "film layers [3, 25] run past the encoder's 25 layers"; "a film layer past the encoder")]
#[test_case(MULTILINGUAL, custom_film_without_layers, "film placement \"custom\" needs `layers`"; "custom film placement without layers")]
#[test_case(MULTILINGUAL, no_free_slot, "num_slots (21) leaves no slot beside the 21 languages"; "no slot beside the languages")]
#[test_case(V4_RNNT, zero_num_heads, "num_heads must be > 0"; "zero num_heads")]
#[test_case(V4_RNNT, odd_head_dim, "head_dim (31) must be a positive even integer"; "odd head_dim")]
#[test_case(V4_RNNT, even_conv_kernel, "conv_kernel (4) must be 0 or odd"; "even conv_kernel")]
#[test_case(V4_RNNT, too_few_mels, "n_mels (6) must be >= 7"; "n_mels below 7")]
#[test_case(V4_RNNT, zero_hop_length, "hop_length must be > 0"; "zero hop_length")]
#[test_case(V4_RNNT, zero_max_symbols_per_step, "max_symbols_per_step must be > 0"; "zero max_symbols_per_step")]
#[test_case(MULTILINGUAL, unknown_film_placement, "unknown film placement \"bogus\""; "unknown film placement")]
#[test_case(MULTILINGUAL, invalid_default_tag, "unknown language \"xx\""; "invalid default_tag")]
fn rejects_config(fixture: &'static str, mutate: Mutation, needle: &str) {
    let mut json = fixture_json(fixture);
    mutate(&mut json);
    let err = parse(&json).err().unwrap_or_else(|| panic!("{needle:?}: the config must not parse"));
    assert!(matches!(err, Error::DecoderConfig { .. }), "{needle:?}: {err:?}");
    assert!(err.to_string().contains(needle), "{needle:?}: {err}");
}

#[test]
fn zero_sample_rate_is_rejected_at_deserialization() {
    let mut json = fixture_json(V4_RNNT);
    zero_sample_rate(&mut json);
    let err = parse(&json).expect_err("zero sample rate must not parse");
    assert!(matches!(err, Error::Config { .. }), "{err:?}");
    assert!(err.to_string().contains("expected a nonzero u32"), "{err}");
}

proptest::proptest! {
    /// Two stride-2 convolutions of an odd kernel: a quarter of the mel frames,
    /// rounded up, whatever the kernel — and none for none.
    #[test]
    fn subsampled_len_is_a_quarter_of_the_mel_frames_rounded_up(mel_frames in 0usize..=1 << 16, kernel in 1usize..=1 << 10) {
        proptest::prop_assert_eq!(subsampled_len(kernel | 1, mel_frames), mel_frames.div_ceil(4));
    }

    /// `time_quantum` is a positive multiple of `subsampling_factor * ds` for
    /// every stack, and `mel_frames_to_quanta` tightly brackets `mel_frames`
    /// monotonically.
    #[test]
    fn lcm_time_quantum_and_quanta_invariants(
        subsampling_factor in 1usize..=16,
        downsamples in proptest::collection::vec(1usize..=16, 1..=6),
        mel_frames in 0usize..=4096,
        delta in 0usize..=128,
    ) {
        let mut cfg = parse(&fixture_json(V4_RNNT)).expect("fixture parses");
        cfg.subsampling_factor = subsampling_factor;
        cfg.encoder.stacks = downsamples
            .iter()
            .map(|&downsample| crate::gigaam::StackConfig {
                downsample,
                dim: 16,
                layers: 1,
                heads: 2,
                head_dim: 8,
                ffn_multiple: 2,
                conv_kernel: 3,
            })
            .collect();
        let lcm_ds = cfg.encoder.lcm_downsample();
        let q = cfg.time_quantum();
        proptest::prop_assert!(lcm_ds >= 1);
        proptest::prop_assert!(q >= 1);
        proptest::prop_assert_eq!(q, subsampling_factor * lcm_ds);
        for &ds in &downsamples {
            proptest::prop_assert_eq!(lcm_ds % ds, 0);
            proptest::prop_assert_eq!(q % (subsampling_factor * ds), 0);
        }
        let q_cnt = cfg.mel_frames_to_quanta(mel_frames);
        proptest::prop_assert!(q_cnt >= 1);
        if mel_frames >= 1 {
            proptest::prop_assert!((q_cnt - 1) * q < mel_frames);
            proptest::prop_assert!(mel_frames <= q_cnt * q);
        }
        let q_cnt_next = cfg.mel_frames_to_quanta(mel_frames + delta);
        proptest::prop_assert!(q_cnt <= q_cnt_next);
    }

    /// `max_t_mel` alignment matches `transcribe.rs`: exact multiple of
    /// `quantum`, bounded in `[quantum, max_mel_frames]`, with
    /// `max_t_q * quantum == max_t_mel`.
    #[test]
    fn max_t_mel_alignment_invariants(
        max_mel_frames in 1usize..=4096,
        chunk_mel in 1usize..=4096,
        quantum in 1usize..=32,
    ) {
        proptest::prop_assume!(max_mel_frames >= quantum);
        let max_mel_aligned = (max_mel_frames / quantum) * quantum;
        let aligned_chunk_mel = if quantum.is_power_of_two() {
            chunk_mel.max(quantum).next_power_of_two().div_ceil(quantum) * quantum
        } else {
            chunk_mel.max(quantum).div_ceil(quantum) * quantum
        };
        let max_t_mel = aligned_chunk_mel.min(max_mel_aligned);
        let max_t_q = max_t_mel / quantum;
        proptest::prop_assert_eq!(max_t_mel % quantum, 0);
        proptest::prop_assert!(max_t_mel >= quantum);
        proptest::prop_assert!(max_t_mel <= max_mel_frames);
        proptest::prop_assert_eq!(max_t_q * quantum, max_t_mel);
    }
}
