//! The language conditioning of the Multilingual checkpoints, through the
//! public API: what a tag weighs, where the FiLM projections sit, and what a
//! tag changes in the encoding.

use std::collections::BTreeSet;

use svod_tensor::Tensor;
use test_case::test_case;

use super::*;
use crate::gigaam::{Error, GigaAmEncoderJit, subsampled_len};

/// The embedding of the miniature Multilingual model: a slot for `auto`, one
/// for each of its five languages, two spare; 16 wide.
const SLOTS: usize = 8;
const DIM: usize = 16;

/// The miniature Multilingual model, its FiLM on the layers `film_layers`
/// (counted over every stack) and a late fusion where `fusion`.
fn language_config(film_layers: &[usize], fusion: bool) -> GigaAmConfig {
    let mut config = multilingual_test_config();
    let language = config.language.as_mut().expect("the Multilingual model conditions on a language");
    language.film_layers = film_layers.to_vec();
    language.fusion_hidden = fusion.then_some(16);
    config
}

/// The vector a model's tag weighs, `[DIM]`.
fn vector(model: &GigaAm) -> Vec<f32> {
    model
        .language
        .as_ref()
        .expect("a model with language conditioning")
        .vector()
        .to_vec::<f32>()
        .expect("read the vector")
}

/// The model under `tag`, as `with_language` leaves it.
fn tagged(config: &GigaAmConfig, tag: &str) -> GigaAm {
    random_model(config).with_language(tag).unwrap_or_else(|err| panic!("{tag:?}: {err}"))
}

/// The miniature Multilingual model, shared.
fn language_model() -> GigaAm {
    random_model(&multilingual_test_config())
}

/// The miniature Multilingual model under `tag`.
fn tagged_model(tag: &str) -> GigaAm {
    language_model().with_language(tag).unwrap_or_else(|err| panic!("{tag:?}: {err}"))
}

/// How much of each embedding slot a tag is: `auto` the first, a language the
/// slot after its index in the config, codes a speaker may share in equal
/// parts, a JSON list the same, whatever the case and the padding.
#[test_case("auto", &[1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]; "auto")]
#[test_case("ru", &[0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]; "a language")]
#[test_case("ru-ru", &[0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]; "a language twice")]
#[test_case("kk", &[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0]; "the third language")]
#[test_case("kz", &[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0]; "Kazakh's other code")]
#[test_case("ru-en", &[0.0, 0.5, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0]; "two languages")]
#[test_case(r#"["ru","en"]"#, &[0.0, 0.5, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0]; "a JSON list")]
#[test_case(r#"["kk", "ru"]"#, &[0.0, 0.5, 0.0, 0.5, 0.0, 0.0, 0.0, 0.0]; "a list in another order")]
#[test_case(r#"["ru","en","ky"]"#, &[0.0, 0.33333334, 0.33333334, 0.0, 0.33333334, 0.0, 0.0, 0.0]; "three languages")]
#[test_case("uz-en-ru", &[0.0, 0.33333334, 0.33333334, 0.0, 0.0, 0.33333334, 0.0, 0.0]; "three languages, dashed")]
#[test_case("auto-ru", &[0.5, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]; "auto and a language")]
#[test_case(r#"["ru","ru"]"#, &[0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]; "a language twice, listed")]
#[test_case(" RU ", &[0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]; "padded")]
#[test_case("Ru-EN", &[0.0, 0.5, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0]; "mixed case")]
#[test_case(r#"["KZ"]"#, &[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0]; "upper case, listed")]
fn a_tag_is_a_weight_over_the_embedding_slots(tag: &str, weights: &[f32]) {
    let model = tagged_model(tag);
    let language = model.language.as_ref().expect("a model with language conditioning");
    assert_eq!(language.tag, tag, "the tag in use is the one asked for");
    let embedding = language.embedding.to_vec::<f32>().expect("read the embedding");
    assert_eq!(embedding.len(), SLOTS * DIM);
    assert_eq!(weights.len(), SLOTS);

    // The vector is the embedding's weighted sum of the slots.
    let expected: Vec<f32> =
        (0..DIM).map(|c| (0..SLOTS).map(|slot| weights[slot] * embedding[slot * DIM + c]).sum()).collect();
    let drift = max_abs_delta(&vector(&model), &expected);
    assert!(drift <= 1e-6, "{tag:?}: the vector is not the slots' weighted sum ({drift})");
}

/// Every slot is its own vector, and every language's is far from the
/// others': the weights are read, not assumed.
#[test]
fn every_slot_has_its_own_vector() {
    let model = language_model();
    let embedding = model.language.as_ref().unwrap().embedding.to_vec::<f32>().unwrap();
    for slot in 1..SLOTS {
        assert!(max_abs_delta(&embedding[..DIM], &embedding[slot * DIM..][..DIM]) > 1e-3, "slot {slot} is the first's");
    }
}

/// `ru-en` is the mean of the two languages' vectors, and a language's two
/// codes one vector.
#[test]
fn a_tag_weighs_the_languages_it_names() {
    let config = multilingual_test_config();
    let (auto, ru, en, kk) = (
        vector(&tagged(&config, "auto")),
        vector(&tagged(&config, "ru")),
        vector(&tagged(&config, "en")),
        vector(&tagged(&config, "kk")),
    );
    let mean = ru.iter().zip(&en).map(|(ru, en)| 0.5 * ru + 0.5 * en).collect::<Vec<_>>();
    for (a, b) in [(&auto, &ru), (&auto, &kk), (&ru, &en), (&ru, &kk)] {
        assert!(max_abs_delta(a, b) > 1e-2, "two tags weigh the same vector");
    }
    assert!(max_abs_delta(&vector(&tagged(&config, "ru-en")), &mean) <= 1e-6, "ru-en is not the mean of ru and en");
    assert_eq!(vector(&tagged(&config, "kz")), kk, "kz is not kk");
}

/// A tag that names no language of the config is refused — an unknown code,
/// an empty one, a list without a tag — naming what it stumbled on, and
/// leaves the tag in use and its vector as they were.
#[test_case("xx", "unknown language \"xx\" in tag \"xx\""; "an unknown code")]
#[test_case("russian", "unknown language \"russian\""; "a language spelled out")]
#[test_case("ru_xx", "unknown language \"ru_xx\""; "an underscore is no separator")]
#[test_case("", "unknown language \"\" in tag \"\""; "empty")]
#[test_case(" ", "unknown language \"\" in tag \" \""; "blank")]
#[test_case("-", "unknown language \"\" in tag \"-\""; "a separator alone")]
#[test_case("ru-", "unknown language \"\" in tag \"ru-\""; "a trailing separator")]
#[test_case("-ru", "unknown language \"\" in tag \"-ru\""; "a leading separator")]
#[test_case("ru-xx", "unknown language \"xx\" in tag \"ru-xx\""; "an unknown code beside a known one")]
#[test_case(r#"["xx"]"#, "unknown language \"xx\""; "an unknown code, listed")]
#[test_case(r#"["ru","xx"]"#, "unknown language \"xx\""; "an unknown code beside a known one, listed")]
#[test_case("[]", "language tag \"[]\" names no language"; "an empty list")]
#[test_case(r#"[""]"#, "unknown language \"\" in tag \"\""; "a list of an empty tag")]
#[test_case("[ru", "language tag \"[ru\" is no JSON list of tags"; "an unterminated list")]
#[test_case(r#"["ru",1]"#, "is no JSON list of tags"; "a list of a number")]
#[test_case("[1]", "is no JSON list of tags"; "a number, listed")]
fn an_unknown_tag_is_refused_and_changes_nothing(tag: &str, needle: &str) {
    let mut model = language_model();
    let before = vector(&model);
    let err = model
        .language
        .as_mut()
        .expect("a model with language conditioning")
        .set_tag(multilingual_test_config().language.as_ref().unwrap(), tag)
        .expect_err("the tag was accepted");
    assert!(matches!(err, Error::DecoderConfig { .. }), "{err:?}");
    assert!(err.to_string().contains(needle), "{tag:?}: {err}");
    assert_eq!(model.language.as_ref().unwrap().tag, "auto", "a refused tag replaced the one in use");
    assert_eq!(vector(&model), before, "a refused tag moved the vector");
}

/// A model without conditioning takes no language.
#[test]
fn a_model_without_conditioning_takes_no_language() {
    for model in [random_model(&test_config()), random_model(&rnnt_test_config())] {
        assert!(model.language.is_none());
        let err = model.with_language("ru").err().expect("a model without conditioning took a language");
        assert!(
            matches!(err, Error::DecoderConfig { .. }) && err.to_string().contains("no language conditioning"),
            "{err:?}"
        );
    }
}

/// A model starts under the config's default tag, `auto` unless it names one.
#[test]
fn a_model_starts_under_the_default_tag() {
    let mut named = multilingual_test_config();
    named.language.as_mut().unwrap().default_tag = "en".into();
    let model = random_model(&named);
    assert_eq!(model.language.as_ref().unwrap().tag, "en");
    assert_eq!(vector(&model), vector(&tagged_model("en")));
    assert_eq!(model.with_language("ru").expect("a language of the config").language.unwrap().tag, "ru");
    assert_eq!(language_model().language.as_ref().unwrap().tag, "auto");
}

/// A FiLM projection on exactly the configured layers, counted over every
/// stack and keyed by the layer's index in its own, `[2·dim, embedding_dim]`
/// as the checkpoints carry them.
#[test_case(vec![1, 3], vec![(0, 1), (2, 0)]; "a layer of two stacks")]
#[test_case(vec![0, 4], vec![(0, 0), (2, 1)]; "the first and the last")]
#[test_case(vec![2], vec![(1, 0)]; "the downsampling stack's layer")]
#[test_case(vec![0, 1, 2, 3, 4], vec![(0, 0), (0, 1), (1, 0), (2, 0), (2, 1)]; "every layer")]
#[test_case(vec![], vec![]; "no layer")]
fn film_projections_sit_on_the_configured_layers(film_layers: Vec<usize>, layers: Vec<(usize, usize)>) {
    let config = language_config(&film_layers, false);
    let sd = fresh_state(&config);
    let film: BTreeSet<String> = sd.keys().filter(|key| key.contains(".film.")).cloned().collect();
    let mut expected = BTreeSet::new();
    for &(s, l) in &layers {
        let dim = config.encoder.stacks[s].dim;
        assert_eq!(sd[&format!("encoder.stacks.{s}.film.{l}.weight")].dims().unwrap(), vec![2 * dim, DIM]);
        assert_eq!(sd[&format!("encoder.stacks.{s}.film.{l}.bias")].dims().unwrap(), vec![2 * dim]);
        expected.insert(format!("encoder.stacks.{s}.film.{l}.weight"));
        expected.insert(format!("encoder.stacks.{s}.film.{l}.bias"));
    }
    assert_eq!(film, expected);
    // The language's own weights are the embedding and, without a fusion, nothing else.
    let own: BTreeSet<&str> = sd.keys().filter(|key| key.starts_with("language.")).map(String::as_str).collect();
    assert_eq!(own, BTreeSet::from(["language.embedding.weight"]));
}

/// How far apart one utterance's frames are under two tags of one model.
fn tag_drift(model: &GigaAm, language: &LanguageConfig, a: &str, b: &str) -> f32 {
    let mel = mel_tensor(&[signal(2, model.config.n_mels, 100)], model.config.n_mels, 100);
    let encode = |tag: &str| {
        let mut model = model.clone();
        model
            .language
            .as_mut()
            .expect("a model with language conditioning")
            .set_tag(language, tag)
            .expect("a language of the config");
        lanes(&model.encode(&mel, &lens(&[100])).expect("encode")).remove(0)
    };
    max_abs_delta(&encode(a), &encode(b))
}

/// The tag reaches the encoding through the FiLM layers and through the late
/// fusion, each on its own; with neither, the tag is only recorded.
#[test]
fn the_tag_changes_the_encoding_through_film_and_fusion() {
    // Measured on the CPU: 0.03 with the fusion alone, 0.05 with the FiLM
    // layers, 0.06 with both, and up to 0.11 between two languages — a tenth
    // of the output's scale. The floor leaves an order under the smallest.
    const CHANGED: f32 = 3e-3;
    for (what, config) in [
        ("FiLM and fusion", language_config(&[1, 3], true)),
        ("FiLM alone", language_config(&[1, 3], false)),
        ("the fusion alone", language_config(&[], true)),
    ] {
        let (model, language) = (random_model(&config), config.language.clone().unwrap());
        let drift = tag_drift(&model, &language, "auto", "ru");
        assert!(drift > CHANGED, "{what}: the tag did not move the encoding ({drift})");
        assert!(tag_drift(&model, &language, "ru", "en") > CHANGED, "{what}: two languages are one encoding");
        assert_eq!(tag_drift(&model, &language, "kz", "kk"), 0.0, "{what}: a language and its code are two encodings");
    }
    let bare = language_config(&[], false);
    let (model, language) = (random_model(&bare), bare.language.clone().unwrap());
    assert_eq!(tag_drift(&model, &language, "auto", "ru"), 0.0, "a tag without FiLM or fusion moved the encoding");
    assert_eq!(tag_drift(&model, &language, "en", "kz"), 0.0);
}

/// The late fusion as the plan spells it, in f32:
/// `enc + out_proj(ReLU(in_proj([enc, language])))` over every frame.
#[test]
fn the_late_fusion_is_the_mlp_of_the_frames_and_the_language() {
    let config = language_config(&[], true);
    let model = tagged(&config, "ru-en");
    let mel = mel_tensor(&[signal(2, config.n_mels, 100)], config.n_mels, 100);
    let encoded = lanes(&model.encode(&mel, &lens(&[100])).expect("encode")).remove(0);
    let language = model.language.as_ref().unwrap();
    let fusion = language.fusion.as_ref().expect("a late fusion");
    let alone = model.encoder.forward_batch(&mel, &lens(&[100]), None).expect("the encoder alone");
    let (b, t) = (alone.dim_const(0).unwrap(), alone.dim_const(2).unwrap());

    let frames = alone.cast(DType::Float32).try_transpose(1, 2).expect("[B, T, d]");
    let vector = language
        .vector()
        .try_reshape([1, 1, DIM as isize])
        .expect("[1, 1, dim]")
        .try_expand([b as isize, t as isize, DIM as isize])
        .expect("[B, T, dim]");
    let joined = Tensor::cat(&[&frames, &vector], -1).expect("[B, T, d + dim]");
    let hidden = joined
        .linear()
        .weight(&fusion.in_proj.weight)
        .bias(fusion.in_proj.bias.as_ref().expect("a biased projection"))
        .call()
        .expect("in_proj")
        .relu()
        .expect("ReLU");
    let fused = hidden
        .linear()
        .weight(&fusion.out_proj.weight)
        .bias(fusion.out_proj.bias.as_ref().expect("a biased projection"))
        .call()
        .expect("out_proj");
    let want = frames.try_add(&fused).expect("enc + fused").try_transpose(1, 2).expect("[B, d, T]");

    let drift = max_abs_delta(&encoded, &lanes(&want).remove(0));
    assert!(drift <= 1e-5, "the late fusion is not `enc + out_proj(ReLU(in_proj([enc, language])))`: {drift}");
    // ... and it is something: the fusion moves the encoder's frames.
    assert!(max_abs_delta(&encoded, &lanes(&alone).remove(0)) > 1e-3);
}

/// The encoder JIT carries the language with it: built from a model under a
/// tag, its frames are that model's eager frames, frame-major, and not
/// another tag's.
#[test]
fn the_encoder_jit_carries_the_tag() {
    let config = language_config(&[1, 3], true);
    let (ru, auto) = (tagged(&config, "ru"), tagged(&config, "auto"));
    let mel = mel_tensor(&[signal(2, config.n_mels, 100)], config.n_mels, 100);
    let mut jit = GigaAmEncoderJit::new(ru.clone());
    jit.prepare_with_config(
        crate::jit::InputSpec::f32(&[1, config.n_mels, 100]).device_local(),
        crate::jit::InputSpec::i32(&[1]),
        &svod_tensor::PrepareConfig::device_local(),
    )
    .expect("prepare");
    jit.mel_mut()
        .expect("the mel slot")
        .copyin(bytemuck::cast_slice(&mel.to_vec::<f32>().expect("read")))
        .expect("copy the mel in");
    jit.lengths_host_write::<i32>().expect("the lengths slot").copy_from(&[100]).expect("the lengths");
    jit.execute().expect("execute");

    let frames = jit.frames_to_vec::<f32>().expect("read the frames");
    assert_eq!(jit.frames_shape().unwrap(), vec![1, subsampled_len(3, 100), config.d_model]);
    let (ru, auto) = (
        lanes(&ru.encode(&mel, &lens(&[100])).expect("encode")).remove(0),
        lanes(&auto.encode(&mel, &lens(&[100])).expect("encode")).remove(0),
    );
    assert!(max_abs_delta(&frames, &ru) <= 1e-5, "the JIT's frames are not the model's under its tag");
    assert!(max_abs_delta(&frames, &auto) > 1e-3, "the JIT's frames do not depend on the tag");
}
