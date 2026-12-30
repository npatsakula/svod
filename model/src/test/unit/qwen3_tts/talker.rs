//! The talker against the reference: prompt assembly, prefill, the code
//! predictor's 15 steps and the talker's chained steps, teacher-forced on the
//! reference's own codes (`talker.safetensors`).

use svod_dtype::DType;
use svod_tensor::Tensor;

use crate::qwen3_tts::config::{CodePredictorConfig, HUB_REPO, TalkerConfig, TtsConfig};
use crate::qwen3_tts::prompt::{self, Prompt};
use crate::qwen3_tts::{Talker, Utterance};

use super::{error_maxima, golden, prompt_embeds, realized, relative_error as relative, tensor};

fn config() -> TtsConfig {
    let repo = crate::hub::HubRepo::open(HUB_REPO, "main").expect("HF Hub API");
    TtsConfig::from_json(&repo.get("config.json").expect("config.json")).expect("config")
}

/// The published talker in f32, loaded once for every test of this module:
/// its 1.9B parameters' cast copies are what the tests share.
fn talker() -> &'static Talker {
    static TALKER: std::sync::OnceLock<Talker> = std::sync::OnceLock::new();
    TALKER.get_or_init(|| {
        let started = std::time::Instant::now();
        let repo = crate::hub::HubRepo::open(HUB_REPO, "main").expect("HF Hub API");
        let weights = repo.get("model.safetensors").expect("weights");
        let sd = crate::state::cast_all(&crate::state::load_safetensors(&weights).expect("weights"), DType::Float32)
            .expect("cast");
        let cast = std::time::Instant::now();
        let mut talker = Talker::empty(&config(), DType::Float32).expect("talker");
        let built = std::time::Instant::now();
        talker.load_state_dict(&sd, "talker").expect("load");
        eprintln!("[load] cast {:.1?}, build {:.1?}, load {:.1?}", cast - started, built - cast, built - started);
        talker
    })
}

/// The caches with a step's keys and values appended, materialized: left
/// lazy, every later read would re-evaluate the whole chain of appends.
fn appended(k: Tensor, nk: Tensor, v: Tensor, nv: Tensor) -> (Tensor, Tensor) {
    let k = Tensor::cat(&[&k, &nk], 1).unwrap();
    let v = Tensor::cat(&[&v, &nv], 1).unwrap();
    Tensor::realize_batch([&k, &v]).unwrap();
    (k, v)
}

fn vec(t: &Tensor) -> Vec<f32> {
    t.realize().unwrap();
    t.as_vec::<f32>().unwrap()
}

#[test]
#[should_panic(expected = "non-finite comparison")]
fn relative_rejects_nan() {
    relative(&[1.0, f32::NAN, 1.0], &[1.0; 3]);
}

/// Our cache `[B, T, layers·Hkv, Dh]` — layer `l`'s heads from `l·Hkv` on
/// axis 2 — against the reference's `[layers, B, Hkv, T, Dh]`, as a relative
/// error over every element.
fn cache_error(ours: &Tensor, reference: &[f32], layers: usize, kv_heads: usize) -> f32 {
    let shape: Vec<usize> = ours.shape().unwrap().iter().map(|s| s.as_const().expect("concrete cache")).collect();
    let (b, t, h, d) = (shape[0], shape[1], shape[2], shape[3]);
    assert_eq!(h, layers * kv_heads, "{shape:?}");
    assert_eq!(reference.len(), layers * b * kv_heads * t * d, "{shape:?} vs reference");
    let ours = vec(ours);
    let mut maxima = (0.0, 0.0);
    for l in 0..layers {
        for kv in 0..kv_heads {
            for row in 0..b {
                for pos in 0..t {
                    let o = &ours[((row * t + pos) * h + l * kv_heads + kv) * d..][..d];
                    let r = &reference[(((l * b + row) * kv_heads + kv) * t + pos) * d..][..d];
                    maxima = o.iter().zip(r).fold(maxima, error_maxima);
                }
            }
        }
    }
    let (num, den) = maxima;
    num / den.max(f32::EPSILON)
}

/// A: Serena, Auto. B: Ryan, Chinese, with an instruction.
fn prompts(sd: &crate::state::StateDict) -> [(&'static str, Utterance); 2] {
    let ids = |key: &str| realized::<i64>(sd, key).into_iter().map(|id| id as i32).collect::<Vec<_>>();
    let make = |prefix: &str, mut lead: Vec<i32>, language| {
        let text = ids(&format!("{prefix}text_ids"));
        lead.extend_from_slice(&text[..3]);
        Utterance {
            lead,
            body: text[3..text.len() - 5].to_vec(),
            speaker: ids(&format!("{prefix}speaker"))[0],
            language,
        }
    };
    [("", make("", Vec::new(), None)), ("b_", make("b_", ids("b_instruct_ids"), Some(ids("b_language")[0])))]
}

#[test]
#[ignore = "needs the Qwen3-TTS goldens and weights"]
fn prompt_embeds_match_reference() {
    let talker = talker();
    let sd = golden("talker.safetensors");
    for (prefix, prompt) in prompts(&sd) {
        let got = vec(&prompt_embeds(talker, &prompt));
        let want: Vec<f32> = realized(&sd, &format!("{prefix}input_embeds"));
        let err = relative(&got, &want);
        println!("prompt {prefix:?}: {} tokens, relative error {err:.2e}", want.len() / talker.config.hidden_size);
        assert!(err < 1e-5, "prompt {prefix:?} embeds differ by {err:.2e}");
    }
}

#[test]
#[ignore = "needs the Qwen3-TTS goldens and weights"]
fn prefill_matches_reference() {
    let talker = talker();
    let c = &talker.config;
    let sd = golden("talker.safetensors");
    for (prefix, prompt) in prompts(&sd) {
        let (logits, past_hidden, k, v) = talker.prefill(&prompt_embeds(talker, &prompt)).unwrap();
        let want_logits: Vec<f32> = realized(&sd, &format!("{prefix}logits"));
        let last = &want_logits[want_logits.len() - c.vocab_size..];
        let logits_err = relative(&vec(&logits), last);
        let hidden_err = relative(&vec(&past_hidden), &realized(&sd, &format!("{prefix}past_hidden")));
        let k_err =
            cache_error(&k, &realized(&sd, &format!("{prefix}cache_k")), c.num_hidden_layers, c.num_key_value_heads);
        let v_err =
            cache_error(&v, &realized(&sd, &format!("{prefix}cache_v")), c.num_hidden_layers, c.num_key_value_heads);
        println!(
            "prefill {prefix:?}: logits {logits_err:.2e}, past_hidden {hidden_err:.2e}, cache_k {k_err:.2e}, cache_v {v_err:.2e}"
        );
        assert!(logits_err < 1e-4 && hidden_err < 1e-4 && k_err < 1e-4 && v_err < 1e-4, "prefill {prefix:?} differs");
    }
}

/// The code predictor over every frame of the golden chain, teacher-forced
/// on the reference's codes: its prefill logits and cache, then its 14 steps.
#[test]
#[ignore = "needs the Qwen3-TTS goldens and weights"]
fn code_predictor_matches_reference() {
    let talker = talker();
    let sd = golden("talker.safetensors");
    let inputs = tensor(&sd, "sub_in_embeds"); // [S, 2, D]
    let steps = tensor(&sd, "sub_step_codes"); // [S, 14]
    let want = tensor(&sd, "sub_logits"); // [S, 15, V]
    let want_k = tensor(&sd, "sub_cache_k"); // [S, layers, 1, Hkv, 2, Dh]
    let frames = inputs.dim_const(0).unwrap();
    let (mut prefill, mut cache, mut step) = (0.0f32, 0.0f32, 0.0f32);
    for f in 0..frames {
        let (logits, k, v) = talker.code_predictor.prefill(&inputs.narrow(0, f, 1).unwrap()).unwrap();
        prefill = prefill.max(relative(&vec(&logits), &vec(&want.narrow(0, f, 1).unwrap().narrow(1, 0, 1).unwrap())));
        cache = cache.max(cache_error(&k, &vec(&want_k.narrow(0, f, 1).unwrap()), 5, 8));
        let (mut k, mut v) = (k, v);
        for j in 1..15 {
            let code = steps.narrow(0, f, 1).unwrap().narrow(1, j - 1, 1).unwrap().cast(DType::Int32);
            let (logits, nk, nv) = talker.code_predictor.step(&code, &k, &v, &Tensor::from_slice([j + 1])).unwrap();
            step = step.max(relative(&vec(&logits), &vec(&want.narrow(0, f, 1).unwrap().narrow(1, j, 1).unwrap())));
            (k, v) = appended(k, nk, v, nv);
        }
    }
    println!(
        "code predictor over {frames} frames: prefill logits {prefill:.2e}, prefill cache {cache:.2e}, step logits {step:.2e}"
    );
    assert!(prefill < 1e-4 && cache < 1e-4 && step < 1e-4);
}

/// The talker's steps over the golden chain, teacher-forced on the
/// reference's codes: every step's logits and hidden state, and the cache
/// after the last.
#[test]
#[ignore = "needs the Qwen3-TTS goldens and weights"]
fn talker_steps_match_reference() {
    let talker = talker();
    let c = &talker.config;
    let sd = golden("talker.safetensors");
    let [(_, prompt), _] = prompts(&sd);
    let embeds = prompt_embeds(talker, &prompt);
    let l = embeds.dim_const(1).unwrap();
    let (_, _, mut k, mut v) = talker.prefill(&embeds).unwrap();
    let code0 = tensor(&sd, "step_code0"); // [S]
    let codes = tensor(&sd, "codes"); // [S, 16]
    let (want_logits, want_hidden) = (tensor(&sd, "step_logits"), tensor(&sd, "step_past_hidden"));
    let steps = code0.dim_const(0).unwrap();
    let (mut logits_err, mut hidden_err) = (0.0f32, 0.0f32);
    for s in 0..steps {
        let (logits, hidden, nk, nv) = talker
            .step(
                &code0.narrow(0, s, 1).unwrap().try_unsqueeze(1).unwrap(),
                &codes.narrow(0, s, 1).unwrap().narrow(1, 1, 15).unwrap().cast(DType::Int32),
                &k,
                &v,
                &Tensor::from_slice([(l + s) as i32]),
            )
            .unwrap();
        logits_err = logits_err.max(relative(&vec(&logits), &vec(&want_logits.narrow(0, s, 1).unwrap())));
        hidden_err = hidden_err.max(relative(&vec(&hidden), &vec(&want_hidden.narrow(0, s, 1).unwrap())));
        (k, v) = appended(k, nk, v, nv);
    }
    let k_err = cache_error(&k, &realized(&sd, "cache_k_final"), c.num_hidden_layers, c.num_key_value_heads);
    let v_err = cache_error(&v, &realized(&sd, "cache_v_final"), c.num_hidden_layers, c.num_key_value_heads);
    println!(
        "{steps} teacher-forced steps: logits {logits_err:.2e}, hidden {hidden_err:.2e}, final cache_k {k_err:.2e}, cache_v {v_err:.2e}"
    );
    assert!(logits_err < 1e-4 && hidden_err < 1e-4 && k_err < 1e-4 && v_err < 1e-4);
}

pub(super) fn tiny_config() -> TtsConfig {
    TtsConfig {
        tts_bos_token_id: 3,
        tts_eos_token_id: 4,
        tts_pad_token_id: 5,
        im_start_token_id: 1,
        im_end_token_id: 2,
        assistant_token_id: 6,
        tts_model_type: "custom_voice".into(),
        tokenizer_type: "qwen3_tts_tokenizer_12hz".into(),
        talker_config: TalkerConfig {
            hidden_size: 16,
            num_hidden_layers: 2,
            num_attention_heads: 4,
            num_key_value_heads: 2,
            head_dim: 8,
            intermediate_size: 32,
            max_position_embeddings: 64,
            rms_norm_eps: 1e-5,
            rope_theta: 10000.0,
            vocab_size: 40,
            text_vocab_size: 50,
            text_hidden_size: 16,
            num_code_groups: 4,
            code_predictor_config: CodePredictorConfig {
                hidden_size: 8,
                num_hidden_layers: 1,
                num_attention_heads: 2,
                num_key_value_heads: 1,
                head_dim: 8,
                intermediate_size: 16,
                max_position_embeddings: 64,
                rms_norm_eps: 1e-5,
                rope_theta: 10000.0,
                vocab_size: 40,
                num_code_groups: 4,
            },
            codec_bos_id: 20,
            codec_eos_token_id: 21,
            codec_pad_id: 22,
            codec_think_id: 23,
            codec_nothink_id: 24,
            codec_think_bos_id: 25,
            codec_think_eos_id: 26,
            codec_language_id: [("english".to_string(), 27)].into_iter().collect(),
            spk_id: [("serena".to_string(), 30)].into_iter().collect(),
            spk_is_dialect: [("serena".to_string(), None)].into_iter().collect(),
        },
    }
}

#[test]
fn codebook_sum_rounds_once_across_all_codebooks() {
    let mut config = tiny_config();
    let c = &mut config.talker_config;
    c.num_code_groups = 16;
    c.code_predictor_config.num_code_groups = 16;
    let d = c.hidden_size;
    let vocab = c.code_predictor_config.vocab_size;
    let table = |weights: Vec<f32>| {
        Tensor::from_slice(weights).try_reshape([-1isize, d as isize]).unwrap().cast(DType::BFloat16)
    };
    // The predictor subtotal 256 + 14/16 rounds to 256 in BF16. Codebook 0
    // cancels 256 in the first row, so the 14 small contributions must survive.
    let mut first = vec![0.0; c.vocab_size * d];
    first[..d].fill(-256.0);
    let mut rest = vec![0.0; 15 * vocab * d];
    for i in 0..15 {
        let start = (i * vocab + i) * d;
        rest[start..start + d].fill(if i == 0 { 256.0 } else { 1.0 / 16.0 });
    }
    let mut talker = Talker::empty(&config, DType::BFloat16).unwrap();
    talker.codec_embedding.weight = table(first);
    talker.code_predictor.codec_embeddings.weight = table(rest);
    let code0 = Tensor::from_slice([0i32, 1]).try_reshape([2isize, 1]).unwrap();
    let codes = Tensor::from_slice((0..15i32).collect::<Vec<_>>().repeat(2)).try_reshape([2isize, 15]).unwrap();
    let frame = talker.codebook_sum(&code0, &codes).unwrap();
    assert_eq!(frame.dims().unwrap(), [2, 1, d]);
    assert_eq!(frame.dtype(), DType::BFloat16);
    let values = vec(&frame.cast(DType::Float32));
    assert_eq!(&values[..d], vec![14.0 / 16.0; d]);
    assert_eq!(&values[d..], vec![256.0; d]);
}

#[test]
fn malformed_predictor_config_is_rejected() {
    let mut config = tiny_config();
    config.talker_config.code_predictor_config.head_dim = 7;
    let err = Talker::empty(&config, DType::Float32).err().unwrap();
    assert!(err.to_string().contains("head_dim"), "{err}");

    let mut config = tiny_config();
    config.talker_config.code_predictor_config.num_code_groups = 0;
    assert!(Talker::empty(&config, DType::Float32).is_err());
}

#[test_case::test_case(|c| c.tts_pad_token_id = c.talker_config.text_vocab_size; "text control")]
#[test_case::test_case(|c| c.talker_config.codec_think_id = c.talker_config.vocab_size; "codec control")]
#[test_case::test_case(|c| c.talker_config.code_predictor_config.num_key_value_heads = 0; "predictor KV heads")]
fn invalid_config_fails_at_construction(invalidate: fn(&mut TtsConfig)) {
    let mut config = tiny_config();
    invalidate(&mut config);
    assert!(matches!(Talker::empty(&config, DType::Float32), Err(crate::qwen3_tts::Error::Config { .. })));
}

#[test]
fn batched_prefill_and_code_predictor_step_shapes() {
    let talker = Talker::empty(&tiny_config(), DType::Float32).unwrap();
    let inputs = Tensor::zeros(&[2, 2, 16], DType::Float32);
    let (logits, hidden, k, v) = talker.prefill(&inputs).unwrap();
    assert_eq!(logits.dims().unwrap(), [2, 40]);
    assert_eq!(hidden.dims().unwrap(), [2, 1, 16]);
    assert_eq!(k.dims().unwrap(), [2, 2, 4, 8]);
    assert_eq!(v.dims().unwrap(), [2, 2, 4, 8]);

    let predictor = &talker.code_predictor;
    let (logits, k, v) = predictor.prefill(&inputs).unwrap();
    assert_eq!(logits.dims().unwrap(), [2, 40]);
    assert_eq!(k.dims().unwrap(), [2, 2, 1, 8]);
    assert_eq!(v.dims().unwrap(), [2, 2, 1, 8]);
    let code = Tensor::zeros(&[2, 1], DType::Int32);
    let (logits, nk, nv) = predictor.step(&code, &k, &v, &Tensor::from_slice([2i32, 2])).unwrap();
    assert_eq!(logits.dims().unwrap(), [2, 40]);
    assert_eq!(nk.dims().unwrap(), [2, 1, 1, 8]);
    assert_eq!(nv.dims().unwrap(), [2, 1, 1, 8]);
}

/// A talker round-trips through its state dict — the published key layout,
/// the code predictor's tables unstacked — and a reloaded one holds every
/// tensor of the original.
#[test]
fn state_dict_round_trip() {
    let config = tiny_config();
    let talker = Talker::empty(&config, DType::Float32).unwrap();
    let sd = talker.state_dict("talker");
    let keys: Vec<String> = sd.keys().cloned().collect();
    for key in [
        "talker.model.layers.1.self_attn.q_proj.weight",
        "talker.model.layers.1.self_attn.k_norm.weight",
        "talker.model.norm.weight",
        "talker.model.text_embedding.weight",
        "talker.text_projection.linear_fc1.bias",
        "talker.text_projection.linear_fc2.weight",
        "talker.model.codec_embedding.weight",
        "talker.codec_head.weight",
        "talker.code_predictor.model.layers.0.mlp.down_proj.weight",
        "talker.code_predictor.model.norm.weight",
        "talker.code_predictor.model.codec_embedding.2.weight",
        "talker.code_predictor.lm_head.2.weight",
        "talker.code_predictor.small_to_mtp_projection.bias",
    ] {
        assert!(sd.contains_key(key), "missing {key} in {keys:?}");
    }
    assert_eq!(
        sd["talker.code_predictor.model.codec_embedding.2.weight"].dims().unwrap(),
        &[40, 16],
        "one codebook's table"
    );
    assert_eq!(sd["talker.code_predictor.lm_head.2.weight"].dims().unwrap(), &[40, 8], "one head");
    assert!(!keys.iter().any(|key| key.contains("embed_tokens")), "no token table of its own");

    assert!(!sd.contains_key("talker.codec_head.bias"));
    let mut reloaded = Talker::empty(&config, DType::Float32).unwrap();
    reloaded.load_state_dict(&sd, "talker").unwrap();

    // The projected pad is derived, not serialized. Check its effect on a step.
    let (_, _, k, v) = talker.prefill(&Tensor::ones(&[1, 2, 16], DType::Float32)).unwrap();
    let step = |model: &Talker| {
        let (logits, ..) = model
            .step(&prompt::ids_row(&[1]), &prompt::ids_row(&[2, 3, 4]), &k, &v, &Tensor::from_slice([2i32]))
            .unwrap();
        vec(&logits)
    };
    // A lazy projection can fuse into the step; a loaded pad is already realized.
    let err = relative(&step(&talker), &step(&reloaded));
    assert!(err < 1e-5, "round-trip step logits: relative error {err}");
    let reloaded = reloaded.state_dict("talker");
    assert_eq!(keys.len(), reloaded.len());
    for key in &keys {
        assert_eq!(vec(&sd[key]), vec(&reloaded[key]), "{key}");
    }
}

/// The prompt's length and layout: the lead, the codec prefill (`n − 1`
/// tokens for `n` codec inputs), the body over one pad and the closing pad
/// over the codec start — `lead + body + 7` without a language, one more with.
#[test_case::test_case(None, 7)]
#[test_case::test_case(Some(27usize), 8)]
fn prompt_length(language: Option<usize>, extra: usize) {
    let config = tiny_config();
    let talker = Talker::empty(&config, DType::Float32).unwrap();
    let ids =
        |n: usize| Tensor::from_slice((0..n as i32).collect::<Vec<_>>()).try_reshape([1isize, n as isize]).unwrap();
    let speaker = Tensor::from_slice([30i32]).try_reshape([1isize, 1]).unwrap();
    let language = language.map(|id| Tensor::from_slice([id as i32]).try_reshape([1isize, 1]).unwrap());
    for (lead, body) in [(3usize, 1usize), (10, 20)] {
        let embeds = prompt::embeds(
            &talker,
            &Prompt { lead_ids: &ids(lead), body_ids: &ids(body), speaker: &speaker, language: language.as_ref() },
        )
        .unwrap();
        assert_eq!(embeds.dim_const(1).unwrap(), lead + body + extra, "lead {lead}, body {body}");
    }
}
