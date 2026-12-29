//! Generation against the reference: its logits processors over its own
//! logits reproduce its argmax chain, and the generator's greedy run — the
//! prepared graphs, the code predictor, the cached talker steps — reproduces
//! its frames and its waveform (`talker.safetensors`, `talker_bf16.safetensors`).

use svod_dtype::DType;
use svod_tensor::Tensor;

use crate::qwen3_tts::config::{HUB_REPO, TtsConfig};
use crate::qwen3_tts::generate::{Generator, Utterance, process, sampling_weights};
use crate::qwen3_tts::{GenerationConfig, Qwen3Tts, Request, Talker};

use super::{golden, max_abs, realized, tensor};

#[test_case::test_case(0, 1.0, &[1, 0, 2, 3]; "disabled")]
#[test_case::test_case(1, 1.0, &[1]; "best only")]
#[test_case::test_case(2, 1.0, &[1, 0, 2]; "cutoff ties")]
#[test_case::test_case(8, 1.0, &[1, 0, 2, 3]; "larger than vocabulary")]
#[test_case::test_case(2, 0.6, &[1, 0]; "nucleus after top k")]
#[test_case::test_case(0, 0.0, &[1]; "always keep one")]
fn sampling_distribution(top_k: usize, top_p: f32, expected: &[u32]) {
    // After temperature scaling the four unsuppressed weights are 2:4:2:1.
    let t = std::f32::consts::LN_2;
    let logits = [2.0 * t, 4.0 * t, 2.0 * t, 0.0, f32::NEG_INFINITY];
    let mut weights = Vec::new();
    let total = sampling_weights(&mut weights, &logits, 2.0, top_k, top_p).unwrap();
    assert_eq!(weights.iter().map(|w| w.0).collect::<Vec<_>>(), expected);
    let want = [2.0, 4.0, 2.0, 1.0];
    let sum: f32 = expected.iter().map(|&id| want[id as usize]).sum();
    for (id, w) in weights {
        assert!((w / total - want[id as usize] / sum).abs() < 1e-6);
    }
}

#[test]
fn top_k_keeps_every_tied_code_even_at_one() {
    let mut weights = Vec::new();
    for k in [1, 50] {
        let total = sampling_weights(&mut weights, &[6.125; 65], 0.9, k, 1.0).unwrap();
        assert_eq!(weights.len(), 65);
        assert_eq!(total, 65.0);
    }
    assert!(sampling_weights(&mut weights, &[f32::NEG_INFINITY], 1.0, 0, 1.0).is_err());
}

#[test]
fn generation_rejects_invalid_active_parameters() {
    let g = GenerationConfig::default();
    for x in [0.0, -0.5, f32::NAN, f32::INFINITY] {
        assert!(GenerationConfig { temperature: x, ..g }.validate().is_err());
        assert!(GenerationConfig { subtalker_temperature: x, ..g }.validate().is_err());
        assert!(GenerationConfig { repetition_penalty: x, ..g }.validate().is_err());
        assert!(GenerationConfig { temperature: x, do_sample: false, ..g }.validate().is_ok());
        assert!(GenerationConfig { subtalker_temperature: x, subtalker_dosample: false, ..g }.validate().is_ok());
    }
    for x in [-0.1, 1.1, f32::NAN] {
        assert!(GenerationConfig { top_p: x, ..g }.validate().is_err());
        assert!(GenerationConfig { subtalker_top_p: x, ..g }.validate().is_err());
    }
    for max_new_tokens in [0, 1] {
        assert!(GenerationConfig { max_new_tokens, ..g }.validate().is_err());
    }
}

fn tiny_talker() -> Talker {
    let mut cfg = super::talker::tiny_config();
    let c = &mut cfg.talker_config;
    c.max_position_embeddings = 32768; // The real context, including both symbolic prefill bounds.
    c.num_code_groups = 16;
    c.code_predictor_config.num_code_groups = 16;
    c.vocab_size = 1025; // Only 0 and EOS remain after suppressing the last 1024 IDs.
    c.codec_eos_token_id = 1024;
    Talker::empty(&cfg, DType::Float32).unwrap()
}

fn utterance(body: usize) -> Utterance {
    Utterance { lead: vec![1, 6, 2], body: vec![7; body], speaker: 30, language: None }
}

#[test]
fn cache_must_hold_every_rows_prompt_and_all_appends() {
    let g = GenerationConfig { max_new_tokens: 3, ..Default::default() };
    let mut rows = [utterance(1012), utterance(1)];
    assert_eq!(g.required_capacity(&rows).unwrap(), 1024);
    rows[0].language = Some(27);
    assert_eq!(g.required_capacity(&rows).unwrap(), 1025);
    let mut generator = Generator::new(&tiny_talker(), g, 2, 1024).unwrap();
    for _ in 0..2 {
        let err = generator.generate(&rows, 7).err().expect("second append would overwrite another row");
        assert!(err.to_string().contains("1025 positions per row"), "{err}");
        rows.swap(0, 1);
    }
    assert!(GenerationConfig { max_new_tokens: usize::MAX, ..g }.required_capacity(&rows).is_err());
}

#[test]
fn prefill_eos_is_never_an_audio_frame() {
    let mut talker = tiny_talker();
    // Make EOS the only permitted code, even before the first full frame.
    talker.config.codec_eos_token_id = 0;
    let g = GenerationConfig { min_new_tokens: 0, max_new_tokens: 3, ..Default::default() };
    let mut generator = Generator::new(&talker, g, 1, 1024).unwrap();
    let result = generator.generate(&[utterance(2)], 7).unwrap();
    assert_eq!(result.ended_by_eos, [true]);
    assert!(result.frames[0].is_empty());
    assert_eq!(result.steps, 0);
}

/// Rebind the shared prefill stack to different lengths and both prompt
/// variants. The next step checks that each row received its own live K/V.
#[test]
fn mixed_prompt_prefills_and_cached_steps_match_eager() {
    use crate::qwen3_tts::prompt::{Prompt, embeds, ids_row};

    let talker = tiny_talker();
    let g = GenerationConfig { max_new_tokens: 2, do_sample: false, subtalker_dosample: false, ..Default::default() };
    let mut generator = Generator::new(&talker, g, 2, 1024).unwrap();
    let mut rows = [Utterance { lead: vec![8, 9, 10, 1, 6, 2], language: Some(27), ..utterance(12) }, utterance(1)];
    for _ in 0..2 {
        let generated = generator.generate(&rows, 0).unwrap();
        for (r, u) in rows.iter().enumerate() {
            let language = u.language.map(|id| ids_row(&[id]));
            let prompt = Prompt {
                lead_ids: &ids_row(&u.lead),
                body_ids: &ids_row(&u.body),
                speaker: &ids_row(&[u.speaker]),
                language: language.as_ref(),
            };
            let (first, _, k, v) = talker.prefill(&embeds(&talker, &prompt).unwrap()).unwrap();
            let frame = generated.frames[r][0].map(|id| id as i32);
            let lens = Tensor::from_slice([u.prompt_len() as i32]);
            let (next, _, _, _) = talker.step(&ids_row(&frame[..1]), &ids_row(&frame[1..]), &k, &v, &lens).unwrap();
            for (step, logits) in [first, next].iter().enumerate() {
                let err = super::relative_error(&generator.trace()[step][r], &vec_of(logits));
                assert!(err < 1e-4, "row {r}, step {step}: relative error {err}");
            }
        }
        rows.swap(0, 1);
        rows[0].body = vec![11; 9];
        rows[1].body.truncate(2);
    }
}

#[test]
fn host_defaults_to_float32() {
    svod_dtype::default_device::with_default_device(svod_dtype::DeviceSpec::Cpu, || {
        assert_eq!(Qwen3Tts::default_dtype(), DType::Float32);
    });
}

/// The golden's prompt A: `Serena`, `Auto`, no instruct.
const TEXT_A: &str = "我叫通义千问，是阿里云的开源大模型。很高兴认识你，今天天气不错，我们一起去公园散步吧。";

/// Greedy under the golden chain's frame budget, its `max_new_tokens`: the
/// reference's own settings.
fn greedy_generation(sd: &crate::state::StateDict) -> GenerationConfig {
    GenerationConfig {
        do_sample: false,
        subtalker_dosample: false,
        max_new_tokens: budget(sd),
        ..GenerationConfig::default()
    }
}

/// The golden chain's frame budget.
fn budget(sd: &crate::state::StateDict) -> usize {
    realized::<i64>(sd, "max_new_tokens")[0] as usize
}

/// Whether the reference's chain ended on EOS rather than its budget: its last
/// step's argmax is the EOS.
fn reference_ended_by_eos(sd: &crate::state::StateDict, eos: u32) -> bool {
    realized::<i64>(sd, "step_argmax").last().copied() == Some(eos as i64)
}

fn snapshot_dir() -> std::path::PathBuf {
    let repo = crate::hub::HubRepo::open(HUB_REPO, "main").expect("HF Hub API");
    repo.get("config.json").expect("config.json").parent().expect("snapshot dir").to_path_buf()
}

fn argmax(logits: &[f32]) -> usize {
    let mut best = 0;
    for (i, &l) in logits.iter().enumerate().skip(1) {
        if l > logits[best] {
            best = i;
        }
    }
    best
}

fn rows(sd: &crate::state::StateDict, key: &str, width: usize) -> Vec<Vec<f32>> {
    let flat: Vec<f32> = realized(sd, key);
    assert_eq!(flat.len() % width, 0);
    flat.chunks(width).map(<[f32]>::to_vec).collect()
}

/// The reference's processors over its own logits take its own codes: the
/// prefill's last row scores the first frame's codebook 0, every step's
/// logits the next — EOS after the last where the chain ended on one —, and
/// the sub-talker's argmax is its sample (`step_argmax`, `codes`).
#[test]
#[ignore = "needs the Qwen3-TTS goldens: SVOD_QWEN3_TTS=$PWD/data/qwen3_tts cargo test -p svod-model --lib qwen3_tts::generate -- --ignored"]
fn processors_reproduce_reference_codes() {
    let sd = golden("talker.safetensors");
    let repo = crate::hub::HubRepo::open(HUB_REPO, "main").expect("HF Hub API");
    let config = TtsConfig::from_json(&repo.get("config.json").expect("config.json")).expect("config");
    let talker = &config.talker_config;
    let (vocab, eos) = (talker.vocab_size, talker.codec_eos_token_id as u32);
    let generation = greedy_generation(&sd);
    let codes: Vec<i64> = realized(&sd, "codes");
    let frames = codes.len() / 16;
    let code0 = |f: usize| codes[f * 16] as u32;
    let prefill: Vec<f32> = realized(&sd, "logits");
    let steps = rows(&sd, "step_logits", vocab);
    let want_argmax: Vec<i64> = realized(&sd, "step_argmax");
    let sub: Vec<f32> = realized(&sd, "sub_logits"); // [S, 15, V]
    let sub_vocab = talker.code_predictor_config.vocab_size;
    assert_eq!(sub.len(), frames * 15 * sub_vocab);

    let mut first = prefill[prefill.len() - vocab..].to_vec();
    process(&mut first, &[], &generation, vocab, eos, &mut vec![false; vocab]);
    assert_eq!(argmax(&first), code0(0) as usize, "the first frame's codebook 0");
    assert_eq!(steps.len(), frames);
    for s in 0..frames {
        let mut logits = steps[s].clone();
        let history: Vec<u32> = (0..=s).map(code0).collect();
        process(&mut logits, &history, &generation, vocab, eos, &mut vec![false; vocab]);
        assert_eq!(argmax(&logits), want_argmax[s] as usize, "step {s}'s argmax");
        if s + 1 < frames {
            assert_eq!(want_argmax[s] as usize, code0(s + 1) as usize);
        } else if reference_ended_by_eos(&sd, eos) {
            assert_eq!(want_argmax[s] as usize, eos as usize, "the chain ends on EOS");
        } else {
            assert_ne!(want_argmax[s] as usize, eos as usize, "a chain cut by its budget did not sample EOS");
        }
    }
    // The sub-talker's warpers keep the argmax: its codes are its logits'.
    for f in 0..frames {
        for j in 0..15 {
            let start = (f * 15 + j) * sub_vocab;
            let logits = &sub[start..start + sub_vocab];
            assert_eq!(argmax(logits) as i64, codes[f * 16 + j + 1], "frame {f} codebook {}", j + 1);
        }
    }
}

/// The generator, greedy, reproduces the reference's frames and its waveform.
#[test]
#[ignore = "needs the Qwen3-TTS goldens and weights: SVOD_QWEN3_TTS=$PWD/data/qwen3_tts cargo test -p svod-model --release --lib qwen3_tts::generate -- --ignored --nocapture"]
fn greedy_generation_matches_reference() {
    let model = Qwen3Tts::from_dir(&snapshot_dir(), DType::Float32).expect("model");
    let sd = golden("talker.safetensors");
    let utterance = model.utterance(&Request::new(TEXT_A, "Serena")).expect("utterance");
    let empty = model.utterance(&Request::new(TEXT_A, "Serena").instruct("")).unwrap();
    assert_eq!(empty.lead, utterance.lead, "an empty instruction must not add a user turn");
    assert!(model.utterance(&Request::new("", "Serena")).is_err());
    let generation = greedy_generation(&sd);
    let budget = generation.max_new_tokens;
    let capacity = generation.required_capacity(std::slice::from_ref(&utterance)).unwrap();
    let mut generator = Generator::new(&model.talker, generation, 1, capacity).expect("generator");
    let generated = generator.generate(&[utterance], 0).expect("generate");
    let want: Vec<i64> = realized(&sd, "codes");
    let got: Vec<i64> = generated.frames[0].iter().flat_map(|f| f.iter().copied()).collect();
    let first_diff = got.iter().zip(&want).position(|(a, b)| a != b).unwrap_or(got.len().min(want.len()));
    let ended = reference_ended_by_eos(&sd, model.config.talker_config.codec_eos_token_id as u32);
    println!(
        "{} frames (the reference {}), ended by EOS {ended}, first differing code at index {first_diff}",
        generated.frames[0].len(),
        want.len() / 16
    );
    assert_eq!(got, want, "the greedy frames differ from the reference's");
    assert_eq!(generated.ended_by_eos[0], ended);
    // Ended on EOS, the scoring forward is the last step; cut by the budget,
    // every step is a frame.
    assert_eq!(generated.steps, if ended { want.len() / 16 } else { budget - 1 });

    let wav = model.decode(&generated.frames).expect("decode").remove(0);
    let reference: Vec<f32> = realized(&sd, "wav");
    let err = super::relative_rms(&wav, &reference);
    println!("waveform over {} samples: relative RMS {err:.2e}", wav.len());
    assert!(err < 1e-5, "the decoded waveform differs by {err:.2e}");
}

/// The published sampling defaults draw valid codes, and both rows of a batch
/// end on EOS well within the budget — the reference ends these two texts at
/// 40 and 14 frames —, whatever their seeds.
#[test]
#[ignore = "needs the Qwen3-TTS weights: SVOD_QWEN3_TTS=$PWD/data/qwen3_tts cargo test -p svod-model --release --lib qwen3_tts::generate -- --ignored --nocapture"]
fn sampled_generation_runs() {
    let model = Qwen3Tts::from_dir(&snapshot_dir(), DType::Float32).expect("model");
    let mut generation = model.generation;
    generation.max_new_tokens = 200;
    let texts = [Request::new(TEXT_A, "Serena"), Request::new("晚安，好梦。", "Ryan").instruct("用温柔的语气说")];
    let utterances: Vec<Utterance> = texts.iter().map(|r| model.utterance(r).expect("utterance")).collect();
    let capacity = generation.required_capacity(&utterances).unwrap();
    let mut generator = Generator::new(&model.talker, generation, texts.len(), capacity).expect("generator");
    let generated = generator.generate(&utterances, 7).expect("generate");
    println!(
        "sampled, seed 7: {:?} frames, ended by EOS {:?}",
        generated.frames.iter().map(Vec::len).collect::<Vec<_>>(),
        generated.ended_by_eos
    );
    let eos = model.config.talker_config.codec_eos_token_id as i64;
    assert!(
        generated.ended_by_eos.iter().all(|&ended| ended),
        "a row rambled past 200 frames: {:?}",
        generated.frames.iter().map(Vec::len).collect::<Vec<_>>()
    );
    for frames in &generated.frames {
        assert!(frames.iter().all(|f| f.iter().all(|&c| (0..2048).contains(&c))), "codes in range");
        assert!(frames.iter().all(|f| f[0] != eos), "EOS is never a frame");
    }
}

/// A row of a batch generates the frames it generates alone: every per-row
/// offset of the generator — the caches, the hidden states, the codes — is
/// exercised. On the host in f32 the chains agree; should rounding between a
/// batch's kernels and a single row's flip a near-tie, the frames agree up to
/// it and the logits that decided it have two codes within rounding of each
/// other. An f32 model and four generators are the host's to hold: skipped on
/// a tk device.
#[test]
#[ignore = "needs the Qwen3-TTS weights: SVOD_QWEN3_TTS=$PWD/data/qwen3_tts cargo test -p svod-model --release --lib qwen3_tts::generate -- --ignored --nocapture"]
fn batched_greedy_rows_match_alone() {
    let device = svod_dtype::default_device::default_device();
    if svod_tk::ops::supported(&device) {
        eprintln!("skipped: {device:?} has tk kernels; an f32 model and four generators are the host's to hold");
        return;
    }
    let model = Qwen3Tts::from_dir(&snapshot_dir(), DType::Float32).expect("model");
    let generation = GenerationConfig {
        do_sample: false,
        subtalker_dosample: false,
        max_new_tokens: 160,
        ..GenerationConfig::default()
    };
    let texts = [TEXT_A, "晚安，好梦。", "Hello there, how are you today?"];
    let utterances: Vec<Utterance> =
        texts.iter().map(|t| model.utterance(&Request::new(t, "Ryan")).expect("utterance")).collect();
    let capacity = generation.required_capacity(&utterances).unwrap();
    let make = |batch: usize| Generator::new(&model.talker, generation, batch, capacity).expect("generator");
    let alone: Vec<(Vec<[i64; 16]>, Generator)> = utterances
        .iter()
        .map(|u| {
            let mut generator = make(1);
            let frames = generator.generate(std::slice::from_ref(u), 0).expect("generate").frames.remove(0);
            (frames, generator)
        })
        .collect();
    let mut together = make(utterances.len());
    let batch = together.generate(&utterances, 0).expect("generate");
    // The margin by which codebook 0 of frame `f` of row `r` won, in the
    // run `trace` belongs to: the logits of step `f - 1` (the prefill's for
    // `f = 0`) after the processors.
    let margin = |trace: &[Vec<Vec<f32>>], r: usize, f: usize, eos: u32| -> f32 {
        let mut logits = trace[f][r].clone();
        let vocab = logits.len();
        process(&mut logits, &[], &generation, vocab, eos, &mut vec![false; vocab]);
        logits.sort_by(|a, b| b.total_cmp(a));
        logits[0] - logits[1]
    };
    let eos = model.config.talker_config.codec_eos_token_id as u32;
    for (r, (rows, (want, alone))) in batch.frames.iter().zip(&alone).enumerate() {
        let agreed = rows.iter().zip(want).take_while(|(a, b)| a == b).count();
        // The chains diverge at `agreed` when either goes on past it.
        let diverged = agreed < rows.len() || agreed < want.len();
        let decided_by = if diverged {
            margin(together.trace(), r, agreed, eos).min(margin(alone.trace(), 0, agreed, eos))
        } else {
            f32::INFINITY
        };
        println!(
            "row {r}: {} frames with the batch, {} alone; agree over {agreed}, where decided by a margin of {decided_by:.2e}",
            rows.len(),
            want.len()
        );
        // f32 rounding of logits in the tens: margins far above it are real.
        assert!(
            !diverged || decided_by < 1e-2,
            "row {r} leaves the alone run at frame {agreed} on a margin of {decided_by:.2e}: not a tie"
        );
    }
}

/// The prefill graph against the eager prefill of the same prompt — the
/// reference's, at f32 exactness —, and the prompt-assembly graph against the
/// eager prompt: the symbolic lead and body lengths concatenate as they should.
#[test]
#[ignore = "needs the Qwen3-TTS goldens and weights: SVOD_QWEN3_TTS=$PWD/data/qwen3_tts cargo test -p svod-model --release --lib qwen3_tts::generate -- --ignored --nocapture"]
fn prefill_graph_matches_eager() {
    use crate::qwen3_tts::prompt;
    use svod_tensor::jit::InputSpec;

    let model = Qwen3Tts::from_dir(&snapshot_dir(), DType::Float32).expect("model");
    let sd = golden("talker.safetensors");
    let utterance = model.utterance(&Request::new(TEXT_A, "Serena")).expect("utterance");
    let row = |ids: &[i32]| prompt::ids_row(ids);
    let p = prompt::Prompt {
        lead_ids: &row(&utterance.lead),
        body_ids: &row(&utterance.body),
        speaker: &row(&[utterance.speaker]),
        language: None,
    };

    // The prompt-assembly graph.
    let embeds_eager: Vec<f32> = {
        let e = prompt::embeds(&model.talker, &p).unwrap();
        e.realize().unwrap();
        e.as_vec::<f32>().unwrap()
    };
    let mut embeds = crate::qwen3_tts::TalkerPrefillEmbedsJit::prepare(
        model.talker.clone(),
        InputSpec::i32(&[1, 1024]),
        InputSpec::i32(&[1, 2048]),
        InputSpec::i32(&[1, 1]),
    )
    .expect("prompt graph");
    embeds.lead_ids_host_write::<i32>().unwrap().copy_at(0, &utterance.lead).unwrap();
    embeds.body_ids_host_write::<i32>().unwrap().copy_at(0, &utterance.body).unwrap();
    embeds.speaker_host_write::<i32>().unwrap().copy_from(&[utterance.speaker]).unwrap();
    embeds.execute_bound(utterance.lead.len() as i64, utterance.body.len() as i64).unwrap();
    let embeds = embeds.embeds_to_vec::<f32>().unwrap();
    assert_eq!(embeds.len(), embeds_eager.len(), "the graph's prompt is as long as the eager one");
    let err = max_abs(&embeds, &embeds_eager);
    println!(
        "prompt graph vs eager, {} tokens: max |Δ| {err:.2e}",
        embeds_eager.len() / model.config.talker_config.hidden_size
    );
    assert!(err < 1e-4, "the prompt graph differs from the eager prompt by {err:.2e}");

    // The prefill graph: the reference's last-token logits.
    let mut generator = Generator::new(&model.talker, greedy_generation(&sd), 1, 64).expect("generator");
    let jit = generator.debug_prefill(&utterance).expect("prefill");
    let (eager, _, _, _) = model.talker.prefill(&prompt::embeds(&model.talker, &p).unwrap()).unwrap();
    let eager: Vec<f32> = {
        eager.realize().unwrap();
        eager.as_vec::<f32>().unwrap()
    };
    let vocab = model.config.talker_config.vocab_size;
    let reference: Vec<f32> = realized(&sd, "logits");
    let reference = &reference[reference.len() - vocab..];
    let (vs_eager, vs_reference) = (max_abs(&jit, &eager), max_abs(&jit, reference));
    println!("prefill graph: max |Δ| {vs_eager:.2e} from eager, {vs_reference:.2e} from the reference");
    assert!(vs_eager < 1e-4 && vs_reference < 1e-4, "the prefill graph differs");
}

/// On a tk device in bf16, the prefill's logits stay within the reference's
/// own bf16 drift of its f32 logits, and the greedy chain opens on the
/// reference's bf16 chain: its first frame is the prefill's decision. Past
/// that a greedy chain leaves any other at its first near-tie — the reference's
/// own bf16 chain leaves its f32 one at frame 13 — so the arithmetic along the
/// reference's path is what `bf16_teacher_forced_path_stays_within_rounding_of_reference`
/// holds. Skipped without a tk device (`SVOD_DEVICE=CUDA|AMD`).
#[test]
#[ignore = "needs a tk device and the Qwen3-TTS goldens: SVOD_DEVICE=CUDA SVOD_QWEN3_TTS=$PWD/data/qwen3_tts cargo test -p svod-model --release --lib qwen3_tts::generate -- --ignored --nocapture"]
fn bf16_prefill_and_greedy_prefix_match_reference() {
    let device = svod_dtype::default_device::default_device();
    if !svod_tk::ops::supported(&device) {
        eprintln!("skipped: {device:?} has no tk kernels");
        return;
    }

    let model = Qwen3Tts::from_dir(&snapshot_dir(), DType::BFloat16).expect("model");
    let sd = golden("talker.safetensors");
    let bf16 = golden("talker_bf16.safetensors");
    let utterance = model.utterance(&Request::new(TEXT_A, "Serena")).expect("utterance");
    let row = |ids: &[i32]| Tensor::from_slice(ids).try_reshape([1isize, ids.len() as isize]).unwrap();
    let prompt = crate::qwen3_tts::prompt::Prompt {
        lead_ids: &row(&utterance.lead),
        body_ids: &row(&utterance.body),
        speaker: &row(&[utterance.speaker]),
        language: None,
    };
    let (logits, _, _, _) =
        model.talker.prefill(&crate::qwen3_tts::prompt::embeds(&model.talker, &prompt).unwrap()).unwrap();
    let logits = {
        let t = logits.cast(DType::Float32);
        t.realize().unwrap();
        t.as_vec::<f32>().unwrap()
    };
    let vocab = model.config.talker_config.vocab_size;
    let check = |key: &str, logits: &[f32]| {
        let f32_reference: Vec<f32> = realized(&sd, key);
        let bf16_reference: Vec<f32> = realized(&bf16, key);
        let vs_f32 = max_abs(logits, &f32_reference[f32_reference.len() - vocab..]);
        let vs_bf16 = max_abs(logits, &bf16_reference[bf16_reference.len() - vocab..]);
        println!("bf16 prefill {key}: max |Δ| {vs_f32:.3} from the f32 reference, {vs_bf16:.3} from its bf16");
        // The reference's own bf16 prefill sits 0.36 from its f32 one.
        assert!(vs_f32 < 0.6 && vs_bf16 < 0.6, "bf16 prefill {key} beyond the reference's own bf16 drift");
    };
    check("logits", &logits);

    let generation = greedy_generation(&bf16);
    let capacity = generation.required_capacity(std::slice::from_ref(&utterance)).unwrap();
    let mut generator = Generator::new(&model.talker, generation, 1, capacity).expect("generator");
    let named =
        model.utterance(&Request::new("晚安，好梦。", "Ryan").language("Chinese").instruct("用温柔的语气说")).unwrap();
    check("b_logits", &generator.debug_prefill(&named).unwrap());
    let generated = generator.generate(&[utterance], 0).expect("generate");
    check("logits", &generator.trace()[0][0]);
    let got: Vec<i64> = generated.frames[0].iter().flat_map(|f| f.iter().copied()).collect();
    let frames_agreeing = |want: &[i64]| got.iter().zip(want).take_while(|(a, b)| a == b).count() / 16;
    let (f32_chain, bf16_chain) =
        (frames_agreeing(&realized(&sd, "codes")), frames_agreeing(&realized::<i64>(&bf16, "codes")));
    println!(
        "bf16 greedy chain: {} frames, ended by EOS {}; agrees with the reference's f32 chain over {f32_chain} frames and with its bf16 chain over {bf16_chain}",
        generated.frames[0].len(),
        generated.ended_by_eos[0]
    );
    assert!(bf16_chain >= 1, "the first frame is the prefill's decision, held to rounding above");
}

/// In bf16 on a tk device, teacher-forced along the reference's own bf16 path
/// (`talker_bf16.safetensors`): every forward's logits stay within bf16
/// rounding of the reference's — the prefill's, each talker step's, and the
/// code predictor's 15 per frame. A greedy chain leaves any other one at the
/// first near-tie, so the chain itself is compared only over its first frames.
#[test]
#[ignore = "needs a tk device and the Qwen3-TTS goldens: SVOD_DEVICE=CUDA SVOD_QWEN3_TTS=$PWD/data/qwen3_tts cargo test -p svod-model --release --lib qwen3_tts::generate -- --ignored --nocapture"]
fn bf16_teacher_forced_path_stays_within_rounding_of_reference() {
    let device = svod_dtype::default_device::default_device();
    if !svod_tk::ops::supported(&device) {
        eprintln!("skipped: {device:?} has no tk kernels");
        return;
    }
    use svod_tensor::nn::Layer;

    let model = Qwen3Tts::from_dir(&snapshot_dir(), DType::BFloat16).expect("model");
    let sd = golden("talker_bf16.safetensors");
    let c = &model.config.talker_config;
    let vocab = c.vocab_size;
    let utterance = model.utterance(&Request::new(TEXT_A, "Serena")).expect("utterance");
    let row = |ids: &[i32]| Tensor::from_slice(ids).try_reshape([1isize, ids.len() as isize]).unwrap();
    let prompt = crate::qwen3_tts::prompt::Prompt {
        lead_ids: &row(&utterance.lead),
        body_ids: &row(&utterance.body),
        speaker: &row(&[utterance.speaker]),
        language: None,
    };
    let embeds = crate::qwen3_tts::prompt::embeds(&model.talker, &prompt).unwrap();
    let l = embeds.dim_const(1).unwrap();
    let f32_of = |t: Tensor| -> Vec<f32> {
        let t = t.cast(DType::Float32);
        t.realize().unwrap();
        t.as_vec::<f32>().unwrap()
    };
    let err = |a: &[f32], b: &[f32]| (max_abs(a, b), super::relative_rms(a, b));

    // The prefill's last-token logits.
    let (logits, _, mut k, mut v) = model.talker.prefill(&embeds).unwrap();
    let want: Vec<f32> = realized(&sd, "logits");
    let prefill = err(&f32_of(logits), &want[want.len() - vocab..]);
    println!("bf16 prefill logits vs the reference's bf16: max |Δ| {:.3}, rel RMS {:.2e}", prefill.0, prefill.1);

    // Every talker step on the reference's codes, and the code predictor's
    // forwards inside each frame.
    // The generator's dtypes: int32 codes.
    let code0 = tensor(&sd, "step_code0").cast(DType::Int32);
    let codes = tensor(&sd, "codes").cast(DType::Int32);
    // Eagerly, every step is a new cache length to compile kernels for, so
    // the path is followed over its first frames: past the 13 over which the
    // reference's bf16 and f32 chains agree.
    let steps = code0.dim_const(0).unwrap().min(24);
    let (want_step, want_hidden, want_sub) =
        (tensor(&sd, "step_logits"), tensor(&sd, "step_past_hidden"), tensor(&sd, "sub_logits"));
    let (mut step_max, mut step_rms, mut hidden_rms, mut sub_max, mut sub_rms) =
        (0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32);
    // The code predictor's worst rel RMS per forward of the frame.
    let mut sub_by_step = [0.0f32; 15];
    for s in 0..steps {
        let (logits, hidden, nk, nv) = model
            .talker
            .step(
                &code0.narrow(0, s, 1).unwrap().try_unsqueeze(1).unwrap(),
                &codes.narrow(0, s, 1).unwrap().narrow(1, 1, 15).unwrap(),
                &k,
                &v,
                &Tensor::from_slice([(l + s) as i32]),
            )
            .unwrap();
        let e = err(&f32_of(logits.clone()), &vec_of(&want_step.narrow(0, s, 1).unwrap()));
        (step_max, step_rms) = (step_max.max(e.0), step_rms.max(e.1));
        hidden_rms =
            hidden_rms.max(super::relative_rms(&f32_of(hidden), &vec_of(&want_hidden.narrow(0, s, 1).unwrap())));
        k = Tensor::cat(&[&k, &nk], 1).unwrap();
        v = Tensor::cat(&[&v, &nv], 1).unwrap();
        Tensor::realize_batch([&k, &v]).unwrap();

        // The frame's code predictor on the reference's inputs — its prefill
        // takes the previous forward's hidden state, the reference's, and
        // codebook 0 —, so its error does not accumulate the talker's.
        let past = if s == 0 {
            tensor(&sd, "past_hidden").try_unsqueeze(1).unwrap()
        } else {
            want_hidden.narrow(0, s - 1, 1).unwrap()
        };
        let past = past.cast(model.talker.dtype());
        let inputs = Tensor::cat(
            &[
                &past,
                &model
                    .talker
                    .codec_embedding
                    .forward(&code0.narrow(0, s, 1).unwrap().try_unsqueeze(1).unwrap())
                    .unwrap(),
            ],
            1,
        )
        .unwrap();
        let (sub, mut ck, mut cv) = model.talker.code_predictor.prefill(&inputs).unwrap();
        let e = err(&f32_of(sub), &vec_of(&want_sub.narrow(0, s, 1).unwrap().narrow(1, 0, 1).unwrap()));
        (sub_max, sub_rms) = (sub_max.max(e.0), sub_rms.max(e.1));
        sub_by_step[0] = sub_by_step[0].max(e.1);
        for (j, worst) in sub_by_step.iter_mut().enumerate().skip(1) {
            let code = codes.narrow(0, s, 1).unwrap().narrow(1, j, 1).unwrap();
            let (sub, nk, nv) =
                model.talker.code_predictor.step(&code, &ck, &cv, &Tensor::from_slice([(j + 1) as i32])).unwrap();
            let e = err(&f32_of(sub), &vec_of(&want_sub.narrow(0, s, 1).unwrap().narrow(1, j, 1).unwrap()));
            (sub_max, sub_rms) = (sub_max.max(e.0), sub_rms.max(e.1));
            *worst = worst.max(e.1);
            ck = Tensor::cat(&[&ck, &nk], 1).unwrap();
            cv = Tensor::cat(&[&cv, &nv], 1).unwrap();
            Tensor::realize_batch([&ck, &cv]).unwrap();
        }
    }
    println!(
        "{steps} steps in bf16 vs the reference's bf16: talker logits max |Δ| {step_max:.3} (rel RMS {step_rms:.2e}), hidden rel RMS {hidden_rms:.2e}; code predictor max |Δ| {sub_max:.3} (rel RMS {sub_rms:.2e})"
    );
    println!("code predictor rel RMS by forward of the frame: {sub_by_step:?}");

    // The yardstick is the reference's own bf16 rounding: its bf16 prefill
    // logits against its f32 ones. Ours sits within a couple of it at the
    // prefill and at the code predictor's first forward, which reads nothing
    // of its own yet; the steps, which read the caches they filled, accumulate
    // it. A logit never moves by more than a few bf16 steps of its magnitude
    // (1 at 128).
    let f32_reference: Vec<f32> = realized(&golden("talker.safetensors"), "logits");
    let drift = super::relative_rms(&want[want.len() - vocab..], &f32_reference[f32_reference.len() - vocab..]);
    println!("the reference's own bf16 rounding at the prefill: rel RMS {drift:.2e}");
    assert!(prefill.1 <= 2.0 * drift, "prefill logits {prefill:?}");
    assert!(sub_by_step[0] <= 2.0 * drift, "the code predictor's first forward {:.2e}", sub_by_step[0]);
    assert!(step_rms <= 3.0 * drift && step_max < 1.5, "talker steps {step_max} {step_rms}");
    assert!(hidden_rms <= 4.0 * drift, "hidden states {hidden_rms}");
    assert!(sub_rms <= 5.0 * drift && sub_max < 1.5, "code predictor {sub_max} {sub_rms}");
}

fn vec_of(t: &Tensor) -> Vec<f32> {
    t.realize().unwrap();
    t.as_vec::<f32>().unwrap()
}

/// The chunk graph against the eager chunked decode and the reference: the
/// golden chain's 109 frames (one chunk, right-padded to the graph's shape)
/// and the decoder fixture's 700 frames (three chunks, seams included).
#[test]
#[ignore = "needs the Qwen3-TTS goldens and weights: SVOD_QWEN3_TTS=$PWD/data/qwen3_tts cargo test -p svod-model --release --lib qwen3_tts::generate -- --ignored --nocapture"]
fn decoder_graph_matches_eager_and_reference() {
    let model = Qwen3Tts::from_dir(&snapshot_dir(), DType::Float32).expect("model");
    let mut decoder = model.decoder().expect("decoder");
    // The decoder fixture's codes are codebook-major `[16, T]`, the talker
    // chain's frame-major `[T, 16]`.
    let frames_of = |codes: &[i64]| -> Vec<[i64; 16]> {
        (0..codes.len() / 16).map(|t| std::array::from_fn(|k| codes[t * 16 + k])).collect()
    };

    let frames = frames_of(&realized::<i64>(&golden("talker.safetensors"), "codes"));
    let got = decoder.decode(&frames).expect("decode");
    let eager = model.decode(&[frames]).expect("eager").remove(0);
    let reference: Vec<f32> = realized(&golden("talker.safetensors"), "wav");
    println!(
        "{} frames, one padded chunk: rel RMS {:.2e} from eager, {:.2e} from the reference",
        got.len() / 1920,
        super::relative_rms(&got, &eager),
        super::relative_rms(&got, &reference)
    );
    assert_eq!(got.len(), reference.len());
    assert!(super::relative_rms(&got, &eager) < 1e-5 && super::relative_rms(&got, &reference) < 1e-5);

    let sd = golden("decoder.safetensors");
    let codes = tensor(&sd, "codes");
    let codes = codes.as_vec::<i64>().unwrap();
    let frames = codes.len() / 16;
    let long: Vec<[i64; 16]> = (0..frames).map(|t| std::array::from_fn(|k| codes[k * frames + t])).collect();
    let got = decoder.decode(&long).expect("decode");
    let reference: Vec<f32> = realized(&sd, "wav_long_chunked");
    println!(
        "{} frames, three chunks: rel RMS {:.2e} from the reference",
        long.len(),
        super::relative_rms(&got, &reference)
    );
    assert_eq!(got.len(), reference.len());
    assert!(
        super::relative_rms(&got, &reference) < 1e-5,
        "the chunk graph differs from the reference's chunked decode"
    );
}

/// Where a frame's time goes on a tk device — the code predictor's 15 steps,
/// the talker step's inputs and execution, its cache appends, its logits
/// read and its codebook 0 and cache lengths written — with the step graph
/// pinned to given cache capacities ([`Generator::start_capacity`]), so a
/// capacity's own cost per frame shows: batch 1, and the example's batch of
/// 3 at the frame budget's rounded capacity and the ones below it. A profile,
/// printed; it asserts only that frames were made.
#[test]
#[ignore = "a profile: SVOD_DEVICE=CUDA SVOD_QWEN3_TTS=$PWD/data/qwen3_tts cargo test -p svod-model --release --lib qwen3_tts::generate::frame_phases -- --ignored --nocapture"]
fn frame_phases_profile() {
    let device = svod_dtype::default_device::default_device();
    if !svod_tk::ops::supported(&device) {
        eprintln!("skipped: {device:?} has no tk kernels");
        return;
    }
    let model = Qwen3Tts::from_dir(&snapshot_dir(), DType::BFloat16).expect("model");
    let texts = [
        Request::new(TEXT_A, "Serena"),
        Request::new("晚安，好梦。", "Ryan"),
        Request::new("Hello there, how are you today?", "Ryan"),
    ];
    for (batch, capacity) in [(1, 1024), (1, 9216), (3, 1024), (3, 8247), (3, 9216)] {
        let utterances: Vec<Utterance> =
            texts[..batch].iter().map(|r| model.utterance(r).expect("utterance")).collect();
        let mut generation = model.generation;
        generation.max_new_tokens = 40;
        let required = generation.required_capacity(&utterances).unwrap();
        // Warm the graphs' kernels with a short run, then time a second.
        let mut generator = Generator::new(&model.talker, generation, batch, required).expect("generator");
        generator.start_capacity(capacity).expect("step capacity");
        let _ = generator.generate(&utterances, 0).expect("warm");
        let started = std::time::Instant::now();
        let generated = generator.generate(&utterances, 1).expect("generate");
        let elapsed = started.elapsed();
        let phases = generator.timing();
        let frames = generated.steps as f64;
        let ms = |d: std::time::Duration| d.as_secs_f64() * 1e3 / frames;
        println!(
            "batch {batch}, step cache of {capacity} positions, {} frames in {:.2?} ({:.1} ms/frame): code predictor {:.1}, talker step + inputs {:.1}, cache appends {:.1}, logits read {:.1}, host writes {:.1} ms/frame",
            generated.steps,
            elapsed,
            ms(elapsed),
            ms(phases[0]),
            ms(phases[1]),
            ms(phases[2]),
            ms(phases[3]),
            ms(phases[4]),
        );
        assert!(generated.steps > 0);
    }
}
