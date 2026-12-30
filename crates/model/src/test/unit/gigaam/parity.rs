//! The real checkpoints against the PyTorch goldens. `scripts/generate_gigaam_golden.py`
//! ran upstream's own model over one clip — f32 on a CPU, f16 on a CUDA device — and
//! saved what it computed at every stage. Each test here loads a checkpoint and reads
//! `data/gigaam/` (not committed), so they are ignored by default:
//! `cargo test -p svod-model --lib gigaam::parity -- --ignored --nocapture`.
//!
//! - the mel front end against torchaudio's;
//! - the encoder's stages and the heads' frame projections: in f32, held to f32 rounding;
//!   in f16, held to a multiple of PyTorch's own f16 drift, read off its two goldens;
//! - the production decode of the golden's own input: the reference's tokens, at its frames;
//! - the transcriber over the clip: the reference's texts, both heads.

use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};

use svod_arch::pipelines::audio::{RunOptions, Transcriber};
use svod_arch::rnnt::{RnntDecoder, RnntOpts};
use svod_dtype::DType;
use svod_tensor::Tensor;
use svod_tensor::jit::InputSpec;

use super::{lens, on_a_device, pick};
use crate::gigaam::ctc::GigaAmCtcJit;
use crate::gigaam::rnnt::RnntBlockBackend;
use crate::gigaam::{
    Checkpoint, GigaAm, GigaAmEncoderJit, GigaAmTranscriber, HeadName, Language, LoadOpts, TranscribeOpts,
    subsampled_len,
};
use crate::state::{self, StateDict};

// ---------------------------------------------------------------------------
// The goldens
// ---------------------------------------------------------------------------

/// A golden: one checkpoint, the revision it was read at, the languages it ran with.
#[derive(Clone, Copy)]
struct Golden {
    repo: &'static str,
    revision: &'static str,
    /// Its files' stem: `data/gigaam/golden_{stem}_{f32cpu,f16cuda}.{safetensors,json}`.
    stem: &'static str,
    /// A language-conditioned checkpoint's tags; a single-language one has none.
    languages: &'static [&'static str],
}

const V4_RNNT: Golden = Golden {
    repo: "ai-sage/GigaAM-v4",
    revision: "9fe3ebf50c9e0cce5eed60d546938632238b6a96",
    stem: "v4_rnnt",
    languages: &[],
};
const V4_CTC: Golden = Golden {
    repo: "ai-sage/GigaAM-v4",
    revision: "5b81216afa29c8b5a1a3e64c424c8416e18c1e5b",
    stem: "v4_ctc",
    languages: &[],
};
const MULTILINGUAL: Golden = Golden {
    repo: "ai-sage/GigaAM-Multilingual-v2",
    revision: "c21483b5e185ff32f6fb2e2c801f92f4e7fbfee8",
    stem: "multilingual_v2",
    languages: &["auto", "ru", "en"],
};

impl Golden {
    fn path(&self, mode: &str, extension: &str) -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../data/gigaam")
            .join(format!("golden_{}_{mode}.{extension}", self.stem))
    }

    /// What the reference computed in `mode` (`f32cpu`, `f16cuda`).
    fn tensors(&self, mode: &str) -> StateDict {
        let path = self.path(mode, "safetensors");
        state::load_safetensors(&path).unwrap_or_else(|error| panic!("{}: {error}", path.display()))
    }

    /// The checkpoint's model under `language`, its encoder computing in `dtype`.
    fn model(&self, dtype: DType, language: Option<&str>) -> GigaAm {
        let checkpoint = Checkpoint::Hub { repo: self.repo, revision: self.revision };
        let encoder_dtype = crate::gigaam::EncoderDtype::try_from(dtype).expect("valid encoder dtype");
        let model = GigaAm::load(checkpoint, LoadOpts::builder().encoder_dtype(encoder_dtype).build())
            .expect("the checkpoint loads");
        match language {
            Some(tag) => model.with_language(tag).expect("the golden's language"),
            None => model,
        }
    }

    /// The reference's text of `head` under `language`.
    fn text(&self, head: HeadName, language: Option<&str>) -> String {
        let sidecar: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(self.path("f32cpu", "json")).expect("the golden's sidecar"))
                .expect("JSON");
        sidecar["heads"][format!("{head}{}", suffix(language))]["text"]
            .as_str()
            .expect("the reference's text")
            .to_string()
    }
}

/// The languages a test runs a golden under: its tags, or none for a single-language
/// checkpoint.
fn languages(golden: Golden) -> Vec<Option<&'static str>> {
    match golden.languages {
        [] => vec![None],
        tags => tags.iter().copied().map(Some).collect(),
    }
}

/// How a language-conditioned checkpoint's golden keys end (`_ru`); a single-language
/// checkpoint's do not.
fn suffix(language: Option<&str>) -> String {
    language.map(|tag| format!("_{tag}")).unwrap_or_default()
}

/// A golden tensor in f32.
fn reference(tensors: &StateDict, key: &str) -> Tensor {
    tensors.get(key).unwrap_or_else(|| panic!("no {key} in the golden")).cast(DType::Float32).contiguous()
}

/// A golden tensor of integers: the reference's token ids or frames.
fn integers(tensors: &StateDict, key: &str) -> Vec<usize> {
    tensors
        .get(key)
        .unwrap_or_else(|| panic!("no {key} in the golden"))
        .to_vec::<i64>()
        .expect("integers")
        .iter()
        .map(|&v| v as usize)
        .collect()
}

/// The golden's key of an encoder stage (`frontend`, `stacks.{s}`, `encoded`) under
/// `language`: the frontend runs before any language conditioning and is stored once.
fn stage_key(stage: &str, language: Option<&str>) -> String {
    match stage.strip_prefix("stacks.") {
        Some(stack) => format!("stack{stack}{}", suffix(language)),
        None if stage == "frontend" => stage.to_string(),
        None => format!("{stage}{}", suffix(language)),
    }
}

/// The golden's key of a head's frame projection: its log-probabilities under a CTC
/// head, its joint's encoder projection under an RNN-T one.
fn projection_key(model: &GigaAm, head: HeadName, language: Option<&str>) -> String {
    let kind = if model.heads.as_ctc().is_some() { "log_probs" } else { "joint_enc" };
    format!("{kind}_{head}{}", suffix(language))
}

/// `got` against the reference's `want`: the largest and the mean absolute difference.
fn deviation(got: &Tensor, want: &Tensor) -> (f32, f64) {
    let (got, want) = (got.cast(DType::Float32), want.cast(DType::Float32));
    assert_eq!(got.dims().expect("dims"), want.dims().expect("dims"), "the shapes differ");
    let (got, want) = (got.to_vec::<f32>().expect("read"), want.to_vec::<f32>().expect("read"));
    let (max, sum) = got.iter().zip(&want).fold((0f32, 0f64), |(max, sum), (got, want)| {
        let difference = (got - want).abs();
        (max.max(difference), sum + f64::from(difference))
    });
    (max, sum / got.len().max(1) as f64)
}

/// `got` against `want`, reported; where it is not within `max` everywhere and within
/// `mean` on average, the line that says so.
fn over(stage: &str, got: &Tensor, want: &Tensor, max: f32, mean: f64) -> Option<String> {
    let (got_max, got_mean) = deviation(got, want);
    eprintln!("{stage:<26} max |Δ| {got_max:.3e}   mean |Δ| {got_mean:.3e}");
    (got_max > max || got_mean > mean)
        .then(|| format!("{stage}: max |Δ| {got_max:e} (at most {max:e}); mean |Δ| {got_mean:e} (at most {mean:e})"))
}

/// The golden's input: its log-mel `mel [1, n_mels, T]` and `T`.
fn input(tensors: &StateDict) -> (Tensor, usize) {
    let mel = reference(tensors, "mel");
    let frames = mel.dim_const(2).expect("the mel's frames");
    (mel, frames)
}

/// What the model computes at the golden's stages, by golden key: `frontend`, every
/// `stacks.{s}` as the encoder shows them, and the encoder module's own output,
/// `encoded [B, E, T]`. The language fusion is applied past that, as upstream applies it
/// past the module: [`projections`] check it, over the fused frames.
fn stages(model: &GigaAm, mel: &Tensor, frames: usize) -> Vec<(String, Tensor)> {
    let embedding = model.language.as_ref().map(Language::vector);
    let mut stages = Vec::new();
    model
        .encoder
        .forward_tapped(mel, &lens(&[frames]), embedding, &mut |name, tensor| {
            let output = name == "out_norm";
            stages.push((
                if output { "encoded" } else { name }.to_string(),
                if output { tensor.try_transpose(1, 2).expect("[B, E, T]") } else { tensor.clone() },
            ));
        })
        .expect("the encoder runs");
    stages
}

/// Each head's projection of the encoder's frames `[T, width]`: a CTC head's
/// log-probabilities, an RNN-T joint's encoder projection.
fn projections(model: &GigaAm, mel: &Tensor, frames: usize) -> Vec<(HeadName, Tensor)> {
    let out =
        model.encode(mel, &lens(&[frames])).expect("the encoder's output").try_transpose(1, 2).expect("[B, T, E]");
    let lane = |projected: Tensor| projected.narrow(0, 0, 1).expect("one lane").try_squeeze(Some(0)).expect("the lane");
    let (ctc, rnnt) = (model.heads.as_ctc(), model.heads.as_rnnt());
    HeadName::ALL
        .into_iter()
        .map(|head| {
            let projected = match (ctc, rnnt) {
                (Some((e2e, raw)), _) => pick(head, e2e, raw).forward(&out).expect("the head"),
                (_, Some((e2e, raw))) => {
                    pick(head, e2e, raw).joint.project_encoder(&out).expect("the joint's projection")
                }
                _ => unreachable!("a checkpoint has heads of one kind"),
            };
            (head, lane(projected))
        })
        .collect()
}

/// A stage's name as a test reports it, under its language where it has one.
fn label(name: &str, language: Option<&str>) -> String {
    language.map_or_else(|| name.to_string(), |tag| format!("{tag}: {name}"))
}

// ---------------------------------------------------------------------------
// The mel front end
// ---------------------------------------------------------------------------

/// Svod's log-mel against torchaudio's over the golden's samples: the same frames.
#[test_case::test_case(V4_RNNT; "v4 rnnt")]
#[test_case::test_case(V4_CTC; "v4 ctc")]
#[test_case::test_case(MULTILINGUAL; "multilingual")]
#[ignore = "heavy: a real checkpoint and its golden"]
fn mel_matches_torchaudio(golden: Golden) {
    let tensors = golden.tensors("f32cpu");
    let samples = reference(&tensors, "samples").to_vec::<f32>().expect("the samples");
    let front = golden.model(DType::Float32, None).mel_spectrogram();
    let mut framed = vec![0f32; front.framed_len(samples.len())];
    front.frame_into(&samples, &mut framed);
    let (frames, len) = (front.num_frames(samples.len()), front.framed_len(samples.len()));
    let framed = Tensor::from_slice(framed).try_reshape([1, len as isize]).expect("[B, L']");
    let got = front.forward_tensor(&framed, &lens(&[frames])).expect("the log-mel");
    assert!(over("mel", &got, &reference(&tensors, "mel"), 1e-3, 1e-4).is_none());
}

// ---------------------------------------------------------------------------
// The encoder and the heads' projections
// ---------------------------------------------------------------------------

/// Every stage of the encoder and each head's frame projection in f32, under every
/// language, against the f32 golden: f32 rounding over 25 layers. With the rotary tables
/// derived instead of read from the checkpoint (which stores them in f16), this stood at
/// 8.4e-4 / 3.3e-2 at `encoded`; it is 9.5e-6 / 1.1e-4 with them loaded.
#[test_case::test_case(V4_RNNT; "v4 rnnt")]
#[test_case::test_case(V4_CTC; "v4 ctc")]
#[test_case::test_case(MULTILINGUAL; "multilingual")]
#[ignore = "heavy: a real checkpoint and its golden"]
fn encoder_and_heads_match_pytorch_in_f32(golden: Golden) {
    /// A stage's largest deviation: f32 roundings of its largest values, accumulated
    /// over 25 layers (measured: 1.1e-4).
    const STAGE_MAX: f32 = 2e-4;
    const STAGE_MEAN: f64 = 1e-5;
    /// A head's largest: its projection sums a frame and a log-softmax divides again
    /// (measured: 4.6e-4 / 1.1e-5).
    const HEAD_MAX: f32 = 1e-3;
    const HEAD_MEAN: f64 = 5e-5;

    let tensors = golden.tensors("f32cpu");
    let mut over_limits = Vec::new();
    for language in languages(golden) {
        let (mel, frames) = input(&tensors);
        let model = golden.model(DType::Float32, language);
        for (stage, got) in stages(&model, &mel, frames) {
            over_limits.extend(over(
                &label(&stage, language),
                &got,
                &reference(&tensors, &stage_key(&stage, language)),
                STAGE_MAX,
                STAGE_MEAN,
            ));
        }
        for (head, got) in projections(&model, &mel, frames) {
            over_limits.extend(over(
                &label(&format!("heads.{head}"), language),
                &got,
                &reference(&tensors, &projection_key(&model, head, language)),
                HEAD_MAX,
                HEAD_MEAN,
            ));
        }
    }
    assert!(over_limits.is_empty(), "{}", over_limits.join("\n"));
}

/// The same in f16 on a device, against the f16 golden: within `MAX_MULTIPLE` of
/// PyTorch's own f16 drift at its largest and `MEAN_MULTIPLE` of it on average, the
/// drift read off PyTorch's f16 and f32 goldens stage by stage.
#[test_case::test_case(V4_RNNT; "v4 rnnt")]
#[test_case::test_case(V4_CTC; "v4 ctc")]
#[test_case::test_case(MULTILINGUAL; "multilingual")]
#[ignore = "heavy: a real checkpoint and its golden; a device: SVOD_DEVICE=CUDA:0 or AMD:0"]
fn encoder_and_heads_match_pytorch_in_f16(golden: Golden) {
    if !on_a_device() {
        eprintln!("skipped: the f16 tests need a device (SVOD_DEVICE=CUDA:0, or AMD:0)");
        return;
    }
    /// A largest deviation may be this multiple of PyTorch's own: a few near-cancellations
    /// swing further than the drift's typical element (measured: 8x at one element).
    const MAX_MULTIPLE: f64 = 10.0;
    /// A mean deviation may be this multiple of PyTorch's own (measured: 1.6x).
    const MEAN_MULTIPLE: f64 = 2.0;
    /// What either may be wherever PyTorch's own is nothing: an f16 rounding of the reference.
    const FLOOR: f64 = 1e-3;

    let (f16, f32) = (golden.tensors("f16cuda"), golden.tensors("f32cpu"));
    for language in languages(golden) {
        let (mel, frames) = input(&f32);
        let model = golden.model(DType::Float16, language);
        let check = |name: &str, got: &Tensor, key: String| {
            let (torch_max, torch_mean) = deviation(&reference(&f16, &key), &reference(&f32, &key));
            let (got_max, got_mean) = deviation(got, &reference(&f16, &key));
            eprintln!(
                "{:<30} max |Δ| {got_max:.3e} (PyTorch's own {torch_max:.3e})   mean |Δ| {got_mean:.3e} (own {torch_mean:.3e})",
                label(name, language)
            );
            assert!(
                f64::from(got_max) <= MAX_MULTIPLE * f64::from(torch_max).max(FLOOR)
                    && got_mean <= MEAN_MULTIPLE * torch_mean.max(FLOOR * 1e-3),
                "{}: max |Δ| {got_max:e} against PyTorch's own f16 drift {torch_max:e}; mean {got_mean:e} against {torch_mean:e}",
                label(name, language)
            );
        };
        for (stage, got) in stages(&model, &mel, frames) {
            check(&stage, &got, stage_key(&stage, language));
        }
        for (head, got) in projections(&model, &mel, frames) {
            check(&format!("heads.{head}"), &got, projection_key(&model, head, language));
        }
    }
}

// ---------------------------------------------------------------------------
// The production decode of the golden's own input
// ---------------------------------------------------------------------------

/// The encoder JIT over one lane's mel at its exact shape, run over `mel`, its frames
/// ready for a head: what the transcriber hands its decoders.
fn encoded_lane(model: &GigaAm, mel: &[f32], mels: usize, frames: usize) -> (GigaAmEncoderJit, usize) {
    let quantum = model.time_quantum();
    let t_q = frames.max(1).div_ceil(quantum);
    let cap = t_q * quantum;
    let mut padded = vec![0.0f32; mels * cap];
    for c in 0..mels {
        padded[c * cap..][..frames].copy_from_slice(&mel[c * frames..][..frames]);
    }
    let t_q_nz = NonZeroUsize::new(t_q).expect("t_q must be > 0");
    let mut jit = GigaAmEncoderJit::builder(model.clone())
        .with_b_bound(NonZeroUsize::MIN)
        .with_t_q_bound(t_q_nz)
        .prepare(InputSpec::f32(&[1, mels, cap]), InputSpec::i32(&[1]))
        .expect("the encoder's plan");
    jit.mel_host_write::<f32>().expect("the mel input").copy_from(&padded).expect("the golden's mel");
    jit.lengths_host_write::<i32>().expect("the lengths").copy_from(&[frames as i32]).expect("the golden's length");
    jit.execute_bound(1, t_q as i64).expect("the encoder runs");
    (jit, subsampled_len(3, cap))
}

/// One RNN-T head's decode of one lane: its tokens at their frames, as the
/// transcriber's backend produces them.
struct Decoded {
    head: HeadName,
    decoder: RnntDecoder,
    /// `(token, frame)` per emission.
    emissions: Vec<(usize, usize)>,
}

/// Each RNN-T head's decode of the encoder's frames on the device.
fn rnnt_decode(model: &GigaAm, mel: &[f32], mels: usize, frames: usize) -> Vec<Decoded> {
    let (jit, cap_t_sub) = encoded_lane(model, mel, mels, frames);
    let valid = [subsampled_len(3, frames)];
    HeadName::ALL
        .into_iter()
        .map(|head| {
            let transducer = model.config.heads.transducer(head).expect("an RNN-T model's head has a transducer");
            let weights = model.heads.rnnt(head).expect("an RNN-T head").clone();
            let symbols = transducer.max_symbols_per_step;
            let mut backend: RnntBlockBackend =
                RnntBlockBackend::from_head(weights, symbols, 4, 1, cap_t_sub).expect("the head's backend");
            backend.bind_frames(0, 1, cap_t_sub, jit.frames()).expect("the frames on the device");
            backend.set_valid(&valid).expect("the lane's length");
            let decoder = RnntDecoder::new(
                transducer.vocabulary().expect("resolved vocab").clone(),
                RnntOpts { max_symbols_per_step: symbols },
            );
            let mut decoded = decoder.decode_batch_blocks(&valid, &mut backend).expect("the decode");
            let emissions = decoded.remove(0).1.iter().map(|emission| (emission.token_id, emission.frame)).collect();
            Decoded { head, decoder, emissions }
        })
        .collect()
}

/// Each CTC head's greedy decode of the fused encoder and heads JIT: its text and the
/// frames of its tokens.
fn ctc_decode(model: &GigaAm, mel: &[f32], mels: usize, frames: usize) -> Vec<(HeadName, String, Vec<usize>)> {
    let quantum = model.time_quantum();
    let t_q = frames.max(1).div_ceil(quantum);
    let cap = t_q * quantum;
    let mut padded = vec![0.0f32; mels * cap];
    for c in 0..mels {
        padded[c * cap..][..frames].copy_from_slice(&mel[c * frames..][..frames]);
    }
    let t_q_nz = NonZeroUsize::new(t_q).expect("t_q must be > 0");
    let mut jit = GigaAmCtcJit::builder(model.clone())
        .with_b_bound(NonZeroUsize::MIN)
        .with_t_q_bound(t_q_nz)
        .prepare(InputSpec::f32(&[1, mels, cap]), InputSpec::i32(&[1]))
        .expect("the fused plan");
    jit.mel_host_write::<f32>().expect("the mel input").copy_from(&padded).expect("the golden's mel");
    jit.lengths_host_write::<i32>().expect("the lengths").copy_from(&[frames as i32]).expect("the golden's length");
    jit.execute_bound(1, t_q as i64).expect("the encoder and the heads run");
    let cap_t_sub = subsampled_len(3, cap);
    let valid = subsampled_len(3, frames);
    [(HeadName::E2e, jit.e2e()), (HeadName::Raw, jit.raw())]
        .into_iter()
        .map(|(head, buffer)| {
            let mut decoder = model.config.heads.decoder(head).expect("a CTC model's head has a CTC decoder").clone();
            let mut log_probs = vec![0f32; cap_t_sub * decoder.total_vocab()];
            buffer.copyout_prefix(bytemuck::cast_slice_mut(&mut log_probs)).expect("the log-probabilities");
            let (text, token_frames) =
                decoder.decode_with_timestamps(&log_probs, cap_t_sub, valid).expect("the decode");
            (head, text, token_frames)
        })
        .collect()
}

/// `mine` against the reference's emissions: the same tokens, each at a frame within
/// `slack` of the reference's. Zero in f32. One in f16, where a near-tied blank flips to
/// the frame beside it: PyTorch's own f16 and f32 do so at the same token (one `▁` of the
/// Multilingual `e2e` head, frame 184 against 185), and svod's f16 at it for `ru`.
fn assert_emissions(
    head: HeadName,
    language: Option<&str>,
    decoder: &RnntDecoder,
    mine: &[(usize, usize)],
    want: &[(usize, usize)],
    slack: isize,
) {
    let spelled = |emissions: &[(usize, usize)]| {
        emissions
            .iter()
            .map(|(token, frame)| {
                format!(
                    "{:?}@{frame}",
                    decoder.vocabulary().get(*token).map(|piece| piece.text.as_str()).unwrap_or("?")
                )
            })
            .collect::<Vec<_>>()
            .join(" ")
    };
    let name = label(&format!("{head}: the reference's tokens"), language);
    assert_eq!(
        mine.iter().map(|emission| emission.0).collect::<Vec<_>>(),
        want.iter().map(|emission| emission.0).collect::<Vec<_>>(),
        "{name}\n  svod:      {}\n  reference: {}",
        spelled(mine),
        spelled(want)
    );
    let moved: Vec<String> = mine
        .iter()
        .zip(want)
        .filter(|((_, frame), (_, reference))| (*frame as isize - *reference as isize).abs() > slack)
        .map(|((token, frame), (_, reference))| {
            format!(
                "{:?} at {frame}, the reference's {reference}",
                decoder.vocabulary().get(*token).map(|piece| piece.text.as_str()).unwrap_or("?")
            )
        })
        .collect();
    assert!(moved.is_empty(), "{}: further than {slack} frame(s) from the reference's: {}", name, moved.join(", "));
}

/// The production decode of the golden's own mel in `mode`'s dtype — the encoder JIT at
/// its exact shape, each head's decoder — against that mode's golden: an RNN-T head's
/// token ids at the reference's frames, a CTC head's text and token frames.
fn check_decode(golden: Golden, mode: &str, dtype: DType, language: Option<&str>, slack: isize) {
    let tensors = golden.tensors(mode);
    let (mel, frames) = input(&tensors);
    let mels = mel.dim_const(1).expect("the mel bins");
    let mel = mel.to_vec::<f32>().expect("the mel");
    let model = golden.model(dtype, language);
    let end = suffix(language);
    let golden_frames = |head: HeadName| integers(&tensors, &format!("frames_{head}{end}"));
    if model.heads.as_rnnt().is_some() {
        for Decoded { head, decoder, emissions: mine } in rnnt_decode(&model, &mel, mels, frames) {
            let want: Vec<(usize, usize)> =
                integers(&tensors, &format!("tokens_{head}{end}")).into_iter().zip(golden_frames(head)).collect();
            assert_emissions(head, language, &decoder, &mine, &want, slack);
        }
    } else {
        for (head, text, token_frames) in ctc_decode(&model, &mel, mels, frames) {
            assert_eq!(
                token_frames,
                golden_frames(head),
                "{}",
                label(&format!("{head}: the reference's token frames"), language)
            );
            assert_eq!(
                text,
                golden.text(head, language),
                "{}",
                label(&format!("{head}: the reference's text"), language)
            );
        }
    }
}

/// The production decode of the golden's own mel is the reference's: the encoder JIT at
/// its exact shape, each head's decoder, under every language.
#[test_case::test_case(V4_RNNT; "v4 rnnt")]
#[test_case::test_case(V4_CTC; "v4 ctc")]
#[test_case::test_case(MULTILINGUAL; "multilingual")]
#[ignore = "heavy: a real checkpoint and its golden"]
fn decode_is_the_reference(golden: Golden) {
    for language in languages(golden) {
        check_decode(golden, "f32cpu", DType::Float32, language, 0);
    }
}

/// As [`decode_is_the_reference`], in f16 on a device, against the f16 golden's: the
/// same tokens, each within a frame of the reference's.
#[test_case::test_case(V4_RNNT; "v4 rnnt")]
#[test_case::test_case(V4_CTC; "v4 ctc")]
#[test_case::test_case(MULTILINGUAL; "multilingual")]
#[ignore = "heavy: a real checkpoint and its golden; a device: SVOD_DEVICE=CUDA:0 or AMD:0"]
fn decode_is_the_reference_in_f16(golden: Golden) {
    if !on_a_device() {
        eprintln!("skipped: the f16 tests need a device (SVOD_DEVICE=CUDA:0, or AMD:0)");
        return;
    }
    for language in languages(golden) {
        check_decode(golden, "f16cuda", DType::Float16, language, 1);
    }
}

// ---------------------------------------------------------------------------
// The transcriber over the clip
// ---------------------------------------------------------------------------

/// The transcriber over the golden's samples — svod's own mel, its bucketed and batched
/// encoder, both heads — spells the reference's texts, under every language.
#[test_case::test_case(V4_RNNT; "v4 rnnt")]
#[test_case::test_case(V4_CTC; "v4 ctc")]
#[test_case::test_case(MULTILINGUAL; "multilingual")]
#[ignore = "heavy: a real checkpoint and its golden"]
fn transcriber_spells_the_reference_text(golden: Golden) {
    let samples = reference(&golden.tensors("f32cpu"), "samples").to_vec::<f32>().expect("the samples");
    for language in languages(golden) {
        let model = golden.model(DType::Float32, language);
        let mut transcriber =
            GigaAmTranscriber::new(model, TranscribeOpts::default().with_beam_decode(false), samples.len())
                .expect("the transcriber");
        let (decodes, _) =
            transcriber.transcribe_windows(&[&samples], RunOptions::default()).expect("the transcription");
        let transcripts = &decodes[0].transcripts;
        assert_eq!(
            transcripts.primary().text(),
            golden.text(HeadName::E2e, language),
            "{}e2e: the reference's text",
            language.map(|tag| format!("{tag}: ")).unwrap_or_default()
        );
        let raw = transcripts.alternative(HeadName::Raw).expect("the raw alternative");
        assert_eq!(
            raw.text(),
            golden.text(HeadName::Raw, language),
            "{}raw: the reference's text",
            language.map(|tag| format!("{tag}: ")).unwrap_or_default()
        );
    }
}
