//! GigaAM's [`Transcriber`](svod_arch::pipelines::audio::Transcriber): the
//! per-window half of the long-form ASR pipeline.
//!
//! [`GigaAmTranscriber`] turns each decode-window of audio into a
//! [`Decode`](svod_arch::pipelines::audio::Decode): the `e2e` head's transcript
//! as the primary and the `raw` head's as the alternative beside it, words
//! relative to the window. The arch pipeline owns the splitting, the
//! decode-window geometry, the core-crop and the stitching. Every JIT is
//! prepared eagerly at construction, sized to the splitter's
//! `max_chunk_samples`. Pair it with a
//! [`Splitter`](svod_arch::pipelines::audio::Splitter) in an
//! [`Asr`](svod_arch::pipelines::audio::Asr).
//!
//! CTC fuses the encoder and both heads into one plan and reads back only the
//! log-probabilities. RN-T runs the encoder alone and hands its frames to each
//! head's projection and block-decode plans on the device; only tokens come
//! back.

use std::num::{NonZeroU32, NonZeroUsize};
use std::time::{Duration, Instant};

use bon::bon;
use snafu::{ResultExt, Snafu};
use svod_arch::ctc::{BeamDecoder, BeamOpts, CtcDecoder, GreedyDecoder};
use svod_arch::pipelines::audio::{Alternative, Decode, RunOptions, Transcriber, Transcript, Transcripts};
use svod_arch::rnnt::{BatchBlockStep, RnntDecoder, RnntOpts};
use svod_device::Buffer;
use svod_runtime::{KernelProfile, RunProfile, StageProfile};
use svod_tensor::PrepareConfig;

pub use svod_arch::pipelines::audio::Word;

use crate::audio::{MelJit, MelSpectrogram};
use crate::gigaam::ctc::{GigaAmCtcJit, GigaAmLangCtcJit};
use crate::gigaam::error::Error;
use crate::gigaam::jit::{GigaAmEncoderJit, GigaAmLangEncoderJit};
use crate::gigaam::language::LanguageTag;
use crate::gigaam::model::{GigaAm, Heads};
use crate::gigaam::rnnt::RnntBlockBackend;
use crate::gigaam::{HeadName, subsampled_len};
use crate::jit::{InputSpec, JitPlan};
use crate::state::scoped;

/// How a CTC head's decoder is configured inside [`GigaAmTranscriber`].
#[derive(Clone, Debug, Default)]
pub enum CtcDecodeStrategy {
    /// Keep the decoder specified by `config.json`.
    #[default]
    FromConfig,
    /// Force greedy decoding over the head's vocabulary.
    Greedy,
    /// Force beam decoding with the supplied options.
    Beam(BeamOpts),
}

const DEFAULT_MAX_SCORES_MIB: NonZeroUsize = NonZeroUsize::new(256).expect("256 > 0");

/// Structural knobs for [`GigaAmTranscriber`].
///
/// [`Default::default`] and [`TranscribeOpts::builder`] use deterministic
/// defaults without reading environment variables. Call
/// [`TranscribeOpts::from_env`] to explicitly opt into `SVOD_*` overrides:
///
/// | Field             | Env var                | Fallback     |
/// |-------------------|------------------------|--------------|
/// | `ctc_decode`      | `SVOD_BEAM_DECODE=1`   | `FromConfig` |
/// | `max_scores_mib`  | `SVOD_MAX_SCORES_MIB`  | `256`        |
/// | `max_batch`       | `SVOD_MAX_BATCH`       | `None`       |
/// | `rnnt_min_lanes`  | `SVOD_RNNT_MIN_LANES`  | `None`       |
#[derive(Clone, Debug)]
pub struct TranscribeOpts {
    /// Override for CTC head decoders (no-op for RN-T).
    pub ctc_decode: CtcDecodeStrategy,
    /// Per-allocation budget for the SDPA scores buffer. Caps `max_batch`
    /// so two simultaneously live scores tensors stay under `2 × max_scores_mib`
    /// MiB.
    pub max_scores_mib: NonZeroUsize,
    /// Optional explicit cap on encoder batch size (still clamped to `1..=config.max_batch_size`).
    pub max_batch: Option<NonZeroUsize>,
    /// Optional override for the minimum RNN-T decode wave lane count.
    pub rnnt_min_lanes: Option<NonZeroUsize>,
}

impl Default for TranscribeOpts {
    fn default() -> Self {
        Self {
            ctc_decode: CtcDecodeStrategy::default(),
            max_scores_mib: DEFAULT_MAX_SCORES_MIB,
            max_batch: None,
            rnnt_min_lanes: None,
        }
    }
}

#[bon]
impl TranscribeOpts {
    #[builder]
    pub fn builder(
        #[builder(default)] ctc_decode: CtcDecodeStrategy,
        #[builder(default = DEFAULT_MAX_SCORES_MIB)] max_scores_mib: NonZeroUsize,
        max_batch: Option<NonZeroUsize>,
        rnnt_min_lanes: Option<NonZeroUsize>,
    ) -> Self {
        Self { ctc_decode, max_scores_mib, max_batch, rnnt_min_lanes }
    }

    pub fn with_beam_decode(mut self, beam: bool) -> Self {
        self.ctc_decode =
            if beam { CtcDecodeStrategy::Beam(BeamOpts::default()) } else { CtcDecodeStrategy::FromConfig };
        self
    }

    /// Read `SVOD_*` environment overrides, falling back to [`Self::default`].
    pub fn from_env() -> Self {
        let env_nonzero = |key: &str| std::env::var(key).ok().and_then(|s| s.parse::<NonZeroUsize>().ok());
        let ctc_decode = if std::env::var("SVOD_BEAM_DECODE").as_deref() == Ok("1") {
            CtcDecodeStrategy::Beam(BeamOpts::default())
        } else {
            CtcDecodeStrategy::FromConfig
        };
        Self {
            ctc_decode,
            max_scores_mib: env_nonzero("SVOD_MAX_SCORES_MIB").unwrap_or(DEFAULT_MAX_SCORES_MIB),
            max_batch: env_nonzero("SVOD_MAX_BATCH"),
            rnnt_min_lanes: env_nonzero("SVOD_RNNT_MIN_LANES"),
        }
    }
}

pub(crate) enum CtcJit {
    Plain(GigaAmCtcJit),
    Lang(GigaAmLangCtcJit),
}

pub(crate) enum EncoderJit {
    Plain(GigaAmEncoderJit),
    Lang(GigaAmLangEncoderJit),
}

/// The plans and decoders of both heads. One instance per transcriber, so the
/// variant-size disparity is irrelevant — boxing would just add an allocation.
#[allow(clippy::large_enum_variant)]
pub(crate) enum HeadDecoder {
    Ctc { jit: CtcJit, decoders: [CtcDecoder; 2] },
    Rnnt { jit: EncoderJit, backends: [RnntBlockBackend; 2], decoders: [RnntDecoder; 2], wave: Wave },
}

/// Decode lanes of a wave: at least this many, so the per-block readback and
/// launch floor are amortized over whole encoder batches. State per lane is
/// tiny; 64 lanes cost 1.3x a 32-lane block for 2x the chunks (RTX 3060),
/// halving the wave count.
const MIN_LANES: usize = 64;

/// The RNN-T decode lanes one block runs over. A wave fills across encoder
/// batches, each head taking a batch's frames into its next free lanes, and is
/// decoded once every lane holds a window: per lane in a wave, a block's steps
/// take as long as the lane with the most frames.
#[derive(Debug)]
pub(crate) struct Wave {
    lanes: usize,
    /// The windows in the wave's lanes, in order.
    windows: Vec<usize>,
}

impl Wave {
    /// A wave of at least `min` lanes, a whole number of encoder batches of `batch`.
    fn new(min: usize, batch: usize) -> Self {
        Self { lanes: min.max(batch).div_ceil(batch) * batch, windows: Vec::new() }
    }

    /// The windows of a batch join the wave's free lanes.
    fn push(&mut self, windows: impl IntoIterator<Item = usize>) {
        self.windows.extend(windows);
    }

    /// Every lane holds a window.
    fn is_full(&self) -> bool {
        self.windows.len() == self.lanes
    }

    /// The wave's windows, the wave emptied.
    fn take(&mut self) -> Vec<usize> {
        std::mem::take(&mut self.windows)
    }
}

/// One stage of a call, as the clock, the profile and the log name it.
#[derive(Clone, Copy)]
enum Stage {
    Mel,
    Encode,
    Decode,
}

/// The three stage walls of a call, accumulated across its batches, and the one
/// batch whose kernels were captured. The JITs submit async and the GPU drains
/// on the first host read, so each wall is bounded by its stage's drain point.
struct Clock {
    walls: [Duration; 3],
    /// The first window of the batch whose kernels are captured.
    captured: Option<usize>,
    /// That batch's kernels, under their stage's name.
    kernels: Option<(&'static str, Vec<KernelProfile>)>,
}

impl Clock {
    /// Over `windows` windows in batches of `max_batch`: with `profile`, the
    /// fourth batch's kernels are captured — past the warm-up — or the last one's.
    fn new(profile: bool, windows: usize, max_batch: usize) -> Self {
        let batches = windows.div_ceil(max_batch);
        Self {
            walls: [Duration::ZERO; 3],
            captured: profile.then(|| 3.min(batches.saturating_sub(1)) * max_batch),
            kernels: None,
        }
    }

    /// Whether the batch starting at `window` is the one captured.
    fn captures(&self, window: usize) -> bool {
        self.captured == Some(window)
    }

    fn add(&mut self, stage: Stage, wall: Duration) {
        self.walls[stage as usize] += wall;
    }

    /// A captured batch's kernels, under their stage's name.
    fn capture(&mut self, name: &'static str, kernels: Option<Vec<KernelProfile>>) {
        if let Some(kernels) = kernels {
            self.kernels = Some((name, kernels));
        }
    }

    /// The call's profile in execution order: host mel, GPU encode (with
    /// captured kernels), and host decode.
    fn profile(self) -> Option<RunProfile> {
        let (name, kernels) = self.kernels?;
        let mut profile = RunProfile::default();
        profile.push(StageProfile::host("mel", self.walls[Stage::Mel as usize]));
        profile.push(StageProfile::gpu(name, self.walls[Stage::Encode as usize], kernels));
        profile.push(StageProfile::host("decode", self.walls[Stage::Decode as usize]));
        Some(profile)
    }
}

/// `f`'s result, and how long it took.
fn timed<T>(f: impl FnOnce() -> Result<T, TranscribeError>) -> Result<(T, Duration), TranscribeError> {
    let start = Instant::now();
    let out = f()?;
    Ok((out, start.elapsed()))
}

/// One call's windows: what each takes — its mel length — and gives — its texts.
struct Run<'a> {
    windows: &'a [&'a [f32]],
    /// Mel frames per window.
    lens: Vec<usize>,
    /// Per window, per head: its text and its words on the window's clock.
    out: Vec<HeadTexts>,
    sample_rate: NonZeroU32,
    clock: Clock,
}

impl Run<'_> {
    /// Seconds per encoder frame of `window`: its length over the frames it kept.
    fn frame_shift(&self, mel_len: usize, window: usize) -> f32 {
        (self.windows[window].len() as f32 / self.sample_rate.get() as f32) / (subsampled_len(3, mel_len).max(1) as f32)
    }

    /// The windows' decodes, and the profile.
    fn finish(self, language: Option<&str>) -> (Vec<Decode>, Option<RunProfile>) {
        let decodes = self
            .out
            .into_iter()
            .map(|[(e2e, e2e_words), (raw, raw_words)]| Decode {
                transcripts: Transcripts::new(
                    Transcript::new(e2e, e2e_words, Vec::new()),
                    [Alternative::new(HeadName::Raw.as_str(), Transcript::new(raw, raw_words, Vec::new()))],
                ),
                language: language.map(str::to_string),
                consumed_sec: None,
            })
            .collect();
        (decodes, self.clock.profile())
    }
}

/// CTC equivalent of [`RnntDecoder::frames_to_words`].
///
/// Walks the decoded `text` in lockstep with `frames` (CTC's
/// `decode_with_timestamps` returns one frame index per emitted *token*; for
/// GigaAM's char-level vocab one token == one Unicode scalar, so `text.chars()`
/// is the right zip target). Splits on ASCII space — no SentencePiece on the
/// CTC side. Returns chunk-relative `[start, end)` in seconds.
pub(crate) fn ctc_frames_to_words(text: &str, frames: &[usize], frame_shift: f32) -> Vec<Word> {
    let mut words: Vec<Word> = Vec::new();
    let mut current = String::new();
    let mut separator = String::new();
    let mut first_frame = 0usize;
    let mut last_frame = 0usize;

    let commit = |words: &mut Vec<Word>, current: &mut String, first: usize, last: usize| {
        if !current.is_empty() {
            words.push(Word {
                text: std::mem::take(current),
                start: first as f32 * frame_shift,
                end: (last + 1) as f32 * frame_shift,
            });
        }
    };

    for (ch, &frame) in text.chars().zip(frames.iter()) {
        if ch == ' ' {
            commit(&mut words, &mut current, first_frame, last_frame);
            separator.push(ch);
            continue;
        }
        if current.is_empty() {
            first_frame = frame;
            current.push_str(&std::mem::take(&mut separator));
        }
        current.push(ch);
        last_frame = frame;
    }
    commit(&mut words, &mut current, first_frame, last_frame);
    words
}

fn rnnt_decode_err(e: svod_arch::rnnt::RnntDecodeError<crate::jit::JitError>) -> TranscribeError {
    TranscribeError::RnntDecode { source: Box::new(e) }
}

/// One window's transcript from each head, in `HeadName` order.
type HeadTexts = [(String, Vec<Word>); 2];

/// `[make(E2e), make(Raw)]`.
fn pair<T>(mut make: impl FnMut(HeadName) -> Result<T, TranscribeError>) -> Result<[T; 2], TranscribeError> {
    Ok([make(HeadName::E2e)?, make(HeadName::Raw)?])
}

/// [`Transcriber::transcribe_windows`] output: the per-window decodes plus the
/// optional per-stage GPU profile.
type WindowDecode = Result<(Vec<Decode>, Option<RunProfile>), TranscribeError>;

// ─── Errors ───────────────────────────────────────────────────────────────

/// Per-window decode failures. Variants stay pattern-matchable rather than
/// type-erased into `Box<dyn Error>`, mirroring `RnntDecodeError<JitError>`.
#[derive(Debug, Snafu)]
#[snafu(visibility(pub(crate)))]
pub enum TranscribeError {
    #[snafu(display("{source}"), context(false))]
    Jit {
        #[snafu(source(from(crate::jit::JitError, Box::new)))]
        source: Box<crate::jit::JitError>,
    },
    #[snafu(display("{source}"))]
    CtcDecode { source: svod_arch::ctc::DecodeError },
    #[snafu(display("{source}"))]
    RnntDecode { source: Box<svod_arch::rnnt::RnntDecodeError<crate::jit::JitError>> },
    #[snafu(display("{source}"))]
    Model {
        #[snafu(source(from(crate::gigaam::error::Error, Box::new)))]
        source: Box<crate::gigaam::error::Error>,
    },
    #[snafu(display("{source}"), context(false))]
    Tensor {
        #[snafu(source(from(svod_tensor::error::Error, Box::new)))]
        source: Box<svod_tensor::error::Error>,
    },
    #[snafu(display("{source}"), context(false))]
    Device {
        #[snafu(source(from(svod_device::error::Error, Box::new)))]
        source: Box<svod_device::error::Error>,
    },
    #[snafu(display(
        "chunk mel length {mel_frames} exceeds transcriber capacity {max_t_mel}; \
         size the transcriber from Splitter::max_chunk_samples (e.g. via Asr::assemble)"
    ))]
    CapacityExceeded { mel_frames: usize, max_t_mel: usize },
}

// ─── Transcriber ──────────────────────────────────────────────────────────

/// Per-window GigaAM transcriber: the prepared encoder/head JITs + mel
/// front-end. Implements [`svod_arch::pipelines::audio::Transcriber`]; pair it
/// with a [`Splitter`](svod_arch::pipelines::audio::Splitter) in an
/// [`Asr`](svod_arch::pipelines::audio::Asr). Every JIT is prepared eagerly at
/// construction, sized to the `max_chunk_samples` the splitter will emit
/// (clamped to the encoder's capacity).
pub struct GigaAmTranscriber {
    model: GigaAm,
    mel: MelSpectrogram,
    /// Graph front-end over host-framed windows; its device output feeds the
    /// encoder's mel input.
    mel_jit: MelJit,
    /// Host staging for the mel JIT's device-local `[max_batch, framed_len]`
    /// input: one `copyin` of the batch's rows instead of kernels reading
    /// pinned host memory over the bus. Rows past the batch are stale; their
    /// frame count is zero, so the mel graph masks them to zero.
    framed: Vec<f32>,
    language_vec: Option<Vec<f32>>,
    head_decoder: HeadDecoder,
    max_batch: usize,
    max_t_mel: usize,
}

impl GigaAmTranscriber {
    /// Build the transcriber and prepare every JIT eagerly, sized to
    /// `max_chunk_samples` (the splitter's emission ceiling) clamped to the
    /// encoder's capacity. `model` is cloned into each JIT (cheap: weights are
    /// shared via `Tensor` handle Arcs).
    pub fn new(model: GigaAm, opts: TranscribeOpts, max_chunk_samples: usize) -> Result<Self, TranscribeError> {
        let mel = model.mel_spectrogram();
        let cfg = &model.config;
        let bounds = model.encoder_bounds();
        // Clamp the splitter's emission ceiling to encoder capacity, then round
        // up to the next power of two aligned to `time_quantum` so the JIT
        // codegen sees a clean symbolic factorisation without runtime padding.
        let quantum = cfg.time_quantum();
        let max_mel_aligned = (cfg.max_mel_frames / quantum).max(1) * quantum;
        let chunk_samples_cap = max_chunk_samples.min(bounds.max_samples());
        let chunk_mel = (chunk_samples_cap / cfg.hop_length).saturating_add(2 * cfg.subsampling_factor);
        let max_t_mel = (chunk_mel.max(quantum).next_power_of_two().div_ceil(quantum) * quantum).min(max_mel_aligned);
        let max_t_q = max_t_mel / quantum;

        // SDPA scores `[B, H, T', T']` are live twice during attention (once
        // per stack at its own rate); budget `max_batch` so they stay under
        // `2 * max_scores_mib`.
        let t_sub_max = (max_t_mel / cfg.subsampling_factor).max(1);
        let bytes_per_batch = cfg.encoder.scores_len(t_sub_max) * model.encoder.input_dtype().bytes();
        let target_scores_bytes = opts.max_scores_mib.get() * 1024 * 1024;
        let max_batch = (target_scores_bytes / bytes_per_batch.max(1)).max(1).min(cfg.max_batch_size);
        let max_batch = match opts.max_batch {
            Some(cap) => max_batch.min(cap.get()).max(1),
            None => max_batch,
        };

        // Device-local output: the log-probs and frames come back in one copy
        // over the copy engine rather than through uncached reads of the
        // host-mapped BAR.
        let prepare_config = PrepareConfig::device_local();
        let mel_spec = InputSpec::f32(&[max_batch, cfg.n_mels, max_t_mel]).device_local();
        let lengths_spec = InputSpec::i32(&[max_batch]);
        let uses_lang = model.uses_language_embedding();
        let language_vec = if uses_lang {
            let lang = model.language.as_ref().expect("uses_language_embedding requires language");
            Some(lang.vector().as_vec::<f32>()?)
        } else {
            None
        };
        let lang_spec = language_vec.as_ref().map(|v| InputSpec::f32(&[1, v.len()]));
        // Framed rows long enough for exactly `max_t_mel` frames.
        let framed_len = (max_t_mel - 1) * cfg.hop_length + cfg.n_fft;
        let mut mel_jit = MelJit::new(mel.clone()).with_b_bound(max_batch);
        scoped("mel", || {
            mel_jit.prepare_with_config(
                InputSpec::f32(&[max_batch, framed_len]).device_local(),
                InputSpec::i32(&[max_batch]),
                &PrepareConfig::device_local(),
            )
        })?;
        let framed = vec![0.0f32; max_batch * framed_len];

        let head_decoder = match &model.heads {
            Heads::Ctc { .. } => {
                let decoders = pair(|head| {
                    let decoder = model.config.heads.decoder(head).expect("a CTC model's head has a CTC decoder");
                    Ok(match &opts.ctc_decode {
                        CtcDecodeStrategy::FromConfig => decoder.clone(),
                        CtcDecodeStrategy::Greedy => {
                            CtcDecoder::Greedy(GreedyDecoder::new(decoder.vocabulary().to_vec()))
                        }
                        CtcDecodeStrategy::Beam(beam_opts) => CtcDecoder::Beam(Box::new(BeamDecoder::new(
                            decoder.vocabulary().to_vec(),
                            beam_opts.clone(),
                        ))),
                    })
                })?;
                let jit = if let Some(lang_spec) = lang_spec {
                    let mut jit = GigaAmLangCtcJit::new(model.clone()).with_b_bound(max_batch).with_t_q_bound(max_t_q);
                    scoped("ctc_head", || jit.prepare_with_config(mel_spec, lengths_spec, lang_spec, &prepare_config))?;
                    CtcJit::Lang(jit)
                } else {
                    let mut jit = GigaAmCtcJit::new(model.clone()).with_b_bound(max_batch).with_t_q_bound(max_t_q);
                    scoped("ctc_head", || jit.prepare_with_config(mel_spec, lengths_spec, &prepare_config))?;
                    CtcJit::Plain(jit)
                };
                HeadDecoder::Ctc { jit, decoders }
            }
            Heads::Rnnt { .. } => {
                let decoders = pair(|head| {
                    let transducer =
                        model.config.heads.transducer(head).expect("an RNN-T model's head has a transducer");
                    let vocab = transducer
                        .vocabulary()
                        .ok_or_else(|| Error::DecoderConfig {
                            message: format!(
                                "heads.{head} has an unresolved SentencePiece model; load tokenizers before building GigaAmTranscriber"
                            ),
                        })
                        .context(ModelSnafu)?;
                    Ok(RnntDecoder::new(
                        vocab.clone(),
                        RnntOpts { max_symbols_per_step: transducer.max_symbols_per_step },
                    ))
                })?;
                let jit = if let Some(lang_spec) = lang_spec {
                    let mut jit =
                        GigaAmLangEncoderJit::new(model.clone()).with_b_bound(max_batch).with_t_q_bound(max_t_q);
                    scoped("encoder", || jit.prepare_with_config(mel_spec, lengths_spec, lang_spec, &prepare_config))?;
                    EncoderJit::Lang(jit)
                } else {
                    let mut jit = GigaAmEncoderJit::new(model.clone()).with_b_bound(max_batch).with_t_q_bound(max_t_q);
                    scoped("encoder", || jit.prepare_with_config(mel_spec, lengths_spec, &prepare_config))?;
                    EncoderJit::Plain(jit)
                };
                let wave = Wave::new(opts.rnnt_min_lanes.map_or(MIN_LANES, NonZeroUsize::get), max_batch);
                let max_t_sub = subsampled_len(3, max_t_mel);
                let backends = pair(|head| {
                    let (head, transducer) = (
                        model
                            .heads
                            .rnnt(head)
                            .ok_or_else(|| Error::DecoderConfig { message: "an RNN-T head of a CTC model".into() })
                            .context(ModelSnafu)?,
                        model.config.heads.transducer(head).expect("an RNN-T model's head has a transducer"),
                    );
                    Ok(RnntBlockBackend::from_head(
                        head.clone(),
                        transducer.max_symbols_per_step,
                        wave.lanes,
                        max_batch,
                        max_t_sub,
                    )?)
                })?;
                HeadDecoder::Rnnt { jit, backends, decoders, wave }
            }
        };

        Ok(Self { model, mel, mel_jit, framed, language_vec, head_decoder, max_batch, max_t_mel })
    }

    pub fn model(&self) -> &GigaAm {
        &self.model
    }

    /// Windows one compiled dispatch decodes. Every dispatch runs at this batch
    /// shape, so a caller pooling windows fills batches of exactly this size.
    pub fn max_batch(&self) -> usize {
        self.max_batch
    }

    pub fn max_t_mel(&self) -> usize {
        self.max_t_mel
    }

    /// Largest waveform window length (samples) whose mel frame count fits in `max_t_mel`.
    pub fn max_window_samples(&self) -> usize {
        let cfg = self.mel.config();
        let pad = if cfg.center { 2 * (cfg.n_fft / 2) } else { 0 };
        self.mel.frames_len(self.max_t_mel).saturating_sub(pad) + (cfg.hop_length - 1)
    }

    pub fn language(&self) -> Option<&str> {
        self.model.language.as_ref().map(|language| language.tag.as_str())
    }

    pub fn parse_language(&self, tag: &str) -> Result<LanguageTag, Error> {
        self.model.parse_language(tag)
    }

    pub fn set_language_tag(&mut self, tag: LanguageTag) -> Result<(), TranscribeError> {
        let language = self
            .model
            .language
            .as_mut()
            .ok_or_else(|| Error::DecoderConfig { message: "this model has no language conditioning".into() })
            .context(ModelSnafu)?;
        language.apply_tag(tag)?;
        if let Some(dst) = self.language_vec.as_mut() {
            *dst = language.vector().as_vec::<f32>()?;
        }
        Ok(())
    }

    pub fn set_language(&mut self, tag: &str) -> Result<(), TranscribeError> {
        let parsed = self.parse_language(tag).context(ModelSnafu)?;
        self.set_language_tag(parsed)
    }

    #[cfg(test)]
    pub(crate) fn seed_stale_wave_for_test(&mut self) {
        let HeadDecoder::Rnnt { wave, backends, .. } = &mut self.head_decoder else { return };
        wave.push([64, 65]);
        backends[0].stats.n_blocks = 7;
    }

    #[cfg(test)]
    pub(crate) fn rnnt_wave_state_for_test(&self) -> (usize, u64) {
        let HeadDecoder::Rnnt { wave, backends, .. } = &self.head_decoder else { return (0, 0) };
        (wave.windows.len(), backends[0].stats.n_blocks)
    }
}

impl HeadDecoder {
    /// The encoder over one batch: the mel and the lengths into its plan, on
    /// the mel's clock; the plan run on the encoder's, its kernels captured when
    /// `profile`; and, for RNN-T, each head's projection of the frames into the
    /// wave's free lanes — device to device, the frames never read by the host.
    #[allow(clippy::too_many_arguments)]
    fn encode(
        &mut self,
        mel: &Buffer,
        lens: &[usize],
        n_mels: usize,
        max_t_mel: usize,
        t_q: usize,
        live_t_sub: usize,
        language_vec: Option<&[f32]>,
        clock: &mut Clock,
        profile: bool,
    ) -> Result<(), TranscribeError> {
        let live_b = lens.len();
        let active_mel_bytes = live_b * n_mels * max_t_mel * std::mem::size_of::<f32>();
        match self {
            Self::Ctc { jit, .. } => {
                let (kernels, wall_mel, wall_enc) = match jit {
                    CtcJit::Plain(jit) => {
                        let (_, wall_mel) = timed(|| feed(jit, mel, active_mel_bytes, lens, None))?;
                        let (kernels, wall_enc) = timed(|| {
                            Ok(if profile {
                                Some(jit.execute_with_vars_profiled(&[("b", live_b as i64), ("t_q", t_q as i64)])?)
                            } else {
                                jit.execute_bound(live_b as i64, t_q as i64)?;
                                None
                            })
                        })?;
                        (kernels, wall_mel, wall_enc)
                    }
                    CtcJit::Lang(jit) => {
                        let (_, wall_mel) = timed(|| feed(jit, mel, active_mel_bytes, lens, language_vec))?;
                        let (kernels, wall_enc) = timed(|| {
                            Ok(if profile {
                                Some(jit.execute_with_vars_profiled(&[("b", live_b as i64), ("t_q", t_q as i64)])?)
                            } else {
                                jit.execute_bound(live_b as i64, t_q as i64)?;
                                None
                            })
                        })?;
                        (kernels, wall_mel, wall_enc)
                    }
                };
                clock.add(Stage::Mel, wall_mel);
                clock.add(Stage::Encode, wall_enc);
                clock.capture("ctc_head", kernels);
            }
            Self::Rnnt { jit, backends, wave, .. } => {
                let (kernels, wall_mel, wall_enc) = match jit {
                    EncoderJit::Plain(jit) => {
                        let (_, wall_mel) = timed(|| feed(jit, mel, active_mel_bytes, lens, None))?;
                        let (kernels, wall_enc) = timed(|| {
                            Ok(if profile {
                                Some(jit.execute_with_vars_profiled(&[("b", live_b as i64), ("t_q", t_q as i64)])?)
                            } else {
                                jit.execute_bound(live_b as i64, t_q as i64)?;
                                None
                            })
                        })?;
                        (kernels, wall_mel, wall_enc)
                    }
                    EncoderJit::Lang(jit) => {
                        let (_, wall_mel) = timed(|| feed(jit, mel, active_mel_bytes, lens, language_vec))?;
                        let (kernels, wall_enc) = timed(|| {
                            Ok(if profile {
                                Some(jit.execute_with_vars_profiled(&[("b", live_b as i64), ("t_q", t_q as i64)])?)
                            } else {
                                jit.execute_bound(live_b as i64, t_q as i64)?;
                                None
                            })
                        })?;
                        (kernels, wall_mel, wall_enc)
                    }
                };
                clock.add(Stage::Mel, wall_mel);
                clock.add(Stage::Encode, wall_enc);
                clock.capture("encoder", kernels);
                let (_, wall) = timed(|| {
                    let frames = match jit {
                        EncoderJit::Plain(jit) => jit.frames()?,
                        EncoderJit::Lang(jit) => jit.frames()?,
                    };
                    for backend in backends.iter_mut() {
                        backend.bind_frames(wave.windows.len(), live_b, live_t_sub, frames)?;
                    }
                    Ok(())
                })?;
                clock.add(Stage::Encode, wall);
            }
        }
        Ok(())
    }

    /// One batch's windows under both heads, each on the decode's clock: a CTC
    /// plan's log-probabilities read back once per head and decoded window by
    /// window; the RNN-T heads' windows joining the wave, decoded once the wave
    /// is full or the batch the last.
    fn decode(
        &mut self,
        run: &mut Run<'_>,
        max_t_sub: usize,
        batch: &[usize],
        last: bool,
    ) -> Result<(), TranscribeError> {
        match self {
            Self::Ctc { jit, decoders } => {
                let (e2e_buf, raw_buf) = match jit {
                    CtcJit::Plain(jit) => (jit.e2e()?, jit.raw()?),
                    CtcJit::Lang(jit) => (jit.e2e()?, jit.raw()?),
                };
                for (head, (log_probs, decoder)) in [e2e_buf, raw_buf].into_iter().zip(decoders.iter_mut()).enumerate()
                {
                    let item_stride = max_t_sub * decoder.total_vocab();
                    // One prefix copyout per head drains the fused dispatch
                    // and skips the inactive lanes of a partial last batch.
                    let mut raw = vec![0f32; batch.len() * item_stride];
                    log_probs.copyout_prefix(bytemuck::cast_slice_mut(&mut raw))?;
                    for (row, &window) in batch.iter().enumerate() {
                        let mel_len = run.lens[window];
                        let shift = run.frame_shift(mel_len, window);
                        let ((text, frames), wall) = timed(|| {
                            decoder
                                .decode_with_timestamps(
                                    &raw[row * item_stride..][..item_stride],
                                    max_t_sub,
                                    subsampled_len(3, mel_len),
                                )
                                .context(CtcDecodeSnafu)
                        })?;
                        run.clock.add(Stage::Decode, wall);
                        let words = ctc_frames_to_words(&text, &frames, shift);
                        run.out[window][head] = (text, words);
                    }
                }
            }
            Self::Rnnt { backends, decoders, wave, .. } => {
                wave.push(batch.iter().copied());
                if wave.is_full() || last {
                    decode_wave(backends, decoders, wave.take(), run)?;
                }
            }
        }
        Ok(())
    }

    /// The RNN-T heads' last partial wave; nothing for CTC, whose every batch is decoded whole.
    fn finish(&mut self, run: &mut Run<'_>) -> Result<(), TranscribeError> {
        if let Self::Rnnt { backends, decoders, wave, .. } = self
            && !wave.windows.is_empty()
        {
            decode_wave(backends, decoders, wave.take(), run)?;
        }
        Ok(())
    }

    /// The RNN-T block stats of a call over `frames_total` encoder frames, the
    /// `e2e` head's.
    fn log_block_stats(&self, frames_total: usize) {
        if let Self::Rnnt { backends, wave, .. } = self {
            let s = &backends[0].stats;
            let block_steps = BatchBlockStep::block_steps(&backends[0]) as u64;
            let lanes = wave.lanes as u64;
            tracing::info!(
                target: "svod_model::gigaam::transcribe",
                n_blocks = s.n_blocks,
                steps_per_lane = s.n_blocks * block_steps,
                tokens_emitted = s.steps_emitted,
                tape_slots = s.n_blocks * lanes * block_steps,
                frames_total,
                exec_ms = s.t_exec.as_secs_f64() * 1e3,
                read_ms = s.t_read.as_secs_f64() * 1e3,
                "rnnt block stats (e2e head)",
            );
        }
    }
}

/// The mel, lengths, and optional language embedding into the encoder plan.
fn feed(
    plan: &mut impl JitPlan,
    mel: &Buffer,
    active_mel_bytes: usize,
    lens: &[usize],
    language_vec: Option<&[f32]>,
) -> Result<(), TranscribeError> {
    plan.input_mut("mel")?.copy_region_from(0, mel, 0, active_mel_bytes)?;
    pack_lengths_buffer(plan.input_host_write("lengths")?, lens);
    if let Some(vec) = language_vec {
        let mut lang = plan.input_host_write::<f32>("language")?;
        lang.as_mut_slice().copy_from_slice(vec);
    }
    Ok(())
}

/// The windows of a wave decoded under both RNN-T heads into `run`.
fn decode_wave(
    backends: &mut [RnntBlockBackend; 2],
    decoders: &[RnntDecoder; 2],
    wave: Vec<usize>,
    run: &mut Run<'_>,
) -> Result<(), TranscribeError> {
    let start = Instant::now();
    let valid: Vec<usize> = wave.iter().map(|&w| subsampled_len(3, run.lens[w])).collect();
    for (head, (backend, decoder)) in backends.iter_mut().zip(decoders.iter()).enumerate() {
        backend.set_valid(&valid)?;
        let decoded = decoder.decode_batch_blocks(&valid, backend).map_err(rnnt_decode_err)?;
        for (slot, (text, emissions)) in decoded.into_iter().enumerate() {
            let window = wave[slot];
            let words = decoder.frames_to_words(&emissions, run.frame_shift(run.lens[window], window));
            run.out[window][head] = (text, words);
        }
    }
    run.clock.add(Stage::Decode, start.elapsed());
    Ok(())
}

/// The windows framed on the host and through the mel plan: its output, on the
/// device. One `copyin` of the batch's rows into the plan's device-local input,
/// instead of kernels reading pinned host memory over the bus; rows past the
/// batch are stale, and their frame count zero, so the mel graph masks them.
fn log_mel<'a>(
    mel: &MelSpectrogram,
    mel_jit: &'a mut MelJit,
    framed: &mut [f32],
    max_batch: usize,
    windows: &[&[f32]],
    lens: &[usize],
) -> Result<&'a Buffer, TranscribeError> {
    let framed_len = framed.len() / max_batch;
    for (row, window) in framed.chunks_mut(framed_len).zip(windows) {
        mel.try_frame_into(window, row)?;
    }
    mel_jit.framed_mut()?.copyin_at(0, bytemuck::cast_slice(&framed[..windows.len() * framed_len]))?;
    pack_lengths_buffer(mel_jit.frames_host_write::<i32>()?, lens);
    mel_jit.execute_bound(windows.len() as i64)?;
    Ok(mel_jit.output()?)
}

impl Transcriber for GigaAmTranscriber {
    type Error = TranscribeError;

    fn sample_rate(&self) -> NonZeroU32 {
        self.model.config.sample_rate
    }

    /// Encode + decode each decode-window's audio into its heads' transcripts
    /// (word times relative to the window start). Every JIT submits async and
    /// the GPU drains on the first host read, so a stage's wall is bounded by
    /// its drain point. The trait's `transcribe_chunks` default does the
    /// core-crop and stitch.
    fn transcribe_windows(&mut self, windows: &[&[f32]], opts: RunOptions) -> WindowDecode {
        if let HeadDecoder::Rnnt { backends, wave, .. } = &mut self.head_decoder {
            wave.take();
            for backend in backends {
                backend.stats = Default::default();
            }
        }
        // No windows (silence-only audio): nothing to encode.
        if windows.is_empty() {
            return Ok((Vec::new(), opts.profile.then(RunProfile::default)));
        }
        let (max_batch, max_t_mel) = (self.max_batch, self.max_t_mel);
        let mut run = Run {
            windows,
            lens: windows.iter().map(|w| self.mel.num_frames(w.len())).collect(),
            out: vec![std::array::from_fn(|_| (String::new(), Vec::new())); windows.len()],
            sample_rate: self.model.config.sample_rate,
            clock: Clock::new(opts.profile, windows.len(), max_batch),
        };
        // A window longer than the plans were sized for would overrun the mel
        // plan's framed rows: fail cleanly instead of overrunning. `Asr::assemble`
        // sizes the transcriber from the splitter, so a hand-mismatched
        // splitter/transcriber pair is what reaches this.
        if let Some(&mel_frames) = run.lens.iter().find(|&&m| m > max_t_mel) {
            return CapacityExceededSnafu { mel_frames, max_t_mel }.fail();
        }
        let max_t_sub = subsampled_len(3, max_t_mel);
        let n_mels = self.model.config.n_mels;
        let lcm_ds = self.model.config.encoder.lcm_downsample();
        let mut order: Vec<usize> = (0..windows.len()).collect();
        order.sort_by(|&a, &b| run.lens[b].cmp(&run.lens[a]).then_with(|| a.cmp(&b)));
        let mut chunks = order.chunks(max_batch).enumerate().peekable();
        while let Some((batch_idx, batch_windows)) = chunks.next() {
            let last = chunks.peek().is_none();
            let captured = run.clock.captures(batch_idx * max_batch);
            let batch_audio: Vec<&[f32]> = batch_windows.iter().map(|&w| windows[w]).collect();
            let batch_lens: Vec<usize> = batch_windows.iter().map(|&w| run.lens[w]).collect();
            let batch_max_mel = batch_lens.iter().copied().max().unwrap_or(0);
            let t_q = self.model.config.mel_frames_to_quanta(batch_max_mel);
            let live_t_sub = t_q * lcm_ds;
            let (mel, wall) = timed(|| {
                log_mel(&self.mel, &mut self.mel_jit, &mut self.framed, max_batch, &batch_audio, &batch_lens)
            })?;
            run.clock.add(Stage::Mel, wall);
            self.head_decoder.encode(
                mel,
                &batch_lens,
                n_mels,
                max_t_mel,
                t_q,
                live_t_sub,
                self.language_vec.as_deref(),
                &mut run.clock,
                captured,
            )?;
            self.head_decoder.decode(&mut run, max_t_sub, batch_windows, last)?;
        }
        self.head_decoder.finish(&mut run)?;
        self.head_decoder.log_block_stats(run.lens.iter().map(|&len| subsampled_len(3, len)).sum());
        tracing::info!(
            target: "svod_model::gigaam::transcribe",
            windows = windows.len(),
            mel_ms = run.clock.walls[Stage::Mel as usize].as_secs_f64() * 1e3,
            encoder_ms = run.clock.walls[Stage::Encode as usize].as_secs_f64() * 1e3,
            decode_ms = run.clock.walls[Stage::Decode as usize].as_secs_f64() * 1e3,
            "gigaam stage breakdown",
        );
        let language = self.model.language.as_ref().map(|language| language.tag.as_str());
        let (decodes, profile) = run.finish(language);
        Ok((decodes, profile))
    }
}

/// Pack per-chunk mel-frame counts into a JIT lengths input view `[max_batch]`,
/// zero-padding unused entries.
pub(crate) fn pack_lengths_buffer(mut lengths: crate::jit::rt::HostWrite<'_, i32>, chunk_lengths: &[usize]) {
    let slice = lengths.as_mut_slice();
    slice.fill(0);
    for (dst, &len) in slice.iter_mut().zip(chunk_lengths) {
        *dst = len as i32;
    }
}
