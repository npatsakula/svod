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

use std::ops::Range;
use std::time::{Duration, Instant};

use bon::bon;
use snafu::{ResultExt, Snafu};
use svod_arch::ctc::{BeamDecoder, BeamOpts, CtcDecoder};
use svod_arch::pipelines::audio::{
    Alternative, Decode, RunOptions, Transcriber, Transcript, Transcripts, words_to_text,
};
use svod_arch::rnnt::{BatchBlockStep, RnntDecoder, RnntOpts};
use svod_device::Buffer;
use svod_runtime::{KernelProfile, RunProfile, StageProfile};
use svod_tensor::PrepareConfig;

pub use svod_arch::rnnt::Word;

use crate::audio::{EncoderBounds, MelJit, MelSpectrogram};
use crate::gigaam::ctc::GigaAmCtcJit;
use crate::gigaam::jit::GigaAmEncoderJit;
use crate::gigaam::model::{GigaAm, Heads};
use crate::gigaam::rnnt::RnntBlockBackend;
use crate::gigaam::{HeadName, subsampled_len};
use crate::jit::{InputSpec, JitPlan};
use crate::state::scoped;

/// User-facing knobs for [`GigaAmTranscriber`].
///
/// Construct with [`TranscribeOpts::builder`] (per-field overrides) or
/// [`TranscribeOpts::from_env`] (read `SVOD_*` env vars with sensible
/// fallbacks). The two agree — `from_env()` is just `builder().build()` —
/// so `builder().beam_decode(true).build()` still consults env for the rest
/// of the fields.
///
/// Field defaults consult these env vars:
///
/// | Field             | Env var                | Fallback |
/// |-------------------|------------------------|----------|
/// | `beam_decode`     | `SVOD_BEAM_DECODE=1`  | `false`  |
/// | `max_scores_mib`  | `SVOD_MAX_SCORES_MIB` | `256`    |
///
/// These are **structural** (they shape the eagerly-built JIT/decoder). Per-run
/// behaviour — word timestamps and profiling — is not here: it's passed per call
/// as [`RunOptions`](svod_arch::pipelines::audio::RunOptions) to
/// [`Asr::transcribe`](svod_arch::pipelines::audio::Asr::transcribe), so one
/// transcriber serves words-on/off and profiled/unprofiled runs.
///
/// VAD-specific knobs (`threshold`, `min_duration`, …) live on the splitter
/// (e.g. `FireRedVadSplitter`), not here.
#[derive(Clone, Debug)]
pub struct TranscribeOpts {
    /// Promote the CTC decoders to beam decoders (no-op for RN-T).
    pub beam_decode: bool,
    /// Per-allocation budget for the SDPA scores buffer. Caps `max_batch`
    /// so two simultaneously live scores tensors stay under `2 × max_scores_mib`
    /// MiB.
    pub max_scores_mib: usize,
}

impl Default for TranscribeOpts {
    fn default() -> Self {
        Self::builder().build()
    }
}

#[bon]
impl TranscribeOpts {
    /// Build via the [`bon`](mod@bon) builder. Each field default consults its
    /// `SVOD_*` env var (see the struct docs for the full table) before
    /// falling back to a literal — so `builder().build()` produces the same
    /// values as [`from_env`](Self::from_env), and partial overrides
    /// (`.beam_decode(true).build()`) still env-read the rest.
    #[builder]
    pub fn builder(
        #[builder(default = std::env::var("SVOD_BEAM_DECODE").as_deref() == Ok("1"))] beam_decode: bool,
        #[builder(default = std::env::var("SVOD_MAX_SCORES_MIB").ok().and_then(|s| s.parse().ok()).unwrap_or(256))]
        max_scores_mib: usize,
    ) -> Self {
        Self { beam_decode, max_scores_mib }
    }

    /// Build from `SVOD_*` env vars with the same fallbacks as the
    /// builder. Equivalent to `Self::builder().build()`.
    pub fn from_env() -> Self {
        Self::builder().build()
    }
}

/// The plans and decoders of both heads. One instance per transcriber, so the
/// variant-size disparity is irrelevant — boxing would just add an allocation.
#[allow(clippy::large_enum_variant)]
pub(crate) enum HeadDecoder {
    Ctc { jit: GigaAmCtcJit, decoders: [CtcDecoder; 2] },
    Rnnt { jit: GigaAmEncoderJit, backends: [RnntBlockBackend; 2], decoders: [RnntDecoder; 2], wave: Wave },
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

    /// The call's profile: the mel stage on the host, then the captured kernels
    /// as the GPU stage, over the encoder's accumulated wall.
    fn profile(self) -> Option<RunProfile> {
        let (name, kernels) = self.kernels?;
        let mut profile = RunProfile::default();
        profile.push(StageProfile::gpu(name, self.walls[Stage::Encode as usize], kernels));
        profile.stages.insert(0, StageProfile::host("mel", self.walls[Stage::Mel as usize]));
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
    sample_rate: usize,
    clock: Clock,
}

impl Run<'_> {
    /// Seconds per encoder frame of `window`: its length over the frames it kept.
    fn frame_shift(&self, mel_len: usize, window: usize) -> f32 {
        (self.windows[window].len() as f32 / self.sample_rate as f32) / (subsampled_len(3, mel_len).max(1) as f32)
    }

    /// The windows' decodes, and the profile.
    fn finish(self, language: Option<&str>) -> (Vec<Decode>, Option<RunProfile>) {
        let decodes = self
            .out
            .into_iter()
            .map(|[(e2e, e2e_words), (raw, raw_words)]| Decode {
                transcripts: Transcripts {
                    primary: Transcript::new(e2e, e2e_words, Vec::new()),
                    alternatives: vec![Alternative {
                        name: HeadName::Raw.to_string(),
                        transcript: Transcript::new(raw, raw_words, Vec::new()),
                    }],
                },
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
        let bounds = EncoderBounds {
            sample_rate: cfg.sample_rate as u32,
            hop_length: cfg.hop_length,
            subsampling_factor: cfg.subsampling_factor,
            max_mel_frames: cfg.max_mel_frames,
            // Internal JIT-sizing bounds only; not used for chunking.
            recommended_target_secs: None,
        };
        // Clamp the splitter's emission ceiling to encoder capacity, then round
        // up to the next power of two so the JIT codegen sees a clean
        // factorisation.
        let chunk_samples_cap = max_chunk_samples.min(bounds.max_samples());
        let chunk_mel = (chunk_samples_cap / cfg.hop_length).saturating_add(2 * cfg.subsampling_factor);
        let max_t_mel = chunk_mel.max(1).next_power_of_two().min(cfg.max_mel_frames).max(cfg.subsampling_factor);

        // SDPA scores `[B, H, T', T']` are live twice during attention (once
        // per stack at its own rate); budget `max_batch` so they stay under
        // `2 * max_scores_mib`.
        let t_sub_max = (max_t_mel / cfg.subsampling_factor).max(1);
        let bytes_per_batch = cfg.encoder.scores_len(t_sub_max) * model.encoder.input_dtype().bytes();
        let target_scores_bytes = opts.max_scores_mib * 1024 * 1024;
        let max_batch = (target_scores_bytes / bytes_per_batch.max(1)).max(1).min(cfg.max_batch_size);

        // Device-local output: the log-probs and frames come back in one copy
        // over the copy engine rather than through uncached reads of the
        // host-mapped BAR.
        let prepare_config = PrepareConfig::device_local();
        let mel_spec = InputSpec::f32(&[max_batch, cfg.n_mels, max_t_mel]).device_local();
        let lengths_spec = InputSpec::i32(&[max_batch]);
        // Framed rows long enough for exactly `max_t_mel` frames.
        let framed_len = (max_t_mel - 1) * cfg.hop_length + cfg.n_fft;
        let mut mel_jit = MelJit::new(mel.clone());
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
                    // Both heads' decoders are CTC ones: the config's heads are of one kind.
                    let decoder = model.config.heads.decoder(head).expect("a CTC model's head has a CTC decoder");
                    Ok(match (&opts.beam_decode, decoder) {
                        (true, CtcDecoder::Greedy(greedy)) => CtcDecoder::Beam(Box::new(BeamDecoder::new(
                            greedy.vocabulary().to_vec(),
                            BeamOpts::default(),
                        ))),
                        _ => decoder.clone(),
                    })
                })?;
                let mut jit = GigaAmCtcJit::new(model.clone());
                // The stage name the profiler groups by is the root of every
                // origin path the capture below mints.
                scoped("ctc_head", || jit.prepare_with_config(mel_spec, lengths_spec, &prepare_config))?;
                HeadDecoder::Ctc { jit, decoders }
            }
            Heads::Rnnt { .. } => {
                // Device-local output: the `[B, T, d_model]` buffer is copied
                // into the heads' projections on the device, never read by the host.
                let mut jit = GigaAmEncoderJit::new(model.clone());
                scoped("encoder", || jit.prepare_with_config(mel_spec, lengths_spec, &prepare_config))?;
                let wave = Wave::new(MIN_LANES, max_batch);
                let max_t_sub = subsampled_len(3, max_t_mel);
                let backends = pair(|head| {
                    let (head, transducer) = (
                        model.heads.rnnt(head).context(ModelSnafu)?,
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
                let decoders = pair(|head| {
                    let transducer =
                        model.config.heads.transducer(head).expect("an RNN-T model's head has a transducer");
                    Ok(RnntDecoder::new(
                        transducer.vocabulary.clone(),
                        RnntOpts { max_symbols_per_step: transducer.max_symbols_per_step },
                    ))
                })?;
                HeadDecoder::Rnnt { jit, backends, decoders, wave }
            }
        };

        Ok(Self { model, mel, mel_jit, framed, head_decoder, max_batch, max_t_mel })
    }

    /// Windows one compiled dispatch decodes. Every dispatch runs at this batch
    /// shape, so a caller pooling windows fills batches of exactly this size.
    pub fn max_batch(&self) -> usize {
        self.max_batch
    }
}

impl HeadDecoder {
    /// The encoder over one batch: the mel and the lengths into its plan, on
    /// the mel's clock; the plan run on the encoder's, its kernels captured when
    /// `profile`; and, for RNN-T, each head's projection of the frames into the
    /// wave's free lanes — device to device, the frames never read by the host.
    fn encode(
        &mut self,
        mel: &Buffer,
        lens: &[usize],
        clock: &mut Clock,
        profile: bool,
    ) -> Result<(), TranscribeError> {
        match self {
            Self::Ctc { jit, .. } => {
                let (_, wall) = timed(|| feed(jit, mel, lens))?;
                clock.add(Stage::Mel, wall);
                let (kernels, wall) = timed(|| run(jit, profile))?;
                clock.add(Stage::Encode, wall);
                clock.capture("ctc_head", kernels);
            }
            Self::Rnnt { jit, backends, wave, .. } => {
                let (_, wall) = timed(|| feed(jit, mel, lens))?;
                clock.add(Stage::Mel, wall);
                let (kernels, wall) = timed(|| run(jit, profile))?;
                clock.add(Stage::Encode, wall);
                clock.capture("encoder", kernels);
                let (_, wall) = timed(|| {
                    let frames = jit.frames()?;
                    for backend in backends.iter_mut() {
                        backend.bind_frames(wave.windows.len(), frames)?;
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
        batch: Range<usize>,
        last: bool,
    ) -> Result<(), TranscribeError> {
        match self {
            Self::Ctc { jit, decoders } => {
                for (head, (log_probs, decoder)) in
                    [jit.e2e()?, jit.raw()?].into_iter().zip(decoders.iter_mut()).enumerate()
                {
                    let item_stride = max_t_sub * decoder.total_vocab();
                    // One prefix copyout per head drains the fused dispatch
                    // and skips the inactive lanes of a partial last batch.
                    let mut raw = vec![0f32; batch.len() * item_stride];
                    log_probs.copyout_prefix(bytemuck::cast_slice_mut(&mut raw))?;
                    for (row, window) in batch.clone().enumerate() {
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
                wave.push(batch);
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

/// The mel and the lengths into the encoder plan.
fn feed(plan: &mut impl JitPlan, mel: &Buffer, lens: &[usize]) -> Result<(), TranscribeError> {
    plan.input_mut("mel")?.copy_from(mel)?;
    pack_lengths_buffer(plan.input_host_write("lengths")?, lens);
    Ok(())
}

/// The plan run; its kernels' profile when `profile`, `None` otherwise.
fn run(plan: &mut impl JitPlan, profile: bool) -> Result<Option<Vec<KernelProfile>>, TranscribeError> {
    Ok(if profile {
        Some(plan.execute_profiled()?)
    } else {
        plan.execute()?;
        None
    })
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
        for (slot, (_pieces, emissions)) in decoded.into_iter().enumerate() {
            let window = wave[slot];
            let words = decoder.frames_to_words(&emissions, run.frame_shift(run.lens[window], window));
            run.out[window][head] = (words_to_text(&words), words);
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
        mel.frame_into(window, row);
    }
    mel_jit.framed_mut()?.copyin_at(0, bytemuck::cast_slice(&framed[..windows.len() * framed_len]))?;
    pack_lengths_buffer(mel_jit.frames_host_write::<i32>()?, lens);
    mel_jit.execute()?;
    Ok(mel_jit.output()?)
}

impl Transcriber for GigaAmTranscriber {
    type Error = TranscribeError;

    fn sample_rate(&self) -> u32 {
        self.model.config.sample_rate as u32
    }

    /// Encode + decode each decode-window's audio into its heads' transcripts
    /// (word times relative to the window start). Every JIT submits async and
    /// the GPU drains on the first host read, so a stage's wall is bounded by
    /// its drain point. The trait's `transcribe_chunks` default does the
    /// core-crop and stitch.
    fn transcribe_windows(&mut self, windows: &[&[f32]], opts: RunOptions) -> WindowDecode {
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
        let mut starts = (0..windows.len()).step_by(max_batch).peekable();
        while let Some(start) = starts.next() {
            let batch = start..(start + max_batch).min(windows.len());
            let last = starts.peek().is_none();
            let captured = run.clock.captures(start);
            let (mel, wall) = timed(|| {
                log_mel(
                    &self.mel,
                    &mut self.mel_jit,
                    &mut self.framed,
                    max_batch,
                    &windows[batch.clone()],
                    &run.lens[batch.clone()],
                )
            })?;
            run.clock.add(Stage::Mel, wall);
            self.head_decoder.encode(mel, &run.lens[batch.clone()], &mut run.clock, captured)?;
            self.head_decoder.decode(&mut run, max_t_sub, batch, last)?;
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
