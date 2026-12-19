//! VAD-aware chunker for long-form ASR.
//!
//! Operates on `&[f32]` per-frame speech probabilities — the output of any
//! frame-level VAD — and packs them into bounded-length [`AudioChunk`]s
//! suitable for feeding to an encoder one chunk at a time. Speech-bearing
//! regions of the waveform are preserved; pure-silence regions between
//! chunks are dropped.
//!
//! The chunker is purely algorithmic: no Tensor or model dependency, no
//! coupling to a specific VAD. The output is sample-index ranges that any
//! downstream decoder can consume.
//!
//! # Algorithm
//!
//! ```text
//! 1. threshold + smoothing  → speech runs (prob-grid indices)
//! 2. split runs ≥ strict_limit at internal prob troughs (balanced toward
//!    geometric targets, preferring real silence via trough_threshold)
//! 3. greedy-pack runs into chunks of ~[min_duration, max_duration]
//!    (closing at inter-segment silence rather than mid-speech)
//! 4. prob indices → samples: the speech run is the text-owning core, with an
//!    optional gap pre-roll into the preceding silence; the decode window is
//!    the core padded for acoustic context and aligned to align_to
//! ```
//!
//! Each [`AudioChunk`] carries a non-overlapping **core** (`start..end`) and a
//! possibly-wider **decode window** (`decode_start..decode_end`). The core owns
//! output text; words decoded in the pad/pre-roll region are cropped back to
//! the core downstream, so extra context never duplicates text at a seam.
//!
//! All knobs live in [`ChunkerOpts`]; nothing inside the algorithm hardcodes
//! sample rates, prob granularity, or alignment.

pub(crate) mod segment;

use std::num::{NonZeroU32, NonZeroUsize};

#[cfg(feature = "serde")]
use serde::{Deserialize, Serialize};
use snafu::{Snafu, ensure};

use segment::threshold_segments;

// ─── Config ───────────────────────────────────────────────────────────────

/// Configuration for [`chunks_from_probs`].
///
/// All `*_duration` fields are wall-clock seconds; the chunker converts to
/// prob-grid indices via `(sample_rate, samples_per_prob)`.
#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(Deserialize, Serialize))]
#[cfg_attr(feature = "serde", serde(default))]
pub struct ChunkerOpts {
    /// Sample rate of the source waveform in Hz.
    pub sample_rate: u32,
    /// Number of input samples covered by one entry of the `probs` array.
    /// Match the stride of the upstream frame-level VAD. Required so the
    /// chunker stays VAD-agnostic.
    pub samples_per_prob: usize,
    /// Speech threshold: prob entries `>= threshold` count as speech.
    pub threshold: f32,
    /// Soft minimum chunk duration. The chunker won't voluntarily close a
    /// chunk shorter than this.
    pub min_duration: f32,
    /// Soft maximum chunk duration. Past `min_duration`, the chunk closes
    /// at the next inter-segment silence (or, for a single long run, at a
    /// local prob trough) instead of extending past max.
    pub max_duration: f32,
    /// Soft target chunk duration (seconds) for deletion-sensitive autoregressive
    /// decoders (RN-T). When `Some(t)`, pack chunks toward `t` and re-split any
    /// still exceeding `1.5·t` at the nearest silence (via `split_long_runs`), so
    /// chunks cluster near `t` — short, locally-coherent contexts — instead of
    /// greedily filling to `max_duration`. `None` (default) keeps the
    /// fill-to-max behaviour. A good start is ~0.3·`max_duration`.
    ///
    /// Precedence with the other duration knobs: `t` supersedes `min_duration`
    /// for packing — the effective pack floor is `min(min_duration, t)` — so a
    /// target below `min_duration` legitimately yields shorter chunks. A target
    /// `>= max_duration` is a no-op (it clamps to the greedy fill-to-max path).
    /// Must be `> 0` when set (enforced by `validate`).
    pub target_duration: Option<f32>,
    /// Hard ceiling. A single VAD segment longer than this is split
    /// internally at prob-trough argmins so no output chunk exceeds it.
    /// Also caps chunk length when an under-min chunk would otherwise
    /// be extended past this.
    pub strict_limit_duration: f32,
    /// Pre-segmentation smoothing: a speech run must contain at least this
    /// many above-threshold probs to be retained.
    pub min_speech_probs: usize,
    /// Pre-segmentation smoothing: a silence gap must span at least this
    /// many below-threshold probs to terminate a speech run.
    pub min_silence_probs: usize,
    /// Two speech runs separated by ≤ this many silence probs are merged
    /// before chunking.
    pub merge_gap_probs: usize,
    /// Window radius (in prob-grid units) for the trough-argmin search when
    /// splitting overlong runs. `None` (default) reuses `min_silence_probs`,
    /// which is fine when smoothing tightness and trough-search width happen
    /// to want the same scale; set explicitly to decouple them.
    pub trough_search_probs: Option<usize>,
    /// Secondary threshold (typically lower than `threshold`) for
    /// `split_long_runs`. When `Some(t)`, search the full legal split
    /// range for the frame closest to the geometric target with prob
    /// `< t`; fall back to the narrow argmin around the target when no
    /// frame qualifies. `None` always uses narrow argmin.
    pub trough_threshold: Option<f32>,
    /// Symmetric pad in samples added to each chunk's **decode window** start/
    /// end (clamped at 0 and the implicit waveform end). Gives the encoder
    /// acoustic context at chunk boundaries; words decoded in the pad are
    /// cropped back to the core downstream so they never duplicate at a seam.
    pub pad_samples: usize,
    /// Max pre-roll (in samples) pulled into a chunk's **core** from the
    /// preceding silence gap. Capped at half the gap (cores stay disjoint) and
    /// at the remaining `strict_limit` headroom (a pre-rolled core never
    /// exceeds the hard cap or the decode-buffer bound). Moves the core-
    /// ownership boundary left so a boundary word ahead of the VAD-detected
    /// onset stays owned by this chunk instead of cropped away. `0` disables it.
    pub preroll_samples: usize,
    /// Snap chunk boundaries to integer multiples of this many samples.
    /// `1` = sample-precise. Set to the encoder's effective frame stride
    /// (e.g. `mel_hop * subsample_factor`) so chunks land on encoder-frame
    /// boundaries. Pathological values (e.g. > min_duration) are the
    /// caller's responsibility — boundaries can shift by up to
    /// `align_to - 1` samples.
    pub align_to: usize,
    /// True total sample count of the source waveform, when known. The prob
    /// grid rounds up past the real audio (the final VAD window is zero-padded),
    /// so `probs_len * samples_per_prob` overshoots the waveform end. Set this to
    /// `waveform.len()` to clamp every chunk's end to the real audio at the
    /// source; `None` (default) falls back to the prob-grid bound, so callers
    /// that don't set it must clamp downstream.
    pub max_total_samples: Option<usize>,
}

impl Default for ChunkerOpts {
    fn default() -> Self {
        Self {
            sample_rate: 16_000,
            samples_per_prob: 512,
            threshold: 0.5,
            min_duration: 15.0,
            max_duration: 22.0,
            target_duration: None,
            strict_limit_duration: 30.0,
            min_speech_probs: 8,
            min_silence_probs: 4,
            merge_gap_probs: 8,
            trough_search_probs: None,
            trough_threshold: None,
            pad_samples: 0,
            preroll_samples: 0,
            align_to: 1,
            max_total_samples: None,
        }
    }
}

// ─── Output ───────────────────────────────────────────────────────────────

/// A speech-bearing region plus the waveform window used to decode it.
///
/// `start_sample..end_sample` is the non-overlapping **core** that owns output
/// text — derive `start_sec`/`end_sec` from it to offset per-chunk transcripts.
/// `decode_start_sample..decode_end_sample` is the possibly-wider **decode
/// window** fed to the encoder for acoustic context; decoded words whose
/// midpoint falls outside the core are cropped downstream, so the extra
/// context never duplicates text at a seam. Sample indices reference the
/// *original* waveform; an end may exceed the waveform length (the final VAD
/// window is zero-padded) — callers clamp at slice time.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AudioChunk {
    pub start_sample: usize,
    pub end_sample: usize,
    pub decode_start_sample: usize,
    pub decode_end_sample: usize,
}

impl AudioChunk {
    /// Core-only chunk: the decode window equals the core (no extra context).
    pub fn new(start_sample: usize, end_sample: usize) -> Self {
        Self { start_sample, end_sample, decode_start_sample: start_sample, decode_end_sample: end_sample }
    }

    /// Chunk with an explicit decode window around the core.
    pub fn with_decode(
        start_sample: usize,
        end_sample: usize,
        decode_start_sample: usize,
        decode_end_sample: usize,
    ) -> Self {
        Self { start_sample, end_sample, decode_start_sample, decode_end_sample }
    }

    /// Length of the text-owning core, in samples.
    pub fn core_len(&self) -> usize {
        self.end_sample.saturating_sub(self.start_sample)
    }

    /// Length of the decode window (model input), in samples.
    pub fn decode_len(&self) -> usize {
        self.decode_end_sample.saturating_sub(self.decode_start_sample)
    }
}

// ─── Errors ───────────────────────────────────────────────────────────────

#[derive(Debug, Snafu)]
#[snafu(visibility(pub))]
pub enum Error {
    #[snafu(display("sample_rate must be > 0"))]
    ZeroSampleRate,
    #[snafu(display("samples_per_prob must be > 0"))]
    ZeroSamplesPerProb,
    #[snafu(display("align_to must be > 0"))]
    ZeroAlignTo,
    #[snafu(display("invalid duration or threshold: {field} = {value}"))]
    InvalidDuration { field: &'static str, value: f32 },
    #[snafu(display("min_duration ({min}) must be ≤ max_duration ({max})"))]
    MinExceedsMax { min: f32, max: f32 },
    #[snafu(display("max_duration ({max}) must be ≤ strict_limit_duration ({strict})"))]
    MaxExceedsStrict { max: f32, strict: f32 },
    #[snafu(display("target_duration ({target}) must be > 0 when set"))]
    TargetNonPositive { target: f32 },
}

pub type Result<T> = std::result::Result<T, Error>;

/// Validated configuration for VAD-aware chunking.
///
/// Parse from [`ChunkerOpts`] via [`ChunkerConfig::parse`] (or [`TryFrom`]).
/// Once constructed, [`ChunkerConfig::chunk`] is infallible and
/// [`ChunkerConfig::max_chunk_samples`] is the single source of truth for the
/// upper bound on any emitted chunk's `decode_len()`.
#[derive(Clone, Debug)]
pub struct ChunkerConfig {
    sample_rate: NonZeroU32,
    samples_per_prob: NonZeroUsize,
    threshold: f32,
    min_duration: f32,
    max_duration: f32,
    target_duration: Option<f32>,
    strict_limit_duration: f32,
    min_speech_probs: usize,
    min_silence_probs: usize,
    merge_gap_probs: usize,
    trough_search_probs: Option<usize>,
    trough_threshold: Option<f32>,
    pad_samples: usize,
    preroll_samples: usize,
    align_to: NonZeroUsize,
}

impl TryFrom<ChunkerOpts> for ChunkerConfig {
    type Error = Error;

    fn try_from(opts: ChunkerOpts) -> Result<Self> {
        Self::parse(opts)
    }
}

impl ChunkerConfig {
    pub fn parse(opts: ChunkerOpts) -> Result<Self> {
        let sample_rate = NonZeroU32::new(opts.sample_rate).ok_or(Error::ZeroSampleRate)?;
        let samples_per_prob = NonZeroUsize::new(opts.samples_per_prob).ok_or(Error::ZeroSamplesPerProb)?;
        let align_to = NonZeroUsize::new(opts.align_to).ok_or(Error::ZeroAlignTo)?;
        ensure!(opts.threshold.is_finite(), InvalidDurationSnafu { field: "threshold", value: opts.threshold });
        ensure!(
            opts.min_duration.is_finite() && opts.min_duration >= 0.0,
            InvalidDurationSnafu { field: "min_duration", value: opts.min_duration }
        );
        ensure!(
            opts.max_duration.is_finite() && opts.max_duration >= 0.0,
            InvalidDurationSnafu { field: "max_duration", value: opts.max_duration }
        );
        ensure!(
            opts.strict_limit_duration.is_finite() && opts.strict_limit_duration > 0.0,
            InvalidDurationSnafu { field: "strict_limit_duration", value: opts.strict_limit_duration }
        );
        ensure!(
            opts.min_duration <= opts.max_duration,
            MinExceedsMaxSnafu { min: opts.min_duration, max: opts.max_duration }
        );
        ensure!(
            opts.max_duration <= opts.strict_limit_duration,
            MaxExceedsStrictSnafu { max: opts.max_duration, strict: opts.strict_limit_duration }
        );
        if let Some(t) = opts.target_duration {
            ensure!(t.is_finite(), InvalidDurationSnafu { field: "target_duration", value: t });
            ensure!(t > 0.0, TargetNonPositiveSnafu { target: t });
        }
        if let Some(t) = opts.trough_threshold {
            ensure!(t.is_finite(), InvalidDurationSnafu { field: "trough_threshold", value: t });
        }
        Ok(Self {
            sample_rate,
            samples_per_prob,
            threshold: opts.threshold,
            min_duration: opts.min_duration,
            max_duration: opts.max_duration,
            target_duration: opts.target_duration,
            strict_limit_duration: opts.strict_limit_duration,
            min_speech_probs: opts.min_speech_probs,
            min_silence_probs: opts.min_silence_probs,
            merge_gap_probs: opts.merge_gap_probs,
            trough_search_probs: opts.trough_search_probs,
            trough_threshold: opts.trough_threshold,
            pad_samples: opts.pad_samples,
            preroll_samples: opts.preroll_samples,
            align_to,
        })
    }

    pub fn sample_rate(&self) -> NonZeroU32 {
        self.sample_rate
    }

    pub fn samples_per_prob(&self) -> NonZeroUsize {
        self.samples_per_prob
    }

    pub fn threshold(&self) -> f32 {
        self.threshold
    }

    pub fn min_duration(&self) -> f32 {
        self.min_duration
    }

    pub fn max_duration(&self) -> f32 {
        self.max_duration
    }

    pub fn target_duration(&self) -> Option<f32> {
        self.target_duration
    }

    pub fn strict_limit_duration(&self) -> f32 {
        self.strict_limit_duration
    }

    pub fn min_speech_probs(&self) -> usize {
        self.min_speech_probs
    }

    pub fn min_silence_probs(&self) -> usize {
        self.min_silence_probs
    }

    pub fn merge_gap_probs(&self) -> usize {
        self.merge_gap_probs
    }

    pub fn trough_search_probs(&self) -> Option<usize> {
        self.trough_search_probs
    }

    pub fn trough_threshold(&self) -> Option<f32> {
        self.trough_threshold
    }

    pub fn pad_samples(&self) -> usize {
        self.pad_samples
    }

    pub fn preroll_samples(&self) -> usize {
        self.preroll_samples
    }

    pub fn align_to(&self) -> NonZeroUsize {
        self.align_to
    }

    fn probs_per_sec(&self) -> f32 {
        self.sample_rate.get() as f32 / self.samples_per_prob.get() as f32
    }

    fn trough_radius(&self) -> usize {
        self.trough_search_probs.unwrap_or(self.min_silence_probs)
    }

    fn active_cap_probs(&self) -> usize {
        let pps = self.probs_per_sec();
        let strict_limit_probs = (self.strict_limit_duration * pps).ceil() as usize;
        let max_probs = (self.max_duration * pps).ceil() as usize;
        self.target_duration
            .map(|d| (d * pps).ceil() as usize)
            .filter(|&t| t > 0 && t < max_probs)
            .map(|t| (t + t / 2).min(max_probs))
            .unwrap_or(strict_limit_probs)
    }

    /// Upper bound (in samples) on the longest chunk [`Self::chunk`] can emit.
    pub fn max_chunk_samples(&self) -> usize {
        strict_chunk_sample_bound(
            self.active_cap_probs(),
            self.trough_radius(),
            self.samples_per_prob.get(),
            self.pad_samples,
            self.align_to.get(),
        )
    }

    /// Pack VAD speech probabilities into bounded-length chunks.
    pub fn chunk(&self, probs: &[f32], max_total_samples: Option<usize>) -> Vec<AudioChunk> {
        if probs.is_empty() {
            return Vec::new();
        }

        let probs_per_sec = self.probs_per_sec();
        let strict_limit_probs = (self.strict_limit_duration * probs_per_sec).ceil() as usize;
        let min_probs = (self.min_duration * probs_per_sec).ceil() as usize;
        let max_probs = (self.max_duration * probs_per_sec).ceil() as usize;

        let trough_radius = self.trough_radius();
        let trough_threshold = self.trough_threshold;

        let mut adapted = ChunkerOpts {
            sample_rate: self.sample_rate.get(),
            samples_per_prob: self.samples_per_prob.get(),
            threshold: self.threshold,
            min_duration: self.min_duration,
            max_duration: self.max_duration,
            target_duration: self.target_duration,
            strict_limit_duration: self.strict_limit_duration,
            min_speech_probs: self.min_speech_probs,
            min_silence_probs: self.min_silence_probs,
            merge_gap_probs: self.merge_gap_probs,
            trough_search_probs: self.trough_search_probs,
            trough_threshold: self.trough_threshold,
            pad_samples: self.pad_samples,
            preroll_samples: self.preroll_samples,
            align_to: self.align_to.get(),
            max_total_samples,
        };
        let segments = loop {
            let segs = threshold_segments(probs, &adapted);
            let any_over = segs.iter().any(|&(s, e)| e - s > strict_limit_probs);
            if !any_over || adapted.min_silence_probs <= 2 {
                break segs;
            }
            adapted.min_silence_probs = (adapted.min_silence_probs / 2).max(2);
            adapted.merge_gap_probs = (adapted.merge_gap_probs / 2).max(1);
        };
        let segments = split_long_runs(segments, probs, trough_radius, trough_threshold, strict_limit_probs);

        let target_probs =
            self.target_duration.map(|d| (d * probs_per_sec).ceil() as usize).filter(|&t| t > 0 && t < max_probs);
        let (chunks, cap_probs) = match target_probs {
            Some(t) => {
                let pack_cap = t.min(max_probs);
                let split_cap = (t + t / 2).min(max_probs);
                let packed = pack_segments(&segments, min_probs.min(pack_cap), pack_cap, strict_limit_probs);
                (split_long_runs(packed, probs, trough_radius, None, split_cap), split_cap)
            }
            None => (pack_segments(&segments, min_probs, max_probs, strict_limit_probs), strict_limit_probs),
        };

        post_process(&chunks, probs.len(), cap_probs, max_total_samples, self)
    }
}

/// Upper bound (in samples) on any chunk [`chunks_from_probs`] can emit:
/// `strict_limit + 2·trough_radius` (split_long_runs slack) `+ 2·pad +
/// 2·align_to` (post-process slack at waveform edges + alignment snap).
/// The `2·align_to` term covers both snaps a decode window takes in
/// `post_process`: `decode_start` floors and `decode_end` ceils, each
/// moving the boundary by up to `align_to − 1`. Single source of truth for
/// downstream callers that need to size buffers or assert the contract.
pub fn strict_chunk_sample_bound(
    strict_limit_probs: usize,
    trough_radius: usize,
    samples_per_prob: usize,
    pad_samples: usize,
    align_to: usize,
) -> usize {
    (strict_limit_probs + 2 * trough_radius) * samples_per_prob + 2 * pad_samples + 2 * align_to
}

// ─── Public entry point ───────────────────────────────────────────────────

/// Pack VAD speech probabilities into bounded-length chunks.
///
/// Output chunks cover only speech-bearing portions of the waveform; silence
/// between chunks is dropped. Boundaries are padded by `opts.pad_samples` and
/// snapped to `opts.align_to` multiples (start floored, end ceil'd, so
/// coverage is preserved). Adjacent chunks that overlap after padding are
/// merged.
pub fn chunks_from_probs(probs: &[f32], opts: &ChunkerOpts) -> Result<Vec<AudioChunk>> {
    let max_total = opts.max_total_samples;
    ChunkerConfig::parse(opts.clone()).map(|cfg| cfg.chunk(probs, max_total))
}

// ─── Internals ────────────────────────────────────────────────────────────

/// Break any speech segment whose length exceeds `strict_limit_probs` into
/// `ceil(len / strict_limit)` near-equal pieces, choosing each split point
/// as the prob argmin within ±`search_radius` of the geometric target. Lands
/// on natural pauses inside long unbroken runs instead of hard-cutting at
/// fixed time intervals.
///
/// Each emitted piece is at least `len / (2 * n)` long. Without that floor
/// a wide `search_radius` can let the argmin land arbitrarily close to a
/// split's neighbours and produce 1-prob shards that downstream code has to
/// special-case. With the floor the worst-case shrinkage is half the
/// average piece length.
fn split_long_runs(
    segments: Vec<(usize, usize)>,
    probs: &[f32],
    search_radius: usize,
    trough_threshold: Option<f32>,
    strict_limit_probs: usize,
) -> Vec<(usize, usize)> {
    if strict_limit_probs == 0 {
        return segments;
    }
    let mut out = Vec::with_capacity(segments.len());
    for (start, end) in segments {
        let len = end - start;
        if len <= strict_limit_probs {
            out.push((start, end));
            continue;
        }
        let n = len.div_ceil(strict_limit_probs);
        let min_piece = (len / (2 * n)).max(1);
        let mut cur = start;
        for k in 1..n {
            let pieces_left = n - k;
            // Constrain the split so this piece is at least `min_piece` long
            // and the remaining `pieces_left` pieces can each hit `min_piece`.
            let hi_floor = end.saturating_sub(pieces_left * min_piece);

            let split = if let Some(t) = trough_threshold {
                // Re-center on the remaining suffix and keep every choice
                // (trough or narrow fallback) inside `[lo_wide, hi_wide]`,
                // preserving `min_piece <= piece <= strict_limit_probs` by
                // induction even when an earlier trough shifted `cur`.
                let target = cur + (end - cur) / (pieces_left + 1);
                let lo_wide = (cur + min_piece).max(end.saturating_sub(pieces_left.saturating_mul(strict_limit_probs)));
                let hi_wide = hi_floor.min(cur.saturating_add(strict_limit_probs));
                let trough_split = (hi_wide >= lo_wide)
                    .then(|| {
                        probs[lo_wide..=hi_wide]
                            .iter()
                            .enumerate()
                            .filter(|&(_, &p)| p < t)
                            .min_by_key(|(i, _)| (lo_wide + i).abs_diff(target))
                            .map(|(i, _)| lo_wide + i)
                    })
                    .flatten();
                if let Some(s) = trough_split {
                    s
                } else {
                    let lo_narrow = target.saturating_sub(search_radius).max(lo_wide);
                    let hi_narrow = target.saturating_add(search_radius).min(hi_wide);
                    if hi_narrow >= lo_narrow {
                        lo_narrow + argmin(&probs[lo_narrow..=hi_narrow])
                    } else {
                        target.clamp(lo_wide, hi_wide.max(lo_wide))
                    }
                }
            } else {
                let target = start + (len * k) / n;
                let lo_narrow = target.saturating_sub(search_radius).max(cur + min_piece);
                let hi_narrow = (target + search_radius).min(hi_floor.saturating_sub(1));
                if hi_narrow >= lo_narrow {
                    lo_narrow + argmin(&probs[lo_narrow..=hi_narrow])
                } else {
                    // Constraints incompatible (radius wider than the available
                    // slack). Fall back to the geometric target, clamped so the
                    // remaining pieces are still non-empty.
                    target.clamp(cur + min_piece, hi_floor.saturating_sub(1).max(cur + min_piece))
                }
            };
            if split > cur && split < end {
                out.push((cur, split));
                cur = split;
            }
        }
        if cur < end {
            out.push((cur, end));
        }
    }
    out
}

fn argmin(slice: &[f32]) -> usize {
    let mut best = 0usize;
    let mut best_v = slice[0];
    for (i, &v) in slice.iter().enumerate().skip(1) {
        if v < best_v {
            best_v = v;
            best = i;
        }
    }
    best
}

/// Greedy-concat speech segments into bounded-length chunks. Closes a chunk
/// when the next segment would push it past `max_probs` AND either the
/// current chunk has reached `min_probs` *or* extending would exceed
/// `strict_limit_probs` (the hard ceiling).
fn pack_segments(
    segments: &[(usize, usize)],
    min_probs: usize,
    max_probs: usize,
    strict_limit_probs: usize,
) -> Vec<(usize, usize)> {
    let mut chunks = Vec::new();
    let mut cur: Option<(usize, usize)> = None;
    for &(s, e) in segments {
        match cur {
            None => cur = Some((s, e)),
            Some((cs, ce)) => {
                let prospective = e - cs;
                let cur_len = ce - cs;
                if prospective > max_probs && (cur_len >= min_probs || prospective > strict_limit_probs) {
                    chunks.push((cs, ce));
                    cur = Some((s, e));
                } else {
                    cur = Some((cs, e));
                }
            }
        }
    }
    if let Some(c) = cur {
        chunks.push(c);
    }
    chunks
}

/// Convert prob-index core ranges to sample ranges and derive decode windows.
/// The core `[start, end]` owns output text; the decode window is the core
/// padded for acoustic context. Pre-roll pulls each post-silence core start
/// back into the preceding gap (bounded by half the gap and the strict-limit
/// headroom) so the first word after a pause isn't clipped. Pre-roll and pad
/// are both capped at half the gap to the neighbour, so cores stay disjoint
/// and adjacent decode windows overlap by at most `align_to - 1` samples
/// (filtered downstream by the core-crop, never duplicating text).
fn post_process(
    chunks: &[(usize, usize)],
    probs_len: usize,
    cap_probs: usize,
    max_total_samples: Option<usize>,
    cfg: &ChunkerConfig,
) -> Vec<AudioChunk> {
    let spp = cfg.samples_per_prob.get();
    let align = cfg.align_to.get();
    let pad = cfg.pad_samples;
    let grid = probs_len * spp;
    let max_sample = max_total_samples.unwrap_or(grid).min(grid);
    let cap_samples = cap_probs * spp;

    let core_start_adj = |i: usize| -> usize {
        let (s, e) = chunks[i];
        let raw_start = s * spp;
        let core_end = (e * spp).min(max_sample);
        let gap_room = if i == 0 {
            raw_start
        } else {
            let prev_core_end = (chunks[i - 1].1 * spp).min(max_sample);
            raw_start.saturating_sub(prev_core_end) / 2
        };
        let headroom = cap_samples.saturating_sub(core_end.saturating_sub(raw_start));
        raw_start - cfg.preroll_samples.min(gap_room).min(headroom)
    };

    let mut out: Vec<AudioChunk> = Vec::with_capacity(chunks.len());
    for (i, &(_s, e)) in chunks.iter().enumerate() {
        let core_start = core_start_adj(i);
        let core_end = (e * spp).min(max_sample);
        if core_end <= core_start {
            continue;
        }

        // Decode-window pad capped at half the gap to the neighbouring
        // (pre-rolled) core — full margin at the waveform edges. Floor
        // division keeps adjacent raw decode windows from crossing a core.
        let pad_left = if i == 0 {
            pad.min(core_start)
        } else {
            let prev_core_end = (chunks[i - 1].1 * spp).min(max_sample);
            pad.min(core_start.saturating_sub(prev_core_end) / 2)
        };
        let pad_right = if i + 1 == chunks.len() {
            pad.min(max_sample.saturating_sub(core_end))
        } else {
            pad.min(core_start_adj(i + 1).saturating_sub(core_end) / 2)
        };

        let decode_start = ((core_start - pad_left) / align) * align;
        let mut decode_end = (core_end + pad_right).min(max_sample).div_ceil(align) * align;
        if decode_end > max_sample {
            decode_end = max_sample;
        }
        if decode_end <= decode_start {
            continue;
        }
        out.push(AudioChunk::with_decode(core_start, core_end, decode_start, decode_end));
    }
    out
}
