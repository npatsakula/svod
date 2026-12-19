use proptest::prelude::*;

use crate::vad::{AudioChunk, ChunkerConfig, ChunkerOpts, Error, chunks_from_probs};

/// Trivial coordinate system: 1 prob = 1 sample = 1 second. Lets us write
/// assertions in human units. Real ASR uses 31.25 probs/sec via
/// `(sample_rate, samples_per_prob)`.
fn fast_opts() -> ChunkerOpts {
    ChunkerOpts {
        sample_rate: 1,
        samples_per_prob: 1,
        threshold: 0.5,
        min_duration: 5.0,
        max_duration: 10.0,
        target_duration: None,
        strict_limit_duration: 15.0,
        min_speech_probs: 1,
        min_silence_probs: 2,
        merge_gap_probs: 0,
        trough_search_probs: None,
        trough_threshold: None,
        pad_samples: 0,
        preroll_samples: 0,
        align_to: 1,
        max_total_samples: None,
    }
}

fn speech(n: usize) -> Vec<f32> {
    vec![1.0; n]
}

fn silence(n: usize) -> Vec<f32> {
    vec![0.0; n]
}

fn cat(parts: &[Vec<f32>]) -> Vec<f32> {
    parts.iter().flatten().copied().collect()
}

// With `pad = 0` and `preroll = 0` the decode window equals the core, so
// `AudioChunk::new(core_start, core_end)` is the expected emission.

#[test]
fn test_chunker_single_segment_under_max() {
    // 7 probs of speech (= 7s, < max=10) bracketed by 3-prob silences.
    let probs = cat(&[silence(3), speech(7), silence(3)]);
    let chunks = chunks_from_probs(&probs, &fast_opts()).unwrap();
    assert_eq!(chunks, vec![AudioChunk::new(3, 10)]);
}

#[test]
fn test_chunker_pack_two_segments_under_max() {
    // 4s + 4s with 2s silence gap = 10s total → fits one chunk (max=10).
    let probs = cat(&[speech(4), silence(2), speech(4)]);
    let chunks = chunks_from_probs(&probs, &fast_opts()).unwrap();
    assert_eq!(chunks, vec![AudioChunk::new(0, 10)]);
}

#[test]
fn test_chunker_close_at_inter_segment_silence() {
    // Three 4s segments with 2s gaps: span 16s. min=5, max=10.
    // - First two pack into [0, 10] (= 10s, exactly max).
    // - Third doesn't fit (would push to 16 > max), and cur_len=10 ≥ min.
    //   Close → chunk[0]=[0,10], chunk[1]=[12,16]. Silence [10,12) dropped.
    let probs = cat(&[speech(4), silence(2), speech(4), silence(2), speech(4)]);
    let chunks = chunks_from_probs(&probs, &fast_opts()).unwrap();
    assert_eq!(chunks, vec![AudioChunk::new(0, 10), AudioChunk::new(12, 16)]);
}

#[test]
fn test_chunker_strict_limit_splits_long_run() {
    // One 30-prob unbroken segment with a deliberate prob trough at index 14
    // (value 0.4). With strict=15, n=ceil(30/15)=2 ⇒ one split target at 15.
    // Search radius = min_silence_probs = 2 ⇒ window [13..=17]. argmin lands
    // on index 14 — *not* the geometric target 15. This is the "do better
    // than GigaAM" property: split at the trough, not at strict_limit.
    let mut probs = vec![1.0f32; 30];
    probs[14] = 0.4;
    let chunks = chunks_from_probs(&probs, &fast_opts()).unwrap();
    assert_eq!(chunks, vec![AudioChunk::new(0, 14), AudioChunk::new(14, 30)]);
}

#[test]
fn test_chunker_drops_silence_between_chunks() {
    // Two well-separated 4s segments, each becomes its own chunk; the 8s
    // silence gap between them is gone from the output.
    let probs = cat(&[speech(4), silence(8), speech(4)]);
    let chunks = chunks_from_probs(&probs, &fast_opts()).unwrap();
    assert_eq!(chunks, vec![AudioChunk::new(0, 4), AudioChunk::new(12, 16)]);
}

#[test]
fn test_chunker_empty_probs() {
    let chunks = chunks_from_probs(&[], &fast_opts()).unwrap();
    assert!(chunks.is_empty());
}

#[test]
fn test_chunker_all_silence() {
    let probs = vec![0.0f32; 100];
    let chunks = chunks_from_probs(&probs, &fast_opts()).unwrap();
    assert!(chunks.is_empty());
}

#[test]
fn test_chunker_all_speech_no_breaks() {
    // 50-prob unbroken speech, strict=15. Every core ≤ strict_limit; total
    // coverage equals input length.
    let probs = vec![1.0f32; 50];
    let opts = fast_opts();
    let chunks = chunks_from_probs(&probs, &opts).unwrap();
    assert!(!chunks.is_empty());
    for c in &chunks {
        assert!(c.core_len() <= 15, "chunk {c:?} exceeds strict_limit");
    }
    assert_eq!(chunks.first().unwrap().start_sample, 0);
    assert_eq!(chunks.last().unwrap().end_sample, 50);
}

#[test]
fn test_chunker_target_duration_shrinks_chunks() {
    // 50-prob unbroken speech. Without a target the chunker fills toward max
    // (~12-13 cores); a soft target re-splits toward ~target, giving more,
    // shorter cores (the autoregressive-decoder deletion fix). Cores still tile
    // the whole signal.
    let probs = vec![1.0f32; 50];
    let base = chunks_from_probs(&probs, &fast_opts()).unwrap();
    let tuned = chunks_from_probs(&probs, &ChunkerOpts { target_duration: Some(5.0), ..fast_opts() }).unwrap();

    let max_core = |cs: &[AudioChunk]| cs.iter().map(AudioChunk::core_len).max().unwrap();
    assert!(max_core(&base) > 10, "baseline fills past 10: {}", max_core(&base));
    assert!(tuned.len() > base.len(), "target yields more chunks: {} vs {}", tuned.len(), base.len());
    assert!(
        tuned.iter().all(|c| c.core_len() <= 10),
        "every target core within ~1.5*target: {:?}",
        tuned.iter().map(AudioChunk::core_len).collect::<Vec<_>>()
    );
    assert_eq!(tuned.first().unwrap().start_sample, 0);
    assert_eq!(tuned.last().unwrap().end_sample, 50);
}

#[test]
fn test_chunker_target_at_or_above_max_is_greedy() {
    // A target >= max_duration engages nothing — identical to the greedy default.
    let probs = cat(&[speech(8), silence(3), speech(12), silence(3), speech(20)]);
    let key = |cs: &[AudioChunk]| {
        cs.iter()
            .map(|c| (c.start_sample, c.end_sample, c.decode_start_sample, c.decode_end_sample))
            .collect::<Vec<_>>()
    };
    let greedy = chunks_from_probs(&probs, &fast_opts()).unwrap();
    let big = chunks_from_probs(&probs, &ChunkerOpts { target_duration: Some(100.0), ..fast_opts() }).unwrap();
    assert_eq!(key(&greedy), key(&big), "target >= max should clamp to the greedy path");
}

#[test]
fn test_chunker_validates_non_positive_target() {
    let zero = ChunkerOpts { target_duration: Some(0.0), ..fast_opts() };
    assert!(matches!(chunks_from_probs(&speech(10), &zero), Err(Error::TargetNonPositive { .. })));
    let neg = ChunkerOpts { target_duration: Some(-1.0), ..fast_opts() };
    assert!(matches!(chunks_from_probs(&speech(10), &neg), Err(Error::TargetNonPositive { .. })));
}

#[test]
fn test_chunker_pad_extends_decode_window_not_core() {
    // Run [10, 20], pad=5. The core stays the speech run; only the decode
    // window grows by the pad (cropped back to the core downstream).
    let probs = cat(&[silence(10), speech(10), silence(10)]);
    let opts = ChunkerOpts { pad_samples: 5, ..fast_opts() };
    let chunks = chunks_from_probs(&probs, &opts).unwrap();
    assert_eq!(chunks, vec![AudioChunk::with_decode(10, 20, 5, 25)]);
}

#[test]
fn test_chunker_pad_clamps_at_edges() {
    // Speech at the start; the decode pad past 0 saturates and past the end
    // clamps. Core is the unpadded speech run.
    let probs = cat(&[speech(8), silence(10)]);
    let opts = ChunkerOpts { pad_samples: 100, ..fast_opts() };
    let chunks = chunks_from_probs(&probs, &opts).unwrap();
    let max_sample = probs.len(); // samples_per_prob = 1
    assert_eq!(chunks, vec![AudioChunk::with_decode(0, 8, 0, max_sample)]);
}

#[test]
fn test_chunker_preroll_extends_core_into_gap() {
    // 10s silence, 6s speech, 10s silence. preroll=4 pulls the core start back
    // into the leading silence (room to spare under strict_limit), so a word
    // ahead of the VAD onset stays owned by this chunk.
    let probs = cat(&[silence(10), speech(6), silence(10)]);
    let opts = ChunkerOpts { preroll_samples: 4, ..fast_opts() };
    let chunks = chunks_from_probs(&probs, &opts).unwrap();
    assert_eq!(chunks, vec![AudioChunk::new(6, 16)]);
}

#[test]
fn test_chunker_preroll_capped_at_half_gap() {
    // Two 6s runs split by a 4s gap (max=10 keeps them separate). The second
    // core pre-rolls back by only half the gap (= 2s), never into the first —
    // cores stay disjoint despite an over-large preroll budget.
    let probs = cat(&[speech(6), silence(4), speech(6)]);
    let opts = ChunkerOpts { preroll_samples: 10, ..fast_opts() };
    let chunks = chunks_from_probs(&probs, &opts).unwrap();
    assert_eq!(chunks, vec![AudioChunk::new(0, 6), AudioChunk::new(8, 16)]);
}

#[test]
fn test_chunker_preroll_bounded_by_strict_limit_headroom() {
    // 15s speech already fills strict_limit=15, so there's no headroom: preroll
    // is suppressed even with 8s of leading silence available, keeping the core
    // (and decode buffer) within the hard cap.
    let probs = cat(&[silence(8), speech(15)]);
    let opts = ChunkerOpts { preroll_samples: 8, ..fast_opts() };
    let chunks = chunks_from_probs(&probs, &opts).unwrap();
    assert_eq!(chunks, vec![AudioChunk::new(8, 23)]);
    assert!(chunks[0].core_len() <= 15);
}

#[test]
fn test_chunker_align_to_640() {
    // 10 probs, samples_per_prob=512, one speech segment at probs [3..7).
    // Core = raw samples (1536, 3584); the decode window is aligned to 640:
    //   start floor: 1536 / 640 = 2.4 → 2 * 640 = 1280.
    //   end ceil:    3584 / 640 = 5.6 → 6 * 640 = 3840.
    let probs = cat(&[silence(3), speech(4), silence(3)]);
    let opts = ChunkerOpts {
        sample_rate: 16000,
        samples_per_prob: 512,
        threshold: 0.5,
        min_duration: 0.0,
        max_duration: 1.0,
        target_duration: None,
        strict_limit_duration: 1.0,
        min_speech_probs: 1,
        min_silence_probs: 2,
        merge_gap_probs: 0,
        trough_search_probs: None,
        trough_threshold: None,
        pad_samples: 0,
        preroll_samples: 0,
        align_to: 640,
        max_total_samples: None,
    };
    let chunks = chunks_from_probs(&probs, &opts).unwrap();
    assert_eq!(chunks, vec![AudioChunk::with_decode(1536, 3584, 1280, 3840)]);
    for c in &chunks {
        assert_eq!(c.decode_start_sample % 640, 0);
        assert_eq!(c.decode_end_sample % 640, 0);
    }
}

#[test]
fn test_chunker_decode_end_can_exceed_waveform_len() {
    // `chunks_from_probs` sees only `probs`, not the raw `waveform`. When the
    // waveform's actual length isn't a multiple of `samples_per_prob`, the
    // last prob's window straddles the waveform end and the emitted chunk's
    // decode/core end reflects the full window — overshooting the waveform by
    // up to `samples_per_prob - 1` samples (callers owning the waveform clamp
    // at slice time, e.g. via `max_total_samples` or when slicing the window).
    let probs = vec![1.0_f32; 4]; // 4 windows × 512 = 2048 samples of coverage
    let waveform_len = 1800; // real waveform ended mid-window
    let opts = ChunkerOpts {
        sample_rate: 16_000,
        samples_per_prob: 512,
        threshold: 0.5,
        min_duration: 0.0,
        max_duration: 1.0,
        target_duration: None,
        strict_limit_duration: 1.0,
        min_speech_probs: 1,
        min_silence_probs: 1,
        merge_gap_probs: 1,
        trough_search_probs: None,
        trough_threshold: None,
        pad_samples: 0,
        preroll_samples: 0,
        align_to: 640, // GigaAM: hop_length * subsampling_factor
        max_total_samples: None,
    };
    let chunks = chunks_from_probs(&probs, &opts).unwrap();
    assert_eq!(chunks, vec![AudioChunk::new(0, 2048)]);
    assert!(chunks[0].end_sample > waveform_len);
}

#[test]
fn test_chunker_max_total_samples_clamps_core_and_decode() {
    // `max_total_samples` clamps both the core end and the decode-window end to
    // the true waveform length, even when the prob grid overshoots.
    let probs = vec![1.0_f32; 4];
    let opts = ChunkerOpts {
        sample_rate: 16_000,
        samples_per_prob: 512,
        threshold: 0.5,
        min_duration: 0.0,
        max_duration: 1.0,
        target_duration: None,
        strict_limit_duration: 1.0,
        min_speech_probs: 1,
        min_silence_probs: 1,
        merge_gap_probs: 1,
        trough_search_probs: None,
        trough_threshold: None,
        pad_samples: 0,
        preroll_samples: 0,
        align_to: 1,
        max_total_samples: Some(1800),
    };
    let chunks = chunks_from_probs(&probs, &opts).unwrap();
    assert_eq!(chunks, vec![AudioChunk::new(0, 1800)]);
}

#[test]
fn test_chunker_validates_min_exceeds_max() {
    let opts = ChunkerOpts { min_duration: 30.0, max_duration: 22.0, ..ChunkerOpts::default() };
    match chunks_from_probs(&[], &opts) {
        Err(Error::MinExceedsMax { min, max }) => {
            assert_eq!(min, 30.0);
            assert_eq!(max, 22.0);
        }
        other => panic!("expected MinExceedsMax, got {other:?}"),
    }
}

#[test]
fn test_chunker_validates_max_exceeds_strict() {
    let opts = ChunkerOpts { max_duration: 40.0, strict_limit_duration: 30.0, ..ChunkerOpts::default() };
    match chunks_from_probs(&[], &opts) {
        Err(Error::MaxExceedsStrict { max, strict }) => {
            assert_eq!(max, 40.0);
            assert_eq!(strict, 30.0);
        }
        other => panic!("expected MaxExceedsStrict, got {other:?}"),
    }
}

#[test]
fn test_chunker_validates_zero_samples_per_prob() {
    let opts = ChunkerOpts { samples_per_prob: 0, ..ChunkerOpts::default() };
    match chunks_from_probs(&[], &opts) {
        Err(Error::ZeroSamplesPerProb) => {}
        other => panic!("expected ZeroSamplesPerProb, got {other:?}"),
    }
}

#[test]
fn test_chunker_validates_zero_sample_rate() {
    let opts = ChunkerOpts { sample_rate: 0, ..ChunkerOpts::default() };
    match chunks_from_probs(&[], &opts) {
        Err(Error::ZeroSampleRate) => {}
        other => panic!("expected ZeroSampleRate, got {other:?}"),
    }
}

#[test]
fn test_chunker_validates_invalid_duration_and_threshold() {
    let nan_threshold = ChunkerOpts { threshold: f32::NAN, ..ChunkerOpts::default() };
    assert!(matches!(ChunkerConfig::parse(nan_threshold), Err(Error::InvalidDuration { field: "threshold", .. })));

    let neg_min = ChunkerOpts { min_duration: -0.5, ..ChunkerOpts::default() };
    assert!(matches!(ChunkerConfig::parse(neg_min), Err(Error::InvalidDuration { field: "min_duration", .. })));

    let zero_strict =
        ChunkerOpts { min_duration: 0.0, max_duration: 0.0, strict_limit_duration: 0.0, ..ChunkerOpts::default() };
    assert!(matches!(
        ChunkerConfig::parse(zero_strict),
        Err(Error::InvalidDuration { field: "strict_limit_duration", .. })
    ));

    let inf_target = ChunkerOpts { target_duration: Some(f32::INFINITY), ..ChunkerOpts::default() };
    assert!(matches!(ChunkerConfig::parse(inf_target), Err(Error::InvalidDuration { field: "target_duration", .. })));

    let nan_trough = ChunkerOpts { trough_threshold: Some(f32::NAN), ..ChunkerOpts::default() };
    assert!(matches!(ChunkerConfig::parse(nan_trough), Err(Error::InvalidDuration { field: "trough_threshold", .. })));
}

#[test]
fn test_chunker_trough_threshold_never_exceeds_strict_limit() {
    // 60s run (1 prob = 1s) with strict_limit = 30s and a single early dip at
    // index 16 under trough_threshold. Without constraining lo_wide to
    // end - pieces_left * strict_limit_probs, the split would land at 16 and
    // leave a 44s tail (> strict_limit = 30s).
    let mut probs = vec![1.0f32; 60];
    probs[16] = 0.05;
    let opts = ChunkerOpts {
        sample_rate: 1,
        samples_per_prob: 1,
        threshold: 0.5,
        min_duration: 5.0,
        max_duration: 20.0,
        target_duration: None,
        strict_limit_duration: 30.0,
        min_speech_probs: 1,
        min_silence_probs: 4,
        merge_gap_probs: 4,
        trough_search_probs: Some(0),
        trough_threshold: Some(0.1),
        pad_samples: 0,
        preroll_samples: 0,
        align_to: 1,
        max_total_samples: None,
    };
    let cfg = ChunkerConfig::parse(opts).unwrap();
    let chunks = cfg.chunk(&probs, None);
    let max_len = cfg.max_chunk_samples();
    assert!(!chunks.is_empty());
    for c in &chunks {
        assert!(c.core_len() <= 30, "chunk {c:?} core_len {} exceeds strict_limit 30", c.core_len());
        assert!(
            c.decode_len() <= max_len,
            "chunk {c:?} decode_len {} exceeds max_chunk_samples {max_len}",
            c.decode_len()
        );
    }
}

#[test]
fn test_chunker_preroll_with_target_duration_respects_bound() {
    // At 16kHz / 512 spp (31.25 probs/s), target_duration = 5.7s produces a
    // tighter cap than strict_limit_duration = 30s. With large preroll_samples
    // and preceding silence, preroll headroom must be computed against the
    // active cap_probs, not strict_limit_duration.
    let opts = ChunkerOpts {
        sample_rate: 16_000,
        samples_per_prob: 512,
        threshold: 0.5,
        min_duration: 1.0,
        max_duration: 22.0,
        target_duration: Some(5.7),
        strict_limit_duration: 30.0,
        min_speech_probs: 1,
        min_silence_probs: 2,
        merge_gap_probs: 0,
        trough_search_probs: Some(0),
        trough_threshold: None,
        pad_samples: 0,
        preroll_samples: 8_000,
        align_to: 1,
        max_total_samples: None,
    };
    let cfg = ChunkerConfig::parse(opts).unwrap();
    let probs = cat(&[silence(40), speech(180), silence(40)]);
    let chunks = cfg.chunk(&probs, None);
    let max_len = cfg.max_chunk_samples();
    assert!(!chunks.is_empty());
    for c in &chunks {
        assert!(
            c.decode_len() <= max_len,
            "chunk {c:?} decode_len {} exceeds max_chunk_samples {max_len}",
            c.decode_len()
        );
    }
}

#[test]
fn test_chunker_validates_zero_align_to() {
    let opts = ChunkerOpts { align_to: 0, ..ChunkerOpts::default() };
    match chunks_from_probs(&[], &opts) {
        Err(Error::ZeroAlignTo) => {}
        other => panic!("expected ZeroAlignTo, got {other:?}"),
    }
}

// ─── Proptests ─────────────────────────────────────────────────────────────
//
// These exercise the algorithm across a broad parameter sweep and check
// invariants that hand-rolled unit tests can't easily cover:
//
// 1. Structural — sorted, non-overlapping cores; decode windows that bracket
//    their core, stay in bounds, are alignment-aligned, and overlap a
//    neighbour by < 2·align_to (rounding slack the downstream crop filters);
//    deterministic across re-runs.
// 2. Strict-limit — with `pad=0, align=1`, every decode window's sample length
//    is bounded by `strict_chunk_sample_bound` even with pre-roll on.
// 3. Coverage — with all smoothing knobs at 1 (no smoothing) and
//    `pad=0, preroll=0, align=1`, every above-threshold prob falls inside some
//    output chunk's core.

proptest! {
    #![proptest_config(ProptestConfig { cases: 200, ..ProptestConfig::default() })]

    #[test]
    fn prop_chunker_structural_invariants(
        probs in prop::collection::vec(0.0f32..=1.0f32, 0..400),
        sample_rate in prop::sample::select(vec![8_000u32, 16_000, 22_050, 44_100, 48_000]),
        samples_per_prob in prop::sample::select(vec![64usize, 128, 256, 512, 1024]),
        threshold in 0.2f32..0.8,
        min_dur in 0.05f32..=2.0,
        max_extra in 0.0f32..=4.0,
        strict_extra in 0.0f32..=8.0,
        min_speech in 1usize..=8,
        min_silence in 1usize..=8,
        merge_gap in 0usize..=8,
        align_to in prop::sample::select(vec![1usize, 64, 256, 512, 640, 1024, 2048]),
        pad_samples in 0usize..=2048,
        preroll_samples in 0usize..=4096,
    ) {
        let max_dur = min_dur + max_extra;
        let strict_dur = max_dur + strict_extra;
        let opts = ChunkerOpts {
            sample_rate,
            samples_per_prob,
            threshold,
            min_duration: min_dur,
            max_duration: max_dur,
            target_duration: None,
            strict_limit_duration: strict_dur,
            min_speech_probs: min_speech,
            min_silence_probs: min_silence,
            merge_gap_probs: merge_gap,
            trough_search_probs: None,
            trough_threshold: None,
            pad_samples,
            preroll_samples,
            align_to,
            max_total_samples: None,
        };
        let chunks = chunks_from_probs(&probs, &opts).unwrap();
        let max_sample = probs.len() * samples_per_prob;

        for w in chunks.windows(2) {
            // Cores are disjoint (pre-roll/pad capped at half the gap).
            prop_assert!(
                w[0].end_sample <= w[1].start_sample,
                "overlapping cores: {:?} and {:?}", w[0], w[1]
            );
            // Decode windows overlap by at most rounding slack on both sides.
            let overlap = w[0].decode_end_sample.saturating_sub(w[1].decode_start_sample);
            prop_assert!(
                overlap < 2 * align_to,
                "decode overlap {overlap} ≥ 2·align_to {}: {:?} and {:?}",
                2 * align_to, w[0], w[1]
            );
        }
        for c in &chunks {
            prop_assert!(c.start_sample < c.end_sample, "empty core: {c:?}");
            prop_assert!(c.end_sample <= max_sample, "core {c:?} exceeds max_sample {max_sample}");
            prop_assert!(c.decode_start_sample <= c.start_sample, "decode starts after core: {c:?}");
            prop_assert!(c.end_sample <= c.decode_end_sample, "decode ends before core: {c:?}");
            prop_assert!(c.decode_start_sample < c.decode_end_sample, "empty decode window: {c:?}");
            prop_assert!(c.decode_end_sample <= max_sample, "decode {c:?} exceeds max_sample {max_sample}");

            // The decode window is alignment-aligned (end may clamp to max).
            prop_assert_eq!(c.decode_start_sample % align_to, 0,
                "decode start {} not aligned to {}", c.decode_start_sample, align_to);
            let end_aligned = c.decode_end_sample % align_to == 0;
            let end_at_max = c.decode_end_sample == max_sample;
            prop_assert!(end_aligned || end_at_max,
                "decode end {} not aligned to {} and not at max_sample {}",
                c.decode_end_sample, align_to, max_sample);
        }
        // Same input, same output.
        let chunks2 = chunks_from_probs(&probs, &opts).unwrap();
        prop_assert_eq!(chunks, chunks2);
    }

    #[test]
    fn prop_chunker_strict_limit_bound(
        probs in prop::collection::vec(0.0f32..=1.0f32, 0..400),
        sample_rate in prop::sample::select(vec![8_000u32, 16_000, 48_000]),
        samples_per_prob in prop::sample::select(vec![128usize, 512, 1024]),
        threshold in 0.2f32..0.8,
        min_dur in 0.1f32..=2.0,
        max_extra in 0.1f32..=5.0,
        strict_extra in 0.0f32..=10.0,
        min_speech in 1usize..=8,
        min_silence in 1usize..=8,
        merge_gap in 0usize..=8,
        preroll_samples in 0usize..=4096,
        pad_samples in 0usize..=4096,
        align_to in prop::sample::select(vec![1usize, 64, 256, 640, 1024]),
    ) {
        let max_dur = min_dur + max_extra;
        let strict_dur = max_dur + strict_extra;
        let opts = ChunkerOpts {
            sample_rate,
            samples_per_prob,
            threshold,
            min_duration: min_dur,
            max_duration: max_dur,
            target_duration: None,
            strict_limit_duration: strict_dur,
            min_speech_probs: min_speech,
            min_silence_probs: min_silence,
            merge_gap_probs: merge_gap,
            trough_search_probs: None,
            trough_threshold: None,
            // pad + alignment snaps (floor start, ceil end) stress the
            // `+ 2 * align_to` term of strict_chunk_sample_bound.
            pad_samples,
            preroll_samples,
            align_to,
            max_total_samples: None,
        };
        let chunks = chunks_from_probs(&probs, &opts).unwrap();
        let probs_per_sec = sample_rate as f32 / samples_per_prob as f32;
        let strict_limit_probs = (strict_dur * probs_per_sec).ceil() as usize;
        // With `trough_search_probs: None` the radius defaults to min_silence.
        let radius = min_silence;
        let bound_samples = crate::vad::strict_chunk_sample_bound(
            strict_limit_probs,
            radius,
            samples_per_prob,
            opts.pad_samples,
            opts.align_to,
        );
        for c in &chunks {
            // Pre-roll grows the core but never past the decode-buffer bound.
            prop_assert!(
                c.decode_len() <= bound_samples,
                "chunk {c:?} decode_len {} exceeds bound {bound_samples} \
                 (strict_probs={strict_limit_probs}, radius={radius}, spp={samples_per_prob})",
                c.decode_len()
            );
        }
    }

    #[test]
    fn prop_chunker_target_caps_chunk_length(
        probs in prop::collection::vec(0.0f32..=1.0f32, 0..400),
        sample_rate in prop::sample::select(vec![8_000u32, 16_000, 48_000]),
        samples_per_prob in prop::sample::select(vec![128usize, 512, 1024]),
        threshold in 0.2f32..0.8,
        min_dur in 0.1f32..=2.0,
        max_extra in 0.5f32..=5.0,
        strict_extra in 0.0f32..=10.0,
        target_frac in 0.2f32..=0.8,
        min_speech in 1usize..=8,
        min_silence in 1usize..=8,
        merge_gap in 0usize..=8,
        pad_samples in 0usize..=4096,
        align_to in prop::sample::select(vec![1usize, 64, 256, 640, 1024]),
    ) {
        // A soft target re-splits via split_long_runs at split_cap = 1.5·target
        // (capped at max), so every chunk obeys the *target* bound — tighter than
        // the strict-limit one.
        let max_dur = min_dur + max_extra;
        let strict_dur = max_dur + strict_extra;
        let target = max_dur * target_frac; // 0 < target < max
        let opts = ChunkerOpts {
            sample_rate,
            samples_per_prob,
            threshold,
            min_duration: min_dur,
            max_duration: max_dur,
            target_duration: Some(target),
            strict_limit_duration: strict_dur,
            min_speech_probs: min_speech,
            min_silence_probs: min_silence,
            merge_gap_probs: merge_gap,
            trough_search_probs: None,
            trough_threshold: None,
            pad_samples,
            preroll_samples: 0,
            align_to,
            max_total_samples: None,
        };
        let chunks = chunks_from_probs(&probs, &opts).unwrap();
        let probs_per_sec = sample_rate as f32 / samples_per_prob as f32;
        let target_probs = (target * probs_per_sec).ceil() as usize;
        let max_probs = (max_dur * probs_per_sec).ceil() as usize;
        let split_cap = (target_probs + target_probs / 2).min(max_probs);
        let radius = min_silence;
        let bound = crate::vad::strict_chunk_sample_bound(split_cap, radius, samples_per_prob, pad_samples, align_to);
        for c in &chunks {
            prop_assert!(
                c.decode_len() <= bound,
                "chunk {c:?} decode_len {} exceeds target split bound {bound} (split_cap={split_cap})",
                c.decode_len()
            );
        }
    }

    #[test]
    fn prop_chunker_combined_bound_with_trough_target_and_preroll(
        probs in prop::collection::vec(0.0f32..=1.0f32, 0..400),
        sample_rate in prop::sample::select(vec![8_000u32, 16_000, 48_000]),
        samples_per_prob in prop::sample::select(vec![128usize, 512, 1024]),
        threshold in 0.2f32..0.8,
        min_dur in 0.1f32..=2.0,
        max_extra in 0.5f32..=5.0,
        strict_extra in 0.0f32..=10.0,
        target_frac in prop::option::of(0.15f32..=1.2),
        min_speech in 1usize..=8,
        min_silence in 1usize..=8,
        merge_gap in 0usize..=8,
        trough_search_probs in prop::option::of(prop::sample::select(vec![0usize, 1, 2, 4, 8])),
        trough_threshold in prop::option::of(0.05f32..=0.5),
        pad_samples in 0usize..=4096,
        preroll_samples in 0usize..=8192,
        align_to in prop::sample::select(vec![1usize, 64, 256, 640, 1024]),
    ) {
        let max_dur = min_dur + max_extra;
        let strict_dur = max_dur + strict_extra;
        let target_duration = target_frac.map(|f| (max_dur * f).max(0.05));
        let opts = ChunkerOpts {
            sample_rate,
            samples_per_prob,
            threshold,
            min_duration: min_dur,
            max_duration: max_dur,
            target_duration,
            strict_limit_duration: strict_dur,
            min_speech_probs: min_speech,
            min_silence_probs: min_silence,
            merge_gap_probs: merge_gap,
            trough_search_probs,
            trough_threshold,
            pad_samples,
            preroll_samples,
            align_to,
            max_total_samples: None,
        };
        let cfg = ChunkerConfig::parse(opts).unwrap();
        let chunks = cfg.chunk(&probs, None);
        let max_len = cfg.max_chunk_samples();
        for c in &chunks {
            prop_assert!(
                c.decode_len() <= max_len,
                "chunk {c:?} decode_len {} exceeds ChunkerConfig::max_chunk_samples() {max_len}",
                c.decode_len()
            );
        }
    }

    #[test]
    fn prop_chunker_unsmoothed_coverage(
        probs in prop::collection::vec(0.0f32..=1.0f32, 1..400),
        threshold in 0.3f32..=0.7,
    ) {
        // With min_speech=min_silence=1, merge_gap=0, pad=0, preroll=0,
        // align=1, every above-threshold prob is its own speech run and must
        // be inside some output chunk's core. If this ever fires, the chunker
        // is dropping speech.
        let samples_per_prob = 512usize;
        let opts = ChunkerOpts {
            sample_rate: 16_000,
            samples_per_prob,
            threshold,
            min_duration: 0.05,
            max_duration: 0.5,
            target_duration: None,
            strict_limit_duration: 0.5,
            min_speech_probs: 1,
            min_silence_probs: 1,
            merge_gap_probs: 0,
            trough_search_probs: None,
            trough_threshold: None,
            pad_samples: 0,
            preroll_samples: 0,
            align_to: 1,
            max_total_samples: None,
        };
        let chunks = chunks_from_probs(&probs, &opts).unwrap();
        for (i, &p) in probs.iter().enumerate() {
            if p >= threshold {
                let lo = i * samples_per_prob;
                let hi = (i + 1) * samples_per_prob;
                let covered = chunks.iter().any(|c| c.start_sample <= lo && hi <= c.end_sample);
                prop_assert!(
                    covered,
                    "above-threshold prob {p:.3} at index {i} (samples {lo}..{hi}) \
                     not covered by any chunk core: {chunks:?}"
                );
            }
        }
    }
}

#[cfg(feature = "serde")]
#[test]
fn test_chunker_serde_default_roundtrip() {
    let opts: ChunkerOpts = serde_json::from_str("{}").unwrap();
    let default = ChunkerOpts::default();
    assert_eq!(opts.sample_rate, default.sample_rate);
    assert_eq!(opts.samples_per_prob, default.samples_per_prob);
    assert!((opts.threshold - default.threshold).abs() < 1e-6);
    assert!((opts.min_duration - default.min_duration).abs() < 1e-6);
    assert!((opts.max_duration - default.max_duration).abs() < 1e-6);
    assert!((opts.strict_limit_duration - default.strict_limit_duration).abs() < 1e-6);
    assert_eq!(opts.min_speech_probs, default.min_speech_probs);
    assert_eq!(opts.min_silence_probs, default.min_silence_probs);
    assert_eq!(opts.merge_gap_probs, default.merge_gap_probs);
    assert_eq!(opts.pad_samples, default.pad_samples);
    assert_eq!(opts.preroll_samples, default.preroll_samples);
    assert_eq!(opts.align_to, default.align_to);
}

#[test]
fn test_chunker_split_long_runs_respects_min_piece_floor() {
    // 25-prob unbroken speech with a deep trough at index 1 and a wide
    // search radius. Without the min_piece floor, the first split would
    // land on probs[1]=0.0, leaving a 1-prob shard. With the floor
    // (min_piece = 25 / (2 * 3) = 4) the split is held back to ≥ index 4.
    let mut probs = vec![1.0f32; 25];
    probs[1] = 0.0;
    let opts = ChunkerOpts {
        sample_rate: 1,
        samples_per_prob: 1,
        threshold: 0.5,
        min_duration: 1.0,
        max_duration: 10.0,
        target_duration: None,
        strict_limit_duration: 10.0,
        min_speech_probs: 1,
        min_silence_probs: 100, // suppress smoothing-driven termination
        merge_gap_probs: 0,
        trough_search_probs: Some(10),
        trough_threshold: None,
        pad_samples: 0,
        preroll_samples: 0,
        align_to: 1,
        max_total_samples: None,
    };
    let chunks = chunks_from_probs(&probs, &opts).unwrap();
    assert!(!chunks.is_empty());
    let first_len = chunks[0].core_len();
    assert!(first_len >= 4, "first chunk too small ({first_len} samples): {chunks:?}");
}

#[test]
fn test_chunker_decoupled_trough_search_radius() {
    // Same 30-prob long-run setup as test_chunker_strict_limit_splits_long_run,
    // but with min_silence=2 (tight smoothing) and a deliberately wide
    // trough_search_probs. Verifies the radius knob is independent of
    // min_silence_probs: the wider window still finds the trough at idx 14
    // even though min_silence is small.
    let mut probs = vec![1.0f32; 30];
    probs[14] = 0.4;
    let opts = ChunkerOpts {
        sample_rate: 1,
        samples_per_prob: 1,
        threshold: 0.5,
        min_duration: 1.0,
        max_duration: 10.0,
        target_duration: None,
        strict_limit_duration: 15.0,
        min_speech_probs: 1,
        min_silence_probs: 2,
        merge_gap_probs: 0,
        trough_search_probs: Some(8),
        trough_threshold: None,
        pad_samples: 0,
        preroll_samples: 0,
        align_to: 1,
        max_total_samples: None,
    };
    let chunks = chunks_from_probs(&probs, &opts).unwrap();
    assert_eq!(chunks, vec![AudioChunk::new(0, 14), AudioChunk::new(14, 30)]);
}

#[test]
fn test_chunker_trough_threshold_fallback_respects_bound() {
    // Regression for CI seed where an early `trough_threshold` split shifts
    // `cur` well before the geometric target and the next split falls back to
    // narrow argmin: every emitted piece must still fit `max_chunk_samples`.
    let mut probs = vec![0.9f32; 93];
    probs[9] = 0.0;
    probs[39] = 0.8;
    let opts = ChunkerOpts {
        sample_rate: 8_000,
        samples_per_prob: 1_024,
        threshold: 0.3,
        min_duration: 0.2,
        max_duration: 1.75,
        target_duration: None,
        strict_limit_duration: 2.85,
        min_speech_probs: 4,
        min_silence_probs: 2,
        merge_gap_probs: 8,
        trough_search_probs: None,
        trough_threshold: Some(0.35),
        pad_samples: 932,
        preroll_samples: 5_946,
        align_to: 640,
        max_total_samples: None,
    };
    let cfg = ChunkerConfig::parse(opts).unwrap();
    let max_len = cfg.max_chunk_samples();
    let chunks = cfg.chunk(&probs, None);
    assert!(!chunks.is_empty());
    for c in &chunks {
        assert!(
            c.decode_len() <= max_len,
            "chunk {c:?} decode_len {} exceeds max_chunk_samples {max_len}",
            c.decode_len()
        );
    }
}

#[cfg(feature = "serde")]
#[test]
fn test_chunker_serde_partial_overrides() {
    // Confirms that serde(default) on the struct lets partial JSON populate
    // only the named fields; unspecified fields fall back to Default.
    let json = r#"{ "min_duration": 10.0, "align_to": 640 }"#;
    let opts: ChunkerOpts = serde_json::from_str(json).unwrap();
    assert!((opts.min_duration - 10.0).abs() < 1e-6);
    assert_eq!(opts.align_to, 640);
    // Other fields stayed at default.
    assert_eq!(opts.sample_rate, 16_000);
    assert_eq!(opts.samples_per_prob, 512);
}
