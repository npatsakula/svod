//! The transcriber: CTC's frame-to-word timing, and both heads' decodes end
//! to end — against the same heads run eagerly over the same audio.

use std::num::NonZeroUsize;

use svod_arch::pipelines::audio::{Decode, RunOptions, Transcribed, Transcriber, Word};
use svod_tensor::Tensor;
use test_case::test_case;

use super::rnnt::{EagerLabels, decoder, head};
use super::*;
use crate::gigaam::transcribe::{ctc_frames_to_words, pack_lengths_buffer};
use crate::gigaam::{CtcDecodeStrategy, GigaAmTranscriber, Heads, TranscribeError, TranscribeOpts};

// ─── CTC frame timing ─────────────────────────────────────────────────────

#[test]
fn ctc_frames_to_words_empty() {
    let words = ctc_frames_to_words("", &[], 0.04);
    assert!(words.is_empty());
}

#[test]
fn ctc_frames_to_words_single_word() {
    // "hello" emitted at frames 10..15.
    let words = ctc_frames_to_words("hello", &[10, 11, 12, 13, 14], 0.04);
    assert_eq!(words, vec![Word { text: "hello".to_string(), start: 10.0 * 0.04, end: 15.0 * 0.04 }]);
}

#[test]
fn ctc_frames_to_words_two_words_with_space() {
    // "hi mom" — the separator belongs to the following exact fragment.
    let words = ctc_frames_to_words("hi mom", &[5, 6, 12, 20, 21, 22], 0.05);
    assert_eq!(
        words,
        vec![
            Word { text: "hi".to_string(), start: 5.0 * 0.05, end: 7.0 * 0.05 },
            Word { text: " mom".to_string(), start: 20.0 * 0.05, end: 23.0 * 0.05 }
        ]
    );
}

#[test]
fn ctc_frames_to_words_leading_and_trailing_spaces() {
    // Outer spaces survive in fragments; complete rendering trims them.
    let words = ctc_frames_to_words(" hi ", &[3, 5, 6, 9], 0.04);
    assert_eq!(words, vec![Word { text: " hi".to_string(), start: 5.0 * 0.04, end: 7.0 * 0.04 }]);
    assert_eq!(svod_arch::pipelines::audio::words_to_text(&words), "hi");
}

#[test]
fn ctc_frames_to_words_consecutive_spaces() {
    // Consecutive separators are retained on the following fragment.
    let words = ctc_frames_to_words("a  b", &[2, 3, 4, 7], 0.04);
    assert_eq!(
        words,
        vec![
            Word { text: "a".to_string(), start: 2.0 * 0.04, end: 3.0 * 0.04 },
            Word { text: "  b".to_string(), start: 7.0 * 0.04, end: 8.0 * 0.04 }
        ]
    );
}

#[test]
fn ctc_frames_to_words_frame_shift_scales_linearly() {
    // Same emissions, half the frame_shift → half the timings.
    let (a, b) = (ctc_frames_to_words("ok", &[10, 11], 0.04), ctc_frames_to_words("ok", &[10, 11], 0.02));
    assert_eq!(a.len(), 1);
    assert_eq!(b.len(), 1);
    assert!((a[0].start - 2.0 * b[0].start).abs() < 1e-6);
    assert!((a[0].end - 2.0 * b[0].end).abs() < 1e-6);
}

/// A word is one exact fragment: it opens at its first emission and closes
/// past its last, a gap in the emissions inside it only lengthening it.
#[test]
fn a_word_spans_its_first_to_its_last_emission() {
    let words = ctc_frames_to_words("абв гд", &[2, 50, 90, 95, 96, 99], 0.04);
    assert_eq!(
        words,
        vec![
            Word { text: "абв".to_string(), start: 2.0 * 0.04, end: 91.0 * 0.04 },
            Word { text: " гд".to_string(), start: 96.0 * 0.04, end: 100.0 * 0.04 }
        ]
    );
    // Text and frames zip: a text longer than the frames is cut to them.
    assert_eq!(
        ctc_frames_to_words("abc", &[1], 0.04),
        vec![Word { text: "a".to_string(), start: 0.04, end: 2.0 * 0.04 }]
    );
    // Every separator, none of the letters: no word.
    assert!(ctc_frames_to_words("  ", &[1, 2], 0.04).is_empty());
}

// ─── Options ──────────────────────────────────────────────────────────────

#[test]
fn transcribe_opts_builder_overrides_fields() {
    let default_opts = TranscribeOpts::default();
    assert!(matches!(default_opts.ctc_decode, CtcDecodeStrategy::FromConfig));
    assert_eq!(default_opts.max_scores_mib.get(), 256);
    assert_eq!(default_opts.max_batch, None);
    assert_eq!(default_opts.rnnt_min_lanes, None);

    let opts = TranscribeOpts::builder()
        .ctc_decode(CtcDecodeStrategy::Greedy)
        .max_scores_mib(NonZeroUsize::new(512).unwrap())
        .max_batch(NonZeroUsize::new(4).unwrap())
        .rnnt_min_lanes(NonZeroUsize::new(16).unwrap())
        .build();
    assert!(matches!(opts.ctc_decode, CtcDecodeStrategy::Greedy));
    assert_eq!(opts.max_scores_mib.get(), 512);
    assert_eq!(opts.max_batch.map(NonZeroUsize::get), Some(4));
    assert_eq!(opts.rnnt_min_lanes.map(NonZeroUsize::get), Some(16));

    let beam = TranscribeOpts::builder().max_scores_mib(NonZeroUsize::new(8).unwrap()).build().with_beam_decode(true);
    assert!(matches!(beam.ctc_decode, CtcDecodeStrategy::Beam(_)));
    assert_eq!(beam.max_scores_mib.get(), 8);
}

// ─── Lengths ──────────────────────────────────────────────────────────────

/// The lengths buffer is the batch's frame counts, the lanes past the batch
/// zeroed — whatever they held.
#[test]
fn pack_lengths_zeroes_the_lanes_past_the_batch() {
    let mut buffer = Tensor::from_slice(vec![7i32; 5]).buffer().expect("a realized buffer");
    let contents =
        |buffer: &svod_device::Buffer| buffer.as_array::<i32>().expect("i32").as_slice().expect("contiguous").to_vec();
    pack_lengths_buffer(buffer.host_write::<i32>().expect("a host mapping"), &[99, 57]);
    assert_eq!(contents(&buffer), [99, 57, 0, 0, 0]);
    pack_lengths_buffer(buffer.host_write::<i32>().expect("a host mapping"), &[]);
    assert_eq!(contents(&buffer), [0; 5]);
    pack_lengths_buffer(buffer.host_write::<i32>().expect("a host mapping"), &[99, 57, 3, 2, 1, 0]);
    assert_eq!(contents(&buffer), [99, 57, 3, 2, 1], "the buffer is as long as it is: the lengths past it are dropped");
}

// ─── End to end ───────────────────────────────────────────────────────────

pub(super) const RATE: usize = 16000;

/// A window of `samples` of deterministic, speech-like audio: syllables —
/// every 80 ms a spectrum of ten partials at random frequencies, amplitudes
/// and phases under a raised cosine — over a floor of noise. Stationary audio
/// would do: its log-mel is the same frame after frame, and every window of a
/// length would decode alike whatever it held.
pub(super) fn window(seed: u64, samples: usize) -> Vec<f32> {
    /// Samples in a syllable.
    const SYLLABLE: usize = 5 * RATE / 62;
    /// The partials of a syllable: frequency, amplitude, phase.
    type Partials = [(f32, f32, f32); 10];

    let mut state = seed.wrapping_mul(2_654_435_761).wrapping_add(12_345);
    let syllable = |state: &mut u64| -> Partials {
        let mut partials: Partials = [(0.0, 0.0, 0.0); 10];
        for (k, partial) in partials.iter_mut().enumerate() {
            let frequency = 120.0 + (next_u64(state) % 3600) as f32;
            let amplitude = ((next_u64(state) >> 40) as f32 / (1u32 << 24) as f32 - 0.5) / (k as f32 + 1.0).powf(0.6);
            let phase = (next_u64(state) % 6283) as f32 / 1000.0;
            *partial = (frequency, amplitude, phase);
        }
        partials
    };
    let mut partials = syllable(&mut state);
    let mut noise = key_stream("window noise", seed);

    (0..samples)
        .map(|i| {
            if i > 0 && i % SYLLABLE == 0 {
                partials = syllable(&mut state);
            }
            let (t, phase) = (i as f32 / RATE as f32, (i % SYLLABLE) as f32 / SYLLABLE as f32);
            let envelope = 0.5 - 0.5 * (2.0 * std::f32::consts::PI * phase).cos();
            let voiced = partials
                .iter()
                .map(|&(frequency, amplitude, phase)| {
                    amplitude * (2.0 * std::f32::consts::PI * frequency * t + phase).sin()
                })
                .sum::<f32>();
            // A floor of noise in `[-0.025, 0.025)`, under the voiced partials.
            2.5 * envelope * voiced + 0.025 * next_signed_unit(&mut noise) as f32
        })
        .collect()
}

/// The windows the tests transcribe: ragged, from 0.6 s to 1.05 s, picked for
/// decodes with words to separate — both heads of the RNN-T model, the raw
/// one of the CTC model — and no decision near a tie: the smallest winning
/// margin over them is 9.7e-4 (RNN-T) and 6.4e-4 (CTC).
pub(super) fn windows() -> Vec<Vec<f32>> {
    [(3, RATE / 2 + 1234), (27, 3 * RATE / 4 + 321), (51, RATE), (47, RATE + 777)]
        .map(|(seed, samples)| window(seed, samples))
        .to_vec()
}

fn as_slices(windows: &[Vec<f32>]) -> Vec<&[f32]> {
    windows.iter().map(Vec::as_slice).collect()
}

/// The models the transcriber tests run, each built once.
fn dense_rnnt() -> GigaAm {
    rnnt_decoding_model(false)
}

fn language_decoding() -> GigaAm {
    decoding_model(&multilingual_test_config(), 0.0)
}

/// The transcriber as a pipeline assembles it for a splitter that emits at
/// most `samples` at a time, decoding greedily or, for CTC, with a beam.
pub(super) fn transcriber(model: GigaAm, samples: usize, beam: bool) -> GigaAmTranscriber {
    let opts = TranscribeOpts::builder().max_scores_mib(NonZeroUsize::new(64).unwrap()).build().with_beam_decode(beam);
    GigaAmTranscriber::new(model, opts, samples).expect("the transcriber")
}

/// A window's log-mel, framed on the host as the model's front end frames
/// it: `[n_mels, frames]` rows, and the frame count.
pub(super) fn log_mel(model: &GigaAm, wave: &[f32]) -> (Vec<f32>, usize) {
    let mel = model.mel_spectrogram();
    let frames = mel.num_frames(wave.len());
    let mut framed = vec![0.0; mel.frames_len(frames)];
    mel.frame_into(wave, &mut framed);
    let framed = Tensor::from_slice(framed).try_reshape([1isize, -1]).expect("one framed row");
    let features = mel.forward_tensor(&framed, &lens(&[frames])).expect("the log-mel");
    (features.cast(DType::Float32).to_vec::<f32>().expect("read the log-mel"), frames)
}

/// A transcript: its text and its words on the window's clock.
type Track = (String, Vec<Word>);

/// What a window decodes to through the eager pipeline — the host-framed
/// log-mel, the eager encoder, each head run on its frames — and the smallest
/// lead a winning class had over the runner-up in either head.
pub(super) struct EagerDecode {
    pub(super) primary: Track,
    pub(super) raw: Track,
    pub(super) min_margin: f32,
}

/// Both heads' transcripts of one window, run eagerly.
pub(super) fn eager_decode(model: &GigaAm, wave: &[f32]) -> EagerDecode {
    let (rows, mel_frames) = log_mel(model, wave);
    let encoded =
        model.encode(&mel_tensor(&[rows], model.config.n_mels, mel_frames), &lens(&[mel_frames])).expect("encode");
    let frames = encoded.dim_const(2).expect("the frame count");
    let frame_shift = wave.len() as f32 / RATE as f32 / frames as f32;
    let decode = |name: HeadName| -> (Track, f32) {
        match &model.heads {
            Heads::Ctc { .. } => {
                let log_probs = ctc_log_probs(model, name, &encoded.try_transpose(1, 2).expect("[B, T, d]"));
                let mut dec = model.config.heads.decoder(name).expect("a CTC head's decoder").clone();
                let margin = log_probs
                    .chunks_exact(dec.total_vocab())
                    .map(|row| {
                        let mut sorted = row.to_vec();
                        sorted.sort_by(|a, b| b.total_cmp(a));
                        sorted[0] - sorted[1]
                    })
                    .fold(f32::MAX, f32::min);
                let (text, emissions) = dec.decode_with_timestamps(&log_probs, frames, frames).expect("the CTC decode");
                ((text.clone(), ctc_frames_to_words(&text, &emissions, frame_shift)), margin)
            }
            Heads::Rnnt { .. } => {
                let mut eager = EagerLabels::new(head(model, name), lanes(&encoded));
                let dec = decoder(model, name);
                let (text, emissions) =
                    dec.decode_batch_labels(&[frames], &mut eager).expect("the eager label loop").remove(0);
                let words = dec.frames_to_words(&emissions, frame_shift);
                ((text, words), eager.min_margin)
            }
        }
    };
    let (primary, raw) = (decode(HeadName::E2e), decode(HeadName::Raw));
    EagerDecode { primary: primary.0, raw: raw.0, min_margin: primary.1.min(raw.1) }
}

/// Both heads' transcripts of one window: the primary's, then the one
/// alternative's, which is `"raw"`.
fn tracks(decode: &Decode) -> [Track; 2] {
    assert_eq!(decode.transcripts.alternatives().len(), 1, "one alternative beside the primary");
    assert_eq!(decode.transcripts.alternatives()[0].name(), "raw");
    let (primary, raw) = (decode.transcripts.primary(), decode.transcripts.alternatives()[0].transcript());
    [(primary.text().to_string(), primary.words().to_vec()), (raw.text().to_string(), raw.words().to_vec())]
}

/// Every word lies inside its window and starts no earlier than the one
/// before it, and spells something. Words emitted at one frame — a head may
/// emit several — each run to that frame's end, as the reference's
/// `frames_to_words` has them, so neighbours may overlap.
fn assert_words_inside(what: &str, words: &[Word], seconds: f32) {
    let mut start = 0.0;
    for word in words {
        assert!(!word.text.trim().is_empty(), "{what}: a word that spells nothing");
        assert!(
            (start..word.end).contains(&word.start) && word.end <= seconds + 1e-5,
            "{what}: {word:?} lies outside its {seconds} s window or starts before the word before it, at {start}"
        );
        start = word.start;
    }
}

/// One decode per window, a primary transcript and a `"raw"` alternative
/// under each: words inside the window, in order — under a beam decoder as
/// under the greedy one — and the conditioning's tag reported. Under the
/// greedy decoders without a tag, some transcripts spell several words of
/// several lengths, so the word times are not one word's.
fn assert_every_window_decodes(model: fn() -> GigaAm, beam: bool, language: Option<&str>) {
    let model = match language {
        Some(tag) => model().with_language(tag).expect("a model with language conditioning"),
        None => model(),
    };
    let windows = windows();
    let mut transcriber = transcriber(model, RATE, beam);
    let (decodes, profile) =
        transcriber.transcribe_windows(&as_slices(&windows), RunOptions::default()).expect("transcribe");

    assert!(profile.is_none(), "a profile nobody asked for");
    assert_eq!(decodes.len(), windows.len(), "one decode per window");
    for (decode, wave) in decodes.iter().zip(&windows) {
        let seconds = wave.len() as f32 / RATE as f32;
        assert_eq!(decode.consumed_sec, None, "a decode that covers its whole window");
        assert_eq!(decode.language, language.map(str::to_string));
        for (what, (text, words)) in [("the primary", &tracks(decode)[0]), ("raw", &tracks(decode)[1])] {
            assert!(!text.trim().is_empty(), "{what} decoded nothing");
            assert_words_inside(what, words, seconds);
        }
    }
    // Word times that separate words: the greedy decodes spell, in some
    // transcripts, several words of several lengths.
    if !beam && language.is_none() {
        let multi: Vec<usize> = decodes
            .iter()
            .flat_map(tracks)
            .filter(|(_, words)| words.len() > 1)
            .map(|(_, words)| words.len())
            .collect();
        assert!(multi.len() >= 2 && multi.iter().any(|&n| n > 2), "the transcripts with several words: {multi:?}");
    }
}

#[test_case(ctc_decoding_model, false, None; "CTC, greedy")]
#[test_case(ctc_decoding_model, true, None; "CTC, beam")]
fn every_window_decodes_under_both_heads(model: fn() -> GigaAm, beam: bool, language: Option<&str>) {
    assert_every_window_decodes(model, beam, language);
}

/// The RNN-T heads', over a block JIT per head.
#[test]
#[ignore = "heavy: an encoder JIT and two block JITs"]
fn an_empty_call_abandons_a_stale_rnnt_wave() {
    let mut transcriber = transcriber(dense_rnnt(), RATE, false);
    transcriber.seed_stale_wave_for_test();

    let (empty, _) = transcriber.transcribe_windows(&[], RunOptions::default()).expect("reset on an empty call");
    assert!(empty.is_empty());
    assert_eq!(transcriber.rnnt_wave_state_for_test(), (0, 0));

    let window = window(3, RATE / 2 + 1234);
    let (decoded, _) = transcriber.transcribe_windows(&[window.as_slice()], RunOptions::default()).expect("fresh wave");
    assert_eq!(decoded.len(), 1);
    assert!(!decoded[0].text().is_empty());
}

#[test_case(dense_rnnt, false, None; "RNN-T")]
#[test_case(language_decoding, false, Some("auto"); "RNN-T with a language")]
#[ignore = "heavy: the transcriber's encoder JIT and a block JIT per head, ~3-4 s in release per case"]
fn every_window_decodes_under_both_heads_rnnt(model: fn() -> GigaAm, beam: bool, language: Option<&str>) {
    assert_every_window_decodes(model, beam, language);
}

/// A batch of ragged windows decodes to what each window decodes alone — and
/// both to what the eager pipeline decodes: the same words at the same times.
/// The fixtures' smallest winning margin is asserted too, so that no argmax
/// can turn on the noise between a batched and a lone encoder.
#[test_case(ctc_decoding_model; "CTC")]
#[test_case(dense_rnnt; "RNN-T")]
#[ignore = "heavy: the transcriber's JITs and an eager decode of every window, ~3 s in release for CTC, ~13-18 s for RNN-T"]
fn a_batch_of_ragged_windows_decodes_like_each_window_alone(model: fn() -> GigaAm) {
    // Measured over the windows: 9.7e-4 at the smallest. A batched encoder
    // drifts from a lone one by 1e-7.
    const MARGIN: f32 = 2e-4;
    let model = model();
    let windows = windows();
    let expected: Vec<EagerDecode> = windows.iter().map(|wave| eager_decode(&model, wave)).collect();
    assert!(
        expected.iter().all(|decode| decode.min_margin > MARGIN),
        "a decision too near a tie: {:?}",
        expected.iter().map(|decode| decode.min_margin).collect::<Vec<_>>()
    );
    let mut transcriber = transcriber(model, RATE, false);

    let (batch, _) = transcriber.transcribe_windows(&as_slices(&windows), RunOptions::default()).expect("transcribe");
    assert_eq!(batch.len(), windows.len());
    for ((decode, expected), wave) in batch.iter().zip(&expected).zip(&windows) {
        let seconds = wave.len() as f32 / RATE as f32;
        for ((text, words), (want_text, want_words)) in
            tracks(decode).into_iter().zip([&expected.primary, &expected.raw])
        {
            assert_eq!(text, *want_text, "the transcriber and the eager pipeline spell differently");
            assert_eq!(words, *want_words, "the transcriber and the eager pipeline time differently");
            assert_words_inside(&text, &words, seconds);
        }
    }
    for (decode, wave) in batch.iter().zip(&windows) {
        let (mut alone, _) =
            transcriber.transcribe_windows(&[wave.as_slice()], RunOptions::default()).expect("transcribe");
        assert_eq!(
            tracks(&alone.remove(0)),
            tracks(decode),
            "a window decoded alone came out differently from the batch"
        );
    }
}

/// The sizing a pipeline hands the transcriber: a window past the capacity
/// is refused with both lengths named, an empty batch decodes nothing, and
/// the profile names the stages.
fn assert_sized_by_its_splitter(model: fn() -> GigaAm, stage: &str) {
    let model = model();
    let config = model.config.clone();
    let mut transcriber = transcriber(model, RATE, false);
    assert_eq!(transcriber.sample_rate().get(), RATE as u32);
    assert_eq!(transcriber.max_batch(), config.max_batch_size);
    let max_win = transcriber.max_window_samples();
    let mel = transcriber.model().mel_spectrogram();
    assert_eq!(mel.num_frames(max_win), transcriber.max_t_mel());
    assert_eq!(mel.num_frames(max_win + 1), transcriber.max_t_mel() + 1);

    let (decodes, profile) = transcriber.transcribe_windows(&[], RunOptions::default()).expect("transcribe nothing");
    assert!(decodes.is_empty() && profile.is_none());
    let (decodes, profile) = transcriber
        .transcribe_windows(&[], RunOptions { profile: true, ..RunOptions::default() })
        .expect("transcribe nothing");
    assert!(decodes.is_empty() && profile.is_some(), "a profile asked for is a profile given, with nothing to time");

    // Sized for a second of audio: 128 mel frames, which two seconds — 199
    // frames, at one per 10 ms past the first 20 ms — overrun.
    let long = window(9, 2 * RATE);
    let err = transcriber
        .transcribe_windows(&[long.as_slice()], RunOptions::default())
        .expect_err("a two-second window fit a transcriber sized for one");
    assert_eq!((2 * RATE - config.n_fft) / config.hop_length + 1, 199);
    assert!(matches!(err, TranscribeError::CapacityExceeded { mel_frames: 199, max_t_mel: 128 }), "{err:?}");

    let windows = windows();
    let (decodes, profile) = transcriber
        .transcribe_windows(&as_slices(&windows), RunOptions { profile: true, ..RunOptions::default() })
        .expect("transcribe");
    assert_eq!(decodes.len(), windows.len());
    let stages: Vec<String> = profile.expect("a profile").stages.iter().map(|stage| stage.name.clone()).collect();
    assert_eq!(
        stages,
        ["mel".to_string(), stage.to_string(), "decode".to_string()],
        "the mel stage, then the encoder's with the heads', then decode"
    );

    // A window no front end covers, shorter than a single frame, decodes
    // nothing rather than failing.
    let tiny = window(8, config.n_fft / 2);
    let (decodes, _) = transcriber.transcribe_windows(&[tiny.as_slice()], RunOptions::default()).expect("transcribe");
    assert_eq!(decodes.len(), 1);
    assert_eq!(decodes[0].text(), "");
    assert_eq!(decodes[0].words(), &[]);
}

#[test_case(ctc_decoding_model, "ctc_head"; "CTC")]
fn the_transcriber_is_sized_by_its_splitter(model: fn() -> GigaAm, stage: &str) {
    assert_sized_by_its_splitter(model, stage);
}

/// The RNN-T heads', two block JITs on top of the encoder's.
#[test_case(dense_rnnt, "encoder"; "RNN-T")]
#[ignore = "heavy: the transcriber's encoder JIT and two block JITs, ~3 s in release"]
fn the_transcriber_is_sized_by_its_splitter_rnnt(model: fn() -> GigaAm, stage: &str) {
    assert_sized_by_its_splitter(model, stage);
}

/// A partial last batch: three windows through a transcriber batching two —
/// the config's `max_batch_size` — so the third crosses the JITs alone in
/// the last batch, with its batch's other lane idle; it decodes as it does
/// through a transcriber handed it alone.
fn assert_partial_last_batch(model: fn() -> GigaAm) {
    let model = model();
    let windows = &windows()[..3];
    let mut transcriber = transcriber(model, RATE, false);
    assert_eq!(transcriber.max_batch(), 2, "a batch of two, and a partial one of one");
    let (batch, _) = transcriber.transcribe_windows(&as_slices(windows), RunOptions::default()).expect("transcribe");
    assert_eq!(batch.len(), windows.len());
    for (decode, wave) in batch.iter().zip(windows) {
        let (mut alone, _) =
            transcriber.transcribe_windows(&[wave.as_slice()], RunOptions::default()).expect("transcribe");
        assert_eq!(
            tracks(&alone.remove(0)),
            tracks(decode),
            "a window decoded alone came out differently from its batch"
        );
    }
}

#[test_case(ctc_decoding_model; "CTC")]
fn a_partial_last_batch_decodes_like_the_window_alone(model: fn() -> GigaAm) {
    assert_partial_last_batch(model);
}

/// The RNN-T heads', two block JITs on top of the encoder's.
#[test_case(dense_rnnt; "RNN-T")]
#[ignore = "heavy: the transcriber's encoder JIT and two block JITs, ~4 s in release"]
fn a_partial_last_batch_decodes_like_the_window_alone_rnnt(model: fn() -> GigaAm) {
    assert_partial_last_batch(model);
}

#[test]
fn reflect_pad_short_window_returns_err_instead_of_panicking() {
    let mut config = test_config();
    config.mel_center = true;
    let model = random_model(&config);
    let mut transcriber = transcriber(model, RATE, false);
    let short = window(7, config.n_fft / 2);
    let err = transcriber.transcribe_windows(&[short.as_slice()], RunOptions::default()).expect_err("must error");
    assert!(matches!(err, TranscribeError::Tensor { .. }), "{err:?}");
}

#[test]
fn transcriber_rejects_unresolved_rnnt_vocab() {
    let mut model = rnnt_decoding_model(false);
    let (e2e, _) = model.config.heads.rnnt_mut().expect("RNN-T heads");
    e2e.vocab = VocabSource::ModelFile("missing.model".into());
    let err =
        GigaAmTranscriber::new(model, TranscribeOpts::default(), RATE).err().expect("must reject unresolved vocab");
    assert!(matches!(err, TranscribeError::Model { .. }), "{err:?}");
    assert!(err.to_string().contains("unresolved SentencePiece model"), "{err}");
}

#[test]
fn dynamic_language_switch_matches_fresh_transcribers() {
    let mut config = multilingual_test_config();
    config.heads = test_config().heads;
    let model = decoding_model(&config, 0.0);
    let wins = windows();
    let slices = as_slices(&wins);

    let mut reused = transcriber(model.clone(), RATE, false);
    reused.set_language("ru").expect("set ru");
    assert_eq!(reused.language(), Some("ru"));
    let (ru_reused, _) = reused.transcribe_windows(&slices, RunOptions::default()).expect("ru reused");

    reused.set_language("en").expect("set en");
    assert_eq!(reused.language(), Some("en"));
    let (en_reused, _) = reused.transcribe_windows(&slices, RunOptions::default()).expect("en reused");

    let mut ru_fresh = transcriber(model.clone().with_language("ru").expect("ru"), RATE, false);
    let (ru_expected, _) = ru_fresh.transcribe_windows(&slices, RunOptions::default()).expect("ru fresh");
    let mut en_fresh = transcriber(model.with_language("en").expect("en"), RATE, false);
    let (en_expected, _) = en_fresh.transcribe_windows(&slices, RunOptions::default()).expect("en fresh");

    for (a, b) in ru_reused.iter().zip(&ru_expected) {
        assert_eq!(tracks(a), tracks(b));
    }
    for (a, b) in en_reused.iter().zip(&en_expected) {
        assert_eq!(tracks(a), tracks(b));
    }
}

/// Ragged windows passed in unsorted order are batched by descending mel length
/// and returned in the caller's original window order, matching single-window decodes.
#[test]
fn length_sorted_batching_preserves_original_window_order() {
    let model = ctc_decoding_model();
    let unsorted = [window(0, RATE / 4), window(1, RATE), window(2, RATE / 2), window(3, RATE * 3 / 4)];
    let mut transcriber = transcriber(model, RATE, false);
    let (batch, _) = transcriber.transcribe_windows(&as_slices(&unsorted), RunOptions::default()).expect("transcribe");
    assert_eq!(batch.len(), unsorted.len());
    for (idx, (decode, wave)) in batch.iter().zip(&unsorted).enumerate() {
        let (mut alone, _) =
            transcriber.transcribe_windows(&[wave.as_slice()], RunOptions::default()).expect("transcribe alone");
        assert_eq!(
            tracks(&alone.remove(0)),
            tracks(decode),
            "unsorted window {idx} differed when length-sorted into batches"
        );
    }
}

proptest::proptest! {
    #![proptest_config(proptest::test_runner::Config::with_cases(4))]

    /// Any permutation of windows produces identical transcripts in original
    /// caller order, and every length-sorted chunk fits within `t_q * quantum`.
    #[test]
    fn length_sorted_batching_permutation_invariance(
        perm in proptest::strategy::Strategy::prop_shuffle(proptest::strategy::Just(vec![0usize, 1, 2, 3])),
    ) {
        let model = ctc_decoding_model();
        let cfg = model.config.clone();
        let quantum = cfg.time_quantum();
        let base_windows = [window(0, RATE / 4), window(1, RATE), window(2, RATE / 2), window(3, RATE * 3 / 4)];
        let mut transcriber = transcriber(model, RATE, false);
        let max_batch = transcriber.max_batch();
        let (baseline, _) = transcriber.transcribe_windows(&as_slices(&base_windows), RunOptions::default()).expect("baseline");

        let permuted: Vec<Vec<f32>> = perm.iter().map(|&i| base_windows[i].clone()).collect();
        let permuted_slices: Vec<&[f32]> = permuted.iter().map(Vec::as_slice).collect();
        let lens: Vec<usize> = permuted.iter().map(|w| transcriber.model().mel_spectrogram().num_frames(w.len())).collect();
        let mut order: Vec<usize> = (0..permuted.len()).collect();
        order.sort_by(|&a, &b| lens[b].cmp(&lens[a]).then_with(|| a.cmp(&b)));
        for chunk in order.chunks(max_batch) {
            let batch_max_mel = chunk.iter().map(|&idx| lens[idx]).max().unwrap_or(0);
            let t_q = cfg.mel_frames_to_quanta(batch_max_mel);
            proptest::prop_assert!(batch_max_mel <= t_q * quantum);
        }

        let (got, _) = transcriber.transcribe_windows(&permuted_slices, RunOptions::default()).expect("permuted");
        proptest::prop_assert_eq!(got.len(), permuted.len());
        for (slot, &orig_idx) in perm.iter().enumerate() {
            proptest::prop_assert_eq!(tracks(&got[slot]), tracks(&baseline[orig_idx]));
        }
    }
}
