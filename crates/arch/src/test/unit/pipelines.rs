use std::convert::Infallible;
use std::num::{NonZeroU32, NonZeroUsize};

use proptest::prelude::*;
use test_case::test_case;

use crate::pipelines::audio::{
    Alternative, Asr, Audio, ChunkResult, Core, Decode, FixedLengthSplitter, RunOptions, RunProfile, Segment, Splitter,
    TimeBase, Transcribed, Transcriber, Transcript, Transcription, Transcripts, Vad, VadSplitter, Window,
    WindowAdvance, Word, words_to_text,
};
use crate::vad::{AudioChunk, ChunkerOpts};

fn nz(n: usize) -> NonZeroUsize {
    NonZeroUsize::new(n).expect("test constant must be non-zero")
}

fn word(text: &str, start: f32, end: f32) -> Word {
    Word { text: text.to_string(), start, end }
}

fn segment(text: &str, start: f32, end: f32) -> Segment {
    Segment { text: text.to_string(), start, end }
}

/// A transcript on base `T` with exactly these parts. `Transcript`'s `base`
/// field is private to `pipelines::audio`, so test expectations use the
/// crate-internal constructor on each explicit base.
fn on_base<T: TimeBase>(text: impl Into<String>, words: Vec<Word>, segments: Vec<Segment>) -> Transcript<T> {
    Transcript::from_parts(text.into(), words, segments)
}

/// One head's decode saying `text` with these words, no segments, and nothing
/// else to report of itself.
fn decode(text: &str, words: Vec<Word>) -> Decode {
    Decode::new(Transcripts::primary_only(Transcript::new(text, words, Vec::new())))
}

/// A further head of a decode: `text` and these words, no segments.
fn alternative(name: &str, text: &str, words: Vec<Word>) -> Alternative<Window> {
    Alternative::new(name, Transcript::new(text, words, Vec::new()))
}

// ─── Mocks ───────────────────────────────────────────────────────────────────

/// VAD that ignores the audio and returns a fixed probability vector.
struct MockVad {
    probs: Vec<f32>,
    samples_per_prob: usize,
}

impl Vad for MockVad {
    type Error = Infallible;
    fn samples_per_prob(&self) -> usize {
        self.samples_per_prob
    }
    fn probs(&mut self, _waveform: &[f32]) -> Result<Vec<f32>, Infallible> {
        Ok(self.probs.clone())
    }
}

/// Transcriber that returns a preset decode per window (1 sample = 1 s).
struct PresetTranscriber {
    out: Vec<Decode>,
}

impl Transcriber for PresetTranscriber {
    type Error = Infallible;
    fn sample_rate(&self) -> NonZeroU32 {
        NonZeroU32::new(1).unwrap()
    }
    fn transcribe_windows(
        &mut self,
        windows: &[&[f32]],
        _opts: RunOptions,
    ) -> Result<(Vec<Decode>, Option<RunProfile>), Infallible> {
        assert_eq!(windows.len(), self.out.len(), "preset length must match window count");
        Ok((self.out.clone(), None))
    }
}

fn fast_chunker_opts() -> ChunkerOpts {
    ChunkerOpts {
        sample_rate: 1,
        samples_per_prob: 1,
        threshold: 0.5,
        min_duration: 1.0,
        max_duration: 10.0,
        target_duration: None,
        strict_limit_duration: 15.0,
        min_speech_probs: 1,
        min_silence_probs: 1,
        merge_gap_probs: 0,
        trough_search_probs: None,
        trough_threshold: None,
        pad_samples: 0,
        preroll_samples: 0,
        align_to: 1,
        max_total_samples: None,
    }
}

// ─── Transcript: to_core / onto / joined (pure host machinery) ───────────────

#[test]
fn crop_keeps_midpoints_inside_core_and_rebases() {
    // core starts 2s into the window, spans 5s (window time [2, 7)).
    let words = vec![word("a", 0.5, 1.5), word("b", 3.5, 4.5), word("c", 7.5, 8.5)];
    let core = Transcript::new("", words, Vec::new()).to_core(2.0, 5.0);
    assert_eq!(core.words(), vec![word("b", 1.5, 2.5)]);
}

#[test]
fn to_core_keeps_a_midpoint_on_its_start_and_drops_one_on_its_end() {
    // The core is half-open: a midpoint exactly at 0 is inside, one exactly at
    // the duration is not — so a word duplicated in two adjacent windows is
    // kept by at most one of them. Core [2, 10) in window time.
    let words = vec![word("on-start", 1.0, 3.0), word("on-end", 9.0, 11.0)];
    let core = Transcript::new("", words, Vec::new()).to_core(2.0, 8.0);
    assert_eq!(core.words(), vec![word("on-start", 0.0, 1.0)]);
}

#[test]
fn to_core_clamps_a_survivor_straddling_a_core_edge() {
    // Core [2, 10) in window time. A word beginning in the pre-roll and one
    // ending in the pad both have their midpoint inside and are cut to fit;
    // one with its midpoint past the end is dropped.
    let words = vec![word("early", 0.0, 5.0), word("late", 7.5, 11.5), word("past", 10.0, 12.0)];
    let core = Transcript::new("", words, Vec::new()).to_core(2.0, 8.0);
    assert_eq!(core.words(), vec![word("early", 0.0, 3.0), word("late", 5.5, 8.0)]);
}

#[test]
fn to_core_crops_segments_by_their_midpoint_and_rebases_them_too() {
    // Segments follow the words' rule: kept on their midpoint, re-based, and a
    // survivor straddling an edge is clamped into the core.
    let segments = vec![segment("s0", 0.0, 4.0), segment("s1", 4.0, 8.0), segment("s2", 12.0, 20.0)];
    // Core [2, 10) in window time: midpoints 2, 6 and 16.
    let core = Transcript::new("", Vec::new(), segments).to_core(2.0, 8.0);
    assert_eq!(core.segments(), vec![segment("s0", 0.0, 2.0), segment("s1", 2.0, 6.0)]);
    assert!(core.words().is_empty());
}

#[test]
fn words_to_text_concatenates_fragments_and_drops_blanks() {
    let words =
        vec![word("  hello", 0.0, 0.1), word("", 0.1, 0.1), word(" \t", 0.1, 0.1), word("  world!  ", 0.2, 0.3)];
    assert_eq!(words_to_text(&words), "hello  world!");
    assert_eq!(words_to_text(&[]), "");
}

#[test]
fn cropped_fragments_reconstruct_without_spacing_heuristics() {
    let words = vec![word(" prefix", 0.0, 1.0), word(" 23", 2.0, 3.0), word("-м", 3.0, 4.0), word(" доме", 4.0, 5.0)];
    let core = Transcript::new("prefix 23-м доме", words, Vec::new()).to_core(1.5, 4.0);
    assert_eq!(core.text(), "23-м доме");
}

#[test]
fn to_core_takes_its_text_from_the_surviving_words() {
    // With a survivor the cropped words own the text — not the window's own
    // text, which still spells what the pad decoded.
    let words = vec![word(" pad", 0.0, 1.0), word(" core", 3.0, 4.0)];
    let core = Transcript::new("pad core", words, Vec::new()).to_core(2.0, 5.0);
    assert_eq!(core, on_base::<Core>("core", vec![word(" core", 1.0, 2.0)], Vec::new()));
}

#[test]
fn to_core_falls_back_to_the_whole_text_trimmed_when_no_word_survived() {
    // A model giving whole-window text only: there is nothing to crop, so the
    // core's text is the window's, trimmed.
    let text_only = Transcript::new("  hello there  ", Vec::new(), Vec::new()).to_core(2.0, 5.0);
    assert_eq!(text_only, on_base::<Core>("hello there", Vec::new(), Vec::new()));

    // Timed words existed, so their complete removal means empty core text.
    let all_outside = Transcript::new(" hi ", vec![word("hi", 0.0, 1.0)], Vec::new()).to_core(2.0, 5.0);
    assert_eq!(all_outside, on_base::<Core>("", Vec::new(), Vec::new()));
}

#[test]
fn to_core_reconstructs_partial_segment_only_text() {
    let segments = vec![
        segment(" before ", 0.0, 1.0),
        segment(" one ", 3.0, 4.0),
        segment("two", 5.0, 6.0),
        segment(" after ", 8.0, 9.0),
    ];
    let core = Transcript::new("whole window", Vec::new(), segments).to_core(2.0, 5.0);
    assert_eq!(core.text(), "one two");
    assert_eq!(core.segments(), vec![segment(" one ", 1.0, 2.0), segment("two", 3.0, 4.0)]);

    let empty = Transcript::new("whole window", Vec::new(), vec![segment("before", 0.0, 1.0)]).to_core(2.0, 4.0);
    assert_eq!(empty.text(), "");
}

#[test]
fn onto_shifts_every_span_onto_the_audio_timeline() {
    // Core time 1.5–3.25 for a chunk starting at 10 s is 11.5–13.25 on the
    // audio. The text doesn't move.
    let words = vec![word(" a", 1.5, 2.0), word(" b", 2.0, 3.25)];
    let core = Transcript::new("a b", words, vec![segment("a b", 1.5, 3.25)]).to_core(0.0, 10.0);
    let audio = core.clone().onto(10.0);
    let expected = on_base::<Audio>(
        "a b",
        vec![word(" a", 11.5, 12.0), word(" b", 12.0, 13.25)],
        vec![segment("a b", 11.5, 13.25)],
    );
    assert_eq!(audio, expected);
    assert_eq!(audio.text(), core.text());
}

#[test]
fn joined_drops_empty_texts_and_concatenates_words_and_segments() {
    let head = Transcript::new("one", vec![word(" one", 0.0, 1.0)], vec![segment("one", 0.0, 1.0)]);
    let tail = Transcript::new("two", vec![word(" two", 1.0, 2.0)], vec![segment("two", 1.0, 2.0)]);
    let both = Transcript::new(
        "one two",
        vec![word(" one", 0.0, 1.0), word(" two", 1.0, 2.0)],
        vec![segment("one", 0.0, 1.0), segment("two", 1.0, 2.0)],
    );
    assert_eq!(head.clone().joined(tail.clone()), both);

    // An empty side adds nothing: no stray space, no empty span.
    assert_eq!(head.clone().joined(Transcript::default()), head);
    assert_eq!(Transcript::default().joined(tail.clone()), tail);
    assert_eq!(Transcript::<Window>::default().joined(Transcript::default()), Transcript::default());

    // Empties scattered through a chain leave the rest joined by single spaces.
    let chain = Transcript::default()
        .joined(Transcript::default())
        .joined(head)
        .joined(Transcript::default())
        .joined(Transcript::default())
        .joined(tail);
    assert_eq!(chain, both);
}

#[test]
fn joined_works_on_every_time_base() {
    // Core- and audio-relative transcripts join the same way: the fold in
    // `Transcription::from_chunks` relies on it.
    let (a, b) = (
        Transcript::new("a", vec![word(" a", 1.0, 2.0)], Vec::new()).to_core(0.0, 5.0),
        Transcript::new("b", vec![word(" b", 2.0, 3.0)], Vec::new()).to_core(0.0, 5.0),
    );
    assert_eq!(
        a.clone().joined(b.clone()),
        on_base::<Core>("a b", vec![word(" a", 1.0, 2.0), word(" b", 2.0, 3.0)], Vec::new())
    );
    assert_eq!(
        a.onto(10.0).joined(b.onto(10.0)),
        on_base::<Audio>("a b", vec![word(" a", 11.0, 12.0), word(" b", 12.0, 13.0)], Vec::new())
    );
}

// ─── Transcripts ─────────────────────────────────────────────────────────────

#[test]
fn transcripts_to_core_crops_the_primary_and_each_alternative_alike() {
    // Core [5, 15) in window time.
    let transcripts = Transcripts::new(
        Transcript::new(
            "pre a1 post",
            vec![word("pre", 1.0, 3.0), word(" a1", 6.0, 8.0)],
            vec![segment("a1", 6.0, 8.0)],
        ),
        vec![
            alternative("raw", "", vec![word("x1", 4.0, 6.0), word("post", 15.0, 17.0)]),
            alternative("e2e", " whole text ", Vec::new()),
        ],
    );
    let core = transcripts.to_core(5.0, 10.0);
    assert_eq!(core.primary(), &on_base::<Core>("a1", vec![word(" a1", 1.0, 3.0)], vec![segment("a1", 1.0, 3.0)]));
    assert_eq!(
        core.alternatives(),
        vec![
            Alternative::from_parts("raw".to_string(), on_base::<Core>("x1", vec![word("x1", 0.0, 1.0)], Vec::new()),),
            Alternative::from_parts("e2e".to_string(), on_base::<Core>("whole text", Vec::new(), Vec::new())),
        ]
    );

    // Names survive the crop and are looked up by name.
    assert_eq!(core.alternative("raw"), core.alternatives().first().map(|a| a.transcript()));
    assert_eq!(core.alternative("e2e").map(|t| t.text()), Some("whole text"));
    assert_eq!(core.alternative("no such head"), None);
}

#[test]
fn transcripts_new_deduplicates_by_name_preserving_first_seen_order() {
    let transcripts = Transcripts::new(
        Transcript::new("p", Vec::new(), Vec::new()),
        vec![
            alternative("raw", "first-raw", Vec::new()),
            alternative("e2e", "first-e2e", Vec::new()),
            alternative("raw", "replaced-raw", Vec::new()),
        ],
    )
    .with_alternative("e2e", Transcript::new("replaced-e2e", Vec::new(), Vec::new()));

    let names: Vec<&str> = transcripts.alternatives().iter().map(|a| a.name()).collect();
    assert_eq!(names, ["raw", "e2e"]);
    assert_eq!(transcripts.alternative("raw").map(|t| t.text()), Some("replaced-raw"));
    assert_eq!(transcripts.alternative("e2e").map(|t| t.text()), Some("replaced-e2e"));
}

#[test]
fn primary_only_carries_no_alternatives() {
    let transcripts = Transcripts::primary_only(Transcript::new("hi", vec![word("hi", 0.0, 1.0)], Vec::new()));
    assert_eq!(transcripts.primary().text(), "hi");
    assert!(transcripts.alternatives().is_empty());
    assert_eq!(transcripts.alternative("raw"), None);
}

// ─── Transcriber::transcribe_chunks, striding (geometry + crop + stitch) ─────

#[test]
fn transcribe_chunks_slices_decode_windows_crops_and_stitches() {
    let waveform = vec![0.0_f32; 50];
    // Chunk A is samples 10–20, decoded from 5: its core sits 5 s into the
    // window. Chunk B is 30–40, decoded from 28: its core sits 2 s in.
    let chunks = vec![AudioChunk::with_decode(10, 20, 5, 25), AudioChunk::with_decode(30, 40, 28, 42)];
    // Window A: only "a1" (mid 7, in core [5,15)) survives; "pre"/"post" are pad.
    // Window B: "b1" (mid 4, in core [2,12)) survives.
    let mut asr = PresetTranscriber {
        out: vec![
            decode("", vec![word("pre", 1.0, 3.0), word("a1", 6.0, 8.0), word("post", 16.0, 18.0)]),
            decode("", vec![word("b1", 3.0, 5.0)]),
        ],
    };
    let out = asr.transcribe_chunks(&waveform, &chunks, RunOptions::default()).unwrap();
    assert_eq!(out.text(), "a1 b1");
    // Chunk-relative 1–3 placed at each chunk's start.
    assert_eq!(out.words(), vec![word("a1", 11.0, 13.0), word("b1", 31.0, 33.0)]);
    assert_eq!(
        out.chunks(),
        vec![
            ChunkResult::from_parts(
                10.0,
                20.0,
                Transcripts::primary_only(on_base::<Core>("a1", vec![word("a1", 1.0, 3.0)], Vec::new())),
                None,
            ),
            ChunkResult::from_parts(
                30.0,
                40.0,
                Transcripts::primary_only(on_base::<Core>("b1", vec![word("b1", 1.0, 3.0)], Vec::new())),
                None,
            ),
        ]
    );
    // A single-head model: no alternatives at any level.
    assert!(out.alternatives().is_empty());
    assert!(out.chunks().iter().all(|c| c.alternatives().is_empty()));
    assert!(out.profile().is_none());
}

#[test]
fn transcribe_chunks_preserves_each_decode_language() {
    let out = two_head_transcription();
    assert_eq!(out.chunks()[0].language(), Some("ru"));
    assert_eq!(out.chunks()[1].language(), None);
    assert_eq!(out.languages().collect::<Vec<_>>(), [Some("ru"), None]);
}

#[test]
fn transcribe_chunks_empty_returns_default() {
    // Silence-only audio yields no chunks → empty Transcription, and
    // transcribe_windows is never called (no zero-window batch-math underflow).
    let mut t = OptsRecorder::default();
    let out = t.transcribe_chunks(&[0.0_f32; 10], &[], RunOptions::default()).unwrap();
    assert_eq!(out.text(), "");
    assert!(out.words().is_empty());
    assert!(out.alternatives().is_empty());
    assert!(out.chunks().is_empty());
    assert!(out.profile().is_none());
    assert!(t.seen.is_empty(), "no chunk, no decode call");

    let profiled =
        t.transcribe_chunks(&[0.0_f32; 10], &[], RunOptions { profile: true, ..Default::default() }).unwrap();
    assert!(profiled.profile().is_some(), "opts.profile == true yields Some(RunProfile) even with empty chunks");
    assert!(t.seen.is_empty(), "no chunk, no decode call");
}

#[test]
fn transcribe_chunks_surfaces_whatever_words_the_model_produced() {
    // `RunOptions` reaches the model (see `window_calls_carry_the_run_options`)
    // and gates no surfacing: under the default `words: false` the pipeline
    // keeps the words a model went ahead and produced.
    let waveform = vec![0.0_f32; 20];
    let chunks = vec![AudioChunk::new(0, 10)];
    let mut asr = PresetTranscriber { out: vec![decode("", vec![word("hi", 1.0, 2.0)])] };
    let out = asr.transcribe_chunks(&waveform, &chunks, ().into()).unwrap();
    assert_eq!(out.text(), "hi");
    assert_eq!(out.words(), vec![word("hi", 1.0, 2.0)]);
    assert_eq!(out.chunks()[0].words(), vec![word("hi", 1.0, 2.0)]);
}

#[test]
fn a_transcriber_without_words_still_stitches_its_text() {
    // Whole-window text and no words — a model that only gives text, or one
    // that skipped the work behind `RunOptions::words`: each chunk's text is
    // its window's, trimmed, and the timeline stays empty even when asked for.
    let waveform = vec![0.0_f32; 30];
    let chunks = vec![AudioChunk::new(0, 10), AudioChunk::new(10, 20), AudioChunk::new(20, 30)];
    let mut asr = PresetTranscriber {
        out: vec![decode(" one ", Vec::new()), decode("  ", Vec::new()), decode("three", Vec::new())],
    };
    let out = asr
        .transcribe_chunks(&waveform, &chunks, RunOptions { words: true, segments: true, ..Default::default() })
        .unwrap();
    // The whitespace-only middle text is empty once trimmed, and dropped.
    assert_eq!(out.text(), "one three");
    assert!(out.words().is_empty());
    assert!(out.segments().is_empty());
    assert_eq!(
        out.chunks().iter().map(|c| c.text()).collect::<Vec<_>>(),
        vec!["one", "", "three"],
        "a chunk with nothing to say stays in the list, empty"
    );
    assert!(out.chunks().iter().all(|c| c.words().is_empty() && c.segments().is_empty()));
}

// ─── Two heads end to end (striding) ─────────────────────────────────────────

/// A dual-head model's decodes over two chunks (1 sample = 1 s): chunk 0 is
/// samples 10–20 decoded from 5 (core [5, 15) in window time), chunk 1 is 30–40
/// decoded from 28 (core [2, 12)).
///
/// | head        | chunk 0                 | chunk 1    |
/// |-------------|-------------------------|------------|
/// | primary     | words + a segment       | words      |
/// | `second`    | words + a segment       | absent     |
/// | `raw`       | words                   | words      |
/// | `text_only` | absent                  | text only  |
///
/// Each chunk lists its heads in a different order, so the result's order can
/// only be the order the chunks first named them in.
fn two_head_asr() -> PresetTranscriber {
    PresetTranscriber {
        out: vec![
            Decode {
                transcripts: Transcripts::new(
                    Transcript::new(
                        "pre a1 post",
                        vec![word("pre", 1.0, 3.0), word(" a1", 6.0, 8.0), word("post", 16.0, 18.0)],
                        vec![segment("a1", 6.0, 8.0)],
                    ),
                    vec![
                        Alternative::new(
                            "second",
                            Transcript::new("", vec![word(" sec-a", 5.5, 7.5)], vec![segment("sec-a", 5.5, 7.5)]),
                        ),
                        alternative("raw", "", vec![word("alt-a", 4.0, 6.0), word("alt-out", 15.0, 17.0)]),
                    ],
                ),
                language: Some("ru".to_string()),
                consumed_sec: None,
            },
            Decode {
                transcripts: Transcripts::new(
                    Transcript::new("b1", vec![word("b1", 3.0, 5.0)], Vec::new()),
                    vec![
                        alternative("text_only", "  tail text  ", Vec::new()),
                        alternative("raw", "", vec![word("alt-b", 2.0, 4.0)]),
                    ],
                ),
                language: None,
                consumed_sec: None,
            },
        ],
    }
}

fn two_head_chunks() -> Vec<AudioChunk> {
    vec![AudioChunk::with_decode(10, 20, 5, 25), AudioChunk::with_decode(30, 40, 28, 42)]
}

/// The two-head model over its two chunks: what the four tests below read.
fn two_head_transcription() -> Transcription {
    two_head_asr().transcribe_chunks(&[0.0_f32; 50], &two_head_chunks(), RunOptions::default()).unwrap()
}

#[test]
fn transcribe_chunks_carries_cropped_alternatives_on_core_time() {
    let out = two_head_transcription();
    let [first, second] = [&out.chunks()[0], &out.chunks()[1]];

    // Chunk 0's core is [5, 15) in window time.
    assert_eq!(first.text(), "a1");
    assert_eq!(first.segments(), vec![segment("a1", 1.0, 3.0)]);
    // A straddling survivor is clamped to the core's start, like the primary's.
    assert_eq!(first.alternative("raw").unwrap().words(), vec![word("alt-a", 0.0, 1.0)]);
    assert_eq!(first.alternative("second").unwrap().segments(), vec![segment("sec-a", 0.5, 2.5)]);
    // Each chunk keeps the order its own decode listed its heads in.
    assert_eq!(names(first), ["second", "raw"]);
    assert_eq!(names(second), ["text_only", "raw"]);
    assert_eq!(first.alternative("text_only"), None, "a head this chunk's decode didn't name");

    // Chunk 1's core is [2, 12) in window time.
    assert_eq!(second.text(), "b1");
    assert_eq!(second.alternative("raw").unwrap().words(), vec![word("alt-b", 0.0, 2.0)]);
    // No words to crop: the whole text, trimmed.
    assert_eq!(second.alternative("text_only").unwrap(), &on_base::<Core>("tail text", Vec::new(), Vec::new()));
}

/// The heads a level's alternatives are named, in order.
fn names<Base: TimeBase, T: Transcribed<Base>>(of: &T) -> Vec<&str> {
    of.alternatives().iter().map(|a| a.name()).collect()
}

#[test]
fn transcription_stitches_each_alternative_onto_the_audio_timeline() {
    let out = two_head_transcription();

    // Core-relative + the chunk's start, for the primary and every head alike.
    assert_eq!(out.text(), "a1 b1");
    assert_eq!(out.words(), vec![word(" a1", 11.0, 13.0), word("b1", 31.0, 33.0)]);
    assert_eq!(out.segments(), vec![segment("a1", 11.0, 13.0)]);
    let raw = out.alternative("raw").unwrap();
    assert_eq!(raw.text(), "alt-a alt-b");
    assert_eq!(raw.words(), vec![word("alt-a", 10.0, 11.0), word("alt-b", 30.0, 32.0)]);
    assert!(raw.segments().is_empty());
    let second = out.alternative("second").unwrap();
    assert_eq!(second.words(), vec![word(" sec-a", 10.5, 12.5)]);
    assert_eq!(second.segments(), vec![segment("sec-a", 10.5, 12.5)]);

    // The whole surface, in one shape: every head any chunk named, once.
    assert_eq!(names(&out), ["second", "raw", "text_only"]);
    assert_eq!(out.alternative("text_only").unwrap(), &on_base::<Audio>("tail text", Vec::new(), Vec::new()));
    assert_eq!(out.alternative("no such head"), None);
    assert_eq!(out.chunks().len(), 2);
    assert!(out.profile().is_none());
}

#[test]
fn alternatives_keep_the_order_the_chunks_first_named_them() {
    // Chunk 0 named `second` then `raw`; chunk 1 named `text_only` then `raw`.
    // First appearance wins — not the last chunk's order (`text_only`, `raw`),
    // and not an alphabetical one.
    let out = two_head_transcription();
    assert_eq!(names(&out), ["second", "raw", "text_only"]);
    assert_eq!(names(&out.chunks()[1]), ["text_only", "raw"], "the chunk's own list is untouched");
}

#[test]
fn a_chunk_lacking_an_alternative_adds_nothing_to_it() {
    let out = two_head_transcription();

    // `second` is chunk 0's alone and `text_only` chunk 1's: neither picked up
    // text, words or segments from the chunk that didn't name it.
    assert_eq!(
        out.alternative("second"),
        Some(&on_base::<Audio>("sec-a", vec![word(" sec-a", 10.5, 12.5)], vec![segment("sec-a", 10.5, 12.5)]))
    );
    assert_eq!(out.alternative("text_only"), Some(&on_base::<Audio>("tail text", Vec::new(), Vec::new())));

    // Stitched alone, a chunk that never named a head yields no such head.
    let [first, second] = [out.chunks()[0].clone(), out.chunks()[1].clone()];
    assert!(Transcription::from_chunks(vec![second], None).alternative("second").is_none());
    assert!(Transcription::from_chunks(vec![first], None).alternative("text_only").is_none());
    assert_eq!(Transcription::from_chunks(Vec::new(), None).text(), "");
    assert!(Transcription::from_chunks(Vec::new(), None).alternatives().is_empty());
}

// ─── Splitters ────────────────────────────────────────────────────────────────

/// The VAD's probabilities become chunks; the splitter's bound is the
/// chunker's strict one, and its profile stage is `vad`.
#[test]
fn vad_splitter_runs_probs_then_chunks() {
    let mut splitter =
        VadSplitter::from_opts(MockVad { probs: vec![1.0; 4], samples_per_prob: 1 }, fast_chunker_opts()).unwrap();
    let chunks = splitter.split(&[0.0_f32; 4]).unwrap();
    assert_eq!(chunks, vec![AudioChunk::new(0, 4)]);
    // strict_chunk_sample_bound((15+2)*1 + 0 + 2*1) = 19 from fast_chunker_opts.
    assert_eq!(splitter.max_chunk_samples(), 19);
    assert_eq!(splitter.profile_label(), "vad");
}

/// A `FixedLengthSplitter` of `window` samples floored to `align` over a
/// waveform of `waveform` samples: its chunks, and `max_chunk_samples`, the
/// larger of the window and the align. With an align past the window a span
/// floors to 0 and widens to the align, so the overshoot chunk is terminal and
/// ends past the waveform — `transcribe_chunks` clamps the slice.
#[test_case(10, 4, 26, &[AudioChunk::new(0, 8), AudioChunk::new(8, 16), AudioChunk::new(16, 26)], 10; "aligned, with an unaligned tail")]
#[test_case(10, 1, 0, &[], 10; "an empty waveform")]
#[test_case(2, 16, 20, &[AudioChunk::new(0, 16), AudioChunk::new(16, 32)], 16; "an align past the window")]
fn fixed_length_splitter_strides(
    window: usize,
    align: usize,
    waveform: usize,
    expected: &[AudioChunk],
    max_chunk: usize,
) {
    let mut splitter = FixedLengthSplitter::new(nz(window), nz(align));
    assert_eq!(splitter.split(&vec![0.0_f32; waveform]).unwrap(), expected);
    assert_eq!(splitter.max_chunk_samples(), max_chunk);
}

// ─── Asr composer end-to-end ──────────────────────────────────────────────────

#[test]
fn asr_composes_split_and_transcribe() {
    // 3 fixed windows → 3 preset decodes → stitched.
    let splitter = FixedLengthSplitter::new(nz(10), nz(1));
    let transcriber = PresetTranscriber {
        out: vec![
            decode("", vec![word("one", 1.0, 2.0)]),
            decode("", vec![word("two", 1.0, 2.0)]),
            decode("", vec![word("three", 1.0, 2.0)]),
        ],
    };
    let mut asr = Asr::new(splitter, transcriber);
    let out = asr.transcribe(&[0.0_f32; 25], ()).unwrap();
    assert_eq!(out.text(), "one two three");
    assert_eq!(out.words(), vec![word("one", 1.0, 2.0), word("two", 11.0, 12.0), word("three", 21.0, 22.0)]);
}

// ─── Window profiles ─────────────────────────────────────────────────────────

/// Batch transcriber: one decode per window saying its length, plus a 1 ms
/// `decode` stage per window when asked.
struct ProfilingTranscriber;

impl Transcriber for ProfilingTranscriber {
    type Error = Infallible;
    fn sample_rate(&self) -> NonZeroU32 {
        NonZeroU32::new(1).unwrap()
    }
    fn transcribe_windows(
        &mut self,
        windows: &[&[f32]],
        opts: RunOptions,
    ) -> Result<(Vec<Decode>, Option<RunProfile>), Infallible> {
        let prof = opts.profile.then(|| {
            let mut p = RunProfile::default();
            p.push(svod_runtime::StageProfile::host("decode", std::time::Duration::from_millis(windows.len() as u64)));
            p
        });
        Ok((windows.iter().map(|window| decode(&window.len().to_string(), Vec::new())).collect(), prof))
    }
}

#[test]
fn transcribe_windows_reports_the_batch_profile() {
    // Two windows contribute 2 ms to the batch's decode stage.
    let waveform = vec![0.0_f32; 20];
    let chunks = vec![AudioChunk::new(0, 10), AudioChunk::new(10, 20)];
    let out = ProfilingTranscriber
        .transcribe_chunks(&waveform, &chunks, RunOptions { profile: true, ..Default::default() })
        .unwrap();
    let profile = out.profile().expect("profile collected");
    assert_eq!(profile.stages.len(), 1, "stages merged by name");
    assert_eq!(profile.stage("decode").unwrap().wall, std::time::Duration::from_millis(2));
}

#[test]
fn transcribe_windows_keeps_each_window_s_decode_in_order() {
    // One decode per window, each its own, in the order the windows were given.
    let windows: Vec<Vec<f32>> = (1..=3).map(|len| vec![0.0_f32; len * 10]).collect();
    let refs: Vec<&[f32]> = windows.iter().map(|w| w.as_slice()).collect();
    let (decodes, profile) = ProfilingTranscriber.transcribe_windows(&refs, RunOptions::default()).unwrap();
    assert_eq!(decodes.iter().map(|d| d.text()).collect::<Vec<_>>(), ["10", "20", "30"]);
    assert!(profile.is_none(), "unprofiled calls collect nothing to merge");
}

#[test]
fn transcribe_window_default_hands_back_the_lone_decode_whole() {
    // A batch-only model gets the single-window method for free: the default
    // runs its one window through `transcribe_windows` and pops that decode,
    // with everything it says of itself.
    struct BatchOnly;
    impl Transcriber for BatchOnly {
        type Error = Infallible;
        fn sample_rate(&self) -> NonZeroU32 {
            NonZeroU32::new(1).unwrap()
        }
        fn transcribe_windows(
            &mut self,
            windows: &[&[f32]],
            _opts: RunOptions,
        ) -> Result<(Vec<Decode>, Option<RunProfile>), Infallible> {
            Ok((
                windows
                    .iter()
                    .map(|w| Decode {
                        transcripts: Transcripts::new(
                            Transcript::new(format!("{} samples", w.len()), Vec::new(), Vec::new()),
                            vec![alternative("raw", "other", Vec::new())],
                        ),
                        language: Some("ru".to_string()),
                        consumed_sec: Some(w.len() as f32),
                    })
                    .collect(),
                None,
            ))
        }
    }
    let (decode, profile) = BatchOnly.transcribe_window(&[0.0_f32; 7], RunOptions::default()).unwrap();
    assert_eq!(decode.text(), "7 samples");
    assert_eq!(decode.language.as_deref(), Some("ru"));
    assert_eq!(decode.consumed_sec, Some(7.0));
    assert_eq!(decode.alternative("raw").map(|t| t.text()), Some("other"));
    assert!(profile.is_none());
}

#[test]
fn a_bad_decode_count_is_an_error_not_a_default_or_truncation() {
    struct WrongCount(usize);
    impl Transcriber for WrongCount {
        type Error = Infallible;

        fn sample_rate(&self) -> NonZeroU32 {
            NonZeroU32::new(1).unwrap()
        }

        fn transcribe_windows(
            &mut self,
            _windows: &[&[f32]],
            _opts: RunOptions,
        ) -> Result<(Vec<Decode>, Option<RunProfile>), Infallible> {
            Ok((vec![Decode::new(Transcripts::default()); self.0], None))
        }
    }

    let error = WrongCount(0).transcribe_window(&[0.0], ().into()).unwrap_err();
    assert!(matches!(error, crate::pipelines::audio::TranscriptionError::DecodeCountMismatch { .. }));

    let error = WrongCount(1)
        .transcribe_chunks(&[0.0; 20], &[AudioChunk::new(0, 10), AudioChunk::new(10, 20)], ().into())
        .unwrap_err();
    assert!(matches!(error, crate::pipelines::audio::TranscriptionError::DecodeCountMismatch { .. }));

    let error = WrongCount(2).transcribe_window(&[0.0], ().into()).unwrap_err();
    assert!(matches!(error, crate::pipelines::audio::TranscriptionError::DecodeCountMismatch { .. }));
}

#[test]
fn asr_profiles_per_call_without_rebuild() {
    // One built Asr serves both modes: a profiled call surfaces the splitter's
    // `vad` stage ahead of the transcriber's `decode`; an unprofiled call on the
    // same instance yields no profile (no rebuild to toggle).
    let splitter =
        VadSplitter::from_opts(MockVad { probs: vec![1.0; 4], samples_per_prob: 1 }, fast_chunker_opts()).unwrap();
    let mut asr = Asr::new(splitter, ProfilingTranscriber);

    let profiled = asr.transcribe(&[0.0_f32; 4], RunOptions { profile: true, ..Default::default() }).unwrap();
    let profile = profiled.profile().expect("profile");
    let stages: Vec<&str> = profile.stages.iter().map(|s| s.name.as_str()).collect();
    assert_eq!(stages, vec!["vad", "decode"], "VAD stage leads the merged profile");

    assert!(asr.transcribe(&[0.0_f32; 4], ()).unwrap().profile().is_none());
}

#[test]
fn asr_surfaces_split_stage_even_when_transcriber_does_not() {
    // Profiled run, but the transcriber emits no profile: the `vad` stage still
    // surfaces on its own.
    let splitter =
        VadSplitter::from_opts(MockVad { probs: vec![1.0; 4], samples_per_prob: 1 }, fast_chunker_opts()).unwrap();
    let transcriber = PresetTranscriber { out: vec![decode("", vec![word("a", 1.0, 2.0)])] };
    let mut asr = Asr::new(splitter, transcriber);
    let out = asr.transcribe(&[0.0_f32; 4], RunOptions { profile: true, ..Default::default() }).unwrap();
    let profile = out.profile().expect("vad-only profile surfaces");
    let stages: Vec<&str> = profile.stages.iter().map(|s| s.name.as_str()).collect();
    assert_eq!(stages, vec!["vad"]);
}

#[test]
fn assemble_sizes_transcriber_from_splitter_bound() {
    // Asr::assemble passes the splitter's max_chunk_samples into the eager
    // transcriber builder — no caller-threaded buffer size.
    let seen = std::cell::Cell::new(0usize);
    let splitter = FixedLengthSplitter::new(nz(10), nz(4)); // max_chunk = max(10, 4) = 10
    let _asr: Asr<_, PresetTranscriber> = Asr::assemble(splitter, |max_chunk| {
        seen.set(max_chunk);
        Ok::<_, Infallible>(PresetTranscriber { out: Vec::new() })
    })
    .unwrap();
    assert_eq!(seen.get(), 10);
}

// ─── Window advance (the seek walk) ───────────────────────────────────────────

/// Answers one preset decode per `transcribe_windows` call and records the
/// window lengths it was handed, so a test can drive and observe the seek
/// walk. A sample a second unless `at_rate` says otherwise.
struct WalkTranscriber {
    answers: std::collections::VecDeque<Decode>,
    advance: Option<WindowAdvance>,
    rate: u32,
    window_lens: Vec<usize>,
}

impl WalkTranscriber {
    fn new(advance: Option<WindowAdvance>, answers: Vec<Decode>) -> Self {
        Self { answers: answers.into(), advance, rate: 1, window_lens: Vec::new() }
    }

    /// Transcribing at `rate` samples a second.
    fn at_rate(mut self, rate: u32) -> Self {
        self.rate = rate;
        self
    }
}

/// One window's decoded text, reaching `covered` seconds into it — said by its
/// segments alone (`consumed_sec` unset).
fn reached(text: &str, covered: f32) -> Decode {
    Decode::new(Transcripts::primary_only(Transcript::new(text, Vec::new(), vec![segment(text, 0.0, covered)])))
}

/// A decode that consumed `consumed` seconds of its window while its segments
/// stop at `segment_end` — the two disagree on purpose.
fn consumed(text: &str, consumed: f32, segment_end: f32) -> Decode {
    Decode { consumed_sec: Some(consumed), ..reached(text, segment_end) }
}

impl Transcriber for WalkTranscriber {
    type Error = Infallible;
    fn sample_rate(&self) -> NonZeroU32 {
        NonZeroU32::new(self.rate).unwrap()
    }
    fn window_advance(&self) -> Option<WindowAdvance> {
        self.advance
    }
    fn transcribe_windows(
        &mut self,
        windows: &[&[f32]],
        _opts: RunOptions,
    ) -> Result<(Vec<Decode>, Option<RunProfile>), Infallible> {
        self.window_lens.extend(windows.iter().map(|w| w.len()));
        Ok((
            windows
                .iter()
                .map(|_| self.answers.pop_front().unwrap_or_else(|| Decode::new(Transcripts::default())))
                .collect(),
            None,
        ))
    }
}

#[test]
fn a_seek_window_keeps_only_what_lies_before_its_advance() {
    // The first window reaches 20 s but decodes past that: what lies beyond
    // belongs to the window that starts there. So each chunk keeps only its
    // share — the primary's and its alternative's alike — on core time.
    let waveform = vec![0.0_f32; 60];
    let chunks = vec![AudioChunk::new(0, 30), AudioChunk::new(30, 60)];
    let spans = vec![word(" a", 1.0, 2.0), word(" b", 21.0, 22.0)];
    let mut t = WalkTranscriber::new(
        Some(WindowAdvance::default()),
        vec![
            Decode {
                transcripts: Transcripts::new(
                    Transcript::new("a b", spans.clone(), vec![segment("a", 1.0, 2.0), segment("b", 21.0, 22.0)]),
                    vec![alternative("raw", "", spans.clone())],
                ),
                language: None,
                consumed_sec: Some(20.0),
            },
            Decode {
                transcripts: Transcripts::new(
                    Transcript::new("b", vec![word(" b", 1.0, 2.0)], vec![segment("b", 1.0, 2.0)]),
                    vec![alternative("raw", "", vec![word(" y", 1.0, 2.0)])],
                ),
                language: None,
                consumed_sec: Some(30.0),
            },
        ],
    );
    let out = t.transcribe_chunks(&waveform, &chunks, RunOptions::default()).unwrap();

    // Cores [0, 20), [20, 50), [50, 60): the second starts where the first
    // stopped and the third is the remainder the waveform allows.
    assert_eq!(t.window_lens, vec![30, 30, 10]);
    assert_eq!(
        out.chunks().iter().map(|c| (c.start_sec(), c.end_sec())).collect::<Vec<_>>(),
        vec![(0.0, 20.0), (20.0, 50.0), (50.0, 60.0)]
    );

    // The first chunk's text is spelled by the words before its advance only.
    assert_eq!(out.chunks().iter().map(|c| c.text()).collect::<Vec<_>>(), vec!["a", "b", ""]);
    assert_eq!(out.chunks()[0].words(), vec![word(" a", 1.0, 2.0)]);
    assert_eq!(out.chunks()[0].segments(), vec![segment("a", 1.0, 2.0)]);

    assert_eq!(out.text(), "a b");
    assert_eq!(out.words(), vec![word(" a", 1.0, 2.0), word(" b", 21.0, 22.0)]);
    assert_eq!(out.segments(), vec![segment("a", 1.0, 2.0), segment("b", 21.0, 22.0)]);
    let raw = out.alternative("raw").unwrap();
    assert_eq!(raw.text(), "a y");
    assert_eq!(raw.words(), vec![word(" a", 1.0, 2.0), word(" y", 21.0, 22.0)]);
}

#[test]
fn seek_walk_clamps_decode_end_to_region_across_silence_gap() {
    // Region 0..20 followed by a gap before 25..45. A partial advance to 15 in
    // the first region must decode 15..20 (len 5), never crossing the gap into
    // 15..35 (len 20).
    let waveform = vec![0.0_f32; 50];
    let chunks = vec![AudioChunk::new(0, 20), AudioChunk::new(25, 45)];
    let mut t = WalkTranscriber::new(
        Some(WindowAdvance::default()),
        vec![consumed("a", 15.0, 15.0), consumed("b", 5.0, 5.0), consumed("c", 20.0, 20.0)],
    );
    let out = t.transcribe_chunks(&waveform, &chunks, RunOptions { profile: true, ..Default::default() }).unwrap();
    assert_eq!(t.window_lens, vec![20, 5, 20]);
    assert_eq!(
        out.chunks().iter().map(|c| (c.start_sec(), c.end_sec())).collect::<Vec<_>>(),
        vec![(0.0, 15.0), (15.0, 20.0), (25.0, 45.0)]
    );
    assert!(out.profile().is_some(), "opts.profile == true yields Some(RunProfile) in seek-walk path");
}

/// One seek walk: `chunks` over a waveform of `samples` samples (a sample a
/// second), each window answered by the next of `decodes`, under `advance` —
/// or, under `None`, once at the splitter's boundaries. What it comes to: the
/// windows decoded, where each chunk's core starts, and the stitched text.
#[test_case(
    60,
    &[(0, 30), (30, 60)],
    Some(WindowAdvance::default()),
    vec![reached("a", 20.0), reached("b", 25.0), reached("c", 30.0)],
    vec![30, 30, 15],
    vec![0.0, 20.0, 45.0],
    "a b";
    "the next window starts where the last decode stopped"
)]
#[test_case(
    60,
    &[(0, 30), (30, 60)],
    Some(WindowAdvance::default()),
    vec![consumed("a", 20.0, 5.0), consumed("b", 25.0, 5.0), consumed("c", 30.0, 5.0)],
    vec![30, 30, 15],
    vec![0.0, 20.0, 45.0],
    "a b c";
    "a reported consumption outranks the last segment's end"
)]
#[test_case(
    60,
    &[(0, 30), (30, 60)],
    Some(WindowAdvance::default()),
    vec![decode("a", Vec::new()), decode("b", Vec::new())],
    vec![30, 30],
    vec![0.0, 30.0],
    "a b";
    "a decode that says nothing about its reach advances a whole stride"
)]
#[test_case(
    60,
    &[(0, 30), (30, 60)],
    Some(WindowAdvance::default()),
    vec![reached("a", 29.5), reached("b", 30.0)],
    vec![30, 30],
    vec![0.0, 30.0],
    "a b";
    "a window that covers itself to within the gap advances a whole stride"
)]
#[test_case(
    60,
    &[(0, 60)],
    Some(WindowAdvance::default()),
    vec![reached("a", 1.0), reached("b", 30.0)],
    vec![60, 30],
    vec![0.0, 30.0],
    "a b";
    "a decode that reaches almost nothing still advances half a window"
)]
#[test_case(
    100,
    &[(0, 20), (60, 80)],
    Some(WindowAdvance::default()),
    vec![reached("a", 20.0), reached("b", 20.0)],
    vec![20, 20],
    vec![0.0, 60.0],
    "a b";
    "a gap between chunks ends a region"
)]
#[test_case(
    60,
    &[(0, 30), (30, 60)],
    None,
    vec![reached("a", 10.0), reached("b", 10.0)],
    vec![30, 30],
    vec![0.0, 30.0],
    "a b";
    "without the opt in, chunks are decoded at the splitter's boundaries"
)]
fn the_seek_walk(
    samples: usize,
    chunks: &[(usize, usize)],
    advance: Option<WindowAdvance>,
    decodes: Vec<Decode>,
    window_lens: Vec<usize>,
    starts: Vec<f32>,
    text: &str,
) {
    let chunks: Vec<AudioChunk> = chunks.iter().map(|&(start, end)| AudioChunk::new(start, end)).collect();
    let mut t = WalkTranscriber::new(advance, decodes);
    let out = t.transcribe_chunks(&vec![0.0_f32; samples], &chunks, RunOptions::default()).unwrap();
    assert_eq!(out.chunks().iter().map(|c| c.start_sec()).collect::<Vec<_>>(), starts);
    assert_eq!(out.text(), text);
    assert_eq!(t.window_lens, window_lens);
}

/// The walk at a real sample rate, 16 kHz, over a four-second window: a
/// decode covering the window to within `min_gap_sec` — a second — advances
/// a whole window, and so does one covering nothing; between the floor, half
/// the window, and that, it advances by what the decode covered, in whole
/// samples — the fraction of one is dropped, not rounded. Each core ends
/// where the next window opens.
#[test_case(3.0, vec![64_000], vec![(0.0, 4.0)]; "a second short of the window: trailing silence")]
#[test_case(3.5, vec![64_000], vec![(0.0, 4.0)]; "half a second short")]
#[test_case(0.0, vec![64_000], vec![(0.0, 4.0)]; "nothing covered")]
#[test_case(-0.5, vec![64_000], vec![(0.0, 4.0)]; "a negative reach")]
#[test_case(2.5, vec![64_000, 24_000], vec![(0.0, 2.5), (2.5, 4.0)]; "two seconds and a half: a whole number of samples")]
#[test_case(2.0 + 3.0 / 1024.0, vec![64_000, 31_954], vec![(0.0, 2.002_875), (2.002_875, 4.0)]; "two seconds and 3/1024: 32 046.875 samples, truncated to 32 046")]
fn the_walk_advances_in_whole_samples_at_16_khz(covered_sec: f32, window_lens: Vec<usize>, spans: Vec<(f32, f32)>) {
    const RATE: usize = 16_000;
    let mut t = WalkTranscriber::new(Some(WindowAdvance::default()), vec![consumed("a", covered_sec, 0.0)])
        .at_rate(RATE as u32);
    let out =
        t.transcribe_chunks(&vec![0.0_f32; 4 * RATE], &[AudioChunk::new(0, 4 * RATE)], RunOptions::default()).unwrap();
    assert_eq!(t.window_lens, window_lens);
    assert_eq!(out.chunks().iter().map(|c| (c.start_sec(), c.end_sec())).collect::<Vec<_>>(), spans);
}

/// A chunk without samples is no window, on either path: never handed to the
/// model, absent from the results.
#[test]
fn a_chunk_without_samples_opens_no_window() {
    let chunks = vec![AudioChunk::new(0, 10), AudioChunk::new(10, 10), AudioChunk::new(20, 30)];
    let (a, b) = (decode("a", vec![word(" a", 0.0, 1.0)]), decode("b", vec![word(" b", 0.0, 1.0)]));

    let mut walk = WalkTranscriber::new(Some(WindowAdvance::default()), vec![a.clone(), b.clone()]);
    let out = walk.transcribe_chunks(&[0.0_f32; 30], &chunks, RunOptions::default()).unwrap();
    assert_eq!(walk.window_lens, vec![10, 10], "the empty chunk opens no window");
    assert_eq!(out.chunks().iter().map(|c| c.start_sec()).collect::<Vec<_>>(), vec![0.0, 20.0]);
    assert_eq!(out.text(), "a b");

    let mut striding = WalkTranscriber::new(None, vec![a, b]);
    let out = striding.transcribe_chunks(&[0.0_f32; 30], &chunks, RunOptions::default()).unwrap();
    assert_eq!(striding.window_lens, vec![10, 10], "the empty chunk's window is handed to the model");
    assert_eq!(
        out.chunks().iter().map(|c| (c.start_sec(), c.end_sec())).collect::<Vec<_>>(),
        vec![(0.0, 10.0), (20.0, 30.0)]
    );
    assert_eq!(out.text(), "a b");
}

/// Two chunks that overlap are two windows, each decoded whole — at the
/// splitter's boundaries and under the walk alike, since only chunks that
/// touch share a region — so what the overlap spells is in the result twice,
/// at its own time each.
#[test_case(None; "at the splitter's boundaries")]
#[test_case(Some(WindowAdvance::default()); "under the walk")]
fn overlapping_chunks_are_decoded_twice(advance: Option<WindowAdvance>) {
    let chunks = vec![AudioChunk::new(0, 10), AudioChunk::new(5, 15)];
    // The same second of audio, [6, 7), as each window sees it.
    let mut t = WalkTranscriber::new(
        advance,
        vec![decode("", vec![word(" w", 6.0, 7.0)]), decode("", vec![word(" w", 1.0, 2.0)])],
    );
    let out = t.transcribe_chunks(&[0.0_f32; 20], &chunks, RunOptions::default()).unwrap();
    assert_eq!(t.window_lens, vec![10, 10]);
    assert_eq!(
        out.chunks().iter().map(|c| (c.start_sec(), c.end_sec())).collect::<Vec<_>>(),
        vec![(0.0, 10.0), (5.0, 15.0)]
    );
    assert_eq!(out.words(), vec![word(" w", 6.0, 7.0), word(" w", 6.0, 7.0)]);
    assert_eq!(out.text(), "w w");
}

// ─── Per-call switches reach the model ────────────────────────────────────────

/// Records the [`RunOptions`] each window call received.
#[derive(Default)]
struct OptsRecorder {
    seen: Vec<RunOptions>,
}

impl Transcriber for OptsRecorder {
    type Error = Infallible;
    fn sample_rate(&self) -> NonZeroU32 {
        NonZeroU32::new(1).unwrap()
    }
    fn transcribe_windows(
        &mut self,
        windows: &[&[f32]],
        opts: RunOptions,
    ) -> Result<(Vec<Decode>, Option<RunProfile>), Infallible> {
        self.seen.push(opts);
        Ok((windows.iter().map(|_| Decode::new(Transcripts::default())).collect(), None))
    }
}

/// A model decides per call whether to do words-only work (Whisper's aligner),
/// so the pipeline hands it the caller's switches unchanged.
#[test]
fn window_calls_carry_the_run_options() {
    let waveform = vec![0.0_f32; 10];
    let mut asr = Asr::new(FixedLengthSplitter::new(nz(5), nz(1)), OptsRecorder::default());
    let opts = RunOptions { words: true, segments: false, profile: true };
    asr.transcribe(&waveform, opts).unwrap();
    let seen = &asr.transcriber_mut().seen;
    assert!(!seen.is_empty());
    assert!(seen.iter().all(|o| o.words && o.profile && !o.segments), "{seen:?}");
}

// ─── Properties: the crop and the stitch against their definitions ───────────

/// A time on a 0.25 s grid: every sum, difference and midpoint below is then
/// exact, so a midpoint meant for a core edge lands on it, not near it.
fn grid(q: i32) -> f32 {
    q as f32 * 0.25
}

fn arb_text() -> impl Strategy<Value = String> {
    prop::sample::select(vec![String::new(), " ".to_string(), "a".to_string(), " b c ".to_string(), "d".to_string()])
}

fn arb_word() -> impl Strategy<Value = Word> {
    (prop::sample::select(vec![" x", " y", " z"]), (-4i32)..=40, 0i32..=12)
        .prop_map(|(text, start, len)| word(text, grid(start), grid(start + len)))
}

fn arb_segment() -> impl Strategy<Value = Segment> {
    (prop::sample::select(vec!["s", " t"]), (-4i32)..=40, 0i32..=12)
        .prop_map(|(text, start, len)| segment(text, grid(start), grid(start + len)))
}

fn arb_window_transcript() -> impl Strategy<Value = Transcript<Window>> {
    (arb_text(), prop::collection::vec(arb_word(), 0..4), prop::collection::vec(arb_segment(), 0..3))
        .prop_map(|(text, words, segments)| Transcript::new(text, words, segments))
}

fn arb_core_transcript() -> impl Strategy<Value = Transcript<Core>> {
    (arb_text(), prop::collection::vec(arb_word(), 0..4), prop::collection::vec(arb_segment(), 0..3))
        .prop_map(|(text, words, segments)| on_base::<Core>(text, words, segments))
}

/// A chunk whose alternatives are a subset of the heads, each named at most
/// once — what a decode hands the pipeline.
fn arb_chunk() -> impl Strategy<Value = ChunkResult> {
    (
        0i32..=40,
        1i32..=20,
        arb_core_transcript(),
        prop::option::of(arb_core_transcript()),
        prop::option::of(arb_core_transcript()),
        prop::option::of(arb_core_transcript()),
    )
        .prop_map(|(start, len, primary, raw, e2e, other)| {
            let alternatives = [("raw", raw), ("e2e", e2e), ("other", other)]
                .into_iter()
                .filter_map(|(name, transcript)| {
                    transcript.map(|transcript| Alternative::from_parts(name.to_string(), transcript))
                })
                .collect();
            ChunkResult::from_parts(
                grid(start),
                grid(start + len),
                Transcripts::from_parts(primary, alternatives),
                None,
            )
        })
}

/// The stitch as defined, written out: texts joined by single spaces with the
/// empties dropped; spans concatenated, each part's placed `at` seconds in.
fn stitched(parts: &[(&Transcript<Core>, f32)]) -> Transcript<Audio> {
    let text = parts.iter().filter(|(p, _)| !p.text().is_empty()).map(|(p, _)| p.text()).collect::<Vec<_>>().join(" ");
    let (mut words, mut segments) = (Vec::new(), Vec::new());
    for &(part, at) in parts {
        words.extend(part.words().iter().map(|w| Word { text: w.text.clone(), start: w.start + at, end: w.end + at }));
        segments.extend(part.segments().iter().map(|s| Segment {
            text: s.text.clone(),
            start: s.start + at,
            end: s.end + at,
        }));
    }
    on_base::<Audio>(text, words, segments)
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(200))]

    #[test]
    fn prop_joined_is_the_naive_stitch(parts in prop::collection::vec(arb_window_transcript(), 0..8)) {
        let folded = parts.iter().cloned().fold(Transcript::<Window>::default(), Transcript::joined);
        let text = parts.iter().filter(|p| !p.text().is_empty()).map(|p| p.text()).collect::<Vec<_>>().join(" ");
        let expected_words: Vec<Word> = parts.iter().flat_map(|p| p.words().to_vec()).collect();
        let expected_segments: Vec<Segment> = parts.iter().flat_map(|p| p.segments().to_vec()).collect();
        prop_assert_eq!(folded.text(), text.as_str());
        prop_assert_eq!(folded.words(), expected_words.as_slice());
        prop_assert_eq!(folded.segments(), expected_segments.as_slice());
        // An empty transcript is therefore an identity on either side.
        let empty = Transcript::<Window>::default().joined(Transcript::default());
        prop_assert_eq!(folded.clone().joined(empty.clone()), folded.clone());
        prop_assert_eq!(empty.joined(folded.clone()), folded);
    }

    /// Two cores tiling one decode window — what a pad overlapping its
    /// neighbour amounts to. A word is kept exactly once iff its midpoint lies
    /// in the tiled span; a survivor is re-based into its core's bounds, moved
    /// by exactly the core's offset where it fits, and never swapped for a peer.
    #[test]
    fn prop_to_core_assigns_each_word_to_exactly_one_tiled_core(
        spans in prop::collection::vec(((-8i32)..=48, 0i32..=12), 0..24),
        duration_q in 4i32..=32,
    ) {
        let duration = grid(duration_q);
        // Each word under its own name, and a segment mirroring it.
        let words = spans
            .into_iter()
            .enumerate()
            .map(|(i, (start, len))| word(&format!("w{i}"), grid(start), grid(start + len)))
            .collect::<Vec<_>>();
        let window = || {
            Transcript::new(
                " whole window ",
                words.clone(),
                words.iter().map(|w| segment(&w.text, w.start, w.end)).collect(),
            )
        };
        let cores = [window().to_core(0.0, duration), window().to_core(duration, duration)];

        for (i, original) in words.iter().enumerate() {
            let mid = 0.5 * (original.start + original.end);
            let tiles = [(0.0..duration).contains(&mid), (duration..2.0 * duration).contains(&mid)];
            prop_assert!(tiles.iter().filter(|&&t| t).count() <= 1, "the cores tile: {mid} in two");
            for (core_index, (core, &tile)) in cores.iter().zip(&tiles).enumerate() {
                // Core 0 starts at the window's start, core 1 `duration` in.
                let offset = grid(duration_q * core_index as i32);
                let survivors = core.words().iter().filter(|k| k.text == original.text).collect::<Vec<_>>();
                prop_assert_eq!(survivors.len(), usize::from(tile), "word {} at {:?}", i, (original.start, original.end));
                // Its segment follows it.
                prop_assert_eq!(core.segments().iter().any(|s| s.text == original.text), tile, "segment of word {}", i);
                let Some(&survivor) = survivors.first() else { continue };
                prop_assert!(
                    (0.0..=duration).contains(&survivor.start) && survivor.start <= survivor.end && survivor.end <= duration,
                    "cut to the core: {survivor:?}"
                );
                // Where the word fits the core it is moved by exactly the offset;
                // only a word straddling an edge is cut.
                let (rel_start, rel_end) = (original.start - offset, original.end - offset);
                if 0.0 <= rel_start && rel_end <= duration {
                    prop_assert_eq!(survivor, &word(&original.text, rel_start, rel_end));
                }
            }
        }

        // The text rule, both branches.
        for core in &cores {
            let spelled = core.words().iter().map(|w| w.text.as_str()).collect::<String>();
            let expected = if words.is_empty() { "whole window".to_string() } else { spelled.trim().to_string() };
            prop_assert_eq!(core.text(), expected.as_str());
        }
    }

    /// `from_chunks` against its definition: the primary and each alternative
    /// stitched as above, each chunk's share placed at its `start_sec`, the
    /// alternatives in the order the chunks first named them.
    #[test]
    fn prop_from_chunks_stitches_the_primary_and_first_seen_alternatives(chunks in prop::collection::vec(arb_chunk(), 0..6)) {
        let out = Transcription::from_chunks(chunks.clone(), None);

        prop_assert_eq!(out.chunks().len(), chunks.len());
        let primary = chunks.iter().map(|c| (c.transcripts().primary(), c.start_sec())).collect::<Vec<_>>();
        prop_assert_eq!(out.transcripts().primary(), &stitched(&primary));

        let mut first_seen: Vec<&str> = Vec::new();
        for name in chunks.iter().flat_map(|c| c.alternatives()).map(|a| a.name()) {
            if !first_seen.contains(&name) {
                first_seen.push(name);
            }
        }
        let named = out.alternatives().iter().map(|a| a.name()).collect::<Vec<_>>();
        prop_assert_eq!(&named, &first_seen);
        for name in &first_seen {
            let parts = chunks
                .iter()
                .filter_map(|c| c.alternatives().iter().find(|a| a.name() == *name).map(|a| (a.transcript(), c.start_sec())))
                .collect::<Vec<_>>();
            prop_assert_eq!(out.alternative(name), Some(&stitched(&parts)), "alternative {}", name);
        }
        prop_assert_eq!(out.alternative("never named"), None);
    }
}
