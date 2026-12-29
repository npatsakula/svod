//! GigaAM-v4 inference demo (CTC + RN-T, both heads).
//!
//! Loads a WAV and runs it through an [`Asr`]: a [`FireRedVadSplitter`]-built
//! `VadSplitter` feeds a [`GigaAmTranscriber`]. The heads follow the loaded
//! weights — a CTC revision drives the fused encoder+heads JIT, an RN-T
//! revision the encoder + each head's predictor/joint backend (SentencePiece
//! `▁ → space` post-processing inside the transcriber). The `e2e` head is the
//! transcript; the `raw` head rides beside it as an alternative.
//!
//! Substitute a `FixedLengthSplitter` (in `svod_arch::pipelines::audio`,
//! sized from `bounds.max_samples()` / `bounds.align_to_samples()`) for the
//! VAD splitter to skip the FireRedVAD hub download — useful for tests, short
//! utterances, or pipelines that already segmented the input.
//!
//! Usage:
//!   cargo run -p svod-examples --release --bin gigaam_infer -- audio.wav
//!   cargo run -p svod-examples --release --bin gigaam_infer -- audio.wav --revision ctc
//!   cargo run -p svod-examples --release --bin gigaam_infer -- audio.wav --profile
//!   cargo run -p svod-examples --release --bin gigaam_infer -- audio.wav \
//!     --repo ai-sage/GigaAM-Multilingual-v2 --language ru
//!   SVOD_ORIGIN=1 cargo run -p svod-examples --release --bin gigaam_infer -- \
//!     audio.wav --profile --origin-depth 3 --profile-json profile.json
//!
//! Env knobs (all optional):
//!   SVOD_VAD_THRESHOLD=f       FireRedVAD speech threshold (default 0.4).

use std::num::NonZeroUsize;
use std::path::PathBuf;
use std::time::Instant;

use clap::{Parser, ValueEnum};

use svod_arch::pipelines::audio::{Asr, RunOptions, Transcribed};
use svod_model::firered_vad::FireRedVadSplitter;
use svod_model::gigaam::{Checkpoint, EncoderDtype, GigaAm, GigaAmTranscriber, LoadOpts, TranscribeOpts};

#[derive(Parser, Debug)]
#[command(about = "GigaAM-v4 transcription demo (CTC + RN-T, e2e and raw heads)", long_about = None)]
struct Args {
    /// Input WAV (16 kHz mono; ints or floats).
    wav: PathBuf,

    /// HF Hub repo or local model directory with the model weights.
    #[arg(long, default_value = "ai-sage/GigaAM-v4")]
    repo: String,

    /// HF Hub revision: `rnnt` (the default), or `ctc`. The head kind follows the weights.
    #[arg(long, default_value = "rnnt")]
    revision: String,

    /// Language for a Multilingual checkpoint: a code (`ru`, `en`), `auto`, or codes a
    /// speaker may share (`ru-en`). A single-language checkpoint ignores it.
    #[arg(long)]
    language: Option<String>,

    /// Emit per-word `[start - end] word` lines.
    #[arg(long)]
    timestamps: bool,

    /// Promote greedy CTC to beam search (no-op for RN-T).
    #[arg(long)]
    beam_decode: bool,

    /// Collect and print the typed per-stage GPU profile.
    #[arg(long)]
    profile: bool,

    /// Write the full profile (stages, kernel rows, origin rollups and the
    /// origin arena) as JSON. Implies --profile collection; set SVOD_ORIGIN=1
    /// for the rollups to carry scopes.
    #[arg(long, value_name = "PATH")]
    profile_json: Option<PathBuf>,

    /// Roll origin paths up to this many outermost frames (default:
    /// `SVOD_ORIGIN_DEPTH`, else the full module path). Call frames are never a
    /// rollup level.
    #[arg(long, value_name = "N")]
    origin_depth: Option<usize>,

    /// SDPA scores buffer budget (MiB).
    #[arg(long)]
    max_scores_mib: Option<NonZeroUsize>,

    /// The dtype the encoder computes in (default: FP16; the heads always run in FP32).
    #[arg(long, value_enum)]
    encoder_dtype: Option<CliEncoderDtype>,

    /// Override the safetensors file name.
    #[arg(long, default_value = "model.safetensors")]
    weights: String,
}

#[derive(Clone, Copy, Debug, ValueEnum)]
enum CliEncoderDtype {
    F32,
    F16,
    Bf16,
}

impl From<CliEncoderDtype> for EncoderDtype {
    fn from(value: CliEncoderDtype) -> Self {
        match value {
            CliEncoderDtype::F32 => EncoderDtype::F32,
            CliEncoderDtype::F16 => EncoderDtype::F16,
            CliEncoderDtype::Bf16 => EncoderDtype::Bf16,
        }
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    svod_examples::init();
    tracing_subscriber::fmt::init();

    let t_total = Instant::now();
    let args = Args::parse();
    let encoder_dtype = args.encoder_dtype.map_or(EncoderDtype::F16, EncoderDtype::from);
    let mut opts = TranscribeOpts::from_env();
    if args.beam_decode {
        opts = opts.with_beam_decode(true);
    }
    if let Some(max_scores_mib) = args.max_scores_mib {
        opts.max_scores_mib = max_scores_mib;
    }

    println!("Loading audio: {}", args.wav.display());
    let (waveform, sample_rate) = load_wav(&args.wav)?;
    let duration_s = waveform.len() as f32 / sample_rate as f32;
    println!("Samples: {} ({:.1}s @ {} Hz)", waveform.len(), duration_s, sample_rate);

    let local_repo = PathBuf::from(&args.repo);
    println!(
        "\nLoading GigaAM from {}{}...",
        args.repo,
        if local_repo.is_dir() { String::new() } else { format!(" ({})", args.revision) }
    );
    let load = LoadOpts::builder().weights(args.weights.clone()).encoder_dtype(encoder_dtype).build();
    let model = if local_repo.is_dir() {
        GigaAm::load(Checkpoint::Dir(&local_repo), load)?
    } else {
        GigaAm::load(Checkpoint::Hub { repo: &args.repo, revision: &args.revision }, load)?
    };
    let model = match &args.language {
        Some(tag) => model.with_language(tag)?,
        None => model,
    };
    if sample_rate != model.config.sample_rate.get() {
        return Err(format!("WAV is {sample_rate} Hz; model expects {} Hz", model.config.sample_rate).into());
    }
    let heads = match model.heads.as_ctc() {
        Some(_) => "CTC",
        None => "RNN-T",
    };
    let language = model.language.as_ref().map_or("single-language", |language| language.tag.as_str());
    println!("Heads: {heads} (e2e, raw); language: {language}");

    let bounds = model.encoder_bounds();
    // `assemble` sizes the (eagerly JIT-prepared) transcriber from the
    // splitter's chunk ceiling — no hand-threaded buffer size.
    let splitter = FireRedVadSplitter::from_hub(&bounds)?;
    let mut asr = Asr::assemble(splitter, |max_chunk| GigaAmTranscriber::new(model, opts.clone(), max_chunk))?;

    println!("Transcribing...");
    let t_transcribe = Instant::now();
    // VAD split → arch pipeline machinery (decode windows → crop → stitch),
    // with the VAD stage folded into the profile.
    let profile = args.profile || args.profile_json.is_some();
    let result = asr.transcribe(&waveform, RunOptions { words: args.timestamps, profile, ..Default::default() })?;
    let dt_transcribe = t_transcribe.elapsed();

    if args.timestamps {
        for chunk in result.chunks() {
            let off = chunk.start_sec();
            for w in chunk.words() {
                println!("  [{:>6.2} - {:6.2}] {}", w.start + off, w.end + off, w.text);
            }
        }
    } else {
        for chunk in result.chunks() {
            if !chunk.text().is_empty() {
                println!("  [{:>6.1}s] {}", chunk.start_sec(), chunk.text());
            }
        }
    }
    if let Some(profile) = result.profile() {
        // `--origin-depth` wins; otherwise the depth the profile was produced at,
        // falling back to `SVOD_ORIGIN_DEPTH` for profiles assembled stage by
        // stage rather than through `ExecutionPlan::profile`.
        let depth = args
            .origin_depth
            .or(profile.origin_depth)
            .or_else(|| svod_runtime::ProfileOptions::from_env().origin_depth);
        if args.profile {
            println!("\n--- Profile ---\n{}", profile.render_report_at(depth));
        }
        if let Some(path) = &args.profile_json {
            std::fs::write(path, profile.to_json_at(depth))?;
            println!("Profile JSON: {}", path.display());
        }
    }

    println!("\n--- Transcript (e2e) ---\n{}", result.text());
    for alternative in result.alternatives() {
        println!("\n--- {} ---\n{}", alternative.name(), alternative.transcript().text());
    }
    if args.timestamps {
        for alternative in result.alternatives() {
            println!("\n--- {} words ---", alternative.name());
            for w in alternative.transcript().words() {
                println!("  [{:>6.2} - {:6.2}] {}", w.start, w.end, w.text);
            }
        }
    }
    println!(
        "\nTotal: {:.2}s; transcribe: {:.2}s; loop RTF: {:.4}x",
        t_total.elapsed().as_secs_f32(),
        dt_transcribe.as_secs_f32(),
        if duration_s > 0.0 { dt_transcribe.as_secs_f64() / duration_s as f64 } else { 0.0 },
    );
    Ok(())
}

fn load_wav(path: &PathBuf) -> Result<(Vec<f32>, u32), Box<dyn std::error::Error>> {
    let mut reader = hound::WavReader::open(path)?;
    let spec = reader.spec();
    if spec.channels != 1 {
        return Err(format!("expected mono (1-channel) WAV, got {} channels", spec.channels).into());
    }
    let samples: Vec<f32> = match (spec.sample_format, spec.bits_per_sample) {
        (hound::SampleFormat::Float, 32) => reader.samples::<f32>().collect::<Result<_, _>>()?,
        (hound::SampleFormat::Int, bits @ (8 | 16 | 24 | 32)) => {
            let scale = (1u64 << (bits - 1)) as f32;
            reader.samples::<i32>().map(|s| s.map(|v| v as f32 / scale)).collect::<Result<_, _>>()?
        }
        (fmt, bits) => return Err(format!("unsupported WAV format: {fmt:?} {bits}-bit").into()),
    };
    Ok((samples, spec.sample_rate))
}
