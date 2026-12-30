//! Qwen3-TTS CustomVoice: text → 24 kHz speech.
//!
//! Loads `Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice`, generates the codec frames of
//! each text in the speaker's voice — every utterance of a run as one batch —
//! and decodes them with the speech tokenizer's decoder. Each utterance is
//! written as raw float32 samples (`<out>.<n>.f32`, `numpy.fromfile(f,
//! dtype=np.float32)`: the reference's own output format), as a 16-bit WAV
//! (`<out>.<n>.wav`), and its frames as JSON (`<out>.<n>.codes.json`, a list
//! of 16-code lists) to compare against the reference's codes.
//!
//! Generated frames are saved before decoding. Retry with `--decode` to
//! write only the audio, leaving all saved codes untouched.
//!
//! Usage:
//!   cargo run -p svod-model --release --example qwen3_tts -- "今天天气不错。" --speaker Serena
//!   cargo run -p svod-model --release --example qwen3_tts -- "晚安，好梦。" --speaker Ryan \
//!       --language Chinese --instruct 用温柔的语气说 --seed 7
//!   cargo run -p svod-model --release --example qwen3_tts -- "Hello there." --greedy --frames 256
//!   cargo run -p svod-model --release --example qwen3_tts -- --decode run.0.codes.json  # decode only
//!
//! Env: `SVOD_DEVICE=CUDA|AMD` selects the device; the compute dtype is bf16
//! where it has bf16 tensor cores (`--dtype f32` or `bf16` to override).

use std::num::NonZeroUsize;
use std::path::PathBuf;
use std::time::Instant;

use clap::Parser;
use svod_dtype::DType;
use svod_model::qwen3_tts::{AUTO_LANGUAGE, Generator, Qwen3Tts, Request};

#[derive(Parser, Debug)]
#[command(about = "Qwen3-TTS CustomVoice text-to-speech", long_about = None)]
struct Args {
    /// Texts to synthesize, one utterance each; the run batches them.
    #[arg(required_unless_present = "decode")]
    text: Vec<String>,

    #[arg(long, default_value = "Serena")]
    speaker: String,

    /// `Auto`, or a language the checkpoint names.
    #[arg(long, default_value = AUTO_LANGUAGE)]
    language: String,

    /// An instruction on the delivery, `<|im_start|>user\n…<|im_end|>`.
    #[arg(long)]
    instruct: Option<String>,

    #[arg(long, default_value_t = 0)]
    seed: u64,

    /// Choose the highest-scoring code instead of sampling on both talkers.
    /// In BF16, changing the batch or frame limit can tip close decisions.
    #[arg(long)]
    greedy: bool,

    /// Codec frames to generate at most, per utterance (12.5 a second).
    #[arg(long)]
    frames: Option<NonZeroUsize>,

    /// Output path prefix; the files are `<out>.<n>.{f32,wav,codes.json}`.
    #[arg(long, default_value = "tts")]
    out: PathBuf,

    /// Decode the frames of a `.codes.json` a run wrote, instead of generating.
    #[arg(long)]
    decode: Option<PathBuf>,

    #[arg(long, default_value = "main")]
    revision: String,

    /// `bf16` or `f32`; the default is the device's.
    #[arg(long)]
    dtype: Option<String>,
}

/// Each output file contains one utterance. Also accept a batch of them.
fn read_codes(json: &str) -> serde_json::Result<Vec<Vec<[i64; 16]>>> {
    #[derive(serde::Deserialize)]
    #[serde(untagged)]
    enum Codes {
        Row(Vec<[i64; 16]>),
        Batch(Vec<Vec<[i64; 16]>>),
    }
    Ok(match serde_json::from_str(json)? {
        Codes::Row(frames) => vec![frames],
        Codes::Batch(rows) => rows,
    })
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = Args::parse();
    let dtype = match args.dtype.as_deref() {
        Some("bf16") => DType::BFloat16,
        Some("f32") => DType::Float32,
        Some(other) => return Err(format!("--dtype {other}: expected `bf16` or `f32`").into()),
        None => Qwen3Tts::default_dtype(),
    };
    let loading = Instant::now();
    let model = Qwen3Tts::from_hub(&args.revision, dtype)?;
    eprintln!("[load] {} in {:.1?}", args.revision, loading.elapsed());

    let prefix = args.out.file_name().ok_or("--out needs a file name")?.to_string_lossy();
    let path = |n: usize, extension: &str| args.out.with_file_name(format!("{prefix}.{n}.{extension}"));
    let frames = match &args.decode {
        Some(path) => read_codes(&std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?)?,
        None => {
            let requests: Vec<Request<'_>> = args
                .text
                .iter()
                .map(|text| {
                    let request = Request::new(text, &args.speaker).language(&args.language);
                    match &args.instruct {
                        Some(instruct) => request.instruct(instruct),
                        None => request,
                    }
                })
                .collect();
            let mut generation = model.generation;
            if args.greedy {
                generation.do_sample = false;
                generation.subtalker_dosample = false;
            }
            if let Some(frames) = args.frames {
                // The initial draw does not produce a complete frame.
                generation.max_new_tokens = frames.get().checked_add(1).ok_or("--frames is too large")?;
            }
            let utterances: Vec<_> = requests.iter().map(|r| model.utterance(r)).collect::<Result<_, _>>()?;
            let capacity = generation.required_capacity(&utterances)?;
            let preparing = Instant::now();
            let mut generator = Generator::new(&model.talker, generation, requests.len(), capacity)?;
            let prepared = Instant::now();
            eprintln!(
                "[prepare] {} row(s), cache of {capacity} positions: {:.2?}",
                requests.len(),
                prepared - preparing
            );
            let generated_at = Instant::now();
            let generated = generator.generate(&utterances, args.seed)?;
            let audio: f64 = generated.frames.iter().map(|frames| frames.len() as f64 / 12.5).sum();
            eprintln!(
                "[generate] {} frames in {:.2?} ({:.2}× real time); ended by EOS: {:?}; steps {}",
                generated.frames.iter().map(Vec::len).sum::<usize>(),
                generated_at.elapsed(),
                audio / generated_at.elapsed().as_secs_f64().max(1e-9),
                generated.ended_by_eos,
                generated.steps,
            );
            // Persist generated codes before decoding. Replay must never rewrite them.
            for (n, frames) in generated.frames.iter().enumerate() {
                std::fs::write(path(n, "codes.json"), serde_json::to_string(frames)?)?;
                eprintln!(
                    "[write] {}: {} frames, {:.2} s",
                    path(n, "codes.json").display(),
                    frames.len(),
                    frames.len() as f64 / 12.5
                );
            }
            generated.frames
        }
    };

    let decoding = Instant::now();
    let mut decoder = model.decoder()?;
    let wavs = frames.iter().map(|frames| decoder.decode(frames)).collect::<Result<Vec<_>, _>>()?;
    eprintln!("[decode] {} samples in {:.2?}", wavs.iter().map(Vec::len).sum::<usize>(), decoding.elapsed());
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate: model.sample_rate(),
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    for (n, wav) in wavs.iter().enumerate() {
        std::fs::write(path(n, "f32"), wav.iter().flat_map(|s| s.to_le_bytes()).collect::<Vec<_>>())?;
        let mut writer = hound::WavWriter::create(path(n, "wav"), spec)?;
        for &s in wav {
            writer.write_sample((s.clamp(-1.0, 1.0) * 32767.0) as i16)?;
        }
        writer.finalize()?;
        eprintln!(
            "[write] {}.{n}.{{f32,wav}}: {} samples, {:.2} s",
            args.out.display(),
            wav.len(),
            wav.len() as f64 / model.sample_rate() as f64
        );
    }
    Ok(())
}

#[cfg(test)]
#[path = "../src/test/unit/qwen3_tts/example.rs"]
mod tests;
