//! Qwen3-TTS 12 Hz 1.7B CustomVoice: text → 24 kHz waveform, a pure-Rust
//! port of [`Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice`] (the `qwen_tts` 0.1.1
//! reference). A named speaker, optionally an instruction and a language, give
//! the voice; the talker generates codec frames autoregressively and the
//! speech tokenizer's decoder turns them into samples.
//!
//! ## Recipe
//!
//! ```no_run
//! use svod_model::qwen3_tts::{Qwen3Tts, Request};
//!
//! let model = Qwen3Tts::from_hub("main", Qwen3Tts::default_dtype())?;
//! let request = Request::new("今天天气不错。", "Serena");
//! let wav = model.synthesize(&[request], 0)?[0].wav.clone(); // f32 in [-1, 1], 24 kHz
//! # Ok::<(), svod_model::qwen3_tts::Error>(())
//! ```
//!
//! [`Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice`]: https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice

pub mod config;
mod decode;
mod decoder;
mod error;
pub(crate) mod generate;
mod jit;
pub(crate) mod prompt;
pub mod talker;
mod tokenizer;

use std::path::Path;
use std::sync::Arc;

use snafu::{ResultExt, ensure};
use svod_dtype::DType;
use svod_tensor::Tensor;

use crate::state;

pub use config::{
    CodePredictorConfig, DecoderConfig, GenerationConfig, HUB_REPO, SpeechTokenizerConfig, TalkerConfig, TtsConfig,
};
pub use decode::Decoder;
pub use decoder::{CHUNK_SIZE, Chunk, LEFT_CONTEXT, SpeechDecoder, chunks};
pub use error::{Error, Result};
pub use generate::{Generated, Generator, PROMPT_CAP, Utterance};
#[cfg(test)]
pub(crate) use jit::TalkerPrefillEmbedsJit;
pub use jit::{
    BODY_CAP, CODE_PREDICTOR_CAPACITY, CodePredictorPrefillJit, CodePredictorStepJit, DECODER_CHUNK, DecoderChunkJit,
    LEAD_CAP, TalkerPrefillJit, TalkerPrefillLangJit, TalkerStepJit,
};
pub use talker::{CodePredictor, Talker};
pub use tokenizer::TextTokenizer;

#[cfg(test)]
pub(crate) use decoder::{CausalConvNet, CausalTransConvNet, SnakeBeta, sum_codebooks};

use error::{ConfigSnafu, DecodeSnafu, HubSnafu};

/// The `language` of a [`Request`] that lets the model pick: the prompt opens
/// with `nothink` instead of a language id.
pub const AUTO_LANGUAGE: &str = "Auto";

/// The files of [`Qwen3Tts::from_dir`], as the Hub repo holds them.
const FILES: [&str; 7] = [
    "config.json",
    "generation_config.json",
    "model.safetensors",
    "vocab.json",
    "tokenizer_config.json",
    "speech_tokenizer/config.json",
    "speech_tokenizer/model.safetensors",
];

/// The model: the text tokenizer, the talker and the speech decoder of one
/// checkpoint, computing in one dtype. Build with [`Qwen3Tts::from_hub`] or
/// [`Qwen3Tts::from_dir`].
#[derive(Clone)]
pub struct Qwen3Tts {
    pub config: TtsConfig,
    pub generation: GenerationConfig,
    pub tokenizer: Arc<TextTokenizer>,
    pub talker: Talker,
    pub decoder: SpeechDecoder,
    speech_config: SpeechTokenizerConfig,
}

/// An utterance to synthesize: its text in a named speaker's voice, in a
/// language the checkpoint names or [`AUTO_LANGUAGE`], with an optional
/// instruction. [`Request::new`] takes the text and the speaker alone.
pub struct Request<'a> {
    pub text: &'a str,
    pub speaker: &'a str,
    pub language: &'a str,
    pub instruct: Option<&'a str>,
}

impl<'a> Request<'a> {
    pub fn new(text: &'a str, speaker: &'a str) -> Self {
        Self { text, speaker, language: AUTO_LANGUAGE, instruct: None }
    }

    pub fn language(mut self, language: &'a str) -> Self {
        self.language = language;
        self
    }

    pub fn instruct(mut self, instruct: &'a str) -> Self {
        self.instruct = Some(instruct);
        self
    }
}

/// An utterance's frames and the waveform the decoder makes of them: samples
/// in `[-1, 1]` at [`Qwen3Tts::sample_rate`].
pub struct Synthesized {
    pub frames: Vec<[i64; 16]>,
    pub wav: Vec<f32>,
}

impl Qwen3Tts {
    /// BF16 on supported tensor cores, FP32 on the host and other devices.
    pub fn default_dtype() -> DType {
        let device = svod_dtype::default_device::default_device();
        if svod_tk::ops::supported(&device) { crate::compute_dtype_for(&device) } else { DType::Float32 }
    }

    /// The published checkpoint at `revision`, fetched file by file into the
    /// Hub cache, computing in `dtype`.
    pub fn from_hub(revision: &str, dtype: DType) -> Result<Self> {
        let context = format!("{HUB_REPO}@{revision}");
        let repo = crate::hub::HubRepo::open(HUB_REPO, revision).context(HubSnafu { context: context.clone() })?;
        let mut dir = None;
        for name in FILES {
            let path = repo.get(name).context(HubSnafu { context: format!("{context}/{name}") })?;
            dir.get_or_insert_with(|| path.parent().expect("a file in a directory").to_path_buf());
        }
        Self::from_dir(&dir.expect("FILES is not empty"), dtype)
    }

    /// A checkpoint directory in the Hub's layout — the files of [`FILES`]
    /// —, computing in `dtype`.
    pub fn from_dir(dir: &Path, dtype: DType) -> Result<Self> {
        let read = |name: &str| -> Result<String> {
            std::fs::read_to_string(dir.join(name))
                .map_err(|e| ConfigSnafu { message: format!("reading {name}: {e}") }.build())
        };
        let config = TtsConfig::from_json_str(&read("config.json")?)?;
        let generation_json = read("generation_config.json")?;
        let generation: GenerationConfig = serde_json::from_str(&generation_json)
            .map_err(|e| ConfigSnafu { message: format!("generation_config.json: {e}") }.build())?;
        generation.validate()?;
        let tokenizer = Arc::new(TextTokenizer::from_json_str(&read("vocab.json")?, &read("tokenizer_config.json")?)?);
        let weights = state::cast_all(&state::load_safetensors(&dir.join("model.safetensors"))?, dtype.clone())?;
        let mut talker = Talker::empty(&config, dtype.clone())?;
        talker.load_state_dict(&weights, "talker")?;
        let speech_config = SpeechTokenizerConfig::from_json(&dir.join("speech_tokenizer").join("config.json"))?;
        let decoder = SpeechDecoder::from_safetensors(
            &dir.join("speech_tokenizer").join("model.safetensors"),
            &speech_config.decoder_config,
            dtype,
        )?;
        Ok(Self { config, generation, tokenizer, talker, decoder, speech_config })
    }

    /// The speakers the checkpoint names, sorted.
    pub fn speakers(&self) -> Vec<&str> {
        self.config.talker_config.spk_id.keys().map(String::as_str).collect()
    }

    /// The languages a request may name — [`AUTO_LANGUAGE`] and every
    /// language that is not a speaker's dialect —, sorted with `Auto` last.
    pub fn languages(&self) -> Vec<String> {
        self.config.talker_config.languages()
    }

    pub fn sample_rate(&self) -> u32 {
        self.speech_config.output_sample_rate as u32
    }

    /// A request's prompt: the instruct over the assistant prompt's three
    /// opening tokens, the text, and the speaker's and language's codec ids.
    pub fn utterance(&self, request: &Request<'_>) -> Result<Utterance> {
        let c = &self.config.talker_config;
        let ids = self.tokenizer.assistant_prompt_ids(request.text);
        ensure!(ids.len() > 8, DecodeSnafu { message: "a prompt needs at least one text token".to_string() });
        let mut lead: Vec<i32> = match request.instruct.filter(|s| !s.is_empty()) {
            Some(instruct) => self.tokenizer.instruct_prompt_ids(instruct).into_iter().map(|id| id as i32).collect(),
            None => Vec::new(),
        };
        lead.extend(ids[..3].iter().map(|&id| id as i32));
        let body = ids[3..ids.len() - 5].iter().map(|&id| id as i32).collect();
        let language = c.language_id(request.language, Some(request.speaker))?.map(|id| id as i32);
        Ok(Utterance { lead, body, speaker: c.speaker_id(request.speaker)? as i32, language })
    }

    /// The speech decoder behind one prepared chunk graph, for decoding more
    /// than once; [`Qwen3Tts::decode`] runs it eagerly instead.
    pub fn decoder(&self) -> Result<Decoder> {
        Decoder::new(&self.decoder)
    }

    /// A generator for `batch` rows whose caches hold `cache_capacity`
    /// positions each ([`Generator::new`]); its graphs stay prepared across
    /// its [`Generator::generate`] calls.
    pub fn generator(&self, batch: usize, cache_capacity: usize) -> Result<Generator> {
        Generator::new(&self.talker, self.generation, batch, cache_capacity)
    }

    /// The frames of every request, as one batch through a generator sized to
    /// the longest prompt and the frame budget. A caller synthesizing
    /// repeatedly keeps a [`Qwen3Tts::generator`] and feeds it
    /// [`Qwen3Tts::utterance`]s instead: the graphs compile once.
    pub fn generate(&self, requests: &[Request<'_>], seed: u64) -> Result<Vec<Vec<[i64; 16]>>> {
        let utterances: Vec<Utterance> = requests.iter().map(|r| self.utterance(r)).collect::<Result<_>>()?;
        let capacity = self.generation.required_capacity(&utterances)?;
        Ok(self.generator(requests.len(), capacity)?.generate(&utterances, seed)?.frames)
    }

    /// The waveform of every utterance's unpadded frames, decoded as the reference's
    /// `decode` does ([`SpeechDecoder::chunked_decode`]): samples in `[-1, 1]`.
    pub fn decode(&self, frames: &[Vec<[i64; 16]>]) -> Result<Vec<Vec<f32>>> {
        frames.iter().map(|rows| self.decode_row(rows)).collect()
    }

    fn decode_row(&self, frames: &[[i64; 16]]) -> Result<Vec<f32>> {
        decode::validate_frames(frames, self.decoder.config.codebook_size)?;
        // `[1, 16, T]`: codebook-major, as the decoder reads frames.
        let codes: Vec<i64> = (0..16).flat_map(|k| frames.iter().map(move |frame| frame[k])).collect();
        let codes = Tensor::from_slice(codes).try_reshape([1isize, 16, frames.len() as isize])?;
        let wav = self.decoder.chunked_decode_validated(&codes)?.cast(DType::Float32);
        wav.realize()?;
        Ok(wav.as_vec::<f32>()?)
    }

    /// Every request synthesized: [`Qwen3Tts::generate`] then
    /// [`Qwen3Tts::decode`].
    pub fn synthesize(&self, requests: &[Request<'_>], seed: u64) -> Result<Vec<Synthesized>> {
        let frames = self.generate(requests, seed)?;
        let wavs = self.decode(&frames)?;
        Ok(frames.into_iter().zip(wavs).map(|(frames, wav)| Synthesized { frames, wav }).collect())
    }
}
