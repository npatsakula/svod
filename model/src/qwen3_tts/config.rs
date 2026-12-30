//! Qwen3-TTS configuration: the checkpoint's `config.json` ([`TtsConfig`],
//! carrying [`TalkerConfig`] and its [`CodePredictorConfig`]),
//! `generation_config.json` ([`GenerationConfig`]) and the speech tokenizer's
//! `speech_tokenizer/config.json` ([`SpeechTokenizerConfig`]). Every shape is
//! read from the checkpoint's files — a field the reference publishes is
//! required here, so a checkpoint of another geometry cannot load as this one
//! by a silently applied default.

use std::collections::BTreeMap;
use std::path::Path;

use serde::{Deserialize, Deserializer};
use svod_dtype::DType;

use crate::qwen3::Qwen3Config;

use super::error::{ConfigSnafu, Error, Result};

/// Hugging Face repo of the ported checkpoint: 1.7B, 12 Hz tokenizer,
/// CustomVoice.
pub const HUB_REPO: &str = "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice";

/// The only speech tokenizer the port decodes with (`tokenizer_type`).
pub const TOKENIZER_TYPE: &str = "qwen3_tts_tokenizer_12hz";

/// The only talker the port generates with (`tts_model_type`): named speakers
/// looked up in [`TalkerConfig::spk_id`].
pub const MODEL_TYPE: &str = "custom_voice";

/// The top-level `config.json`.
#[derive(Clone, Debug, Deserialize)]
pub struct TtsConfig {
    /// Text ids embedded through the talker's `text_embedding` and projected
    /// as the `[tts_bos]`, `[tts_eos]` and pad rows of the prompt.
    pub tts_bos_token_id: usize,
    pub tts_eos_token_id: usize,
    pub tts_pad_token_id: usize,
    /// `<|im_start|>` and `<|im_end|>`, which bracket the prompts' text.
    pub im_start_token_id: usize,
    pub im_end_token_id: usize,
    /// `assistant`, the word every prompt opens with.
    pub assistant_token_id: usize,
    /// Must be [`MODEL_TYPE`].
    pub tts_model_type: String,
    /// Must be [`TOKENIZER_TYPE`].
    pub tokenizer_type: String,
    pub talker_config: TalkerConfig,
}

impl TtsConfig {
    pub fn from_json(path: &Path) -> Result<Self> {
        let json = std::fs::read_to_string(path).map_err(|e| config_err(format!("reading {}: {e}", path.display())))?;
        Self::from_json_str(&json)
    }

    pub fn from_json_str(json: &str) -> Result<Self> {
        let config: Self = serde_json::from_str(json).map_err(|e| config_err(format!("JSON parse error: {e}")))?;
        config.validate()?;
        Ok(config)
    }

    pub(super) fn validate(&self) -> Result<()> {
        if self.tts_model_type != MODEL_TYPE {
            return ConfigSnafu { message: format!("tts_model_type `{}` is not `{MODEL_TYPE}`", self.tts_model_type) }
                .fail();
        }
        if self.tokenizer_type != TOKENIZER_TYPE {
            return ConfigSnafu {
                message: format!("tokenizer_type `{}` is not `{TOKENIZER_TYPE}`", self.tokenizer_type),
            }
            .fail();
        }
        let text_vocab = self.talker_config.text_vocab_size;
        for id in [self.tts_bos_token_id, self.tts_eos_token_id, self.tts_pad_token_id] {
            if id >= text_vocab {
                return Err(config_err(format!("text control id {id} outside 0..{text_vocab}")));
            }
        }
        self.talker_config.validate()
    }
}

/// `talker_config`: the 28-layer Qwen3 stack's geometry, the text and codec
/// tables around it, the code predictor's geometry, and the codec ids the
/// prompt is assembled from.
#[derive(Clone, Debug, Deserialize)]
pub struct TalkerConfig {
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub intermediate_size: usize,
    pub max_position_embeddings: usize,
    pub rms_norm_eps: f64,
    pub rope_theta: f64,
    /// The codec vocabulary: the rows of `codec_embedding` and the columns of
    /// `codec_head` (3072).
    pub vocab_size: usize,
    /// Rows of `text_embedding` (151936).
    pub text_vocab_size: usize,
    /// Columns of `text_embedding` (2048).
    pub text_hidden_size: usize,
    /// Codebooks per frame (16): codebook 0 is the talker's token, the code
    /// predictor generates the other 15.
    pub num_code_groups: usize,
    pub code_predictor_config: CodePredictorConfig,
    pub codec_bos_id: usize,
    pub codec_eos_token_id: usize,
    pub codec_pad_id: usize,
    pub codec_think_id: usize,
    pub codec_nothink_id: usize,
    pub codec_think_bos_id: usize,
    pub codec_think_eos_id: usize,
    /// Language name (lower case) → the codec id announcing it; `Auto` is
    /// absent: an automatic language sends no id and opens with `nothink`
    /// instead of `think`.
    pub codec_language_id: BTreeMap<String, usize>,
    /// Speaker name (lower case) → its codec id.
    pub spk_id: BTreeMap<String, usize>,
    /// Speaker name → the dialect whose language id replaces a `Chinese` or
    /// `Auto` request for that speaker; `None` where the reference says
    /// `false`.
    #[serde(deserialize_with = "false_or_string")]
    pub spk_is_dialect: BTreeMap<String, Option<String>>,
}

impl TalkerConfig {
    fn validate(&self) -> Result<()> {
        let cp = &self.code_predictor_config;
        if self.num_code_groups < 2 || self.num_code_groups != cp.num_code_groups {
            return Err(config_err("talker and predictor must agree on at least two codebooks".into()));
        }
        for (name, heads, kv) in [
            ("talker", self.num_attention_heads, self.num_key_value_heads),
            ("predictor", cp.num_attention_heads, cp.num_key_value_heads),
        ] {
            if heads == 0 || kv == 0 || !heads.is_multiple_of(kv) {
                return Err(config_err(format!("invalid {name} attention heads: {heads} query, {kv} key/value")));
            }
        }
        let controls = [
            self.codec_bos_id,
            self.codec_eos_token_id,
            self.codec_pad_id,
            self.codec_think_id,
            self.codec_nothink_id,
            self.codec_think_bos_id,
            self.codec_think_eos_id,
        ];
        for &id in controls.iter().chain(self.spk_id.values()).chain(self.codec_language_id.values()) {
            if id >= self.vocab_size {
                return Err(config_err(format!("codec control id {id} outside 0..{}", self.vocab_size)));
            }
        }
        for (name, key) in &self.spk_is_dialect {
            if let Some(dialect) = key
                && !self.codec_language_id.contains_key(dialect)
            {
                return ConfigSnafu {
                    message: format!("speaker {name} speaks dialect `{dialect}`, which `codec_language_id` lacks"),
                }
                .fail();
            }
            if !self.spk_id.contains_key(name) {
                return ConfigSnafu { message: format!("`spk_is_dialect` lists speaker {name}, `spk_id` does not") }
                    .fail();
            }
        }
        Ok(())
    }

    /// The decoder stack's [`Qwen3Config`]: every layer reads its geometry
    /// from here. `vocab_size` is 1 — the talker feeds the stack projections
    /// of its own `text_embedding` and `codec_embedding`, so the stack's
    /// table is a one-row placeholder that nothing reads.
    pub fn stack_config(&self, dtype: DType) -> Qwen3Config {
        Qwen3Config {
            vocab_size: 1,
            hidden_size: self.hidden_size,
            num_hidden_layers: self.num_hidden_layers,
            num_attention_heads: self.num_attention_heads,
            num_key_value_heads: self.num_key_value_heads,
            head_dim: self.head_dim,
            intermediate_size: self.intermediate_size,
            max_position_embeddings: self.max_position_embeddings,
            rms_norm_eps: self.rms_norm_eps,
            rope_theta: self.rope_theta,
            attention_bias: false,
            tie_word_embeddings: false,
            pad_token_id: self.codec_pad_id,
            dtype,
        }
    }

    /// The codec id of `speaker`, matched case-insensitively as the
    /// reference does.
    pub fn speaker_id(&self, speaker: &str) -> Result<usize> {
        self.spk_id
            .get(&speaker.to_lowercase())
            .copied()
            .ok_or_else(|| Error::Speaker { speaker: speaker.to_owned(), known: self.known(&self.spk_id) })
    }

    /// The reference's `get_supported_languages` excludes internal codec
    /// names containing `dialect`, even if no speaker currently uses them.
    fn is_public_language(name: &str) -> bool {
        !name.contains("dialect")
    }

    /// The codec id announcing `language` for `speaker`: `None` for `Auto`,
    /// which opens with `nothink`. A dialect cannot be requested directly;
    /// it replaces `Chinese` or `Auto` for the corresponding speaker.
    pub fn language_id(&self, language: &str, speaker: Option<&str>) -> Result<Option<usize>> {
        let name = language.to_lowercase();
        let mut id = if name == "auto" {
            None
        } else {
            let code = self.codec_language_id.get(&name).filter(|_| Self::is_public_language(&name));
            Some(
                *code
                    .ok_or_else(|| Error::Language { language: language.into(), known: self.languages().join(", ") })?,
            )
        };
        if let Some(dialect) = match name.as_str() {
            "auto" | "chinese" => {
                speaker.and_then(|s| self.spk_is_dialect.get(&s.to_lowercase())).and_then(Option::as_deref)
            }
            _ => None,
        } {
            id = Some(self.codec_language_id[dialect]);
        }
        Ok(id)
    }

    /// The languages the prompt can announce: `Auto` and every name in
    /// `codec_language_id` that is not a dialect.
    pub fn languages(&self) -> Vec<String> {
        let mut names: Vec<String> =
            self.codec_language_id.keys().filter(|name| Self::is_public_language(name)).cloned().collect();
        names.push("Auto".into());
        names
    }

    fn known(&self, map: &BTreeMap<String, usize>) -> String {
        map.keys().cloned().collect::<Vec<_>>().join(", ")
    }
}

/// `code_predictor_config`: the sub-talker, a 5-layer Qwen3 stack of the
/// Qwen3-Embedding-0.6B layer shape behind a `small_to_mtp_projection`.
#[derive(Clone, Debug, Deserialize)]
pub struct CodePredictorConfig {
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub intermediate_size: usize,
    pub max_position_embeddings: usize,
    pub rms_norm_eps: f64,
    pub rope_theta: f64,
    /// Rows of each of the 15 codec embeddings and columns of each of the
    /// 15 heads (2048).
    pub vocab_size: usize,
    pub num_code_groups: usize,
}

impl CodePredictorConfig {
    /// The stack's [`Qwen3Config`]; `vocab_size` is a one-row placeholder, as
    /// in [`TalkerConfig::stack_config`].
    pub fn stack_config(&self, dtype: DType) -> Qwen3Config {
        Qwen3Config {
            vocab_size: 1,
            hidden_size: self.hidden_size,
            num_hidden_layers: self.num_hidden_layers,
            num_attention_heads: self.num_attention_heads,
            num_key_value_heads: self.num_key_value_heads,
            head_dim: self.head_dim,
            intermediate_size: self.intermediate_size,
            max_position_embeddings: self.max_position_embeddings,
            rms_norm_eps: self.rms_norm_eps,
            rope_theta: self.rope_theta,
            attention_bias: false,
            tie_word_embeddings: false,
            pad_token_id: 0,
            dtype,
        }
    }
}

/// `generation_config.json`, with the reference wrapper's fallback defaults.
#[derive(Clone, Copy, Debug, Deserialize)]
#[serde(default)]
pub struct GenerationConfig {
    pub do_sample: bool,
    pub repetition_penalty: f32,
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: usize,
    pub subtalker_dosample: bool,
    pub subtalker_temperature: f32,
    pub subtalker_top_p: f32,
    pub subtalker_top_k: usize,
    /// Generation budget including the initial draw. At most `max_new_tokens - 1`
    /// complete frames (8192 draws in the published file, 11 minutes of audio).
    pub max_new_tokens: usize,
    /// EOS cannot end the generation before this many frames.
    pub min_new_tokens: usize,
}

impl Default for GenerationConfig {
    fn default() -> Self {
        Self {
            do_sample: true,
            repetition_penalty: 1.05,
            temperature: 0.9,
            top_p: 1.0,
            top_k: 50,
            subtalker_dosample: true,
            subtalker_temperature: 0.9,
            subtalker_top_p: 1.0,
            subtalker_top_k: 50,
            // The reference wrapper's own fallback when the file is absent.
            max_new_tokens: 2048,
            min_new_tokens: 2,
        }
    }
}

/// The speech tokenizer's `speech_tokenizer/config.json`, decode side.
#[derive(Clone, Debug, Deserialize)]
pub struct SpeechTokenizerConfig {
    /// Samples per codec frame (1920 at 12.5 Hz).
    pub decode_upsample_rate: usize,
    pub output_sample_rate: usize,
    pub decoder_config: DecoderConfig,
}

impl SpeechTokenizerConfig {
    pub fn from_json(path: &Path) -> Result<Self> {
        let json = std::fs::read_to_string(path).map_err(|e| config_err(format!("reading {}: {e}", path.display())))?;
        serde_json::from_str(&json).map_err(|e| config_err(format!("JSON parse error: {e}")))
    }
}

/// `decoder_config` of the speech tokenizer: the token → waveform decoder.
#[derive(Clone, Debug, Deserialize)]
pub struct DecoderConfig {
    /// Channels entering `pre_conv` and leaving it; the ConvNeXt blocks' width.
    pub latent_dim: usize,
    /// Channels the codebooks sum to (512).
    pub codebook_dim: usize,
    pub codebook_size: usize,
    /// Channels of the first `decoder` convolution (1536); each of the
    /// `upsample_rates` blocks halves them.
    pub decoder_dim: usize,
    /// The pre-transformer's width (512).
    pub hidden_size: usize,
    /// Its SwiGLU width (1024).
    pub intermediate_size: usize,
    pub head_dim: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub num_hidden_layers: usize,
    pub num_quantizers: usize,
    /// Codebooks of the `rvq_first` quantizer (1); the rest are `rvq_rest`.
    pub num_semantic_quantizers: usize,
    pub rms_norm_eps: f64,
    pub rope_theta: f64,
    /// Keys each transformer query sees before itself, itself included.
    pub sliding_window: usize,
    /// Upsampling of the `decoder` blocks, each with its own `SnakeBeta`
    /// block; the product is the frames → samples ratio together with
    /// `upsampling_ratios`.
    pub upsample_rates: Vec<usize>,
    /// Upsampling of the ConvNeXt stage (two 2× blocks: 12.5 Hz → 50 Hz).
    pub upsampling_ratios: Vec<usize>,
}

impl DecoderConfig {
    /// Samples per codec frame: `upsampling_ratios` × `upsample_rates` (1920).
    pub fn total_upsample(&self) -> usize {
        self.upsampling_ratios.iter().chain(&self.upsample_rates).product()
    }

    /// Channels after the `decoder` block of index `layer` (its transposed
    /// convolution halves them).
    pub fn decoder_dim_after(&self, layer: usize) -> usize {
        self.decoder_dim / (1 << (layer + 1))
    }
}

fn config_err(message: String) -> Error {
    ConfigSnafu { message }.build()
}

/// The reference's `spk_is_dialect`: `false`, or the dialect's name.
fn false_or_string<'de, D>(deserializer: D) -> std::result::Result<BTreeMap<String, Option<String>>, D::Error>
where
    D: Deserializer<'de>,
{
    use serde::de::Error;

    let raw = BTreeMap::<String, serde_json::Value>::deserialize(deserializer)?;
    raw.into_iter()
        .map(|(speaker, dialect)| {
            let dialect = match dialect {
                serde_json::Value::String(name) => Some(name),
                serde_json::Value::Bool(false) => None,
                other => {
                    return Err(D::Error::custom(format!(
                        "speaker {speaker}: `{other}` is neither a dialect nor false"
                    )));
                }
            };
            Ok((speaker, dialect))
        })
        .collect()
}
