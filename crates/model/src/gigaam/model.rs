//! GigaAM: the Zapformer encoder under two heads of one kind, `e2e` and `raw`,
//! and the language conditioning a Multilingual checkpoint adds.
//!
//! [`GigaAm::load`] is where every loader ends: the checkpoint's keys are placed
//! in the model's layout and checked against a fresh model of the config, the
//! encoder's floats cast to one compute dtype (the heads and the language
//! conditioning stay f32, as upstream keeps them), and the SentencePiece
//! vocabularies read.

use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};

use svod_dtype::DType;
use svod_tensor::Tensor;
use svod_tensor::nn::Module;

use crate::audio::{EncoderBounds, MelConfig, MelScale, MelSpectrogram, PadMode};
use crate::hub::HubRepo;
use crate::sentencepiece;
use crate::state::{self, StateDict, scoped};

use super::Result;
use super::config::{GigaAmConfig, HeadName, HeadsConfig, TransducerConfig, VocabSource};
use super::ctc::CTCHead;
use super::error::Error;
use super::language::{Language, LanguageTag};
use super::remap::remap_checkpoint;
use super::rnnt::RnntHead;
use super::zapformer::Zapformer;

/// WER+RTF-tuned soft chunk target (seconds) for the GigaAM RN-T pipeline, tuned
/// on the v3 Conformer over the Russian benchmark and carried to v4 unreasured.
/// Short chunks cut the RN-T decoder's autoregressive skip-deletions (the
/// largest long-form WER win there) and keep the encoder's `max_t_mel` in the
/// 1024-frame power-of-two bucket. Tuned for both FireRed and Silero front-ends
/// — it is encoder/decoder-driven, so it is VAD-independent.
pub const TUNED_TARGET_SECS: f32 = 5.7;

/// The heads' SentencePiece models; `None` for a head whose vocabulary is the config's own.
#[derive(Clone, Copy, Debug, Default)]
pub struct Tokenizers<'a> {
    pub e2e: Option<&'a Path>,
    pub raw: Option<&'a Path>,
}

impl<'a> Tokenizers<'a> {
    pub fn new(e2e: Option<&'a Path>, raw: Option<&'a Path>) -> Self {
        Self { e2e, raw }
    }

    pub fn get(&self, head: HeadName) -> Option<&'a Path> {
        match head {
            HeadName::E2e => self.e2e,
            HeadName::Raw => self.raw,
        }
    }
}

/// GigaAM: one encoder under two heads of one kind.
#[derive(Clone, Module)]
pub struct GigaAm {
    #[module(skip)]
    pub config: GigaAmConfig,
    pub(crate) encoder: Zapformer,
    pub heads: Heads,
    /// The language conditioning under its current tag; `None` for a single-language checkpoint.
    pub language: Option<Language>,
}

/// Where a GigaAM checkpoint is read from. Built once per load, so the
/// variants' size disparity is irrelevant.
#[allow(clippy::large_enum_variant)]
#[derive(Clone, Debug)]
pub enum Checkpoint<'a> {
    /// A HuggingFace Hub repository at a branch or revision (`"rnnt"`, `"ctc"`):
    /// its `config.json`, its weights file and the SentencePiece models the
    /// config names.
    Hub { repo: &'a str, revision: &'a str },
    /// A directory holding the same files.
    Dir(&'a Path),
    /// A state dict in the model's own layout — a checkpoint's keys placed by
    /// the remap, or one this model wrote — under its config, with the
    /// SentencePiece models read over the vocabularies where there are any.
    StateDict { dict: &'a StateDict, config: GigaAmConfig, tokenizers: Tokenizers<'a> },
}

/// Compute dtype for the GigaAM encoder; the heads and language conditioning
/// stay f32, as upstream keeps them.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum EncoderDtype {
    #[default]
    F16,
    Bf16,
    F32,
}

impl EncoderDtype {
    pub const fn dtype(self) -> DType {
        match self {
            Self::F16 => DType::Float16,
            Self::Bf16 => DType::BFloat16,
            Self::F32 => DType::Float32,
        }
    }
}

impl From<EncoderDtype> for DType {
    fn from(value: EncoderDtype) -> Self {
        value.dtype()
    }
}

impl TryFrom<DType> for EncoderDtype {
    type Error = Error;

    fn try_from(dtype: DType) -> Result<Self> {
        if dtype == DType::Float16 {
            Ok(Self::F16)
        } else if dtype == DType::BFloat16 {
            Ok(Self::Bf16)
        } else if dtype == DType::Float32 {
            Ok(Self::F32)
        } else {
            Err(Error::EncoderDtype { dtype })
        }
    }
}

/// What a loader may choose: the name of the weights file a Hub revision or a
/// directory holds, and the dtype the encoder computes in — f16, bf16 or f32;
/// the heads and the language conditioning stay f32, as upstream keeps them.
#[derive(Clone, Debug, bon::Builder)]
pub struct LoadOpts {
    #[builder(default = LoadOpts::WEIGHTS.to_string())]
    pub weights: String,
    #[builder(default)]
    pub encoder_dtype: EncoderDtype,
}

impl LoadOpts {
    /// The weights file every published checkpoint holds.
    pub const WEIGHTS: &'static str = "model.safetensors";
}

impl Default for LoadOpts {
    fn default() -> Self {
        Self::builder().build()
    }
}

/// A checkpoint's two heads, always of one kind. One per model, so the RNN-T
/// variant's predictor state is held inline rather than boxed.
#[derive(Clone, Module)]
#[allow(clippy::large_enum_variant)]
pub enum Heads {
    Ctc { e2e: CTCHead, raw: CTCHead },
    Rnnt { e2e: RnntHead, raw: RnntHead },
}

impl Heads {
    /// Both CTC heads, or `None` for an RNN-T model.
    pub fn as_ctc(&self) -> Option<(&CTCHead, &CTCHead)> {
        match self {
            Self::Ctc { e2e, raw } => Some((e2e, raw)),
            Self::Rnnt { .. } => None,
        }
    }

    /// Both RNN-T heads, or `None` for a CTC model.
    pub fn as_rnnt(&self) -> Option<(&RnntHead, &RnntHead)> {
        match self {
            Self::Ctc { .. } => None,
            Self::Rnnt { e2e, raw } => Some((e2e, raw)),
        }
    }

    /// One CTC head by name.
    pub fn ctc(&self, head: HeadName) -> Option<&CTCHead> {
        let (e2e, raw) = self.as_ctc()?;
        Some(match head {
            HeadName::E2e => e2e,
            HeadName::Raw => raw,
        })
    }

    /// One RNN-T head by name.
    pub fn rnnt(&self, head: HeadName) -> Option<&RnntHead> {
        let (e2e, raw) = self.as_rnnt()?;
        Some(match head {
            HeadName::E2e => e2e,
            HeadName::Raw => raw,
        })
    }

    /// Both CTC heads over the encoder's frames `[B, T, E]`: their
    /// log-probabilities, each under its own scope, `heads.e2e` or `heads.raw`.
    pub(crate) fn forward_ctc(&self, frames: &Tensor) -> Result<(Tensor, Tensor)> {
        let (e2e, raw) = self.expect_ctc("the CTC heads")?;
        Ok((
            scoped("heads", || scoped("e2e", || e2e.forward(frames)))?,
            scoped("heads", || scoped("raw", || raw.forward(frames)))?,
        ))
    }

    pub(crate) fn expect_ctc(&self, ctx: &str) -> Result<(&CTCHead, &CTCHead)> {
        self.as_ctc()
            .ok_or_else(|| Error::DecoderConfig { message: format!("{ctx} needs CTC heads: this model's are RNN-T") })
    }

    fn with_random_weights(config: &GigaAmConfig) -> Result<Self> {
        Ok(match &config.heads {
            HeadsConfig::Ctc { e2e, raw } => Self::Ctc {
                e2e: CTCHead::empty(config.d_model, e2e.total_vocab()),
                raw: CTCHead::empty(config.d_model, raw.total_vocab()),
            },
            HeadsConfig::Rnnt { e2e, raw } => {
                Self::Rnnt { e2e: rnnt_head(config.d_model, e2e)?, raw: rnnt_head(config.d_model, raw)? }
            }
        })
    }

    fn from_state_dict(sd: &StateDict, config: &GigaAmConfig) -> Result<Self> {
        let prefix = |head: HeadName| format!("heads.{head}");
        // Every tensor is the model's shape before anything loads: `check_state` saw to it.
        let ctc = |head: HeadName, decoder: &svod_arch::ctc::CtcDecoder| -> Result<CTCHead> {
            let mut loaded = CTCHead::empty(config.d_model, decoder.total_vocab());
            loaded.load_state_dict(sd, &prefix(head))?;
            Ok(loaded)
        };
        let rnnt = |head: HeadName, transducer: &TransducerConfig| -> Result<RnntHead> {
            let mut loaded = rnnt_head(config.d_model, transducer)?;
            loaded.load_state_dict(sd, &prefix(head))?;
            // The loaded blank row: what the predictor starts every utterance from.
            loaded.predictor.prepare_for_inference()?;
            Ok(loaded)
        };
        Ok(match &config.heads {
            HeadsConfig::Ctc { e2e, raw } => Self::Ctc { e2e: ctc(HeadName::E2e, e2e)?, raw: ctc(HeadName::Raw, raw)? },
            HeadsConfig::Rnnt { e2e, raw } => {
                Self::Rnnt { e2e: rnnt(HeadName::E2e, e2e)?, raw: rnnt(HeadName::Raw, raw)? }
            }
        })
    }
}

impl GigaAm {
    /// Validate and parse `tag` for this model's language conditioning.
    pub fn parse_language(&self, tag: &str) -> Result<LanguageTag> {
        self.config
            .language
            .as_ref()
            .ok_or_else(|| Error::DecoderConfig { message: "this model has no language conditioning".into() })?
            .parse_tag(tag)
    }

    /// Apply a pre-validated [`LanguageTag`].
    pub fn with_language_tag(mut self, tag: LanguageTag) -> Result<Self> {
        let language = self
            .language
            .as_mut()
            .ok_or_else(|| Error::DecoderConfig { message: "this model has no language conditioning".into() })?;
        language.apply_tag(tag)?;
        Ok(self)
    }

    /// Use `tag` for the language conditioning: `"auto"`, a language code, or
    /// codes a speaker may share (`"ru-en"`).
    pub fn with_language(self, tag: impl Into<String>) -> Result<Self> {
        let parsed = self.parse_language(&tag.into())?;
        self.with_language_tag(parsed)
    }

    /// Minimum mel-frame quantum aligned with frontend subsampling and every stack's downsampling.
    pub fn time_quantum(&self) -> usize {
        self.config.time_quantum()
    }

    /// Encoder-derived sizing bounds for chunking and JIT buffer setup.
    pub fn encoder_bounds(&self) -> EncoderBounds {
        let cfg = &self.config;
        EncoderBounds::new(
            cfg.sample_rate,
            NonZeroUsize::new(cfg.hop_length).expect("validated hop_length > 0"),
            NonZeroUsize::new(cfg.subsampling_factor).expect("validated subsampling_factor > 0"),
            NonZeroUsize::new(cfg.max_mel_frames).expect("validated max_mel_frames > 0"),
        )
        .with_recommended_target_secs(self.recommended_chunk_secs())
    }

    /// Whether the encoder graph reads the language embedding tensor at runtime.
    pub(crate) fn uses_language_embedding(&self) -> bool {
        self.language.as_ref().is_some_and(|l| l.fusion.is_some())
            || self.encoder.stacks.iter().any(|s| s.film.iter().any(Option::is_some))
    }

    /// The log-mel front end this model's checkpoint was trained on.
    pub fn mel_spectrogram(&self) -> MelSpectrogram {
        let cfg = &self.config;
        MelSpectrogram::new(&MelConfig {
            sample_rate: cfg.sample_rate.get() as usize,
            n_fft: cfg.n_fft,
            hop_length: cfg.hop_length,
            win_length: cfg.win_length,
            n_mels: cfg.n_mels,
            center: cfg.mel_center,
            mel_scale: MelScale::Htk,
            periodic: true,
            pad_mode: PadMode::Reflect,
            preemphasis: None,
            log: MelSpectrogram::LOG,
        })
    }

    /// Recommended soft chunk-target duration (seconds) for this model, or `None`
    /// for greedy fill-to-max. RN-T benefits from the target-split (autoregressive
    /// skip-deletion); CTC (non-autoregressive) does not, so it returns `None`.
    pub fn recommended_chunk_secs(&self) -> Option<f32> {
        self.heads.as_rnnt().is_some().then_some(TUNED_TARGET_SECS)
    }

    /// The encoder's frames `[B, d_model, T]` in f32, with an explicit language
    /// embedding when supplied.
    pub fn encode_with_embedding(&self, mel: &Tensor, lengths: &Tensor, embedding: Option<&Tensor>) -> Result<Tensor> {
        let encoded = self.encoder.forward_batch(mel, lengths, embedding)?.cast(DType::Float32);
        match (self.language.as_ref(), embedding) {
            (Some(Language { fusion: Some(fusion), .. }), Some(embedding)) => fusion.forward(&encoded, embedding),
            _ => Ok(encoded),
        }
    }

    /// The encoder's frames `[B, d_model, T]` in f32, the language conditioning applied.
    pub fn encode(&self, mel: &Tensor, lengths: &Tensor) -> Result<Tensor> {
        self.encode_with_embedding(mel, lengths, self.language.as_ref().map(Language::vector))
    }

    /// From the Hub's `main` revision, the encoder in f16.
    pub fn from_hub(model_id: &str) -> Result<Self> {
        Self::load(Checkpoint::Hub { repo: model_id, revision: "main" }, LoadOpts::default())
    }

    /// From a Hub branch or revision (`"rnnt"`, `"ctc"`), the encoder in f16.
    pub fn from_hub_with_revision(model_id: &str, revision: &str) -> Result<Self> {
        Self::load(Checkpoint::Hub { repo: model_id, revision }, LoadOpts::default())
    }

    /// From a state dict in the model's own layout, the encoder in f16: the
    /// one loader that reads no file.
    pub fn from_state_dict(sd: &StateDict, config: GigaAmConfig, tokenizers: &Tokenizers<'_>) -> Result<Self> {
        Self::load(Checkpoint::StateDict { dict: sd, config, tokenizers: *tokenizers }, LoadOpts::default())
    }

    /// Where every loader ends. A checkpoint's keys are placed in the model's
    /// layout and the state checked against a fresh model of the config — key
    /// for key, shape for shape, f32 outside the encoder — before anything
    /// loads; the encoder's floats are all converted to `encoder_dtype`, so no
    /// f32 bias promotes reduced-precision activations before attention, and
    /// realized once, so no call re-casts them; the SentencePiece vocabularies
    /// are read over the config's.
    pub fn load(checkpoint: Checkpoint<'_>, opts: LoadOpts) -> Result<Self> {
        match checkpoint {
            Checkpoint::Hub { repo, revision } => {
                let repo = HubRepo::open(repo, revision)?;
                let config = GigaAmConfig::from_json(&repo.get("config.json")?)?;
                let weights = repo.get(&opts.weights)?;
                let tokenizer = |head| -> Result<Option<PathBuf>> {
                    Ok(match config.heads.transducer(head).and_then(|t| t.tokenizer_file()) {
                        Some(name) => Some(repo.get(name)?),
                        None => None,
                    })
                };
                let (e2e, raw) = (tokenizer(HeadName::E2e)?, tokenizer(HeadName::Raw)?);
                Self::from_file(&weights, &Tokenizers::new(e2e.as_deref(), raw.as_deref()), config, opts)
            }
            Checkpoint::Dir(dir) => {
                let config = GigaAmConfig::from_json(&dir.join("config.json"))?;
                let (e2e, raw) =
                    (tokenizer_path(dir, &config, HeadName::E2e), tokenizer_path(dir, &config, HeadName::Raw));
                Self::from_file(
                    &dir.join(&opts.weights),
                    &Tokenizers::new(e2e.as_deref(), raw.as_deref()),
                    config,
                    opts,
                )
            }
            Checkpoint::StateDict { dict, config, tokenizers } => {
                Self::assemble(dict, config, &tokenizers, opts.encoder_dtype)
            }
        }
    }

    /// A weights file beside the config it was trained with.
    fn from_file(weights: &Path, tokenizers: &Tokenizers<'_>, config: GigaAmConfig, opts: LoadOpts) -> Result<Self> {
        Self::assemble(&state::load_safetensors(weights)?, config, tokenizers, opts.encoder_dtype)
    }

    /// The state dict is the model's, the vocabularies read, the parts built.
    fn assemble(
        sd: &StateDict,
        mut config: GigaAmConfig,
        tokenizers: &Tokenizers<'_>,
        encoder_dtype: EncoderDtype,
    ) -> Result<Self> {
        config.validate()?;
        let sd = place_keys(sd, &config)?;
        // Before anything loads: the state is the model's, key for key and shape for shape.
        check_state(&Self::with_random_weights(config.clone())?.state_dict(""), &sd)?;
        let sd = cast_encoder(sd, encoder_dtype.dtype())?;
        let encoder = Zapformer::from_state_dict(&sd, &config)?;
        let heads = Heads::from_state_dict(&sd, &config)?;
        read_vocabularies(&mut config, tokenizers)?;
        let language = match &config.language {
            Some(language) => Some(Language::from_state_dict(&sd, language, config.d_model)?),
            None => None,
        };
        Ok(Self { config, encoder, heads, language })
    }

    /// A model with the config's shape and random weights under the default
    /// language tag: what a state dict is loaded into.
    pub fn with_random_weights(config: GigaAmConfig) -> Result<Self> {
        config.validate()?;
        let encoder = Zapformer::with_random_weights(&config)?;
        let heads = Heads::with_random_weights(&config)?;
        let language = config
            .language
            .as_ref()
            .map(|language| Language::with_random_weights(language, config.d_model))
            .transpose()?;
        Ok(Self { config, encoder, heads, language })
    }
}

/// An RNN-T head of a config's shape, its blank embedding row zeroed: what the
/// predictor starts an utterance from.
fn rnnt_head(enc_hidden: usize, transducer: &TransducerConfig) -> Result<RnntHead> {
    let mut head = RnntHead::empty(
        enc_hidden,
        transducer.pred_hidden,
        transducer.pred_rnn_layers,
        transducer.joint_hidden,
        transducer.num_classes,
    );
    head.predictor.prepare_for_inference()?;
    Ok(head)
}

/// `sd` against `template`, a fresh model's state: every key of the model's
/// there once, with its shape; and in f32 outside the encoder, which alone
/// takes the encoder dtype.
fn check_state(template: &StateDict, sd: &StateDict) -> Result<()> {
    let mismatch = |message: String| Error::CheckpointConfig { message };
    if let Some(key) = sd.keys().find(|key| !template.contains_key(*key)) {
        return Err(mismatch(format!("the state dict keeps {key:?}, which this model does not")));
    }
    for (key, want) in template {
        let Some(tensor) = sd.get(key) else { return Err(mismatch(format!("the state dict keeps no {key:?}"))) };
        let (got, want) = (tensor.dims()?, want.dims()?);
        if got != want {
            return Err(mismatch(format!("{key} is {got:?} in the state dict and {want:?} in the model")));
        }
        if !key.starts_with("encoder.") && tensor.dtype() != DType::Float32 {
            return Err(mismatch(format!(
                "{key} is {:?} in the state dict; outside the encoder computes f32",
                tensor.dtype()
            )));
        }
    }
    Ok(())
}

/// A state dict in the model's own layout: a checkpoint's keys are placed, one
/// already in the layout stays.
fn place_keys(sd: &StateDict, config: &GigaAmConfig) -> Result<StateDict> {
    if sd.keys().any(|key| key.starts_with("model.")) {
        return remap_checkpoint(sd.clone(), config);
    }
    if let Some(key) = sd.keys().find(|key| {
        key.starts_with("head.") || key.starts_with("encoder.layers") || key.starts_with("encoder.pre_encode")
    }) {
        return Err(Error::CheckpointConfig {
            message: format!("checkpoint key {key:?} is a GigaAM v1–v3 one: only v4 checkpoints are supported"),
        });
    }
    Ok(sd.clone())
}

/// The encoder's floats in `dtype`, realized once: a lazy cast would be re-run
/// by every call reading the weight.
fn cast_encoder(sd: StateDict, dtype: DType) -> Result<StateDict> {
    let mut casts = Vec::new();
    let sd = sd
        .into_iter()
        .map(|(key, tensor)| {
            let tensor = if key.starts_with("encoder.") && tensor.dtype().is_float() && tensor.dtype() != dtype {
                let cast = tensor.cast(dtype.clone()).contiguous();
                casts.push(cast.clone());
                cast
            } else {
                tensor
            };
            (key, tensor)
        })
        .collect();
    Tensor::realize_batch(&casts)?;
    Ok(sd)
}

/// Where a head's SentencePiece model is under `dir`: `None` for a char-wise head.
fn tokenizer_path(dir: &Path, config: &GigaAmConfig, head: HeadName) -> Option<PathBuf> {
    Some(dir.join(config.heads.transducer(head)?.tokenizer_file()?))
}

/// The vocabularies the RNN-T decoders spell classes with: the SentencePiece
/// models' pieces, where there are any, else the config's own.
fn read_vocabularies(config: &mut GigaAmConfig, tokenizers: &Tokenizers<'_>) -> Result<()> {
    let Some((e2e, raw)) = config.heads.rnnt_mut() else { return Ok(()) };
    for (head, transducer) in HeadName::ALL.into_iter().zip([e2e, raw]) {
        if let Some(path) = tokenizers.get(head) {
            let vocab = sentencepiece::load_vocab(path)
                .map_err(|e| Error::DecoderConfig { message: format!("{}: {e}", path.display()) })?;
            if vocab.len() + 1 != transducer.num_classes {
                return Err(Error::DecoderConfig {
                    message: format!(
                        "heads.{head}: vocabulary length + 1 ({}) != num_classes ({}); the blank is the class after the vocabulary",
                        vocab.len() + 1,
                        transducer.num_classes
                    ),
                });
            }
            transducer.vocab = VocabSource::Resolved(vocab);
        } else {
            match &transducer.vocab {
                VocabSource::Resolved(vocab) => {
                    if vocab.len() + 1 != transducer.num_classes {
                        return Err(Error::DecoderConfig {
                            message: format!(
                                "heads.{head}: vocabulary length + 1 ({}) != num_classes ({}); the blank is the class after the vocabulary",
                                vocab.len() + 1,
                                transducer.num_classes
                            ),
                        });
                    }
                }
                VocabSource::ModelFile(file_name) => {
                    return Err(Error::DecoderConfig {
                        message: format!("heads.{head}: SentencePiece model {file_name:?} was not provided"),
                    });
                }
            }
        }
    }
    Ok(())
}
