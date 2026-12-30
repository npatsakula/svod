//! GigaAM's `config.json`: the log-mel front end, the encoder, the two heads
//! with their decoders, the language conditioning, and the bounds the loaders
//! and the pipeline size by.
//!
//! Parsing mirrors what upstream's hydra instantiate does with the same file:
//! every encoder list may be a comma-separated string, a JSON list, or one
//! number standing for every stack, and an absent field takes the
//! constructor's default. Targets are dispatched on the leaf of `_target_`,
//! whose package path drifts between releases.

use std::collections::BTreeMap;
use std::fmt;
use std::num::{NonZeroU32, NonZeroUsize};
use std::path::Path;

use serde::Deserialize;
use serde::de::Error as _;
use serde_json::Value;
use snafu::ResultExt;
use svod_arch::ctc::{CtcDecoder, GreedyDecoder};
use svod_arch::rnnt::Vocabulary;

use super::error::{ConfigIoSnafu, ConfigSnafu, Error, Result};

/// The activation after the frontend's convolutions and before the
/// feed-forwards' output projections.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Activation {
    Silu,
    /// SwishR at those places and SwishL in the ConvNeXt block: upstream's default.
    Swish,
}

/// The model's shape and decoders, as `config.json` describes them.
#[derive(Clone, Debug)]
pub struct GigaAmConfig {
    pub sample_rate: NonZeroU32,
    pub n_mels: usize,
    pub n_fft: usize,
    pub hop_length: usize,
    pub win_length: usize,
    pub mel_center: bool,
    /// Mel frames per encoder frame.
    pub subsampling_factor: usize,
    /// The encoder's frame width, what every head reads.
    pub d_model: usize,
    pub encoder: ZapformerConfig,
    pub heads: HeadsConfig,
    pub language: Option<LanguageConfig>,
    /// The most mel frames an utterance may have.
    pub max_mel_frames: usize,
    /// The most encoder frames an utterance may have: the rotary tables' length.
    pub max_encoder_frames: usize,
    pub max_batch_size: usize,
}

#[derive(Clone, Debug)]
pub struct ZapformerConfig {
    /// The frame width into the first stack, out of the frontend and of the encoder.
    pub embed_dim: usize,
    pub frontend: FrontendConfig,
    pub stacks: Vec<StackConfig>,
    pub activation: Activation,
    /// How many frame positions the rotary tables hold.
    pub max_seq_len: usize,
}

impl ZapformerConfig {
    /// Layers over every stack.
    pub fn layers(&self) -> usize {
        self.stacks.iter().map(|stack| stack.layers).sum()
    }

    /// Least common multiple of every stack's downsampling factor (at least 1).
    pub fn lcm_downsample(&self) -> usize {
        self.stacks.iter().fold(1, |acc, stack| lcm(acc, stack.downsample.max(1)))
    }

    /// The elements of the largest attention's scores over `frames` encoder
    /// frames: `heads × frames²` at that stack's own rate.
    pub fn scores_len(&self, frames: usize) -> usize {
        self.stacks.iter().map(|stack| stack.heads * frames.div_ceil(stack.downsample.max(1)).pow(2)).max().unwrap_or(0)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FrontendConfig {
    /// The three convolutions' output channels.
    pub channels: [usize; 3],
    /// The first convolution and the ConvNeXt block see no later frame.
    pub causal: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StackConfig {
    /// How many encoder frames one of the stack's frames merges.
    pub downsample: usize,
    pub dim: usize,
    pub layers: usize,
    pub heads: usize,
    /// Each head's query, key and value width.
    pub head_dim: usize,
    /// The feed-forwards' hidden width, in units of `dim`.
    pub ffn_multiple: usize,
    /// The convolution module's kernel; 0 leaves the module and FFN2 out.
    pub conv_kernel: usize,
}

/// One of a checkpoint's two heads.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum HeadName {
    /// The formatted transcript.
    E2e,
    /// The normalised one.
    Raw,
}

impl HeadName {
    pub const ALL: [Self; 2] = [Self::E2e, Self::Raw];

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::E2e => "e2e",
            Self::Raw => "raw",
        }
    }

    pub const fn index(self) -> usize {
        self as usize
    }
}

impl fmt::Display for HeadName {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl AsRef<str> for HeadName {
    fn as_ref(&self) -> &str {
        self.as_str()
    }
}

/// The two heads, always of one kind.
#[derive(Clone, Debug)]
pub enum HeadsConfig {
    Ctc { e2e: CtcDecoder, raw: CtcDecoder },
    Rnnt { e2e: TransducerConfig, raw: TransducerConfig },
}

impl HeadsConfig {
    pub fn ctc(&self) -> Option<(&CtcDecoder, &CtcDecoder)> {
        match self {
            Self::Ctc { e2e, raw } => Some((e2e, raw)),
            Self::Rnnt { .. } => None,
        }
    }

    pub fn rnnt(&self) -> Option<(&TransducerConfig, &TransducerConfig)> {
        match self {
            Self::Ctc { .. } => None,
            Self::Rnnt { e2e, raw } => Some((e2e, raw)),
        }
    }

    /// Both RNN-T heads to change in place, or `None` for a CTC model.
    pub(crate) fn rnnt_mut(&mut self) -> Option<(&mut TransducerConfig, &mut TransducerConfig)> {
        match self {
            Self::Ctc { .. } => None,
            Self::Rnnt { e2e, raw } => Some((e2e, raw)),
        }
    }

    pub fn decoder(&self, head: HeadName) -> Option<&CtcDecoder> {
        let (e2e, raw) = self.ctc()?;
        Some(match head {
            HeadName::E2e => e2e,
            HeadName::Raw => raw,
        })
    }

    pub fn transducer(&self, head: HeadName) -> Option<&TransducerConfig> {
        let (e2e, raw) = self.rnnt()?;
        Some(match head {
            HeadName::E2e => e2e,
            HeadName::Raw => raw,
        })
    }
}

/// Source of an RNN-T head's piece vocabulary.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum VocabSource {
    /// Resolved vocabulary pieces; invariant: `vocab.len() + 1 == num_classes`.
    Resolved(Vocabulary),
    /// SentencePiece `.model` file name declared in `config.json`, not yet loaded from disk.
    ModelFile(String),
}

/// An RNN-T head with its greedy decoder.
#[derive(Clone, Debug)]
pub struct TransducerConfig {
    pub pred_hidden: usize,
    pub pred_rnn_layers: usize,
    pub joint_hidden: usize,
    /// `vocabulary.len() + 1`: the blank is the last class.
    pub num_classes: usize,
    pub max_symbols_per_step: NonZeroUsize,
    /// Resolved pieces or the SentencePiece `.model` file name awaiting load.
    pub vocab: VocabSource,
}

impl TransducerConfig {
    pub fn vocabulary(&self) -> Option<&Vocabulary> {
        match &self.vocab {
            VocabSource::Resolved(vocab) => Some(vocab),
            VocabSource::ModelFile(_) => None,
        }
    }

    pub fn tokenizer_file(&self) -> Option<&str> {
        match &self.vocab {
            VocabSource::ModelFile(name) => Some(name.as_str()),
            VocabSource::Resolved(_) => None,
        }
    }
}

#[derive(Clone, Debug)]
pub struct LanguageConfig {
    /// The codes a tag may name, each at its own slot of the embedding.
    pub languages: Vec<String>,
    /// The tag a model without one uses.
    pub default_tag: String,
    pub num_slots: usize,
    pub embedding_dim: usize,
    /// The layers, counted over every stack, whose output a language vector scales and shifts.
    pub film_layers: Vec<usize>,
    /// The late fusion's hidden width: an MLP over the encoder's output and the language vector.
    pub fusion_hidden: Option<usize>,
}

impl GigaAmConfig {
    /// Minimum mel-frame quantum: exact multiple of both the frontend's
    /// subsampling factor and every stack's downsampling factor (always at least 1).
    pub fn time_quantum(&self) -> usize {
        self.subsampling_factor.max(1).saturating_mul(self.encoder.lcm_downsample()).max(1)
    }

    /// Number of [`time_quantum`](Self::time_quantum) chunks covering
    /// `mel_frames` (always at least 1).
    pub fn mel_frames_to_quanta(&self, mel_frames: usize) -> usize {
        mel_frames.max(1).div_ceil(self.time_quantum())
    }

    pub fn from_json(path: &Path) -> Result<Self> {
        let data = std::fs::read_to_string(path).context(ConfigIoSnafu)?;
        let root: Value = serde_json::from_str(&data).context(ConfigSnafu)?;
        let cfg = root
            .get("cfg")
            .ok_or_else(|| invalid("config.json has no `cfg` object: only GigaAM v4 checkpoints are supported"))?;
        Self::from_raw(serde_json::from_value(cfg.clone()).context(ConfigSnafu)?)
    }

    fn from_raw(raw: RawCfg) -> Result<Self> {
        let pre = &raw.preprocessor;
        if let Some(scale) = pre.mel_scale.as_deref()
            && !scale.eq_ignore_ascii_case("htk")
        {
            return Err(invalid(format!("unsupported mel_scale {scale:?}: the front end is HTK")));
        }
        if pre.mel_norm.is_some() {
            return Err(invalid("unsupported mel_norm: the front end normalizes no mel filterbank"));
        }
        if pre.n_fft != pre.win_length {
            return Err(invalid(format!(
                "unsupported n_fft ({}) != win_length ({}): the front end needs equal lengths",
                pre.n_fft, pre.win_length
            )));
        }
        if !raw.heads.contains_key("e2e") || !raw.heads.contains_key("raw") {
            return Err(invalid("config.json needs the heads `e2e` and `raw`: an ssl checkpoint has none"));
        }

        let enc = raw.encoder;
        if enc.target.rsplit('.').next() != Some("ZapformerEncoder") {
            return Err(invalid(format!("unsupported encoder {:?}: Svod implements the Zapformer", enc.target)));
        }
        let activation = match enc.activation.as_deref().map(str::to_ascii_lowercase).as_deref() {
            None | Some("swish") => Activation::Swish,
            Some("silu") => Activation::Silu,
            Some(other) => return Err(invalid(format!("unsupported activation {other:?}"))),
        };
        // A chunked encoder's full-context mode is no mode: a dual-mode checkpoint
        // defaults to full context, any other to `chunk_size` when `causal`.
        let first_chunk = |value: &Value| value.as_i64().or_else(|| value.as_array()?.first()?.as_i64()).unwrap_or(-1);
        if !enc.dual_mode && enc.causal && first_chunk(&enc.chunk_size) > 0 {
            return Err(invalid("a chunked, streaming-only encoder: streaming is not supported yet"));
        }
        let downsamples = enc.downsampling_factor.0;
        if downsamples.is_empty() || downsamples.contains(&0) {
            return Err(invalid("downsampling_factor needs a positive factor per stack"));
        }
        let count = downsamples.len();
        let at = |list: List, what: &str| list.at(count, what);
        let dims = at(enc.encoder_dim, "encoder_dim")?;
        let layer_counts = at(enc.num_encoder_layers, "num_encoder_layers")?;
        let head_counts = at(enc.num_heads, "num_heads")?;
        if head_counts.contains(&0) {
            return Err(invalid("num_heads must be > 0 for every stack"));
        }
        let value_dims = at(enc.value_head_dim, "value_head_dim")?;
        let query_dims = match enc.query_head_dim {
            Some(list) => at(list, "query_head_dim")?,
            None => dims.iter().zip(&head_counts).map(|(dim, heads)| dim / heads).collect(),
        };
        let multiples = at(enc.feedforward_multiple, "feedforward_multiple")?;
        let kernels = at(enc.conv_params, "conv_params")?;
        let mut stacks = Vec::with_capacity(count);
        for i in 0..count {
            if query_dims[i] != value_dims[i] {
                return Err(invalid(format!(
                    "stack {i}: query_head_dim {} != value_head_dim {}; attention needs equal widths",
                    query_dims[i], value_dims[i]
                )));
            }
            stacks.push(StackConfig {
                downsample: downsamples[i],
                dim: dims[i],
                layers: layer_counts[i],
                heads: head_counts[i],
                head_dim: value_dims[i],
                ffn_multiple: multiples[i],
                conv_kernel: kernels[i],
            });
        }
        let embed_dim = enc.embed_dim.unwrap_or(dims[0]);
        if enc.in_channels != pre.features {
            return Err(invalid(format!(
                "encoder in_channels ({}) != preprocessor features ({})",
                enc.in_channels, pre.features
            )));
        }
        let channels: [usize; 3] = enc
            .frontend_channels
            .at(3, "frontend_channels")?
            .try_into()
            .map_err(|_| invalid("frontend_channels needs three"))?;
        let encoder = ZapformerConfig {
            embed_dim,
            frontend: FrontendConfig { channels, causal: enc.causal_frontend },
            stacks,
            activation,
            max_seq_len: enc.max_seq_len,
        };

        let decoding =
            |name: &str| raw.decodings.get(name).ok_or_else(|| invalid(format!("config has no `decodings.{name}`")));
        let e2e = parse_head(HeadName::E2e, &raw.heads["e2e"], decoding("e2e")?, embed_dim)?;
        let raw_head = parse_head(HeadName::Raw, &raw.heads["raw"], decoding("raw")?, embed_dim)?;
        let heads = match (e2e, raw_head) {
            (Head::Ctc(e2e), Head::Ctc(raw)) => HeadsConfig::Ctc { e2e, raw },
            (Head::Rnnt(e2e), Head::Rnnt(raw)) => HeadsConfig::Rnnt { e2e: *e2e, raw: *raw },
            _ => return Err(invalid("the heads `e2e` and `raw` are not of one kind")),
        };

        let layers = encoder.layers();
        let language = raw
            .language_conditioning
            .map(|conditioning| {
                let film = match &conditioning.film {
                    Some(film) if film.enabled => match film.placement.as_deref() {
                        Some("custom") => {
                            film.layers.clone().ok_or_else(|| invalid("film placement \"custom\" needs `layers`"))?
                        }
                        Some("all") => (0..layers).collect(),
                        None | Some("every_n") => {
                            if film.every_n == 0 {
                                return Err(invalid("film.every_n must be > 0"));
                            }
                            (film.every_n - 1..layers).step_by(film.every_n).collect()
                        }
                        Some(other) => {
                            return Err(invalid(format!(
                                "unknown film placement {other:?}: expected \"every_n\", \"all\", or \"custom\""
                            )));
                        }
                    },
                    _ => Vec::new(),
                };
                if film.iter().any(|&layer| layer >= layers) {
                    return Err(invalid(format!("film layers {film:?} run past the encoder's {layers} layers")));
                }
                if conditioning.num_slots <= conditioning.languages.len() {
                    return Err(invalid(format!(
                        "num_slots ({}) leaves no slot beside the {} languages",
                        conditioning.num_slots,
                        conditioning.languages.len()
                    )));
                }
                Ok(LanguageConfig {
                    default_tag: conditioning.default_tag.unwrap_or_else(|| "auto".into()),
                    languages: conditioning.languages,
                    num_slots: conditioning.num_slots,
                    embedding_dim: conditioning.embedding_dim,
                    film_layers: film,
                    fusion_hidden: conditioning.late_fusion.filter(|fusion| fusion.enabled).map(|fusion| fusion.hidden),
                })
            })
            .transpose()?;

        let max_encoder_frames = enc.max_seq_len * downsamples.iter().copied().min().unwrap_or(1);
        let config = Self {
            sample_rate: pre.sample_rate,
            n_mels: pre.features,
            n_fft: pre.n_fft,
            hop_length: pre.hop_length,
            win_length: pre.win_length,
            mel_center: pre.center,
            subsampling_factor: 4,
            d_model: embed_dim,
            encoder,
            heads,
            language,
            max_mel_frames: max_encoder_frames * 4,
            max_encoder_frames,
            max_batch_size: 32,
        };
        config.validate()?;
        Ok(config)
    }

    pub fn validate(&self) -> Result<()> {
        if self.n_mels < 7 {
            return Err(invalid(format!("n_mels ({}) must be >= 7 for two stride-2 3x3 convolutions", self.n_mels)));
        }
        if self.n_fft == 0 {
            return Err(invalid("n_fft must be > 0"));
        }
        if self.hop_length == 0 {
            return Err(invalid("hop_length must be > 0"));
        }
        if self.win_length == 0 {
            return Err(invalid("win_length must be > 0"));
        }
        if self.n_fft != self.win_length {
            return Err(invalid(format!(
                "unsupported n_fft ({}) != win_length ({}): the front end needs equal lengths",
                self.n_fft, self.win_length
            )));
        }
        if self.subsampling_factor == 0 {
            return Err(invalid("subsampling_factor must be > 0"));
        }
        if self.d_model == 0 {
            return Err(invalid("d_model must be > 0"));
        }
        if self.max_mel_frames == 0 {
            return Err(invalid("max_mel_frames must be > 0"));
        }
        if self.max_encoder_frames == 0 {
            return Err(invalid("max_encoder_frames must be > 0"));
        }
        if self.max_batch_size == 0 {
            return Err(invalid("max_batch_size must be > 0"));
        }
        if self.encoder.embed_dim == 0 {
            return Err(invalid("encoder.embed_dim must be > 0"));
        }
        if self.encoder.max_seq_len == 0 {
            return Err(invalid("encoder.max_seq_len must be > 0"));
        }
        if self.encoder.frontend.channels.contains(&0) {
            return Err(invalid("encoder.frontend.channels must all be > 0"));
        }
        if self.encoder.stacks.is_empty() {
            return Err(invalid("encoder.stacks must not be empty"));
        }
        let mut lcm_ds = 1usize;
        for (i, stack) in self.encoder.stacks.iter().enumerate() {
            if stack.downsample == 0 {
                return Err(invalid(format!("stack {i}: downsample must be > 0")));
            }
            lcm_ds = checked_lcm(lcm_ds, stack.downsample)
                .ok_or_else(|| invalid(format!("stack {i}: downsampling factor LCM overflows usize")))?;
            if stack.dim == 0 {
                return Err(invalid(format!("stack {i}: dim must be > 0")));
            }
            if stack.heads == 0 {
                return Err(invalid(format!("stack {i}: heads must be > 0")));
            }
            if stack.head_dim == 0 || !stack.head_dim.is_multiple_of(2) {
                return Err(invalid(format!(
                    "stack {i}: head_dim ({}) must be a positive even integer",
                    stack.head_dim
                )));
            }
            if stack.ffn_multiple == 0 {
                return Err(invalid(format!("stack {i}: ffn_multiple must be > 0")));
            }
            if stack.conv_kernel != 0 && stack.conv_kernel.is_multiple_of(2) {
                return Err(invalid(format!("stack {i}: conv_kernel ({}) must be 0 or odd", stack.conv_kernel)));
            }
        }
        if self.subsampling_factor.checked_mul(lcm_ds).is_none() {
            return Err(invalid("time_quantum (subsampling_factor * lcm_downsample) overflows usize"));
        }
        if let Some(language) = &self.language {
            if language.embedding_dim == 0 {
                return Err(invalid("language.embedding_dim must be > 0"));
            }
            if language.num_slots <= language.languages.len() {
                return Err(invalid(format!(
                    "num_slots ({}) leaves no slot beside the {} languages",
                    language.num_slots,
                    language.languages.len()
                )));
            }
            if language.fusion_hidden.is_some_and(|h| h == 0) {
                return Err(invalid("language.fusion_hidden must be > 0"));
            }
            let layers = self.encoder.layers();
            if language.film_layers.iter().any(|&layer| layer >= layers) {
                return Err(invalid(format!(
                    "film layers {:?} run past the encoder's {layers} layers",
                    language.film_layers
                )));
            }
            language.parse_tag(&language.default_tag)?;
        }
        match &self.heads {
            HeadsConfig::Ctc { e2e, raw } => {
                for (name, dec) in [(HeadName::E2e, e2e), (HeadName::Raw, raw)] {
                    if dec.total_vocab() < 2 {
                        return Err(invalid(format!("heads.{name}: total_vocab ({}) must be >= 2", dec.total_vocab())));
                    }
                }
            }
            HeadsConfig::Rnnt { e2e, raw } => {
                for (name, t) in [(HeadName::E2e, e2e), (HeadName::Raw, raw)] {
                    if t.pred_hidden == 0 {
                        return Err(invalid(format!("heads.{name}: pred_hidden must be > 0")));
                    }
                    if t.pred_rnn_layers == 0 {
                        return Err(invalid(format!("heads.{name}: pred_rnn_layers must be > 0")));
                    }
                    if t.joint_hidden == 0 {
                        return Err(invalid(format!("heads.{name}: joint_hidden must be > 0")));
                    }
                    if t.num_classes == 0 {
                        return Err(invalid(format!("heads.{name}: num_classes must be > 0")));
                    }
                    match &t.vocab {
                        VocabSource::Resolved(v) if v.len() + 1 != t.num_classes => {
                            return Err(invalid(format!(
                                "heads.{name}: vocabulary length + 1 ({}) != num_classes ({})",
                                v.len() + 1,
                                t.num_classes
                            )));
                        }
                        VocabSource::ModelFile(f) if f.is_empty() => {
                            return Err(invalid(format!("heads.{name}: tokenizer model file name must not be empty")));
                        }
                        _ => {}
                    }
                }
            }
        }
        Ok(())
    }
}

fn invalid(message: impl Into<String>) -> Error {
    Error::DecoderConfig { message: message.into() }
}

/// One head with its decoder, as `heads.<name>` and `decodings.<name>` describe them.
enum Head {
    Ctc(CtcDecoder),
    Rnnt(Box<TransducerConfig>),
}

fn parse_head(name: HeadName, head: &Value, decoding: &Value, embed_dim: usize) -> Result<Head> {
    let target = head["_target_"].as_str().unwrap_or_default();
    let options: Decoding = serde_json::from_value(decoding.clone()).context(ConfigSnafu)?;
    if target.contains("RNNTHead") {
        let head: RnntHead = serde_json::from_value(head.clone()).context(ConfigSnafu)?;
        let joint = head.joint;
        if !options.target.contains("RNNT") {
            return Err(invalid(format!("decodings.{name} is {:?} for an RNN-T head", options.target)));
        }
        if head.decoder.num_classes.is_some_and(|classes| classes != joint.num_classes) {
            return Err(invalid(format!("heads.{name}: decoder.num_classes != joint.num_classes")));
        }
        if joint.pred_hidden.is_some_and(|hidden| hidden != head.decoder.pred_hidden) {
            return Err(invalid(format!("heads.{name}: joint.pred_hidden != decoder.pred_hidden")));
        }
        if joint.enc_hidden != embed_dim {
            return Err(invalid(format!(
                "heads.{name}.joint.enc_hidden ({}) != the encoder width ({embed_dim})",
                joint.enc_hidden
            )));
        }
        if head.decoder.pred_hidden == 0 {
            return Err(invalid(format!("heads.{name}: pred_hidden must be > 0")));
        }
        if head.decoder.pred_rnn_layers == 0 {
            return Err(invalid(format!("heads.{name}: pred_rnn_layers must be > 0")));
        }
        if joint.joint_hidden == 0 {
            return Err(invalid(format!("heads.{name}: joint_hidden must be > 0")));
        }
        if joint.num_classes == 0 {
            return Err(invalid(format!("heads.{name}: num_classes must be > 0")));
        }
        let max_symbols_per_step = match options.max_symbols_per_step {
            Some(n) => NonZeroUsize::new(n)
                .ok_or_else(|| invalid(format!("decodings.{name}: max_symbols_per_step must be > 0")))?,
            None => NonZeroUsize::new(10).expect("10 > 0"),
        };
        let vocabulary: Vocabulary = options.vocabulary.unwrap_or_default().into();
        let vocab = if let Some(raw_path) = options.model_path.filter(|path| !path.is_empty()) {
            let file_name = Path::new(raw_path.trim())
                .file_name()
                .and_then(|n| n.to_str())
                .filter(|n| !n.is_empty() && *n != "." && *n != "..")
                .ok_or_else(|| invalid(format!("decodings.{name}: invalid model_path {raw_path:?}")))?;
            if !vocabulary.is_empty() && vocabulary.len() + 1 != joint.num_classes {
                return Err(invalid(format!(
                    "decodings.{name}: vocabulary length + 1 ({}) != num_classes ({}); the blank is the class after the vocabulary",
                    vocabulary.len() + 1,
                    joint.num_classes
                )));
            }
            VocabSource::ModelFile(file_name.to_string())
        } else {
            if vocabulary.len() + 1 != joint.num_classes {
                return Err(invalid(format!(
                    "decodings.{name}: vocabulary length + 1 ({}) != num_classes ({}); the blank is the class after the vocabulary",
                    vocabulary.len() + 1,
                    joint.num_classes
                )));
            }
            VocabSource::Resolved(vocabulary)
        };
        return Ok(Head::Rnnt(Box::new(TransducerConfig {
            pred_hidden: head.decoder.pred_hidden,
            pred_rnn_layers: head.decoder.pred_rnn_layers,
            joint_hidden: joint.joint_hidden,
            num_classes: joint.num_classes,
            max_symbols_per_step,
            vocab,
        })));
    }
    if target.contains("CTCHead") {
        let head: CtcHead = serde_json::from_value(head.clone()).context(ConfigSnafu)?;
        if head.feat_in != embed_dim {
            return Err(invalid(format!("heads.{name}.feat_in ({}) != the encoder width ({embed_dim})", head.feat_in)));
        }
        return Ok(Head::Ctc(ctc_decoder(name, &options, decoding, head.num_classes)?));
    }
    Err(invalid(format!("unsupported heads.{name} target {target:?}")))
}

/// The CTC decoder `decodings.<name>` describes: greedy over the block's
/// vocabulary, or a beam decoder over the same, whose options are the block.
fn ctc_decoder(name: HeadName, options: &Decoding, decoding: &Value, classes: usize) -> Result<CtcDecoder> {
    let target = options.target.as_str();
    let decoder = if target.contains("CTCGreedyDecoding") {
        CtcDecoder::Greedy(GreedyDecoder::new(options.vocabulary.clone().unwrap_or_default()))
    } else if target.contains("CTCBeamDecoding") {
        CtcDecoder::Beam(Box::new(serde_json::from_value(decoding.clone()).context(ConfigSnafu)?))
    } else {
        return Err(invalid(format!("decodings.{name} is {target:?} for a CTC head")));
    };
    if decoder.total_vocab() != classes {
        return Err(invalid(format!(
            "decodings.{name}: vocabulary length + 1 ({}) != num_classes ({classes}); the blank is the class after the vocabulary",
            decoder.total_vocab()
        )));
    }
    Ok(decoder)
}

// ─── Serde mirror structs (private) ───────────────────────────────────────

#[derive(Deserialize)]
struct RawCfg {
    preprocessor: RawPreprocessor,
    encoder: RawEncoder,
    #[serde(default)]
    heads: BTreeMap<String, Value>,
    #[serde(default)]
    decodings: BTreeMap<String, Value>,
    #[serde(default)]
    language_conditioning: Option<RawLanguage>,
}

#[derive(Deserialize)]
struct RawPreprocessor {
    features: usize,
    sample_rate: NonZeroU32,
    n_fft: usize,
    hop_length: usize,
    win_length: usize,
    #[serde(default = "default_true")]
    center: bool,
    #[serde(default)]
    mel_scale: Option<String>,
    #[serde(default)]
    mel_norm: Option<String>,
}

/// Upstream's `ZapformerEncoder` arguments. Fields the full-context forward
/// does not read (`window_size`, `chunk_window`, `dropout`, ...) are not mirrored.
#[derive(Deserialize)]
struct RawEncoder {
    #[serde(rename = "_target_")]
    target: String,
    #[serde(default = "default_in_channels")]
    in_channels: usize,
    #[serde(default)]
    embed_dim: Option<usize>,
    #[serde(default = "default_frontend_channels")]
    frontend_channels: List,
    #[serde(default)]
    causal_frontend: bool,
    #[serde(default)]
    causal: bool,
    #[serde(default)]
    dual_mode: bool,
    #[serde(default = "default_chunk_size")]
    chunk_size: Value,
    #[serde(default = "default_encoder_dim")]
    encoder_dim: List,
    #[serde(default = "default_num_encoder_layers")]
    num_encoder_layers: List,
    #[serde(default = "default_num_heads")]
    num_heads: List,
    #[serde(default)]
    query_head_dim: Option<List>,
    #[serde(default = "default_value_head_dim")]
    value_head_dim: List,
    #[serde(default = "default_feedforward_multiple")]
    feedforward_multiple: List,
    #[serde(default = "default_conv_params")]
    conv_params: List,
    #[serde(default = "default_downsampling_factor")]
    downsampling_factor: List,
    #[serde(default)]
    activation: Option<String>,
    #[serde(default = "default_max_seq_len")]
    max_seq_len: usize,
}

#[derive(Deserialize)]
struct RawLanguage {
    languages: Vec<String>,
    #[serde(default)]
    default_tag: Option<String>,
    embedding_dim: usize,
    num_slots: usize,
    #[serde(default)]
    film: Option<RawFilm>,
    #[serde(default)]
    late_fusion: Option<RawFusion>,
}

#[derive(Deserialize)]
struct RawFilm {
    #[serde(default = "default_true")]
    enabled: bool,
    #[serde(default = "default_every_n")]
    every_n: usize,
    #[serde(default)]
    placement: Option<String>,
    #[serde(default)]
    layers: Option<Vec<usize>>,
}

#[derive(Deserialize)]
struct RawFusion {
    #[serde(default = "default_true")]
    enabled: bool,
    #[serde(default = "default_fusion_hidden")]
    hidden: usize,
}

#[derive(Deserialize)]
struct CtcHead {
    feat_in: usize,
    num_classes: usize,
}

#[derive(Deserialize)]
struct RnntHead {
    decoder: RnntDecoder,
    joint: RnntJoint,
}

#[derive(Deserialize)]
struct RnntDecoder {
    pred_hidden: usize,
    pred_rnn_layers: usize,
    #[serde(default)]
    num_classes: Option<usize>,
}

#[derive(Deserialize)]
struct RnntJoint {
    enc_hidden: usize,
    joint_hidden: usize,
    num_classes: usize,
    #[serde(default)]
    pred_hidden: Option<usize>,
}

/// A head's `decodings.<name>`: the fields every decoding may carry, its target deciding which.
#[derive(Deserialize)]
struct Decoding {
    #[serde(rename = "_target_")]
    target: String,
    #[serde(default)]
    max_symbols_per_step: Option<usize>,
    #[serde(default)]
    vocabulary: Option<Vec<String>>,
    #[serde(default)]
    model_path: Option<String>,
}

/// A constructor's list argument: `"1,2,1"`, `[1, 2, 1]`, or one number for every stack.
struct List(Vec<usize>);

impl List {
    /// The list over `count` stacks: one number stands for every stack, else there are exactly `count`.
    fn at(self, count: usize, what: &str) -> Result<Vec<usize>> {
        match self.0.as_slice() {
            [one] => Ok(vec![*one; count]),
            values if values.len() == count => Ok(values.to_vec()),
            values => Err(invalid(format!("{what} lists {} values for {count} stacks", values.len()))),
        }
    }
}

impl<'de> Deserialize<'de> for List {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        let whole = |value: &Value| {
            value
                .as_u64()
                .and_then(|n| usize::try_from(n).ok())
                .ok_or_else(|| D::Error::custom("a non-negative integer"))
        };
        Ok(List(match Value::deserialize(deserializer)? {
            Value::Number(number) => vec![whole(&Value::Number(number))?],
            Value::String(text) => text
                .split(',')
                .map(|part| part.trim().parse::<usize>().map_err(D::Error::custom))
                .collect::<std::result::Result<_, _>>()?,
            Value::Array(values) => values.iter().map(whole).collect::<std::result::Result<_, _>>()?,
            _ => return Err(D::Error::custom("a number, a comma-separated string or a list of them")),
        }))
    }
}

fn default_true() -> bool {
    true
}
fn default_in_channels() -> usize {
    64
}
fn default_frontend_channels() -> List {
    List(vec![8, 32, 128])
}
fn default_encoder_dim() -> List {
    List(vec![320, 512, 768, 512])
}
fn default_num_encoder_layers() -> List {
    List(vec![6, 8, 14, 8])
}
fn default_num_heads() -> List {
    List(vec![4; 4])
}
fn default_value_head_dim() -> List {
    List(vec![96; 4])
}
fn default_feedforward_multiple() -> List {
    List(vec![4, 4, 3, 4])
}
fn default_conv_params() -> List {
    List(vec![31, 31, 15, 31])
}
fn default_downsampling_factor() -> List {
    List(vec![1, 2, 4, 2])
}
fn default_chunk_size() -> Value {
    Value::from(-1)
}
fn default_max_seq_len() -> usize {
    10000
}
fn default_every_n() -> usize {
    4
}
fn default_fusion_hidden() -> usize {
    2048
}

fn gcd(mut a: usize, mut b: usize) -> usize {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

fn checked_lcm(a: usize, b: usize) -> Option<usize> {
    let g = gcd(a, b);
    if g == 0 {
        return Some(0);
    }
    (a / g).checked_mul(b)
}

fn lcm(a: usize, b: usize) -> usize {
    checked_lcm(a, b).unwrap_or(usize::MAX)
}

/// Encoder frames `mel_frames` mel frames become under the frontend's two
/// stride-2 convolutions of kernel `kernel_size`: `(len + 1) / 2` each.
///
/// No frames give none; a sub-frame window clamps to one, not wraps.
pub(crate) fn subsampled_len(kernel_size: usize, mel_frames: usize) -> usize {
    let pad = (kernel_size - 1) / 2;
    let mut len = mel_frames;
    for _ in 0..2 {
        if len == 0 {
            return 0;
        }
        len = len.saturating_add(2 * pad).saturating_sub(kernel_size) / 2 + 1;
    }
    len
}
