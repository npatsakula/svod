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
use std::path::Path;

use serde::Deserialize;
use serde::de::Error as _;
use serde_json::Value;
use snafu::ResultExt;
use svod_arch::ctc::{CtcDecoder, GreedyDecoder};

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
    pub sample_rate: usize,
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

    /// The elements of the largest attention's scores over `frames` encoder
    /// frames: `heads × frames²` at that stack's own rate.
    pub fn scores_len(&self, frames: usize) -> usize {
        self.stacks.iter().map(|stack| stack.heads * frames.div_ceil(stack.downsample).pow(2)).max().unwrap_or(0)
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

/// An RNN-T head with its greedy decoder.
#[derive(Clone, Debug)]
pub struct TransducerConfig {
    pub pred_hidden: usize,
    pub pred_rnn_layers: usize,
    pub joint_hidden: usize,
    /// `vocabulary.len() + 1`: the blank is the last class.
    pub num_classes: usize,
    pub max_symbols_per_step: usize,
    /// Token strings by class; empty until a SentencePiece vocabulary is read over it.
    pub vocabulary: Vec<String>,
    /// The SentencePiece model the vocabulary is read from, by file name;
    /// `None` when the vocabulary is the config's own.
    pub tokenizer: Option<String>,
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
                        _ => (film.every_n.saturating_sub(1)..layers).step_by(film.every_n.max(1)).collect(),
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
        Ok(Self {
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
        })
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
        let vocabulary = options.vocabulary.unwrap_or_default();
        if !vocabulary.is_empty() && vocabulary.len() + 1 != joint.num_classes {
            return Err(invalid(format!(
                "decodings.{name}: vocabulary length + 1 ({}) != num_classes ({}); the blank is the class after the vocabulary",
                vocabulary.len() + 1,
                joint.num_classes
            )));
        }
        return Ok(Head::Rnnt(Box::new(TransducerConfig {
            pred_hidden: head.decoder.pred_hidden,
            pred_rnn_layers: head.decoder.pred_rnn_layers,
            joint_hidden: joint.joint_hidden,
            num_classes: joint.num_classes,
            max_symbols_per_step: options.max_symbols_per_step.unwrap_or(10),
            vocabulary,
            tokenizer: options.model_path.filter(|path| !path.is_empty()),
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
    sample_rate: usize,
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
