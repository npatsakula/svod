//! The speech tokenizer's decoder: the codec frames of `num_quantizers`
//! codebooks → a waveform at `total_upsample` samples per frame (24 kHz for
//! 12.5 Hz codes). The `decoder` half of `Qwen3TTSTokenizerV2Model`.
//!
//! Every stage is causal — sample `n` depends on frames `⌊n / upsample⌋` and
//! earlier only — so a prefix of the codes decodes to the prefix of the
//! waveform.

use std::path::Path;

use snafu::{ResultExt, ensure};
use svod_dtype::DType;
use svod_ir::{Op, SInt};
use svod_tensor::Tensor;
use svod_tensor::nn::{Module, StateDict};

use super::config::{DecoderConfig, HUB_REPO, SpeechTokenizerConfig};
use super::decode::validate_ids;
use super::error::{ConfigSnafu, DecodeSnafu, HubSnafu, Result};
use crate::state;

mod conv;
mod quantizer;
mod transformer;

pub use conv::{CausalConvNet, CausalTransConvNet, SnakeBeta};
use conv::{ConvNeXtBlock, DecoderBlock};
use quantizer::Quantizer;
#[cfg(test)]
pub(crate) use quantizer::sum_codebooks;
use transformer::PreTransformer;

/// Frames per chunk of [`SpeechDecoder::chunked_decode`], the reference's default.
pub const CHUNK_SIZE: usize = 300;

/// Frames before a chunk that it is decoded with, the reference's default.
pub const LEFT_CONTEXT: usize = 25;

/// The checkpoint's key prefix of every decoder weight, under the tokenizer's own.
const PREFIX: &str = "decoder";

/// The speech tokenizer's decoder, `decoder.*` of `speech_tokenizer/model.safetensors`.
#[derive(Clone, Module)]
pub struct SpeechDecoder {
    #[module(skip)]
    pub config: DecoderConfig,
    quantizer: Quantizer,
    pre_conv: CausalConvNet,
    pre_transformer: PreTransformer,
    /// `upsample.N`: `upsampling_ratios[N]`, a stride-`ratio` transposed
    /// convolution (`0`) and a ConvNeXt block (`1`).
    upsample: Vec<(CausalTransConvNet, ConvNeXtBlock)>,
    /// `decoder.0..6`: the first convolution, one [`DecoderBlock`] per
    /// `upsample_rates` entry, the last `SnakeBeta` and the one-channel convolution.
    decoder: Vec<DecoderStep>,
}

/// One entry of the reference's `decoder` list; the entry wraps its module, so
/// the module's keys are the entry's.
#[derive(Clone, Module)]
enum DecoderStep {
    Conv(CausalConvNet),
    Block(DecoderBlock),
    Snake(SnakeBeta),
}

impl DecoderStep {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        match self {
            Self::Conv(conv) => conv.forward(x),
            Self::Block(block) => block.forward(x),
            Self::Snake(snake) => snake.forward(x),
        }
    }
}

/// A chunk of [`SpeechDecoder::chunked_decode`]: frames `start..end`, decoded
/// with the `context` frames before them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Chunk {
    pub start: usize,
    pub context: usize,
    pub end: usize,
}

/// The chunks `frames` frames are decoded in. A chunk takes [`LEFT_CONTEXT`]
/// frames of left context, except the first, which takes none; the reference's
/// rule is `start − left_context > 0`, so a chunk starting within the context
/// takes every frame before it.
pub fn chunks(frames: usize) -> impl Iterator<Item = Chunk> {
    (0..frames).step_by(CHUNK_SIZE).map(move |start| Chunk {
        start,
        context: if start > LEFT_CONTEXT { LEFT_CONTEXT } else { start },
        end: (start + CHUNK_SIZE).min(frames),
    })
}

impl SpeechDecoder {
    /// The decoder of `config` at PyTorch's initial weights, in `dtype`.
    /// Both codebook groups and every upsampling stage must be nonempty.
    pub fn empty(config: &DecoderConfig, dtype: DType) -> Result<Self> {
        ensure!(
            (1..config.num_quantizers).contains(&config.num_semantic_quantizers)
                && config.codebook_size > 0
                && config.codebook_dim >= 2,
            ConfigSnafu { message: "decoder needs nonempty semantic and residual codebooks".to_string() }
        );
        let latent = config.latent_dim;
        let rates = &config.upsample_rates;
        ensure!(
            latent > 0
                && rates.iter().chain(&config.upsampling_ratios).all(|&r| r > 0)
                && rates.len() < usize::BITS as usize
                && config.decoder_dim >> rates.len() > 0,
            ConfigSnafu { message: "decoder needs positive strides and channels at every stage".to_string() }
        );
        let upsample = config
            .upsampling_ratios
            .iter()
            .map(|&ratio| {
                (
                    CausalTransConvNet::new(latent, latent, ratio, ratio, dtype.clone()),
                    ConvNeXtBlock::new(latent, dtype.clone()),
                )
            })
            .collect();
        let output_dim = config.decoder_dim >> rates.len();
        let mut decoder =
            vec![DecoderStep::Conv(CausalConvNet::new(latent, config.decoder_dim, 7, 1, 1, dtype.clone()))];
        decoder.extend(
            rates
                .iter()
                .enumerate()
                .map(|(i, &rate)| DecoderStep::Block(DecoderBlock::new(config.decoder_dim >> i, rate, dtype.clone()))),
        );
        decoder.extend([
            DecoderStep::Snake(SnakeBeta::new(output_dim, dtype.clone())),
            DecoderStep::Conv(CausalConvNet::new(output_dim, 1, 7, 1, 1, dtype.clone())),
        ]);
        Ok(Self {
            config: config.clone(),
            quantizer: Quantizer::new(config, dtype.clone()),
            pre_conv: CausalConvNet::new(config.codebook_dim, latent, 3, 1, 1, dtype.clone()),
            pre_transformer: PreTransformer::new(config, dtype.clone()),
            upsample,
            decoder,
        })
    }

    /// `decoder.*` of the speech tokenizer's checkpoint `sd` — its `encoder.*`
    /// half is not read — in `dtype`.
    pub fn from_state_dict(sd: &StateDict, config: &DecoderConfig, dtype: DType) -> Result<Self> {
        let scope = format!("{PREFIX}.");
        let own: StateDict =
            sd.iter().filter(|(key, _)| key.starts_with(&scope)).map(|(key, w)| (key.clone(), w.clone())).collect();
        let mut model = Self::empty(config, dtype.clone())?;
        model.load_state_dict(&state::cast_all(&own, dtype)?, PREFIX)?;
        Ok(model)
    }

    /// [`Self::from_state_dict`] of `speech_tokenizer/model.safetensors` at `path`.
    pub fn from_safetensors(path: &Path, config: &DecoderConfig, dtype: DType) -> Result<Self> {
        Self::from_state_dict(&state::load_safetensors(path)?, config, dtype)
    }

    /// The published checkpoint of [`HUB_REPO`] at `revision`: its geometry
    /// from `speech_tokenizer/config.json`, its weights from
    /// `speech_tokenizer/model.safetensors`.
    pub fn from_hub(revision: &str, dtype: DType) -> Result<Self> {
        let context = format!("{HUB_REPO}@{revision}");
        let repo = crate::hub::HubRepo::open(HUB_REPO, revision).context(HubSnafu { context: context.clone() })?;
        let file = |name: &str| repo.get(name).context(HubSnafu { context: format!("{context}/{name}") });
        let config = SpeechTokenizerConfig::from_json(&file("speech_tokenizer/config.json")?)?;
        Self::from_safetensors(&file("speech_tokenizer/model.safetensors")?, &config.decoder_config, dtype)
    }

    /// `codes`: integer `[B, num_quantizers, T]` → `[B, 1, T·upsample]` samples
    /// clamped to `[-1, 1]`. Concrete inputs must contain only IDs in
    /// `0..codebook_size`. Callers tracing symbolic inputs must enforce this
    /// range when supplying the graph's inputs.
    pub fn forward(&self, codes: &Tensor) -> Result<Tensor> {
        self.check_codes(codes)?;
        self.forward_chunk(codes)
    }

    /// The graph for a chunk whose IDs the caller has checked on the host.
    pub(super) fn forward_chunk(&self, codes: &Tensor) -> Result<Tensor> {
        self.check_shape(codes)?;
        let hidden = self.pre_conv.forward(&self.quantizer.decode(codes)?)?.try_transpose(1, 2)?;
        let mut hidden = self.pre_transformer.forward(&hidden)?.try_transpose(1, 2)?;
        for (conv, block) in &self.upsample {
            hidden = block.forward(&conv.forward(&hidden)?)?;
        }
        let mut wav = hidden;
        for step in &self.decoder {
            wav = step.forward(&wav)?;
        }
        Ok(wav.clamp().min(-1.0).max(1.0).call()?)
    }

    /// The reference's `decode`: [`Self::forward`] over [`CHUNK_SIZE`]-frame
    /// chunks, each decoded with its [`chunks`]'s left context and reduced to
    /// its own samples. The seams see `LEFT_CONTEXT` frames of history where
    /// the attention window reaches [`DecoderConfig::sliding_window`], so the
    /// result differs from [`Self::forward`] from the second chunk on.
    pub fn chunked_decode(&self, codes: &Tensor) -> Result<Tensor> {
        self.check_codes(codes)?;
        self.chunked_decode_validated(codes)
    }

    pub(super) fn chunked_decode_validated(&self, codes: &Tensor) -> Result<Tensor> {
        let upsample = self.config.total_upsample();
        let parts = chunks(codes.dim_const(2)?)
            .map(|Chunk { start, context, end }| -> Result<Tensor> {
                let wav = self.forward_chunk(&codes.narrow(2, start - context, end - start + context)?)?;
                Ok(wav.narrow(2, context * upsample, (end - start) * upsample)?)
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Tensor::cat(&parts.iter().collect::<Vec<_>>(), 2)?)
    }

    fn check_codes(&self, codes: &Tensor) -> Result<()> {
        self.check_shape(codes)?;
        // Free graph inputs have no values to inspect. Parameters inside
        // kernel bodies are local, not symbolic inputs of the decoder.
        if codes.dim(0)?.is_symbolic()
            || codes.uop().toposort_call_aware(false).iter().any(|u| matches!(u.op(), Op::Param(_) | Op::DefineVar(_)))
        {
            return Ok(());
        }
        validate_ids(&codes.cast(DType::Int64).to_vec::<i64>()?, self.config.codebook_size)
    }

    fn check_shape(&self, codes: &Tensor) -> Result<()> {
        let shape = codes.shape()?;
        let is_frames = shape.len() == 3
            && shape[1] == SInt::Const(self.config.num_quantizers)
            && shape[2].as_const().is_some_and(|t| t > 0);
        ensure!(
            codes.dtype().is_int() && is_frames,
            DecodeSnafu {
                message: format!(
                    "expected an integer [B, {}, T ≥ 1] tensor of codec frames, got {:?} {:?}",
                    self.config.num_quantizers,
                    codes.dtype(),
                    shape
                )
            }
        );
        Ok(())
    }
}
