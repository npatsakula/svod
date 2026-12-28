//! The pre-transformer: pre-norm layers of RoPE'd attention under a sliding
//! causal window and SwiGLU MLPs, each scaled per channel by a LayerScale,
//! between an input and an output projection. All `[B, T, C]`.

use svod_dtype::DType;
use svod_tensor::Tensor;
use svod_tensor::nn::{Linear, Module, RmsNorm, StateDict, get_tensor, prefixed};
use svod_tk::ops::{self, Attn, Rotary};

use crate::init::{Bias, fan_in_uniform, linear};
use crate::qwen3::Qwen3MLP;

use super::super::config::DecoderConfig;
use super::super::error::Result;

/// The reference's `layer_scale_initial_scale`.
const LAYER_SCALE_INITIAL: f64 = 0.01;

/// The projection `layer` applies to `[.., in]`.
fn project(layer: &Linear, x: &Tensor) -> Result<Tensor> {
    Ok(ops::linear(x, &layer.weight, ops::Linear { bias: layer.bias.as_ref(), ..Default::default() })?)
}

/// `Qwen3TTSTokenizerV2DecoderLayerScale`: a learned per-channel scale.
/// State-dict key: `scale`.
#[derive(Clone, Module)]
pub struct LayerScale {
    pub scale: Tensor,
}

impl LayerScale {
    fn new(channels: usize, dtype: DType) -> Self {
        Self { scale: Tensor::full(&[channels], LAYER_SCALE_INITIAL, dtype).contiguous() }
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        Ok(x.try_mul(&self.scale)?)
    }
}

/// `Qwen3TTSTokenizerV2DecoderAttention`: `head_dim`-wide heads, no projection
/// biases, causal, a key `j` visible to query `i` only while `i − j < window`.
///
/// `q_proj`, `k_proj` and `v_proj` read the same input, so their weights are
/// stacked into one `[(H + 2·Hkv)·Dh, D]` GEMM at load; the state dict keeps the
/// published four-key layout.
#[derive(Clone)]
pub struct Attention {
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    /// Keys each query sees before itself, itself included (`sliding_window`).
    pub window: usize,
    /// `q_proj.weight` over `k_proj.weight` over `v_proj.weight`.
    pub qkv_weight: Tensor,
    pub o_proj_weight: Tensor,
}

impl Attention {
    pub fn new(config: &DecoderConfig, dtype: DType) -> Self {
        let hidden = config.hidden_size;
        let (queries, kv) =
            (config.num_attention_heads * config.head_dim, config.num_key_value_heads * config.head_dim);
        Self {
            num_heads: config.num_attention_heads,
            num_kv_heads: config.num_key_value_heads,
            head_dim: config.head_dim,
            window: config.sliding_window,
            qkv_weight: fan_in_uniform(&[queries + 2 * kv, hidden], hidden, dtype.clone()),
            o_proj_weight: fan_in_uniform(&[hidden, queries], queries, dtype),
        }
    }

    /// Row extents of `qkv_weight`: `[q, k, v]`.
    fn qkv_rows(&self) -> [usize; 3] {
        [self.num_heads * self.head_dim, self.num_kv_heads * self.head_dim, self.num_kv_heads * self.head_dim]
    }

    /// `x`: `[B, T, D]` → `[B, T, D]`. `rope`: the `(cos, sin)` tables of the
    /// positions `0..T`, sequence-major `[1, T, 1, Dh/2]`.
    fn forward(&self, x: &Tensor, rope: &(Tensor, Tensor)) -> Result<Tensor> {
        let rope = Rotary {
            cos: &rope.0,
            sin: &rope.1,
            heads: self.num_heads + self.num_kv_heads,
            head_dim: self.head_dim,
            norm: None,
        };
        let qkv = ops::linear(x, &self.qkv_weight, ops::Linear { rope: Some(rope), ..Default::default() })?;
        // The band `[i − window + 1, i]`: `i − j < window`.
        let window = Some((self.window.saturating_sub(1), 0));
        let attn = ops::attention_packed(
            &qkv,
            self.num_heads,
            self.num_kv_heads,
            Attn { causal: true, window, ..Attn::default() },
        )?;
        // Heads are sequence-major, so merging them is a plain reshape.
        let merged = (self.num_heads * self.head_dim).into();
        let attn = attn.try_reshape([attn.dim(0)?, attn.dim(1)?, merged])?;
        Ok(ops::linear(&attn, &self.o_proj_weight, ops::Linear::default())?)
    }
}

impl Module for Attention {
    fn write_state(&self, prefix: &str, out: &mut StateDict) {
        let mut start = 0;
        for (name, rows) in ["q_proj.weight", "k_proj.weight", "v_proj.weight"].into_iter().zip(self.qkv_rows()) {
            out.insert(prefixed(prefix, name), self.qkv_weight.narrow(0, start, rows).expect("stacked qkv weight"));
            start += rows;
        }
        out.insert(prefixed(prefix, "o_proj.weight"), self.o_proj_weight.clone());
    }

    fn load_state_dict(&mut self, sd: &StateDict, prefix: &str) -> svod_tensor::error::Result<()> {
        let (q, k, v) = (
            get_tensor(sd, &prefixed(prefix, "q_proj.weight"))?,
            get_tensor(sd, &prefixed(prefix, "k_proj.weight"))?,
            get_tensor(sd, &prefixed(prefix, "v_proj.weight"))?,
        );
        // One buffer, as in `Qwen3MLP`: a lazy `cat` is re-read per part in the GEMM's K loop.
        self.qkv_weight = Tensor::cat(&[&q, &k, &v], 0)?.contiguous();
        self.qkv_weight.realize()?;
        self.o_proj_weight = get_tensor(sd, &prefixed(prefix, "o_proj.weight"))?;
        Ok(())
    }
}

/// `Qwen3TTSTokenizerV2DecoderTransformerLayer`:
/// `x + ls·attn(rmsnorm(x))`, then `y + ls·swiglu(rmsnorm(y))`.
/// State-dict keys: `input_layernorm.*`, `self_attn.*`, `self_attn_layer_scale.*`,
/// `post_attention_layernorm.*`, `mlp.*`, `mlp_layer_scale.*`.
#[derive(Clone, Module)]
pub struct TransformerLayer {
    pub input_layernorm: RmsNorm,
    #[module(key = "self_attn")]
    pub attention: Attention,
    pub self_attn_layer_scale: LayerScale,
    pub post_attention_layernorm: RmsNorm,
    pub mlp: Qwen3MLP,
    pub mlp_layer_scale: LayerScale,
}

impl TransformerLayer {
    pub fn new(config: &DecoderConfig, dtype: DType) -> Self {
        let rms = || RmsNorm::with_dims(config.hidden_size, config.rms_norm_eps, dtype.clone());
        let scale = || LayerScale::new(config.hidden_size, dtype.clone());
        Self {
            input_layernorm: rms(),
            attention: Attention::new(config, dtype.clone()),
            self_attn_layer_scale: scale(),
            post_attention_layernorm: rms(),
            mlp: Qwen3MLP::empty(config.hidden_size, config.intermediate_size, dtype.clone()),
            mlp_layer_scale: scale(),
        }
    }

    fn forward(&self, x: &Tensor, rope: &(Tensor, Tensor)) -> Result<Tensor> {
        let normed = ops::rms_norm(x, &self.input_layernorm.weight, self.input_layernorm.eps)?;
        let x = self.self_attn_layer_scale.forward(&self.attention.forward(&normed, rope)?)?.try_add(x)?;
        let normed = ops::rms_norm(&x, &self.post_attention_layernorm.weight, self.post_attention_layernorm.eps)?;
        Ok(self.mlp_layer_scale.forward(&self.mlp.forward(&normed)?)?.try_add(&x)?)
    }
}

/// `Qwen3TTSTokenizerV2DecoderTransformerModel`: `input_proj`, the layers, the
/// final norm and `output_proj`, all between `[B, T, latent_dim]`. State-dict
/// keys: `input_proj.*`, `layers.N.*`, `norm.weight`, `output_proj.*`.
#[derive(Clone, Module)]
pub struct PreTransformer {
    pub input_proj: Linear,
    pub layers: Vec<TransformerLayer>,
    pub norm: RmsNorm,
    pub output_proj: Linear,
    pub head_dim: usize,
    pub rope_theta: f64,
}

impl PreTransformer {
    pub fn new(config: &DecoderConfig, dtype: DType) -> Self {
        Self {
            input_proj: linear(config.latent_dim, config.hidden_size, Bias::FanIn, dtype.clone()),
            layers: (0..config.num_hidden_layers).map(|_| TransformerLayer::new(config, dtype.clone())).collect(),
            norm: RmsNorm::with_dims(config.hidden_size, config.rms_norm_eps, dtype.clone()),
            output_proj: linear(config.hidden_size, config.latent_dim, Bias::FanIn, dtype),
            head_dim: config.head_dim,
            rope_theta: config.rope_theta,
        }
    }

    /// The `(cos, sin)` RoPE tables of positions `0..positions`: sequence-major
    /// `[1, positions, 1, Dh/2]`, built per call — a chunk decodes from position 0.
    fn rope(&self, positions: usize, dtype: DType) -> Result<(Tensor, Tensor)> {
        let (cos, sin) = Tensor::rope_table(self.rope_theta, positions, self.head_dim, dtype)?;
        Ok((cos.try_transpose(1, 2)?, sin.try_transpose(1, 2)?))
    }

    pub(super) fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let rope = self.rope(x.dim_const(1)?, x.dtype())?;
        let h = self.layers.iter().try_fold(project(&self.input_proj, x)?, |h, layer| layer.forward(&h, &rope))?;
        project(&self.output_proj, &ops::rms_norm(&h, &self.norm.weight, self.norm.eps)?)
    }
}
