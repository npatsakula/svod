//! The waveform side of the decoder: the causal convolutions, `SnakeBeta` and
//! the blocks the reference assembles from them. Each maps `[B, C, T]` to
//! `[B, C', T·s]`, reading inputs `⌊t / s⌋` and earlier only.

use snafu::ensure;
use svod_dtype::DType;
use svod_tensor::Tensor;
use svod_tensor::nn::{Conv1d, Layer, LayerNorm, Linear, Module, StateDict, get_tensor, prefixed};
use svod_tk::ops::{self, Act};

use crate::init::{Bias, conv1d, fan_in_uniform, linear};

use super::super::error::{DecodeSnafu, Result};

/// `Qwen3TTSTokenizerV2CausalConvNet`: a stride-one convolution padded with
/// `(k − 1)·d` zeros on the left and none on the right, so output `t` reads
/// inputs `t − (k − 1)·d, …, t` and the output is as long as the input.
/// State-dict keys: `conv.weight`, `conv.bias`.
#[derive(Clone, Module)]
pub struct CausalConvNet {
    pub conv: Conv1d,
}

impl CausalConvNet {
    /// `in_channels` counts every group together, as the convolution sees them.
    pub fn new(
        in_channels: usize,
        out_channels: usize,
        kernel: usize,
        dilation: usize,
        groups: usize,
        dtype: DType,
    ) -> Self {
        Self {
            conv: conv1d(in_channels / groups, out_channels, kernel, Bias::FanIn, dtype)
                .with_padding((((kernel - 1) * dilation) as isize, 0))
                .with_dilation(dilation)
                .with_groups(groups),
        }
    }

    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        Ok(self.conv.forward(x)?)
    }
}

/// `Qwen3TTSTokenizerV2CausalTransConvNet`: `ConvTranspose1d(in, out, k, s)`,
/// which writes `(T − 1)·s + k` samples for `T` inputs, cropped to the first
/// `T·s` (`k ≥ s`). Sample `q·s + r` of the output reads inputs `q − m` through
/// tap `r + m·s`: the taps of one residue `r` of the output index fall a frame
/// apart. State-dict keys: `conv.weight`, `conv.bias`.
#[derive(Clone)]
pub struct CausalTransConvNet {
    /// `conv.weight` `[in, out, k]` as the GEMM of [`Self::forward`] reads its
    /// rows: `weight[c, o, j]` at `[j, o, c]`, the kernel axis padded with zero
    /// taps to a multiple of the stride. One contiguous buffer, built at load:
    /// through a strided view of the checkpoint's layout the GEMM would gather.
    pub taps: Tensor,
    /// `conv.bias`, `[out]`.
    pub bias: Tensor,
    pub stride: usize,
    /// The kernel before the padding.
    pub kernel: usize,
}

impl CausalTransConvNet {
    pub fn new(in_channels: usize, out_channels: usize, kernel: usize, stride: usize, dtype: DType) -> Self {
        let fan_in = out_channels * kernel;
        Self {
            taps: fan_in_uniform(&[kernel.div_ceil(stride) * stride, out_channels, in_channels], fan_in, dtype.clone()),
            bias: fan_in_uniform(&[out_channels], fan_in, dtype),
            stride,
            kernel,
        }
    }

    /// `x`: `[B, in, T]` → `[B, out, T·s]`, as one GEMM: its rows are the taps,
    /// so it maps every frame through every tap at once — `k·T` frame maps,
    /// where the convolution over the zero-interleaved signal would make `s`
    /// times as many.
    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let stride = self.stride;
        ensure!(
            self.kernel >= stride,
            DecodeSnafu {
                message: format!(
                    "a causal transposed convolution needs a kernel of at least its stride, got k = {}, s = {stride}",
                    self.kernel
                )
            }
        );
        let (batch, frames) = (x.dim(0)?, x.dim(2)?);
        let (outputs, inputs) = (self.taps.dim_const(1)?, self.taps.dim_const(2)?);
        let taps = self.taps.dim_const(0)? / stride;
        let rows = self.taps.try_reshape([taps * stride * outputs, inputs])?;
        // `[B, tap, residue, out, frame]`: every tap's map of every frame.
        let maps =
            rows.matmul(x)?.try_reshape([batch.clone(), taps.into(), stride.into(), outputs.into(), frames.clone()])?;
        // Tap `m` of a residue lands `m` frames later than tap 0: delayed, zeros behind.
        let mut summed = maps.narrow(1, 0, 1)?;
        for tap in 1..taps {
            let delayed = maps
                .narrow(1, tap, 1)?
                .try_pad(&[(0, 0), (0, 0), (0, 0), (0, 0), (tap as isize, 0)])?
                .narrow(-1, 0, frames.clone())?;
            summed = summed.try_add(&delayed)?;
        }
        // `out[o, q·s + r]`: the residues of a frame interleave.
        let summed = summed.try_squeeze(Some(1))?.try_permute(&[0, 2, 3, 1])?;
        let summed = summed.try_reshape([batch, outputs.into(), frames * stride])?;
        Ok(summed.try_add(&self.bias.try_reshape([1, outputs, 1])?)?)
    }
}

impl Module for CausalTransConvNet {
    fn write_state(&self, prefix: &str, out: &mut StateDict) {
        let taps = self.taps.narrow(0, 0, self.kernel).expect("the kernel's taps");
        out.insert(prefixed(prefix, "conv.weight"), taps.try_permute(&[2, 1, 0]).expect("rank 3"));
        out.insert(prefixed(prefix, "conv.bias"), self.bias.clone());
    }

    fn load_state_dict(&mut self, sd: &StateDict, prefix: &str) -> svod_tensor::error::Result<()> {
        let weight = get_tensor(sd, &prefixed(prefix, "conv.weight"))?;
        self.kernel = weight.dim_const(2)?;
        let pad = (self.stride - self.kernel % self.stride) % self.stride;
        let padded = if pad == 0 { weight } else { weight.try_pad(&[(0, 0), (0, 0), (0, pad as isize)])? };
        self.taps = padded.try_permute(&[2, 1, 0])?.contiguous();
        self.taps.realize()?;
        self.bias = get_tensor(sd, &prefixed(prefix, "conv.bias"))?;
        Ok(())
    }
}

/// `SnakeBeta(x) = x + sin(x·e^α)² / (e^β + 1e-9)` per channel. `alpha` and
/// `beta` are the stored parameters, `[C]` each; the exponentials are the
/// reference's, taken at forward. State-dict keys: `alpha`, `beta`.
#[derive(Clone, Module)]
pub struct SnakeBeta {
    pub alpha: Tensor,
    pub beta: Tensor,
}

impl SnakeBeta {
    pub fn new(channels: usize, dtype: DType) -> Self {
        Self {
            alpha: Tensor::zeros(&[channels], dtype.clone()).contiguous(),
            beta: Tensor::zeros(&[channels], dtype).contiguous(),
        }
    }

    /// Realized: the convolution after it reads every sample once per output
    /// channel and tap, and would evaluate the transcendentals on each read.
    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let alpha = self.alpha.try_exp()?.try_reshape([1, -1, 1])?;
        let beta = self.beta.try_exp()?.try_add(1e-9f32)?.try_reshape([1, -1, 1])?;
        Ok(x.try_add(&x.try_mul(&alpha)?.sin()?.square().try_div(&beta)?)?.contiguous())
    }
}

/// `Qwen3TTSTokenizerV2DecoderDecoderResidualUnit`: `x + k1(SnakeBeta(k7_d(SnakeBeta(x))))`.
/// State-dict keys: `act1.*`, `conv1.conv.*`, `act2.*`, `conv2.conv.*`.
#[derive(Clone, Module)]
pub struct ResidualUnit {
    pub act1: SnakeBeta,
    pub conv1: CausalConvNet,
    pub act2: SnakeBeta,
    pub conv2: CausalConvNet,
}

impl ResidualUnit {
    pub fn new(channels: usize, dilation: usize, dtype: DType) -> Self {
        Self {
            act1: SnakeBeta::new(channels, dtype.clone()),
            conv1: CausalConvNet::new(channels, channels, 7, dilation, 1, dtype.clone()),
            act2: SnakeBeta::new(channels, dtype.clone()),
            conv2: CausalConvNet::new(channels, channels, 1, 1, 1, dtype),
        }
    }

    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let unit = self.conv2.forward(&self.act2.forward(&self.conv1.forward(&self.act1.forward(x)?)?)?)?;
        Ok(unit.try_add(x)?)
    }
}

/// One step of a [`DecoderBlock`]: the list is heterogeneous, so each entry
/// wraps its module and keeps the module's own keys.
#[derive(Clone, Module)]
pub enum BlockStep {
    Snake(SnakeBeta),
    Conv(CausalTransConvNet),
    Unit(ResidualUnit),
}

impl BlockStep {
    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        match self {
            Self::Snake(snake) => snake.forward(x),
            Self::Conv(conv) => conv.forward(x),
            Self::Unit(unit) => unit.forward(x),
        }
    }
}

/// `Qwen3TTSTokenizerV2DecoderDecoderBlock`: `SnakeBeta`, a `k = 2r` stride-`r`
/// transposed convolution down to half the channels, and a residual unit at
/// each dilation 1, 3 and 9: `T` samples at rate `r` become `T·r`. State-dict
/// keys: `block.{0..4}.*`.
#[derive(Clone, Module)]
pub struct DecoderBlock {
    pub block: Vec<BlockStep>,
}

impl DecoderBlock {
    pub fn new(in_channels: usize, rate: usize, dtype: DType) -> Self {
        let out_channels = in_channels / 2;
        Self {
            block: vec![
                BlockStep::Snake(SnakeBeta::new(in_channels, dtype.clone())),
                BlockStep::Conv(CausalTransConvNet::new(in_channels, out_channels, 2 * rate, rate, dtype.clone())),
                BlockStep::Unit(ResidualUnit::new(out_channels, 1, dtype.clone())),
                BlockStep::Unit(ResidualUnit::new(out_channels, 3, dtype.clone())),
                BlockStep::Unit(ResidualUnit::new(out_channels, 9, dtype)),
            ],
        }
    }

    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        self.block.iter().try_fold(x.clone(), |x, step| step.forward(&x))
    }
}

/// The reference's `nn.LayerNorm` epsilon inside the ConvNeXt block.
const CONVNEXT_EPS: f64 = 1e-6;

/// `Qwen3TTSTokenizerV2ConvNeXtBlock`: a depthwise causal `k7` convolution,
/// then over channels a `LayerNorm`, a GELU MLP of width `4·C`, and the
/// `gamma`-scaled result added to the input. State-dict keys: `dwconv.*`,
/// `norm.*`, `pwconv1.*`, `pwconv2.*`, `gamma`.
#[derive(Clone, Module)]
pub struct ConvNeXtBlock {
    pub dwconv: CausalConvNet,
    pub norm: LayerNorm,
    pub pwconv1: Linear,
    pub pwconv2: Linear,
    pub gamma: Tensor,
}

impl ConvNeXtBlock {
    pub fn new(channels: usize, dtype: DType) -> Self {
        Self {
            dwconv: CausalConvNet::new(channels, channels, 7, 1, channels, dtype.clone()),
            norm: LayerNorm::with_dims(channels, true, CONVNEXT_EPS, dtype.clone()),
            pwconv1: linear(channels, 4 * channels, Bias::FanIn, dtype.clone()),
            pwconv2: linear(4 * channels, channels, Bias::FanIn, dtype.clone()),
            gamma: Tensor::full(&[channels], 1e-6, dtype).contiguous(),
        }
    }

    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let h = self.dwconv.forward(x)?.try_transpose(1, 2)?;
        let h = ops::layer_norm(&h, &self.norm.weight, self.norm.bias.as_ref(), self.norm.eps)?;
        // `nn.GELU()`: the exact erf form, which `Act::Gelu` applies on every path.
        let h = ops::linear(
            &h,
            &self.pwconv1.weight,
            ops::Linear { act: Act::Gelu, bias: self.pwconv1.bias.as_ref(), ..Default::default() },
        )?;
        let h = ops::linear(
            &h,
            &self.pwconv2.weight,
            ops::Linear { bias: self.pwconv2.bias.as_ref(), ..Default::default() },
        )?;
        Ok(h.try_mul(&self.gamma)?.try_transpose(1, 2)?.try_add(x)?)
    }
}
