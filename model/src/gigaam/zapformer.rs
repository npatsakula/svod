//! GigaAM-v4's encoder, the Zapformer: a convolutional frontend, then residual
//! stacks of layers at one or two frame rates, then an output norm.
//!
//! The frontend convolves the log-mel three times (stride 2 after the first, so
//! an encoder frame is four mel frames, 40 ms) and projects to the encoder
//! width `E`. A stack takes its frames at the encoder rate and projects them
//! into its own width; one that downsamples takes `downsample` frames as one.
//! Its layer is `FFN → gated attention → (windowed convolution → FFN)` in a
//! quarter-strength residual, normed; the stack's output is its input plus the
//! projection's transpose over a weighted sum of the bypass and every layer's
//! output. Whatever the stacks, a frame comes out `E` wide.
//!
//! Attention's queries and keys are rotated by interleaved pairs at the
//! stack's own frame positions; its values and output are sigmoid-gated. The
//! convolution adds a weighted mean over the valid frames (the attention
//! window, which is the whole sequence in the full-context mode).
//!
//! State keys are the checkpoint's, regrouped: `frontend.*`, `stacks.{s}.*`
//! (`proj.weight`, `input_scale`, `residual_scales`, `film.{i}.*`,
//! `layers.{l}.*`), `rope.{r}.{cos,sin}` and `out_norm.{scale,eps}`.
//! Every origin scope is a state-key segment.

use svod_dtype::DType;
use svod_ir::SInt;
use svod_ir::origin::OriginScope;
use svod_tensor::Tensor;
use svod_tensor::nn::{Linear, Module, RmsNorm, StateDict, get_tensor, prefixed};
use svod_tk::ops::{self, Act, Attn, KeyMask};

use crate::init::{Bias, fan_in_uniform, linear, zeros};
use crate::state::{scoped, scoped_index};

use super::GigaAmConfig;
use super::config::{Activation, StackConfig, ZapformerConfig};
use super::error::Error;

type Result<T> = super::Result<T>;

/// `RMSNormTorch`'s epsilon.
const RMS_EPS: f64 = 1e-6;
/// The rotary tables' base.
const ROPE_BASE: f64 = 10000.0;
/// The standard deviation `OrthogonalLinear` is initialized at, which its scale undoes.
const WEIGHT_RMS: f64 = 0.3;
/// SwishR, the default checkpoints' activation: `silu(a·x − b) − c·x + d`.
const SWISH_R: (f32, f32, f32, f32) = (0.68320286, 0.31602, 0.0128980065, 0.13324858);
/// SwishL, the ConvNeXt block's.
const SWISH_L: (f32, f32, f32, f32) = (0.6395216, 2.0870407, 0.021007253, 0.23033164);

fn swish(x: &Tensor, (a, b, c, d): (f32, f32, f32, f32)) -> Result<Tensor> {
    let silu = x.try_mul(a)?.try_sub(b)?.silu()?;
    Ok(silu.try_sub(&x.try_mul(c)?)?.try_add(d)?)
}

impl Activation {
    /// After the frontend's convolutions, and before every feed-forward's and
    /// the convolution's output projection: SiLU, or SwishR.
    pub(crate) fn apply(self, x: &Tensor) -> Result<Tensor> {
        match self {
            Self::Silu => Ok(x.silu()?),
            Self::Swish => swish(x, SWISH_R),
        }
    }

    /// The ConvNeXt block's: SiLU, or SwishL.
    fn block(self, x: &Tensor) -> Result<Tensor> {
        match self {
            Self::Silu => Ok(x.silu()?),
            Self::Swish => swish(x, SWISH_L),
        }
    }

    /// `act(x·wᵀ + bias)` through `layer`, SiLU fused into the GEMM's epilogue.
    fn project(self, x: &Tensor, layer: &Linear) -> Result<Tensor> {
        let opts = ops::Linear { bias: layer.bias.as_ref(), ..ops::Linear::default() };
        match self {
            Self::Silu => Ok(ops::linear(x, &layer.weight, ops::Linear { act: Act::Silu, ..opts })?),
            Self::Swish => self.apply(&ops::linear(x, &layer.weight, opts)?),
        }
    }
}

/// A biased `Linear`'s own projection, unactivated.
fn project(x: &Tensor, layer: &Linear) -> Result<Tensor> {
    let opts = ops::Linear { bias: layer.bias.as_ref(), ..ops::Linear::default() };
    Ok(ops::linear(x, &layer.weight, opts)?)
}

// ---------------------------------------------------------------------------
// Frontend
// ---------------------------------------------------------------------------

/// A convolution's `weight` and `bias` under the checkpoint's own keys: a 4-D
/// `[out, in, rows, cols]` kernel, a 3-D `[out, in, kernel]` one running over
/// time alone.
#[derive(Clone, Module)]
pub(crate) struct Conv {
    pub weight: Tensor,
    pub bias: Tensor,
}

impl Conv {
    /// A square kernel over `input` channels, PyTorch's fan-in bias.
    fn empty(out: usize, input: usize, kernel: usize, dtype: DType) -> Self {
        let fan_in = input * kernel * kernel;
        Self {
            weight: fan_in_uniform(&[out, input, kernel, kernel], fan_in, dtype.clone()),
            bias: fan_in_uniform(&[out], fan_in, dtype),
        }
    }

    /// A 1×1 kernel's projection of the channels: `x [.., in] → [.., out]`.
    fn project(&self, x: &Tensor) -> Result<Tensor> {
        let (out, input) = (self.weight.dim_const(0)?, self.weight.dim_const(1)?);
        let opts = ops::Linear { bias: Some(&self.bias), ..ops::Linear::default() };
        Ok(ops::linear(x, &self.weight.try_reshape([out as isize, input as isize])?, opts)?)
    }

    /// The convolution of the padded `x [B, .., .., in]` (channels last) at
    /// `stride`: `[B, T', F', out]`, PyTorch's output extents. The sum over the
    /// kernel's taps, each a view of `x` at that offset times the kernel's
    /// slice there. A tap over several input channels is a GEMM over the
    /// pixels, the bias on the first and the sum so far in its epilogue; one
    /// over a single input channel, which every output channel reads (a stem,
    /// or depthwise), a product chain, summed in f32.
    ///
    /// Where the graph's convolution holds `[batch, in, out, T', F', k²]` —
    /// gigabytes of f16 for a batch of lanes — this holds views of the input.
    #[cfg(test)]
    pub(crate) fn forward(&self, x: &Tensor, stride: usize) -> Result<Tensor> {
        self.forward_with_time(x, stride, None)
    }

    pub(crate) fn forward_with_time(&self, x: &Tensor, stride: usize, out_t: Option<SInt>) -> Result<Tensor> {
        let [out, input, rows, cols] = match self.weight.dims()?.as_slice() {
            [out, input, rows, cols] => [*out, *input, *rows, *cols],
            [out, input, rows] => [*out, *input, *rows, 1],
            shape => panic!("a convolution kernel is [out, in, rows] or [out, in, rows, cols], not {shape:?}"),
        };
        let shape = [out, input, rows, cols].map(|d| d as isize);
        let weight = self.weight.try_reshape(shape)?;
        let (b, t_in, f_in, c_in) = (x.dim(0)?, x.dim(1)?, x.dim_const(2)?, x.dim_const(3)?);
        let f_out = f_in.checked_sub(cols).expect("the padding covers the kernel") / stride + 1;

        let (x, t_out) = if stride == 1 {
            let t_out = out_t.unwrap_or_else(|| &t_in - (rows - 1));
            (x.clone(), t_out)
        } else {
            let slack_f = (f_out * stride + cols - 1).saturating_sub(f_in);
            let (t_out, slack_t) = match t_in.as_const() {
                Some(n) => {
                    let padded = n.checked_sub(rows).expect("the padding covers the kernel");
                    let t_out_computed = padded / stride + 1;
                    if let Some(expected) = out_t
                        && expected.as_const() != Some(t_out_computed)
                    {
                        return Err(Error::EncoderConfig {
                            message: format!(
                                "conv out_t {expected} does not match concrete output length {t_out_computed}"
                            ),
                        });
                    }
                    let slack_t = (t_out_computed * stride + rows - 1).saturating_sub(n);
                    (SInt::Const(t_out_computed), slack_t)
                }
                None => {
                    let t_out = match out_t {
                        Some(t_out) => t_out,
                        None => {
                            let base = &t_in - (rows - 1);
                            let (scale, var) = base.factor_positive_scale().ok_or_else(|| Error::EncoderConfig {
                                message: "expected symbolic time axis in strided convolution".into(),
                            })?;
                            if !scale.is_multiple_of(stride) {
                                return Err(Error::EncoderConfig {
                                    message: format!(
                                        "symbolic time scale {scale} is not divisible by conv stride {stride}"
                                    ),
                                });
                            }
                            SInt::Symbolic(var) * (scale / stride)
                        }
                    };
                    if let (Some(t_in_max), Some(t_out_max)) = (t_in.vmax(), t_out.vmax()) {
                        let required =
                            t_out_max.checked_mul(stride).and_then(|v| v.checked_add(rows - 1)).ok_or_else(|| {
                                Error::EncoderConfig {
                                    message: "strided convolution output extent overflows usize".into(),
                                }
                            })?;
                        if required > t_in_max {
                            return Err(Error::EncoderConfig {
                                message: format!(
                                    "symbolic strided convolution requires time extent {required} (t_out_vmax={t_out_max}, stride={stride}, rows={rows}) > t_in_vmax={t_in_max}"
                                ),
                            });
                        }
                    } else {
                        return Err(Error::EncoderConfig {
                            message: "symbolic strided convolution requires bounded time extents".into(),
                        });
                    }
                    (t_out, 0)
                }
            };
            let x = if slack_t == 0 && slack_f == 0 {
                x.clone()
            } else {
                x.try_pad(&[(0, 0), (0, slack_t as isize), (0, slack_f as isize), (0, 0)])?
            };
            (x, t_out)
        };

        let mut sum: Option<Tensor> = None;
        for row in 0..rows {
            for col in 0..cols {
                let raw_view = if stride == 1 {
                    x.narrow(1, row, t_out.clone())?.narrow(2, col, f_out)?
                } else {
                    offset(&x, [row, col], stride, &b, &t_out, f_out, c_in)?
                };
                let view = raw_view.cast(if input == 1 { DType::Float32 } else { x.dtype() });
                let weight = weight.narrow(2, row, 1)?.narrow(3, col, 1)?;
                sum = Some(if input == 1 {
                    let kernel = weight.try_reshape([1, 1, 1, out as isize])?.cast(DType::Float32);
                    let product = view.try_mul(&kernel)?;
                    match sum.take() {
                        Some(sum) => product.try_add(sum)?,
                        None => product.try_add(self.bias.cast(DType::Float32))?,
                    }
                } else {
                    let opts = ops::Linear {
                        bias: sum.is_none().then_some(&self.bias),
                        residual: sum.as_ref(),
                        ..ops::Linear::default()
                    };
                    let y =
                        ops::linear(&view.contiguous(), &weight.try_reshape([out as isize, input as isize])?, opts)?;
                    if svod_ir::UOp::realized_capacity_base(&y.uop()).is_some() { y } else { y.contiguous() }
                });
            }
        }
        Ok(sum.expect("a kernel has a tap").cast(x.dtype()))
    }
}

/// What a convolution's outputs read at one kernel offset: every `stride`-th
/// frame and bin of the padded `x [B, .., .., Cin]` from `at` on, as
/// `[B, T', F', Cin]`. A crop, a split of both axes into whole strides and a
/// crop of each stride's first step: a view.
fn offset(
    x: &Tensor,
    at: [usize; 2],
    stride: usize,
    b: &SInt,
    t_out: &SInt,
    f_out: usize,
    cin: usize,
) -> Result<Tensor> {
    let strides =
        [b.clone(), t_out.clone(), SInt::Const(stride), SInt::Const(f_out), SInt::Const(stride), SInt::Const(cin)];
    let first =
        [None, None, Some((SInt::Const(0), SInt::Const(1))), None, Some((SInt::Const(0), SInt::Const(1))), None];
    let cropped = x.narrow(1, at[0], t_out * stride)?.narrow(2, at[1], f_out * stride)?;
    Ok(cropped.try_reshape(strides)?.try_shrink(first)?.try_reshape([
        b.clone(),
        t_out.clone(),
        SInt::Const(f_out),
        SInt::Const(cin),
    ])?)
}

/// A `kernel`'s time padding of the frontend's frames: the kernel's whole
/// reach to the left and none to the right when causal, else half each way.
fn time_padding(kernel: usize, causal: bool) -> (isize, isize) {
    let kernel = kernel as isize;
    if causal { (kernel - 1, 0) } else { (kernel / 2, kernel / 2) }
}

/// The ConvNeXt block: a depthwise convolution, then pointwise
/// `c → 3c → act → c`, in a residual.
#[derive(Clone, Module)]
pub(crate) struct ConvNeXt {
    pub depthwise_conv: Conv,
    pub pointwise_conv1: Conv,
    pub pointwise_conv2: Conv,
}

impl ConvNeXt {
    fn forward(&self, x: &Tensor, activation: Activation, causal: bool) -> Result<Tensor> {
        let kernel = self.depthwise_conv.weight.dim_const(2)?;
        let half = kernel as isize / 2;
        let out_t = x.dim(1)?;
        let padded = x.try_pad(&[(0, 0), time_padding(kernel, causal), (half, half), (0, 0)])?;
        let y = scoped("depthwise_conv", || self.depthwise_conv.forward_with_time(&padded, 1, Some(out_t)))?;
        let wide = scoped("pointwise_conv1", || self.pointwise_conv1.project(&y))?;
        let activated = activation.block(&wide)?;
        scoped("pointwise_conv2", || Ok(self.pointwise_conv2.project(&activated)?.try_add(x)?))
    }
}

/// The frontend: three convolutions over the log-mel, a ConvNeXt block, and
/// the projection to the encoder width. It keeps its frames channels last,
/// `[B, time, bin, channel]`, where a convolution's tap is a view.
#[derive(Clone, Module)]
pub(crate) struct Frontend {
    pub conv1: Conv,
    pub conv2: Conv,
    pub conv3: Conv,
    pub convnext: ConvNeXt,
    pub out: Linear,
    /// The first convolution and the block's see no later frame: left-only time padding.
    causal: bool,
    #[module(skip)]
    activation: Activation,
}

impl Frontend {
    fn empty(config: &ZapformerConfig, n_mels: usize, dtype: DType) -> Self {
        let [c1, c2, c3] = config.frontend.channels;
        // The first convolution keeps a frame per mel frame; the other two
        // halve the frames and lose two bins each.
        let bins = (n_mels - 3) / 2 + 1;
        let bins = (bins - 3) / 2 + 1;
        let square = |out: usize, input: usize| Conv::empty(out, input, 3, dtype.clone());
        Self {
            conv1: square(c1, 1),
            conv2: square(c2, c1),
            conv3: square(c3, c2),
            convnext: ConvNeXt {
                depthwise_conv: Conv::empty(c3, 1, if config.frontend.causal { 3 } else { 7 }, dtype.clone()),
                pointwise_conv1: Conv::empty(3 * c3, c3, 1, dtype.clone()),
                pointwise_conv2: Conv::empty(c3, 3 * c3, 1, dtype.clone()),
            },
            out: linear(c3 * bins, config.embed_dim, Bias::FanIn, dtype),
            causal: config.frontend.causal,
            activation: config.activation,
        }
    }

    /// The log-mel `mel [B, n_mels, T]` over `lengths [B]` valid mel frames, as
    /// `[B, T/4, E]` (zero past a length) and the frame counts.
    pub fn forward(&self, mel: &Tensor, lengths: &Tensor) -> Result<(Tensor, Tensor)> {
        const FRONTEND_SUBSAMPLING: usize = 2 * 2;
        let mut lengths = lengths.clone();
        let mut x = mel.try_transpose(-1, -2)?.cast(self.out.weight.dtype());
        let symbolic_t = match x.dim(1)? {
            SInt::Const(_) => None,
            ref t => {
                let (scale, var) = t.factor_positive_scale().ok_or_else(|| Error::EncoderConfig {
                    message: "expected symbolic time axis in frontend".into(),
                })?;
                if !scale.is_multiple_of(FRONTEND_SUBSAMPLING) {
                    return Err(Error::EncoderConfig {
                        message: format!("symbolic mel time scale {scale} must be divisible by {FRONTEND_SUBSAMPLING}"),
                    });
                }
                Some((scale, var))
            }
        };
        // Padded frames are zeroed before and after every convolution: the
        // log-mel of zero-padded audio is its floor, not zero, and may not leak
        // into a shorter lane's valid frames.
        let mask = |x: &Tensor, lengths: &Tensor| -> Result<Tensor> {
            let (b, t) = (x.dim(0)?, x.dim(1)?);
            let ones = std::iter::repeat_n(SInt::Const(1), x.ndim()? - 2);
            let shape: Vec<SInt> = [b, t.clone()].into_iter().chain(ones).collect();
            let valid = Tensor::sequence_mask_dynamic(lengths, &t)?.cast(x.dtype()).try_reshape(shape)?;
            Ok(x.try_mul(&valid)?)
        };
        let half = |conv: &Conv| -> Result<(isize, isize)> {
            let half = conv.weight.dim_const(2)? as isize / 2;
            Ok((half, half))
        };
        // One channel, the log-mel's; a bin's neighbours on both sides.
        let kernel = self.conv1.weight.dim_const(2)?;
        let conv1_t = x.dim(1)?;
        x = mask(&x.try_unsqueeze(-1)?, &lengths)?;
        x = x.try_pad(&[(0, 0), time_padding(kernel, self.causal), half(&self.conv1)?, (0, 0)])?;
        x = mask(
            &self.activation.apply(&scoped("conv1", || self.conv1.forward_with_time(&x, 1, Some(conv1_t)))?)?,
            &lengths,
        )?;
        for (idx, (name, conv)) in [("conv2", &self.conv2), ("conv3", &self.conv3)].into_iter().enumerate() {
            // Every second frame and bin: the kernel's reach in time, none in a bin.
            x = x.try_pad(&[(0, 0), half(conv)?, (0, 0), (0, 0)])?;
            let out_t = symbolic_t.as_ref().map(|(scale, var)| SInt::Symbolic(var.clone()) * (scale >> (idx + 1)));
            x = self.activation.apply(&scoped(name, || conv.forward_with_time(&x, 2, out_t))?)?;
            lengths = lengths.try_add(1i32)?.try_div(2i32)?;
            x = mask(&x, &lengths)?;
        }
        x = scoped("convnext", || self.convnext.forward(&x, self.activation, self.causal))?;
        // Channels and bins side by side, channels first: the projection's input.
        let (b, t, f, c) = (x.dim(0)?, x.dim(1)?, x.dim_const(2)?, x.dim_const(3)?);
        let x = x.try_permute(&[0, 1, 3, 2])?.try_reshape([b, t, SInt::Const(c * f)])?;
        let x = scoped("out", || project(&x, &self.out))?;
        Ok((mask(&x, &lengths)?, lengths))
    }
}

// ---------------------------------------------------------------------------
// Blocks
// ---------------------------------------------------------------------------

#[derive(Clone, Module)]
pub(crate) struct FeedForward {
    pub in_proj: Linear,
    pub out_proj: Linear,
}

impl FeedForward {
    fn empty(dim: usize, multiple: usize, dtype: DType) -> Self {
        let wide = dim * multiple;
        Self { in_proj: linear(dim, wide, Bias::FanIn, dtype.clone()), out_proj: linear(wide, dim, Bias::FanIn, dtype) }
    }

    /// `residual + out_proj(act(in_proj(x)))`, the add in the second GEMM's epilogue.
    fn forward(&self, x: &Tensor, activation: Activation, residual: &Tensor) -> Result<Tensor> {
        let wide = scoped("in_proj", || activation.project(x, &self.in_proj))?;
        let opts =
            ops::Linear { bias: self.out_proj.bias.as_ref(), residual: Some(residual), ..ops::Linear::default() };
        Ok(scoped("out_proj", || ops::linear(&wide, &self.out_proj.weight, opts))?)
    }
}

/// Multi-head attention over an RMS-normalized input. The queries and keys are
/// a projection of the layer's input, rotated by interleaved pairs; the values
/// and the output are sigmoid-gated projections of the layer's state.
#[derive(Clone, Module)]
pub(crate) struct Attention {
    pub in_norm: RmsNorm,
    pub qk_in_proj: Linear,
    pub vg_in_proj: Linear,
    pub out_proj: Linear,
    pub heads: usize,
    pub head_dim: usize,
}

impl Attention {
    fn empty(dim: usize, heads: usize, head_dim: usize, dtype: DType) -> Self {
        let width = heads * head_dim;
        Self {
            in_norm: RmsNorm::with_dims(dim, RMS_EPS, dtype.clone()),
            qk_in_proj: linear(dim, 2 * width, Bias::FanIn, dtype.clone()),
            vg_in_proj: linear(dim, 3 * width, Bias::FanIn, dtype.clone()),
            out_proj: linear(width, dim, Bias::FanIn, dtype),
            heads,
            head_dim,
        }
    }

    /// `residual + out_proj(gated softmax(q·kᵀ)·v)`: `x_qk` gives the queries
    /// and keys, `x_vg` the values and the gates; `lens [B]` count the valid
    /// key frames; `rope` holds the frames' `(cos, sin)` rows. A query with no
    /// valid key (a lane without frames) attends to nothing.
    fn forward(
        &self,
        x_qk: &Tensor,
        x_vg: &Tensor,
        rope: &(Tensor, Tensor),
        lens: &Tensor,
        residual: &Tensor,
    ) -> Result<Tensor> {
        let (b, t, width) = (x_vg.dim(0)?, x_vg.dim(1)?, self.heads * self.head_dim);
        let heads = [b.clone(), t.clone(), SInt::Const(self.heads), SInt::Const(self.head_dim)];
        let (cos, sin) = rope;
        let normed =
            scoped("in_norm", || -> Result<Tensor> { Ok(ops::rms_norm(x_qk, &self.in_norm.weight, RMS_EPS)?) })?;
        let qk = scoped("qk_in_proj", || project(&normed, &self.qk_in_proj))?;
        let (q, k) = (qk.narrow(-1, 0, width)?, qk.narrow(-1, width, width)?);
        let (q, k) = (
            q.try_reshape(heads.clone())?.apply_rotary_emb(cos, sin, true)?,
            k.try_reshape(heads.clone())?.apply_rotary_emb(cos, sin, true)?,
        );
        let vg = scoped("vg_in_proj", || project(x_vg, &self.vg_in_proj))?;
        let (v, gate_in, gate_out) =
            (vg.narrow(-1, 0, width)?, vg.narrow(-1, width, width)?, vg.narrow(-1, 2 * width, width)?);
        let v = v.try_mul(&gate_in.sigmoid()?)?.try_reshape(heads)?;
        let keys = KeyMask::Lens(&lens.try_reshape([b.clone()])?);
        let attended = ops::attention(&q, &k, &v, Attn { keys, ..Attn::default() })?;
        let out = attended.try_reshape([b, t, SInt::Const(width)])?.try_mul(&gate_out.sigmoid()?)?;
        let opts =
            ops::Linear { bias: self.out_proj.bias.as_ref(), residual: Some(residual), ..ops::Linear::default() };
        scoped("out_proj", || Ok(ops::linear(&out, &self.out_proj.weight, opts)?))
    }
}

/// The convolution module's mean weights (`weights`).
#[derive(Clone, Module)]
pub(crate) struct WeightedMean {
    pub weights: Tensor,
}

/// The convolution module: a gated projection, whose value half goes through a
/// depthwise convolution, is added a weighted mean over the valid frames and is
/// gated, before the activated output projection.
#[derive(Clone, Module)]
pub(crate) struct Convolution {
    pub in_proj: Linear,
    pub depthwise_conv: Conv,
    pub weighted_mean: WeightedMean,
    pub out_proj: Linear,
}

impl Convolution {
    fn empty(dim: usize, kernel: usize, dtype: DType) -> Self {
        Self {
            in_proj: linear(dim, 2 * dim, Bias::FanIn, dtype.clone()),
            depthwise_conv: Conv {
                weight: fan_in_uniform(&[dim, 1, kernel], kernel, dtype.clone()),
                bias: fan_in_uniform(&[dim], kernel, dtype.clone()),
            },
            weighted_mean: WeightedMean { weights: zeros(&[dim], dtype.clone()) },
            out_proj: linear(dim, dim, Bias::FanIn, dtype),
        }
    }

    /// `residual + out_proj(act((conv(h) + mean)·sigmoid(gate)))`: `h` is the
    /// projection's first half, zeroed where `valid [B, T]` is false. The
    /// convolution, the mean, the sum and the gating run in f32.
    fn forward(&self, x: &Tensor, valid: &Tensor, activation: Activation, residual: &Tensor) -> Result<Tensor> {
        let (dim, kernel) = (x.dim_const(2)?, self.depthwise_conv.weight.dim_const(2)? as isize);
        let proj = scoped("in_proj", || project(x, &self.in_proj))?;
        let (h, gate) = (proj.narrow(-1, 0, dim)?, proj.narrow(-1, dim, dim)?);
        // Zero past a lane's length, in f32: the convolution, the mean, the sum
        // and the gating all run there.
        let h = h.cast(DType::Float32).where_(&valid.try_unsqueeze(-1)?, 0.0f32)?;
        // Over every valid frame: the attention window is the whole sequence.
        let weights = self.weighted_mean.weights.cast(DType::Float32);
        let mean = h.masked_mean(valid, 1)?.try_mul(&weights)?;
        // Over time alone: one bin wide, the kernel centred.
        let half = kernel / 2;
        let out_t = h.dim(1)?;
        let padded = h.try_unsqueeze(2)?.try_pad(&[(0, 0), (half, half), (0, 0), (0, 0)])?;
        let y = scoped("depthwise_conv", || self.depthwise_conv.forward_with_time(&padded, 1, Some(out_t)))?;
        let gated =
            y.try_squeeze(Some(2))?.try_add(&mean.try_unsqueeze(1)?)?.try_mul(gate.sigmoid()?.cast(DType::Float32))?;
        // Activated in f32, as the reference does before its 16-bit GEMM; stored in the stream's dtype.
        let z = activation.apply(&gated)?.cast(x.dtype()).contiguous();
        let opts =
            ops::Linear { bias: self.out_proj.bias.as_ref(), residual: Some(residual), ..ops::Linear::default() };
        scoped("out_proj", || Ok(ops::linear(&z, &self.out_proj.weight, opts)?))
    }
}

#[derive(Clone, Module)]
pub(crate) struct Layer {
    pub feed_forward1: FeedForward,
    pub self_attn: Attention,
    pub conv_module: Option<Convolution>,
    pub feed_forward2: Option<FeedForward>,
    pub norm: RmsNorm,
    #[module(skip)]
    activation: Activation,
}

impl Layer {
    fn empty(config: &StackConfig, activation: Activation, dtype: DType) -> Self {
        let (dim, conv) = (config.dim, config.conv_kernel > 0);
        Self {
            feed_forward1: FeedForward::empty(dim, config.ffn_multiple, dtype.clone()),
            self_attn: Attention::empty(dim, config.heads, config.head_dim, dtype.clone()),
            conv_module: conv.then(|| Convolution::empty(dim, config.conv_kernel, dtype.clone())),
            feed_forward2: conv.then(|| FeedForward::empty(dim, config.ffn_multiple, dtype.clone())),
            norm: RmsNorm::with_dims(dim, RMS_EPS, dtype),
            activation,
        }
    }

    /// One layer over `x [B, T, dim]`: each block's output added to the stream,
    /// the stream's growth added back at a quarter, and the RMS norm.
    fn forward(&self, x: &Tensor, rope: &(Tensor, Tensor), lens: &Tensor, valid: &Tensor) -> Result<Tensor> {
        let act = self.activation;
        let h = scoped("feed_forward1", || self.feed_forward1.forward(x, act, x))?;
        // The queries and keys read the layer's input, the values its state after FFN1.
        let h = scoped("self_attn", || self.self_attn.forward(x, &h, rope, lens, &h))?;
        let h = match &self.conv_module {
            Some(conv) => scoped("conv_module", || conv.forward(&h, valid, act, &h))?,
            None => h,
        };
        let h = match &self.feed_forward2 {
            Some(ffn) => scoped("feed_forward2", || ffn.forward(&h, act, &h))?,
            None => h,
        };
        let sum = x.try_add(&h.try_sub(x)?.try_mul(0.25)?)?;
        scoped("norm", || -> Result<Tensor> { Ok(ops::rms_norm(&sum, &self.norm.weight, RMS_EPS)?) })
    }
}

/// `h·(1 + γ) + β` with `γ, β` the language embedding's projection for one layer.
pub(crate) fn film(h: &Tensor, projection: &Linear, embedding: &Tensor) -> Result<Tensor> {
    let width = h.dim_const(2)?;
    let gamma_beta = scoped("film", || -> Result<Tensor> {
        Ok(project(&embedding.cast(h.dtype()), projection)?.try_unsqueeze(1)?)
    })?;
    let (gamma, beta) = (gamma_beta.narrow(-1, 0, width)?, gamma_beta.narrow(-1, width, width)?);
    Ok(h.try_mul(&gamma.try_add(1.0)?)?.try_add(&beta)?)
}

// ---------------------------------------------------------------------------
// Stack
// ---------------------------------------------------------------------------

/// A stack's projection: `x·(w·s)ᵀ` in, `bypass·(w·s)` out, under the scale `s`
/// its initialization is trained with. State-dict key: `weight`, unscaled.
#[derive(Clone)]
pub(crate) struct OrthogonalLinear {
    pub weight: Tensor,
    /// `weight·s`, and the same transposed: what the two directions multiply by.
    scaled: Tensor,
    transposed: Tensor,
}

impl OrthogonalLinear {
    fn new(weight: Tensor) -> svod_tensor::error::Result<Self> {
        // `s = fan_in⁻¹ᐟ² / 0.3`: the product in f32, rounded once to the weight's dtype.
        let fan_in = weight.dim_const(1)? as f64;
        let scale = 1.0 / (fan_in.sqrt() * WEIGHT_RMS);
        let scaled = weight.cast(DType::Float32).try_mul(scale as f32)?.cast(weight.dtype()).contiguous();
        let transposed = scaled.try_transpose(0, 1)?.contiguous();
        Tensor::realize_batch([&scaled, &transposed])?;
        Ok(Self { weight, scaled, transposed })
    }
}

/// One residual stack.
#[derive(Clone)]
pub(crate) struct Stack {
    pub proj: OrthogonalLinear,
    pub layers: Vec<Layer>,
    /// The bypass's weight: of the projection, then of every layer's output.
    pub residual_scales: Vec<f32>,
    pub input_scale: f32,
    pub downsample: usize,
    /// A language FiLM projection on the layers that have one, by layer: the
    /// language embedding's width in, a scale and a shift of the stack's out.
    pub film: Vec<Option<Linear>>,
    rope: usize,
}

impl Stack {
    pub(crate) fn empty(
        config: &StackConfig,
        embed_dim: usize,
        activation: Activation,
        rope: usize,
        dtype: DType,
    ) -> Result<Self> {
        let mut residual_scales = vec![1.0 / config.layers as f32; config.layers + 1];
        residual_scales[0] = -1.0;
        Ok(Self {
            proj: OrthogonalLinear::new(fan_in_uniform(
                &[config.dim, embed_dim * config.downsample],
                embed_dim * config.downsample,
                dtype.clone(),
            ))?,
            layers: (0..config.layers).map(|_| Layer::empty(config, activation, dtype.clone())).collect(),
            residual_scales,
            input_scale: 1.0,
            downsample: config.downsample,
            film: Vec::new(),
            rope,
        })
    }

    /// The stack over `x [B, T', E·ds]` under `lens [B]` valid frames at its rate.
    pub(crate) fn forward(
        &self,
        x: &Tensor,
        rope: &(Tensor, Tensor),
        lens: &Tensor,
        embedding: Option<&Tensor>,
    ) -> Result<Tensor> {
        // Shared by every layer's convolution: built outside their scopes, it is one tensor.
        let valid = {
            let _shared = OriginScope::suspend();
            Tensor::sequence_mask_dynamic(lens, &x.dim(1)?)?
        };
        let h = scoped("proj", || ops::linear(x, &self.proj.scaled, ops::Linear::default()))?;
        // The bypass weighs the projection as it is; the layers read it under the input scale.
        let mut bypass = h.clone().try_mul(self.residual_scales[0])?;
        let mut h = h.try_mul(self.input_scale)?;
        for (i, layer) in self.layers.iter().enumerate() {
            let next = scoped_index("layers", i, || layer.forward(&h, rope, lens, &valid))?;
            let next = match (&self.film[i], embedding) {
                (Some(projection), Some(embedding)) => film(&next, projection, embedding)?,
                _ => next,
            };
            bypass = bypass.try_add(&next.try_mul(self.residual_scales[i + 1])?)?;
            h = next;
        }
        let opts = ops::Linear { residual: Some(x), ..ops::Linear::default() };
        Ok(scoped("proj", || ops::linear(&bypass, &self.proj.transposed, opts))?)
    }

    /// `lens` at the stack's rate: `downsample` merged frames are valid while their first is.
    fn lens(&self, lens: &Tensor) -> Result<Tensor> {
        match self.downsample {
            1 => Ok(lens.clone()),
            ds => Ok(lens.try_add(ds as i32 - 1)?.try_div(ds as i32)?),
        }
    }
}

/// The rotary tables of one head width, `(cos, sin)`, `[1, 1, positions, head_dim/2]`:
/// a position's row against a head's pairs. State keys: `cos`, `sin`. A fresh
/// model derives them as the reference does; a checkpoint's own are loaded
/// over those, since it stores them quantized to f16 and the reference
/// rotates by those very values.
#[derive(Clone, Module)]
pub(crate) struct Rope {
    pub cos: Tensor,
    pub sin: Tensor,
}

impl Rope {
    fn new(head_dim: usize, positions: usize) -> Result<Self> {
        let (cos, sin) = Tensor::rope_table(ROPE_BASE, positions, head_dim, DType::Float32)?;
        Tensor::realize_batch([&cos, &sin])?;
        Ok(Self { cos, sin })
    }

    /// The first `frames` positions' rows in `dtype`, `[frames, 1, head_dim/2]`:
    /// built once per stack, under the table's own scope, so every layer of the
    /// stack shares them.
    fn rows(&self, frames: &SInt, dtype: DType) -> Result<(Tensor, Tensor)> {
        let positions = self.cos.dim_const(2)?;
        let max_frames = frames.vmax().ok_or_else(|| Error::EncoderConfig {
            message: "rotary embedding frame count has no upper bound".into(),
        })?;
        if max_frames > positions {
            return Err(Error::EncoderConfig {
                message: format!("sequence length {max_frames} exceeds rotary table length {positions}"),
            });
        }
        let half = self.cos.dim_const(3)?;
        let rows = |table: &Tensor| -> Result<Tensor> {
            Ok(table
                .narrow(2, 0usize, frames.clone())?
                .try_reshape([frames.clone(), SInt::Const(1), SInt::Const(half)])?
                .cast(dtype.clone()))
        };
        Ok((rows(&self.cos)?, rows(&self.sin)?))
    }
}

// ---------------------------------------------------------------------------
// Encoder
// ---------------------------------------------------------------------------

/// The encoder's output norm, `x·scale / sqrt(mean(x²) + eps²)`, with learned scalars.
#[derive(Clone)]
pub(crate) struct OutNorm {
    pub scale: f32,
    pub eps: f32,
}

impl OutNorm {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let dtype = x.dtype();
        let x32 = x.cast(DType::Float32);
        let mean_square = x32.square().mean_with().axes(-1isize).keepdim(true).call()?;
        let inverse = mean_square.try_add(self.eps * self.eps)?.try_rsqrt()?.try_mul(self.scale)?;
        Ok(x32.try_mul(&inverse)?.cast(dtype))
    }
}

/// A state-dict scalar, whatever the checkpoint's dtype.
fn scalar(sd: &StateDict, key: &str) -> svod_tensor::error::Result<f32> {
    get_tensor(sd, key)?.cast(DType::Float32).item::<f32>()
}

impl Module for OutNorm {
    fn write_state(&self, prefix: &str, out: &mut StateDict) {
        let scalar = |value: f32| Tensor::from_slice([value]).try_squeeze(None).expect("one element is a scalar");
        out.insert(prefixed(prefix, "scale"), scalar(self.scale));
        out.insert(prefixed(prefix, "eps"), scalar(self.eps));
    }

    fn load_state_dict(&mut self, sd: &StateDict, prefix: &str) -> svod_tensor::error::Result<()> {
        self.scale = scalar(sd, &prefixed(prefix, "scale"))?;
        self.eps = scalar(sd, &prefixed(prefix, "eps"))?;
        Ok(())
    }
}

impl Module for Stack {
    fn write_state(&self, prefix: &str, out: &mut StateDict) {
        out.insert(prefixed(prefix, "proj.weight"), self.proj.weight.clone());
        out.insert(prefixed(prefix, "input_scale"), Tensor::from_slice([self.input_scale]));
        out.insert(prefixed(prefix, "residual_scales"), Tensor::from_slice(&self.residual_scales));
        for (i, projection) in self.film.iter().enumerate() {
            if let Some(projection) = projection {
                projection.write_state(&prefixed(prefix, &format!("film.{i}")), out);
            }
        }
        for (i, layer) in self.layers.iter().enumerate() {
            layer.write_state(&prefixed(prefix, &format!("layers.{i}")), out);
        }
    }

    fn load_state_dict(&mut self, sd: &StateDict, prefix: &str) -> svod_tensor::error::Result<()> {
        self.proj = OrthogonalLinear::new(get_tensor(sd, &prefixed(prefix, "proj.weight"))?)?;
        self.input_scale = scalar(sd, &prefixed(prefix, "input_scale"))?;
        let scales = get_tensor(sd, &prefixed(prefix, "residual_scales"))?;
        self.residual_scales = scales.cast(DType::Float32).to_vec::<f32>()?;
        for (i, projection) in self.film.iter_mut().enumerate() {
            if let Some(projection) = projection {
                projection.load_state_dict(sd, &prefixed(prefix, &format!("film.{i}")))?;
            }
        }
        for (i, layer) in self.layers.iter_mut().enumerate() {
            layer.load_state_dict(sd, &prefixed(prefix, &format!("layers.{i}")))?;
        }
        Ok(())
    }
}

/// The encoder: frontend, stacks, output norm.
#[derive(Clone, Module)]
pub(crate) struct Zapformer {
    pub frontend: Frontend,
    pub stacks: Vec<Stack>,
    /// The rotary tables by head width, one per distinct width, in the order
    /// the stacks first name them.
    pub rope: Vec<Rope>,
    pub out_norm: OutNorm,
    /// The frame width into the first stack and out of the last.
    #[module(skip)]
    pub embed_dim: usize,
    #[module(skip)]
    lcm_downsample: usize,
}

impl Zapformer {
    pub fn with_random_weights(config: &GigaAmConfig) -> Result<Self> {
        let (encoder, dtype) = (&config.encoder, DType::Float32);
        let embedding_dim = config.language.as_ref().map_or(0, |language| language.embedding_dim);
        let film: Vec<usize> =
            config.language.iter().flat_map(|language| language.film_layers.iter().copied()).collect();
        let mut tables: Vec<(usize, Rope)> = Vec::new();
        let mut first = 0;
        let mut stacks = Vec::with_capacity(encoder.stacks.len());
        for shape in &encoder.stacks {
            let rope = match tables.iter().position(|(width, _)| *width == shape.head_dim) {
                Some(index) => index,
                None => {
                    tables.push((shape.head_dim, Rope::new(shape.head_dim, encoder.max_seq_len)?));
                    tables.len() - 1
                }
            };
            let mut stack = Stack::empty(shape, encoder.embed_dim, encoder.activation, rope, dtype.clone())?;
            // A layer projects the language embedding when its index over every stack has one.
            stack.film = (first..first + shape.layers)
                .map(|at| film.contains(&at).then(|| linear(embedding_dim, 2 * shape.dim, Bias::FanIn, dtype.clone())))
                .collect();
            stacks.push(stack);
            first += shape.layers;
        }
        let out_norm = OutNorm { scale: 0.2, eps: 0.1 };
        Ok(Self {
            frontend: Frontend::empty(encoder, config.n_mels, dtype),
            stacks,
            out_norm,
            rope: tables.into_iter().map(|(_, rope)| rope).collect(),
            embed_dim: encoder.embed_dim,
            lcm_downsample: encoder.lcm_downsample(),
        })
    }

    pub(crate) fn from_state_dict(sd: &StateDict, config: &GigaAmConfig) -> Result<Self> {
        let mut encoder = Self::with_random_weights(config)?;
        encoder.load_state_dict(sd, "encoder")?;
        Ok(encoder)
    }

    /// The dtype the encoder computes in.
    pub fn input_dtype(&self) -> DType {
        self.frontend.conv1.weight.dtype()
    }

    /// The log-mel `mel [B, n_mels, T]` over `lengths [B]` valid mel frames as
    /// `[B, E, T/4]` in the encoder's dtype. `embedding [1, width]` is the language
    /// vector the FiLM layers condition on, where the model has them.
    pub fn forward_batch(&self, mel: &Tensor, lengths: &Tensor, embedding: Option<&Tensor>) -> Result<Tensor> {
        self.forward_tapped(mel, lengths, embedding, &mut |_, _| {})
    }

    /// [`Self::forward_batch`], showing `tap` every stage's output in order:
    /// `frontend [B, T, E]`, `stacks.{s} [B, T/ds, E·ds]` at the stack's own
    /// rate, then `out_norm [B, T, E]`, before the final transpose.
    pub(crate) fn forward_tapped(
        &self,
        mel: &Tensor,
        lengths: &Tensor,
        embedding: Option<&Tensor>,
        tap: &mut dyn FnMut(&str, &Tensor),
    ) -> Result<Tensor> {
        let (x, lens) = scoped("frontend", || self.frontend.forward(mel, lengths))?;
        tap("frontend", &x);
        let (b, t) = (x.dim(0)?, x.dim(1)?);
        let (x, padded, symbolic_t) = match t.as_const() {
            Some(t_const) => {
                // Zero-padded time to whole frames for the LCM of every stack's downsample.
                let padded = t_const.div_ceil(self.lcm_downsample) * self.lcm_downsample;
                let x =
                    if padded == t_const { x } else { x.try_pad(&[(0, 0), (0, (padded - t_const) as isize), (0, 0)])? };
                (x, SInt::Const(padded), None)
            }
            None => {
                let (scale, var) = t.factor_positive_scale().ok_or_else(|| Error::EncoderConfig {
                    message: "expected symbolic time axis in Zapformer".into(),
                })?;
                if let Some(bad) = self.stacks.iter().find(|stack| !scale.is_multiple_of(stack.downsample)) {
                    return Err(Error::EncoderConfig {
                        message: format!(
                            "symbolic encoder time scale {scale} is not divisible by stack downsample {}",
                            bad.downsample
                        ),
                    });
                }
                (x, t.clone(), Some((scale, var)))
            }
        };
        let dtype = x.dtype();
        let valid = {
            let _shared = OriginScope::suspend();
            Tensor::sequence_mask_dynamic(&lens, &padded)?
        };
        let mut x = x;
        for (s, stack) in self.stacks.iter().enumerate() {
            let frames = match (&symbolic_t, padded.as_const()) {
                (Some((scale, var)), _) => SInt::Symbolic(var.clone()) * (scale / stack.downsample),
                (None, Some(padded_const)) => SInt::Const(padded_const / stack.downsample),
                (None, None) => unreachable!("handled above"),
            };
            x = self.stack_input(&x, &valid, &b, s, &frames)?;
            let rope = scoped_index("rope", stack.rope, || self.rope[stack.rope].rows(&frames, dtype.clone()))?;
            let lens = stack.lens(&lens)?;
            x = scoped_index("stacks", s, || stack.forward(&x, &rope, &lens, embedding))?;
            tap(&format!("stacks.{s}"), &x);
            x = x.try_reshape([b.clone(), padded.clone(), SInt::Const(self.embed_dim)])?;
        }
        let unpadded = if padded == t { x } else { x.narrow(1, 0usize, t)? };
        let x = scoped("out_norm", || self.out_norm.forward(&unpadded))?;
        tap("out_norm", &x);
        Ok(x.try_transpose(1, 2)?)
    }

    /// `x [B, T, E]`'s frames for stack `s`: `downsample` of them as one, zeroed
    /// past a length when they merge (a lane's padding must stay zero).
    fn stack_input(&self, x: &Tensor, valid: &Tensor, b: &SInt, s: usize, frames: &SInt) -> Result<Tensor> {
        let downsample = self.stacks[s].downsample;
        let zeroed = (downsample > 1).then(|| x.try_mul(&valid.cast(x.dtype()).try_unsqueeze(-1)?)).transpose()?;
        Ok(zeroed.as_ref().unwrap_or(x).try_reshape([
            b.clone(),
            frames.clone(),
            SInt::Const(self.embed_dim * downsample),
        ])?)
    }
}
