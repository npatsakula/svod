//! CTC projection head: a pointwise projection of the encoder's frame width to
//! the classes, then a `log_softmax`. Produces the `[B, T, vocab]`
//! log-probabilities consumed by `svod_arch::ctc` decoders — the head itself is
//! just the final projection, not the decoder.

use svod_dtype::DType;
use svod_tensor::Tensor;

use svod_tensor::nn::Module;

use crate::init::fan_in_uniform;

use super::super::Result;

/// `Conv1d(d_model, vocab, kernel 1)` in the checkpoint's own shape.
#[derive(Clone, Module)]
pub struct CTCHead {
    /// `[vocab, d_model, 1]`.
    pub weight: Tensor,
    /// `[vocab]`.
    pub bias: Tensor,
}

impl CTCHead {
    pub fn empty(d_model: usize, vocab: usize) -> Self {
        Self {
            weight: fan_in_uniform(&[vocab, d_model, 1], d_model, DType::Float32),
            bias: fan_in_uniform(&[vocab], d_model, DType::Float32),
        }
    }

    /// The frames `[B, T, d_model]` as log-probabilities `[B, T, vocab]`.
    pub fn forward(&self, frames: &Tensor) -> Result<Tensor> {
        let (vocab, d_model) = (self.weight.dim_const(0)?, self.weight.dim_const(1)?);
        let weight = self.weight.try_reshape([vocab as isize, d_model as isize])?;
        let logits = frames.linear().weight(&weight).bias(&self.bias).call()?;
        Ok(logits.log_softmax(-1isize)?)
    }
}
