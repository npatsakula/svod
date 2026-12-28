//! The `quantizer`: the codebook row of every code, summed within its group
//! and projected to the width `pre_conv` reads.

use svod_dtype::DType;
use svod_ir::SInt;
use svod_tensor::Tensor;
use svod_tensor::nn::{Module, StateDict, get_tensor, prefixed};
use svod_tk::ops;

use crate::init::fan_in_uniform;

use super::super::config::DecoderConfig;
use super::super::error::Result;

/// The least `cluster_usage` a codebook row is divided by (the reference's `epsilon`).
const CLUSTER_USAGE_FLOOR: f64 = 1e-5;

/// `ResidualVectorQuantizer` at decode: the rows of its `n_q` codebooks are
/// summed into one `[dim]` vector per frame, which `output_proj` — a bias-free
/// `1×1` convolution — maps to `output_dim` channels.
///
/// A codebook is stored as `embedding_sum / clamp(cluster_usage, 1e-5)`; that
/// quotient is taken once at load into one `[n_q·codebook_size, dim]` table
/// whose row `k·codebook_size + code` is codebook `k`'s row `code`, so a decode
/// gathers by a single index. Written back, the table is the `embedding_sum`
/// over a `cluster_usage` of ones: the same rows.
#[derive(Clone)]
pub struct ResidualVectorQuantizer {
    pub n_q: usize,
    pub codebook_size: usize,
    pub dim: usize,
    pub output_dim: usize,
    pub tables: Tensor,
    /// `output_proj.weight`, `[output_dim, dim]`.
    pub output_proj: Tensor,
}

impl ResidualVectorQuantizer {
    pub fn new(n_q: usize, codebook_size: usize, dim: usize, output_dim: usize, dtype: DType) -> Self {
        Self {
            n_q,
            codebook_size,
            dim,
            output_dim,
            tables: fan_in_uniform(&[n_q * codebook_size, dim], dim, dtype.clone()),
            output_proj: fan_in_uniform(&[output_dim, dim], dim, dtype),
        }
    }

    /// `codes` `[B, n_q, T]` → the summed rows through the projection, `[B, T, output_dim]`.
    fn decode(&self, codes: &Tensor) -> Result<Tensor> {
        let (batch, n_q, frames) = (codes.dim(0)?, codes.dim_const(1)?, codes.dim(2)?);
        // A traced graph cannot reject a bad runtime ID. Keep even those
        // gathers inside their own codebook before adding the table offsets.
        let codes = codes.cast(DType::Int64).clamp().min(0i64).max(self.codebook_size as i64 - 1).call()?;
        let offsets = (0..n_q).map(|k| (k * self.codebook_size) as i64).collect::<Vec<_>>();
        let rows = codes.try_add(&Tensor::from_slice(offsets).try_reshape([1, n_q, 1])?)?.try_reshape([-1isize])?;
        let embeddings =
            self.tables.index_select(0, &rows)?.try_reshape([batch, SInt::Const(n_q), frames, self.dim.into()])?;
        Ok(ops::linear(&sum_codebooks(&embeddings)?, &self.output_proj, ops::Linear::default())?)
    }
}

/// Unlike the talker's single reduction, the decoder adds one residual at a
/// time in the model dtype. A bf16 `sum` would round only once, after f32 accumulation.
pub(crate) fn sum_codebooks(embeddings: &Tensor) -> svod_tensor::error::Result<Tensor> {
    if embeddings.dtype() != DType::BFloat16 {
        return embeddings.sum(1);
    }
    let mut sum = embeddings.narrow(1, 0, 1)?;
    for k in 1..embeddings.dim_const(1)? {
        sum = sum.try_add(&embeddings.narrow(1, k, 1)?)?;
    }
    sum.try_squeeze(Some(1))
}

impl Module for ResidualVectorQuantizer {
    fn write_state(&self, prefix: &str, out: &mut StateDict) {
        let ones = Tensor::ones(&[self.codebook_size], self.tables.dtype());
        for k in 0..self.n_q {
            let codebook = format!("{prefix}.vq.layers.{k}._codebook");
            let rows =
                self.tables.narrow(0, k * self.codebook_size, self.codebook_size).expect("a codebook of the table");
            out.insert(format!("{codebook}.embedding_sum"), rows);
            out.insert(format!("{codebook}.cluster_usage"), ones.clone());
        }
        let weight = self.output_proj.try_reshape([self.output_dim, self.dim, 1]).expect("an [output_dim, dim] weight");
        out.insert(prefixed(prefix, "output_proj.weight"), weight);
    }

    fn load_state_dict(&mut self, sd: &StateDict, prefix: &str) -> svod_tensor::error::Result<()> {
        let codebook = |k: usize, name: &str| get_tensor(sd, &format!("{prefix}.vq.layers.{k}._codebook.{name}"));
        let tables = (0..self.n_q)
            .map(|k| {
                let usage = codebook(k, "cluster_usage")?.clamp().min(CLUSTER_USAGE_FLOOR).call()?.try_unsqueeze(1)?;
                codebook(k, "embedding_sum")?.try_div(&usage)
            })
            .collect::<svod_tensor::error::Result<Vec<_>>>()?;
        self.tables = Tensor::cat(&tables.iter().collect::<Vec<_>>(), 0)?.contiguous();
        self.tables.realize()?;
        self.output_proj =
            get_tensor(sd, &prefixed(prefix, "output_proj.weight"))?.try_reshape([self.output_dim, self.dim])?;
        Ok(())
    }
}

/// `SplitResidualVectorQuantizer`: codebook 0 (`rvq_first`) and codebooks 1..
/// (`rvq_rest`) are summed and projected apart, and the two projections added.
/// State-dict keys: `rvq_first.*`, `rvq_rest.*`; the `input_proj` weights of
/// both are the encoder's and are not read.
#[derive(Clone, Module)]
pub struct Quantizer {
    pub rvq_first: ResidualVectorQuantizer,
    pub rvq_rest: ResidualVectorQuantizer,
}

impl Quantizer {
    pub fn new(config: &DecoderConfig, dtype: DType) -> Self {
        let (semantic, dim, output_dim) =
            (config.num_semantic_quantizers, config.codebook_dim / 2, config.codebook_dim);
        Self {
            rvq_first: ResidualVectorQuantizer::new(semantic, config.codebook_size, dim, output_dim, dtype.clone()),
            rvq_rest: ResidualVectorQuantizer::new(
                config.num_quantizers - semantic,
                config.codebook_size,
                dim,
                output_dim,
                dtype,
            ),
        }
    }

    /// `codes` `[B, K, T]` → `[B, codebook_dim, T]`.
    pub(super) fn decode(&self, codes: &Tensor) -> Result<Tensor> {
        let (semantic, quantizers) = (self.rvq_first.n_q, codes.dim_const(1)?);
        let quantized = self.rvq_first.decode(&codes.narrow(1, 0, semantic)?)?;
        let quantized = if quantizers > semantic {
            quantized.try_add(&self.rvq_rest.decode(&codes.narrow(1, semantic, quantizers - semantic)?)?)?
        } else {
            quantized
        };
        Ok(quantized.try_transpose(1, 2)?)
    }
}
