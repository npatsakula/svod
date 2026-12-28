//! Qwen3 attention: GQA with per-head Q/K RMSNorm before RoPE, causal, no
//! projection biases.
//!
//! The checkpoint's `q_proj`/`k_proj`/`v_proj` read the same input, so they are
//! stacked into one `[(H + 2·Hkv)·Dh, D]` weight at load; the state dict keeps
//! the published three-key layout. One dtype and one `eps` permitting, the
//! single GEMM norms and rotates `q` and `k` as it stores them and attention
//! reads the three in place; the graph does both after the GEMM otherwise.
//! Heads are sequence-major, `[B, L, H, Dh]`, so the head merge is a plain reshape.

use svod_ir::SInt;
use svod_tensor::Tensor;
use svod_tensor::nn::{Layer, Module, RmsNorm, StateDict, get_tensor, prefixed};
use svod_tk::ops::{self, Attn, Cache, KeyMask, Rotary};

use crate::init::fan_in_uniform;

use super::error::Result;
use super::model::gather_tokens;

#[derive(Clone)]
pub struct Qwen3Attention {
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    /// `q_proj.weight` over `k_proj.weight` over `v_proj.weight`.
    pub qkv_weight: Tensor,
    pub o_proj_weight: Tensor,
    /// Read by the crate alone: [`Self::head_norm`] is rebuilt from them in
    /// `load_state_dict`, so a weight set past it would leave the fused GEMM
    /// norming by the old one.
    pub(crate) q_norm: RmsNorm,
    pub(crate) k_norm: RmsNorm,
    /// `q_norm`'s weight a query head over `k_norm`'s a key head, `[(H + Hkv)·Dh]`.
    head_norm: Tensor,
}

fn head_norm(q: &RmsNorm, k: &RmsNorm, heads: usize, kv_heads: usize) -> svod_tensor::error::Result<Tensor> {
    Ok(Tensor::cat(&[&q.weight.repeat(&[heads.into()])?, &k.weight.repeat(&[kv_heads.into()])?], 0)?.contiguous())
}

impl Qwen3Attention {
    pub fn empty(
        hidden_size: usize,
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        eps: f64,
        dtype: svod_dtype::DType,
    ) -> Self {
        let qkv_rows = (num_heads + 2 * num_kv_heads) * head_dim;
        let (q_norm, k_norm) =
            (RmsNorm::with_dims(head_dim, eps, dtype.clone()), RmsNorm::with_dims(head_dim, eps, dtype.clone()));
        Self {
            num_heads,
            num_kv_heads,
            head_dim,
            qkv_weight: fan_in_uniform(&[qkv_rows, hidden_size], hidden_size, dtype.clone()),
            o_proj_weight: fan_in_uniform(&[hidden_size, num_heads * head_dim], num_heads * head_dim, dtype.clone()),
            head_norm: head_norm(&q_norm, &k_norm, num_heads, num_kv_heads).expect("norm weights of one size"),
            q_norm,
            k_norm,
        }
    }

    /// Row extents of `qkv_weight`: `[q, k, v]`.
    fn qkv_rows(&self) -> [usize; 3] {
        let kv = self.num_kv_heads * self.head_dim;
        [self.num_heads * self.head_dim, kv, kv]
    }

    /// `x`: `(B, L, D)` → `(B, L, D)`. `rope`: sequence-major `(cos, sin)`,
    /// `[1, L, 1, Dh/2]` by position or `[B, L, 1, Dh/2]` by token.
    pub fn forward(&self, x: &Tensor, rope: &(Tensor, Tensor)) -> Result<Tensor> {
        self.forward_packed(x, None, rope, None)
    }

    /// [`Self::forward`] over packed rows: `seg_start` `[B, L]` is the row
    /// index each token's sequence starts at (see [`super::Packing`]), hiding
    /// the sequences packed before it. Padding is on the right, behind the
    /// causal edge, so it needs no mask. `residual` is added in the `o_proj`
    /// GEMM's epilogue.
    pub(crate) fn forward_packed(
        &self,
        x: &Tensor,
        residual: Option<&Tensor>,
        rope: &(Tensor, Tensor),
        seg_start: Option<&Tensor>,
    ) -> Result<Tensor> {
        let (attn, _, _) = self.mix(x, rope, seg_start)?;
        Ok(ops::linear(&attn, &self.o_proj_weight, ops::Linear { residual, ..Default::default() })?)
    }

    /// [`Self::forward_packed`] also returning the keys and values attention
    /// read, `(B, L, Hkv, Dh)` each, normed and rotated: what a decode step's
    /// caches hold.
    pub(crate) fn forward_packed_with_kv(
        &self,
        x: &Tensor,
        residual: Option<&Tensor>,
        rope: &(Tensor, Tensor),
        seg_start: Option<&Tensor>,
    ) -> Result<(Tensor, Tensor, Tensor)> {
        let (attn, k, v) = self.mix(x, rope, seg_start)?;
        let out = ops::linear(&attn, &self.o_proj_weight, ops::Linear { residual, ..Default::default() })?;
        Ok((out, k, v))
    }

    /// One token `(B, 1, D)` over this layer's cached heads and itself: the
    /// decode step of [`super::Qwen3Model::forward_step`]. `k_cache` and
    /// `v_cache` `(B, cap, layers·Hkv, Dh)` hold every layer's keys and values,
    /// this layer's from head `head_start`; `key_lens (B)` counts the cached
    /// positions each row sees and is its position too, by which `rope
    /// (B, 1, 1, Dh/2)` turns it. The row's projected keys and values are scored
    /// after the cache, not yet written to it. → `(B, 1, D)` and the row's
    /// `(B, 1, Hkv, Dh)` keys and values.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_step(
        &self,
        x: &Tensor,
        residual: &Tensor,
        rope: &(Tensor, Tensor),
        k_cache: &Tensor,
        v_cache: &Tensor,
        key_lens: &Tensor,
        head_start: usize,
    ) -> Result<(Tensor, Tensor, Tensor)> {
        let b = x.dim(0)?;
        let (q, k, v) = if self.carries(x, rope) {
            let rope = Rotary {
                cos: &rope.0,
                sin: &rope.1,
                heads: self.num_heads + self.num_kv_heads,
                head_dim: self.head_dim,
                norm: Some((&self.head_norm, self.q_norm.eps)),
            };
            let qkv = ops::linear(x, &self.qkv_weight, ops::Linear { rope: Some(rope), ..Default::default() })?;
            let parts = qkv.split(&self.qkv_rows(), -1)?;
            let heads = |p: &Tensor, h: usize| {
                p.try_reshape([b.clone(), SInt::Const(1), SInt::Const(h), SInt::Const(self.head_dim)])
            };
            (
                heads(&parts[0], self.num_heads)?,
                heads(&parts[1], self.num_kv_heads)?,
                heads(&parts[2], self.num_kv_heads)?,
            )
        } else {
            let qkv = ops::linear(x, &self.qkv_weight, ops::Linear::default())?;
            self.prologue(&qkv, rope)?
        };
        let cache =
            Cache { head_start, kv_heads: self.num_kv_heads, row_map: None, appended: Some((&k, &v)), app_lens: None };
        let opts = Attn { keys: KeyMask::Lens(key_lens), cache: Some(cache), ..Attn::default() };
        let attn = ops::attention(&q, k_cache, v_cache, opts)?;
        let attn = attn.try_reshape([b, SInt::Const(1), SInt::Const(self.num_heads * self.head_dim)])?;
        let out =
            ops::linear(&attn, &self.o_proj_weight, ops::Linear { residual: Some(residual), ..Default::default() })?;
        Ok((out, k, v))
    }

    /// [`Self::forward_packed`] for the tokens at `at` `(B, S)` alone,
    /// `(B, S, D)`: every token is attended to, but only those are projected.
    pub(crate) fn forward_at(
        &self,
        x: &Tensor,
        residual: &Tensor,
        rope: &(Tensor, Tensor),
        seg_start: Option<&Tensor>,
        at: &Tensor,
    ) -> Result<Tensor> {
        let attn = gather_tokens(&self.mix(x, rope, seg_start)?.0, at)?;
        let residual = gather_tokens(residual, at)?;
        Ok(ops::linear(&attn, &self.o_proj_weight, ops::Linear { residual: Some(&residual), ..Default::default() })?)
    }

    /// The heads' mixed values before `o_proj`, `(B, L, H·Dh)`, and the
    /// `(B, L, Hkv, Dh)` keys and values the attention read. The GEMM norms
    /// and rotates as it stores where the norm weights, the rope tables and
    /// the stream share a dtype and one `eps` (a tile that cannot carry the
    /// norm rotates on the graph inside `ops::linear`); the graph does both
    /// after the GEMM otherwise.
    fn mix(&self, x: &Tensor, rope: &(Tensor, Tensor), seg_start: Option<&Tensor>) -> Result<(Tensor, Tensor, Tensor)> {
        let (b, l) = (x.dim(0)?, x.dim(1)?);
        let opts = Attn { causal: true, seg_start, ..Attn::default() };
        let (attn, k, v) = if self.carries(x, rope) {
            let (heads, norm) = (self.num_heads + self.num_kv_heads, Some((&self.head_norm, self.q_norm.eps)));
            let rotary = Rotary { cos: &rope.0, sin: &rope.1, heads, head_dim: self.head_dim, norm };
            let qkv = ops::linear(x, &self.qkv_weight, ops::Linear { rope: Some(rotary), ..Default::default() })?;
            let attn = ops::attention_packed(&qkv, self.num_heads, self.num_kv_heads, opts)?;
            // The epilogue normed and rotated `q` and `k` in place: the
            // slices are what the packed kernel read.
            let parts = qkv.split(&self.qkv_rows(), -1)?;
            let heads = |p: &Tensor, h: usize| {
                p.try_reshape([b.clone(), l.clone(), SInt::Const(h), SInt::Const(self.head_dim)])
            };
            (attn, heads(&parts[1], self.num_kv_heads)?, heads(&parts[2], self.num_kv_heads)?)
        } else {
            let qkv = ops::linear(x, &self.qkv_weight, ops::Linear::default())?;
            let (q, k, v) = self.prologue(&qkv, rope)?;
            (ops::attention(&q, &k, &v, opts)?, k, v)
        };
        let attn = attn.try_reshape([b, l, SInt::Const(self.num_heads * self.head_dim)])?;
        Ok((attn, k, v))
    }

    /// Whether the projection GEMM carries the `q`/`k` norms and the turn:
    /// one `eps`, and norm weights, rope tables and stream of one dtype.
    fn carries(&self, x: &Tensor, rope: &(Tensor, Tensor)) -> bool {
        let (q_norm, k_norm) = (&self.q_norm, &self.k_norm);
        q_norm.eps == k_norm.eps
            && [&q_norm.weight, &k_norm.weight, &rope.0, &rope.1].iter().all(|t| t.dtype() == x.dtype())
    }

    /// The plain GEMM output `[B, L, (H + 2·Hkv)·Dh]` → the three sequence-major
    /// head tensors attention consumes: split, `q`/`k` normed over `Dh` on the
    /// graph, then rotated — the graph takes the dtypes and the two `eps` as
    /// they are.
    fn prologue(&self, qkv: &Tensor, (cos, sin): &(Tensor, Tensor)) -> Result<(Tensor, Tensor, Tensor)> {
        let (q_norm, k_norm) = (&self.q_norm, &self.k_norm);
        let (b, l) = (qkv.dim(0)?, qkv.dim(1)?);
        let parts = qkv.split(&self.qkv_rows(), -1)?;
        let heads = |p: &Tensor, h: usize| -> Result<Tensor> {
            Ok(p.try_reshape([b.clone(), l.clone(), SInt::Const(h), SInt::Const(self.head_dim)])?)
        };
        let q = q_norm.forward(&heads(&parts[0], self.num_heads)?)?.apply_rotary_emb(cos, sin, false)?;
        let k = k_norm.forward(&heads(&parts[1], self.num_kv_heads)?)?.apply_rotary_emb(cos, sin, false)?;
        Ok((q, k, heads(&parts[2], self.num_kv_heads)?))
    }
}

impl Module for Qwen3Attention {
    fn write_state(&self, prefix: &str, out: &mut StateDict) {
        let mut start = 0;
        for (name, rows) in ["q_proj.weight", "k_proj.weight", "v_proj.weight"].iter().zip(self.qkv_rows()) {
            out.insert(prefixed(prefix, name), self.qkv_weight.narrow(0, start, rows).expect("stacked qkv weight"));
            start += rows;
        }
        out.insert(prefixed(prefix, "o_proj.weight"), self.o_proj_weight.clone());
        self.q_norm.write_state(&prefixed(prefix, "q_norm"), out);
        self.k_norm.write_state(&prefixed(prefix, "k_norm"), out);
    }

    fn load_state_dict(&mut self, sd: &StateDict, prefix: &str) -> svod_tensor::error::Result<()> {
        let q = get_tensor(sd, &prefixed(prefix, "q_proj.weight"))?;
        let k = get_tensor(sd, &prefixed(prefix, "k_proj.weight"))?;
        let v = get_tensor(sd, &prefixed(prefix, "v_proj.weight"))?;
        // One buffer, as in `Qwen3MLP`: a lazy `cat` is re-read per part in
        // the GEMM's K loop.
        self.qkv_weight = Tensor::cat(&[&q, &k, &v], 0)?.contiguous();
        self.qkv_weight.realize()?;
        self.o_proj_weight = get_tensor(sd, &prefixed(prefix, "o_proj.weight"))?;
        self.q_norm.load_state_dict(sd, &prefixed(prefix, "q_norm"))?;
        self.k_norm.load_state_dict(sd, &prefixed(prefix, "k_norm"))?;
        self.head_norm = head_norm(&self.q_norm, &self.k_norm, self.num_heads, self.num_kv_heads)?;
        self.head_norm.realize()
    }
}
