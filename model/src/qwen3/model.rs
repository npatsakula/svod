//! Root Qwen3 decoder backbone: token embeddings → RoPE decoder stack →
//! final RMSNorm. Exposes `forward` returning the `(B, L, D)` last-hidden-state.
//!
//! Loads from a HuggingFace `model.safetensors` checkpoint with bare keys
//! (`embed_tokens.weight`, `layers.N.*`, `norm.weight` — no `model.` prefix).
//! Compute dtype is `config.dtype` (bf16 by default, f32 for CPU parity).
//!
//! **Padding convention: right.** Attention is causal, so a real token never
//! sees the padding after it and no mask is needed anywhere in the stack; the
//! attention runs with no key mask. Rows are then read back at
//! [`last_token`]. RoPE only enters through position differences, so this is
//! the reference's left-padded result to rounding.
//!
//! [`Qwen3Model::forward_packed`] takes rows that hold several sequences end
//! to end: each sequence restarts its positions at 0 and a segment mask keeps
//! it from seeing the ones packed before it, so the row's padding shrinks to
//! whatever the packer could not fill.

use std::path::Path;

use snafu::ensure;
use svod_dtype::{DType, ScalarDType};
use svod_ir::SInt;
use svod_tensor::Tensor;
use svod_tensor::nn::{Embedding, Layer, Module, RmsNorm, prefixed};

use crate::state::{self, StateDict};

use super::config::Qwen3Config;
use super::decoder_layer::{Qwen3DecoderLayer, rms_norm};
use super::error::{ContextLengthSnafu, Result};

#[derive(Clone, Module)]
pub struct Qwen3Model {
    #[module(skip)]
    pub config: Qwen3Config,
    #[module(key = "embed_tokens")]
    pub embeddings: Embedding,
    pub layers: Vec<Qwen3DecoderLayer>,
    pub norm: RmsNorm,
    /// `(cos, sin)` over every position the model admits, `[1, P, 1, Dh/2]` —
    /// the sequence-major broadcast the attention layout wants. Realized once
    /// at construction; a forward slices its prefix.
    #[module(skip)]
    rope: (Tensor, Tensor),
    /// The table's angular frequencies, `[Dh/2]` f32, for rotating packed
    /// rows' tokens at their own positions.
    #[module(skip)]
    inv_freq: Tensor,
}

/// The length multiple 16-bit concrete sequences pad to on a tk device, and
/// the embedder's packing-bucket granularity. It is not a kernel tile; tk's
/// kernels bound any length, and the symbolic sequence path executes at the
/// live length without padding.
pub(crate) const SEQUENCE_TILE: usize = 128;

/// Positions the rope cache holds: the context rounded up to
/// [`SEQUENCE_TILE`], because the concrete [`Qwen3Model::forward`] path pads a
/// 16-bit sequence to that tile on tk devices and narrows the cache to the
/// padded length. The symbolic path narrows to the upper bound and shrinks to
/// the live length without padding; rows past the context are only ever read by
/// concrete causal-invisible padding.
fn rope_positions(config: &Qwen3Config) -> usize {
    config.max_position_embeddings.max(1).next_multiple_of(SEQUENCE_TILE)
}

/// Sequence-major `(cos, sin)` for `positions` positions, realized.
fn rope_cache(config: &Qwen3Config, positions: usize) -> svod_tensor::error::Result<(Tensor, Tensor)> {
    let (cos, sin) = Tensor::rope_table(config.rope_theta, positions, config.head_dim, config.dtype.clone())?;
    let seq_major = |t: Tensor| t.try_transpose(1, 2).expect("4-D rope table").contiguous();
    let (cos, sin) = (seq_major(cos), seq_major(sin));
    Tensor::realize_batch([&cos, &sin])?;
    Ok((cos, sin))
}

/// The hidden states at `index` `[B, S]` positions of each row: `[B, L, D]`
/// gathered along the sequence → `[B, S, D]`.
pub(crate) fn gather_tokens(hidden: &Tensor, index: &Tensor) -> Result<Tensor> {
    let (b, d) = (hidden.dim(0)?, hidden.dim(2)?);
    let s = index.dim(1)?;
    let index = index.try_reshape([b.clone(), s.clone(), SInt::Const(1)])?.try_expand([b, s, d])?;
    Ok(hidden.gather(1, &index)?)
}

/// Every layer's `(B, T, Hkv, Dh)` keys or values side by side over the head
/// axis: the `(B, T, layers·Hkv, Dh)` a step's cache holds, layer `i`'s heads
/// from `i·Hkv`.
fn pack_kv(parts: &[Tensor]) -> Result<Tensor> {
    Ok(Tensor::cat(&parts.iter().collect::<Vec<_>>(), 2)?)
}

/// The hidden state of each row's last real token: `[B, L, D]` gathered at
/// `lengths - 1` → `[B, D]`.
///
/// **`lengths` `[B]` is the caller's contract: each entry in `1..=L`.** The
/// values live on the device — a JIT plan binds them long after this graph is
/// built — so the range cannot be checked here without a sync, and the gather
/// would answer an entry outside it with a row of zeros (an all-zero embedding,
/// a flat `sigmoid(0)` score). The index saturates into the row instead, so a
/// degenerate length pools a real token: the same rule [`super::Qwen3Embedder`]
/// applies when it embeds an empty row as one pad token.
pub(crate) fn last_token(hidden: &Tensor, lengths: &Tensor) -> Result<Tensor> {
    let (b, l) = (hidden.dim(0)?, hidden.dim(1)?);
    let dtype = lengths.dtype();
    let index = match l.as_const() {
        Some(len) => {
            let last = len.saturating_sub(1) as isize;
            lengths.try_sub(1)?.clamp().min(0isize).max(last).call()?
        }
        None => {
            let l_minus_1 = Tensor::from_lazy(l.to_uop(dtype)).try_sub(1)?;
            let last = l_minus_1.maximum(0isize)?;
            lengths.try_sub(1)?.clamp().min(0isize).max(&last).call()?
        }
    };
    let index = index.try_reshape([b, SInt::Const(1)])?;
    Ok(gather_tokens(hidden, &index)?.try_squeeze(Some(1))?)
}

/// The layout of packed rows — several sequences end to end in one row of
/// `[B, L]` tokens, both tables `[B, L]` `i32`.
#[derive(Clone, Copy)]
pub struct Packing<'a> {
    /// Each token's position within its own sequence.
    pub positions: &'a Tensor,
    /// The row index of the first token of each token's sequence; a token
    /// attends to nothing before it.
    pub seg_start: &'a Tensor,
}

impl Qwen3Model {
    /// Fails on a `head_dim` below 2 or odd, and when the rope tables cannot be realized on the default device.
    pub fn empty(config: Qwen3Config) -> Result<Self> {
        let vocab_size = config.vocab_size;
        Self::with_embeddings(config, vocab_size)
    }

    /// The stack without a token table: a model fed embeddings of its own
    /// (`forward_embeds`, `forward_step`) reads `embed_tokens` never, so the
    /// table is one row. [`Self::load_stack_state_dict`] loads such a model.
    pub(crate) fn empty_stack(config: Qwen3Config) -> Result<Self> {
        Self::with_embeddings(config, 1)
    }

    fn with_embeddings(config: Qwen3Config, vocab_size: usize) -> Result<Self> {
        let dtype = config.dtype.clone();
        let embeddings = crate::init::embedding(vocab_size, config.hidden_size, dtype.clone());
        let layers = (0..config.num_hidden_layers).map(|_| Qwen3DecoderLayer::empty(&config)).collect();
        let norm = RmsNorm::with_dims(config.hidden_size, config.rms_norm_eps, dtype);
        let rope = rope_cache(&config, rope_positions(&config))?;
        let inv_freq = Tensor::rope_inv_freq(config.rope_theta, config.head_dim)?;
        inv_freq.realize()?;
        Ok(Self { config, embeddings, layers, norm, rope, inv_freq })
    }

    /// [`Module::write_state`] for the layers and the final norm alone: the
    /// state a [`Self::empty_stack`] model owns.
    pub(crate) fn write_stack_state(&self, prefix: &str, out: &mut StateDict) {
        self.layers.write_state(&prefixed(prefix, "layers"), out);
        self.norm.write_state(&prefixed(prefix, "norm"), out);
    }

    /// [`Module::load_state_dict`] for the layers and the final norm alone,
    /// from a checkpoint whose keys are `layers.N.*` and `norm.weight` under
    /// `prefix`.
    pub(crate) fn load_stack_state_dict(&mut self, sd: &StateDict, prefix: &str) -> Result<()> {
        self.layers.load_state_dict(sd, &prefixed(prefix, "layers"))?;
        Ok(self.norm.load_state_dict(sd, &prefixed(prefix, "norm"))?)
    }

    /// The `(cos, sin)` prefix of the realized cache covering `positions`
    /// positions — sequence-major `[1, positions, 1, Dh/2]`.
    pub(crate) fn rope_prefix(&self, positions: usize) -> Result<(Tensor, Tensor)> {
        Ok((self.rope.0.narrow(1, 0, positions)?, self.rope.1.narrow(1, 0, positions)?))
    }

    /// `(cos, sin)` at each token's own position, `positions` `[B, L]` →
    /// `[B, L, 1, Dh/2]`, by the cache's own arithmetic (f32 angles, then the
    /// model dtype): the rows the cache holds at those positions, without a
    /// gather over its `P` rows.
    fn rope_at(&self, positions: &Tensor) -> Result<(Tensor, Tensor)> {
        let (b, l) = (positions.dim(0)?, positions.dim(1)?);
        let angles = positions
            .cast(DType::Float32)
            .try_reshape([b, l, SInt::Const(1), SInt::Const(1)])?
            .try_mul(&self.inv_freq)?;
        let dtype = self.config.dtype.clone();
        Ok((angles.cos()?.cast(dtype.clone()), angles.sin()?.cast(dtype)))
    }

    /// `(cos, sin)` rotating a sequence of `seq` tokens by positions
    /// `0..seq`: the cache's rows, narrowed to a concrete length or to a
    /// symbolic one's live extent within its bound.
    fn rope_for_seq(&self, seq: SInt) -> Result<(Tensor, Tensor)> {
        let max_position_embeddings = self.config.max_position_embeddings;
        let Some(seq_len) = seq.as_const() else {
            let cap = seq.vmax().ok_or_else(|| {
                svod_tensor::error::Error::from(svod_tensor::error::ErrorKind::SymbolicShapeUnsupported {
                    operation: "Qwen3Model over a symbolic sequence axis".to_string(),
                })
            })?;
            ensure!(cap <= max_position_embeddings, ContextLengthSnafu { seq_len: cap, max_position_embeddings });
            let (cos_cap, sin_cap) = self.rope_prefix(cap)?;
            let cos = cos_cap.try_shrink([None, Some((SInt::Const(0), seq.clone())), None, None])?;
            let sin = sin_cap.try_shrink([None, Some((SInt::Const(0), seq)), None, None])?;
            return Ok((cos, sin));
        };
        ensure!(seq_len <= max_position_embeddings, ContextLengthSnafu { seq_len, max_position_embeddings });
        self.rope_prefix(seq_len)
    }

    /// Sequence length the stack runs at: on a device with tk kernels,
    /// 16-bit activations pad up to [`SEQUENCE_TILE`]; padded rows are
    /// causal-invisible and sliced off again.
    fn padded_len(&self, seq_len: usize) -> usize {
        let sixteen_bit = matches!(self.config.dtype.base(), ScalarDType::BFloat16 | ScalarDType::Float16);
        if sixteen_bit && svod_tk::ops::supported(&self.embeddings.weight.device()) {
            seq_len.next_multiple_of(SEQUENCE_TILE)
        } else {
            seq_len
        }
    }

    /// Right-padded `input_ids` `(B, L)` → last-hidden-state `(B, L, D)`, for
    /// any `L` within the config's context.
    pub fn forward(&self, input_ids: &Tensor) -> Result<Tensor> {
        let seq_sint = input_ids.dim(1)?;
        let Some(seq_len) = seq_sint.as_const() else {
            let (cos, sin) = self.rope_for_seq(seq_sint)?;
            return self.stack(input_ids, &(cos, sin), None, None);
        };
        ensure!(
            seq_len <= self.config.max_position_embeddings,
            ContextLengthSnafu { seq_len, max_position_embeddings: self.config.max_position_embeddings }
        );
        let padded = self.padded_len(seq_len);
        // Any id is a valid pad under the causal mask; zero is the cheapest.
        let ids = if padded > seq_len {
            input_ids.try_pad(&[(0, 0), (0, (padded - seq_len) as isize)])?
        } else {
            input_ids.clone()
        };
        let rope = self.rope_prefix(padded)?;
        let h = self.stack(&ids, &rope, None, None)?;
        Ok(if padded > seq_len { h.narrow(1, 0, seq_len)? } else { h })
    }

    /// `hidden (B, L, D)`, tokens the caller embedded, → its last-hidden-state
    /// `(B, L, D)` and the stack's keys and values `(B, L, layers·Hkv, Dh)`
    /// each with layer `i`'s heads from `i·Hkv`: the caches of the steps that
    /// follow, as [`Self::forward_step`] reads them. [`Self::forward`] without
    /// the token table and without the tile padding of 16-bit rows: a caller
    /// that caches what the stack saw keeps its rows whole.
    pub(crate) fn forward_embeds_with_kv(&self, hidden: &Tensor) -> Result<(Tensor, Tensor, Tensor)> {
        let rope = self.rope_for_seq(hidden.dim(1)?)?;
        self.stack_with_kv(hidden, &rope)
    }

    /// One token's `hidden (B, 1, D)` after the `key_lens (B)` cached
    /// positions of `k_cache` and `v_cache (B, cap, layers·Hkv, Dh)` — its
    /// position too — → `(B, 1, D)`, and the token's `(B, 1, layers·Hkv, Dh)`
    /// keys and values for the caller to append at `key_lens`.
    pub(crate) fn forward_step(
        &self,
        hidden: &Tensor,
        k_cache: &Tensor,
        v_cache: &Tensor,
        key_lens: &Tensor,
    ) -> Result<(Tensor, Tensor, Tensor)> {
        let rope = self.rope_at(&key_lens.try_reshape([key_lens.dim(0)?, SInt::Const(1)])?)?;
        let kv_heads = self.config.num_key_value_heads;
        let mut h = hidden.clone();
        let (mut ks, mut vs) = (Vec::new(), Vec::new());
        for (layer, head_start) in self.layers.iter().zip((0..).step_by(kv_heads)) {
            let (next, k, v) = layer.forward_step(&h, &rope, k_cache, v_cache, key_lens, head_start)?;
            h = next;
            ks.push(k);
            vs.push(v);
        }
        Ok((rms_norm(&self.norm, &h)?, pack_kv(&ks)?, pack_kv(&vs)?))
    }

    fn stack_with_kv(&self, hidden: &Tensor, rope: &(Tensor, Tensor)) -> Result<(Tensor, Tensor, Tensor)> {
        let mut h = hidden.clone();
        let (mut ks, mut vs) = (Vec::new(), Vec::new());
        for layer in &self.layers {
            let (next, k, v) = layer.forward_packed_with_kv(&h, rope, None)?;
            h = next;
            ks.push(k);
            vs.push(v);
        }
        Ok((rms_norm(&self.norm, &h)?, pack_kv(&ks)?, pack_kv(&vs)?))
    }

    /// Packed `input_ids` `(B, L)` → last-hidden-state `(B, L, D)`: every
    /// token is rotated by its own position and sees only its own sequence.
    /// `L` is the caller's — the packer sizes rows to [`SEQUENCE_TILE`].
    pub fn forward_packed(&self, input_ids: &Tensor, packing: &Packing) -> Result<Tensor> {
        let rope = self.rope_at(packing.positions)?;
        self.stack(input_ids, &rope, Some(packing.seg_start), None)
    }

    /// [`Self::forward_packed`] at the tokens `at` `(B, S)` alone, `(B, S, D)`:
    /// the last layer runs [`Qwen3DecoderLayer`]'s `forward_at`, so every token
    /// is attended to and only those are transformed.
    pub fn forward_packed_at(&self, input_ids: &Tensor, packing: &Packing, at: &Tensor) -> Result<Tensor> {
        let rope = self.rope_at(packing.positions)?;
        self.stack(input_ids, &rope, Some(packing.seg_start), Some(at))
    }

    /// The decoder stack and final norm over embedded `ids`, of every token
    /// or of those at `at` `(B, S)`.
    fn stack(
        &self,
        ids: &Tensor,
        rope: &(Tensor, Tensor),
        seg_start: Option<&Tensor>,
        at: Option<&Tensor>,
    ) -> Result<Tensor> {
        let h = self.embeddings.forward(ids)?;
        self.stack_embeds(h, rope, seg_start, at)
    }

    /// [`Self::stack`] over `hidden`: tokens embedded by the caller.
    fn stack_embeds(
        &self,
        hidden: Tensor,
        rope: &(Tensor, Tensor),
        seg_start: Option<&Tensor>,
        at: Option<&Tensor>,
    ) -> Result<Tensor> {
        let mut h = hidden;
        let (last, rest) = match (at, self.layers.split_last()) {
            (Some(at), Some((last, rest))) => (Some((last, at)), rest),
            _ => (None, &self.layers[..]),
        };
        for layer in rest {
            h = layer.forward_packed(&h, rope, seg_start)?;
        }
        if let Some((last, at)) = last {
            h = last.forward_at(&h, rope, seg_start, at)?;
        } else if let Some(at) = at {
            h = gather_tokens(&h, at)?;
        }
        rms_norm(&self.norm, &h)
    }

    pub fn from_hub(model_id: &str, mut config: Qwen3Config) -> Result<Self> {
        Self::from_hub_with_revision(model_id, "main", &mut config)
    }

    pub fn from_hub_with_revision(model_id: &str, revision: &str, config: &mut Qwen3Config) -> Result<Self> {
        let repo = crate::hub::HubRepo::open(model_id, revision)?;
        let cfg_path = repo.get("config.json")?;
        let parsed = Qwen3Config::from_json(&cfg_path)?;
        config.merge_structural_from(&parsed);

        let dir = crate::qwen3::download_safetensors(&repo)?;
        Self::from_safetensors_dir(&dir, config.clone())
    }

    pub fn from_safetensors(path: &Path, config: Qwen3Config) -> Result<Self> {
        let sd = state::load_safetensors(path)?;
        Self::from_state_dict(&sd, config)
    }

    /// Load from a directory containing `model.safetensors` (single-file) or
    /// `model.safetensors.index.json` + shards (multi-shard).
    pub fn from_safetensors_dir(dir: &Path, config: Qwen3Config) -> Result<Self> {
        let sd = state::load_safetensors_dir(dir)?;
        Self::from_state_dict(&sd, config)
    }

    pub fn from_state_dict(sd: &StateDict, config: Qwen3Config) -> Result<Self> {
        let dtype = config.dtype.clone();
        let mut model = Self::empty(config)?;
        model.load_state_dict(&state::cast_all(sd, dtype)?, "")?;
        Ok(model)
    }
}
