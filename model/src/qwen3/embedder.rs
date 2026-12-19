//! Qwen3 embedding model: decoder backbone + last-token pooling + L2 normalize
//! (the `sentence-transformers` `modules.json` pipeline).
//!
//! Inputs are right-padded; `lengths` names each row's real token count and
//! the pooled token is the one at `lengths - 1`. Loads from the same
//! `model.safetensors` as [`Qwen3Model`] (bare keys, no `model.` prefix).

use std::path::Path;

use svod_dtype::DType;
use svod_tensor::Tensor;
use svod_tensor::nn::Module;

use crate::state::{self, StateDict};

use super::config::Qwen3Config;
use super::error::Result;
use super::model::{Packing, Qwen3Model, last_token};

#[derive(Clone, Module)]
pub struct Qwen3Embedding {
    #[module(key = "")]
    pub model: Qwen3Model,
    pub normalize: bool,
}

impl Qwen3Embedding {
    /// Fails as [`Qwen3Model::empty`] does.
    pub fn empty(config: Qwen3Config) -> Result<Self> {
        Ok(Self { model: Qwen3Model::empty(config)?, normalize: true })
    }

    /// Right-padded `input_ids` `(B, L)` + `lengths` `(B)` → f32 embeddings
    /// `(B, D)`. Each length is the row's real token count and must be in
    /// `1..=L`; the values are the device's, so the range goes unchecked and a
    /// row outside it saturates into itself.
    pub fn encode(&self, input_ids: &Tensor, lengths: &Tensor) -> Result<Tensor> {
        self.pool(last_token(&self.model.forward(input_ids)?, lengths)?)
    }

    /// Packed `input_ids` `(B, L)` (see [`Packing`]) → f32 embeddings
    /// `(B·S, D)` of the tokens at `pool_idx` `(B, S)`, each sequence's last.
    pub fn encode_packed(&self, input_ids: &Tensor, packing: &Packing, pool_idx: &Tensor) -> Result<Tensor> {
        let pooled = self.model.forward_packed_at(input_ids, packing, pool_idx)?;
        let (b, s, d) = (pooled.dim(0)?, pooled.dim(1)?, pooled.dim(2)?);
        self.pool(pooled.try_reshape([b * s, d])?)
    }

    fn pool(&self, pooled: Tensor) -> Result<Tensor> {
        let pooled = pooled.cast(DType::Float32);
        Ok(if self.normalize { pooled.lp_normalize(-1, 2)? } else { pooled })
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

    /// Load from a directory containing `model.safetensors` or multi-shard files.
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
