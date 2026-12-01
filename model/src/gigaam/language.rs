//! The language conditioning of the Multilingual checkpoints. A tag names
//! slots of a learned embedding; FiLM layers scale and shift chosen encoder
//! layers by the tag's vector, and a late fusion adds an MLP of the encoder's
//! output and it to that output.
//!
//! State keys: `embedding.weight` and `fusion.{in_proj,out_proj}.*`.

use svod_dtype::DType;
use svod_tensor::Tensor;
use svod_tensor::nn::{Linear, Module, StateDict, get_tensor, prefixed};

use crate::init::{Bias, fan_in_uniform, linear};

use super::LanguageConfig;
use super::error::{Error, Result};

/// The late fusion over every frame: `enc + out_proj(ReLU(in_proj([enc, language])))`, in f32.
#[derive(Clone, Module)]
pub struct LateFusion {
    pub in_proj: Linear,
    pub out_proj: Linear,
}

impl LateFusion {
    /// `encoded [B, width, T]` with the language vector `language [1, dim]` folded in.
    pub(crate) fn forward(&self, encoded: &Tensor, language: &Tensor) -> Result<Tensor> {
        let (b, t, dim) = (encoded.dim_const(0)?, encoded.dim_const(2)?, language.dim_const(1)?);
        let frames = encoded.try_transpose(1, 2)?;
        let language =
            language.try_reshape([1isize, 1isize, dim as isize])?.try_expand([b as isize, t as isize, dim as isize])?;
        let joined = Tensor::cat(&[&frames, &language], -1)?;
        let (bias, out_bias) = (bias(&self.in_proj), bias(&self.out_proj));
        let hidden = joined.linear().weight(&self.in_proj.weight).bias(bias).call()?.relu()?;
        let fused = hidden.linear().weight(&self.out_proj.weight).bias(out_bias).call()?;
        Ok(frames.try_add(&fused)?.try_transpose(1, 2)?)
    }
}

/// The bias of a `Linear` this model always gives one.
fn bias(layer: &Linear) -> &Tensor {
    layer.bias.as_ref().expect("GigaAM's late fusion linears are biased")
}

/// A model's language conditioning under one tag.
#[derive(Clone)]
pub struct Language {
    /// `[num_slots, embedding_dim]`: a vector per language slot.
    pub embedding: Tensor,
    /// The late fusion, where the checkpoint has one.
    pub fusion: Option<LateFusion>,
    /// The tag in use.
    pub tag: String,
    /// How much of each slot the tag is.
    weights: Vec<f32>,
    /// The tag's vector `[1, embedding_dim]`: the embedding's weighted sum of its slots.
    vector: Tensor,
}

impl Language {
    pub(crate) fn with_random_weights(config: &LanguageConfig, width: usize) -> Self {
        let mut this = Self {
            embedding: fan_in_uniform(&[config.num_slots, config.embedding_dim], config.embedding_dim, DType::Float32),
            fusion: config.fusion_hidden.map(|hidden| LateFusion {
                in_proj: linear(width + config.embedding_dim, hidden, Bias::FanIn, DType::Float32),
                out_proj: linear(hidden, width, Bias::FanIn, DType::Float32),
            }),
            tag: String::new(),
            weights: Vec::new(),
            vector: Tensor::from_slice([0f32]),
        };
        this.set_tag(config, &config.default_tag).expect("the default tag names a language of the config");
        this
    }

    pub(crate) fn from_state_dict(sd: &StateDict, config: &LanguageConfig, width: usize) -> Result<Self> {
        let mut this = Self::with_random_weights(config, width);
        this.load_state_dict(sd, "language")?;
        Ok(this)
    }

    /// Use `tag`: `"auto"`, a language code, or codes a speaker may share,
    /// `"ru-en"` or a JSON list of them, each weighed alike.
    pub fn set_tag(&mut self, config: &LanguageConfig, tag: &str) -> Result<()> {
        self.weights = tag_weights(tag, config)?;
        self.tag = tag.to_string();
        self.weigh()?;
        Ok(())
    }

    /// The tag's vector: the embedding's weighted sum of the tag's slots.
    pub fn vector(&self) -> &Tensor {
        &self.vector
    }

    fn weigh(&mut self) -> svod_tensor::error::Result<()> {
        let slots = self.embedding.dim_const(0)?;
        let weights = Tensor::from_slice(&self.weights).try_reshape([1isize, slots as isize])?;
        self.vector = weights.matmul(&self.embedding)?.contiguous();
        self.vector.realize()?;
        Ok(())
    }
}

/// How much of each slot `tag` is: its codes at a weight of one each, the
/// whole normalized to sum to one. Slot 0 is `auto`; a language's slot is its
/// index plus one.
fn tag_weights(tag: &str, config: &LanguageConfig) -> Result<Vec<f32>> {
    let tags: Vec<String> = if tag.starts_with('[') {
        serde_json::from_str(tag)
            .map_err(|_| Error::DecoderConfig { message: format!("language tag {tag:?} is no JSON list of tags") })?
    } else {
        vec![tag.to_string()]
    };
    let mut weights = vec![0.0; config.num_slots];
    for tag in &tags {
        for code in tag.trim().to_lowercase().split('-') {
            let slot = if code == "auto" {
                Some(0)
            } else {
                // Kazakh's two codes.
                let language = if code == "kz" { "kk" } else { code };
                config.languages.iter().position(|known| known == language).map(|at| at + 1)
            }
            .ok_or_else(|| Error::DecoderConfig {
                message: format!("unknown language {code:?} in tag {tag:?}: {:?} or \"auto\"", config.languages),
            })?;
            weights[slot] += 1.0;
        }
    }
    let sum: f32 = weights.iter().sum();
    if sum == 0.0 {
        return Err(Error::DecoderConfig { message: format!("language tag {tag:?} names no language") });
    }
    weights.iter_mut().for_each(|weight| *weight /= sum);
    Ok(weights)
}

impl Module for Language {
    fn write_state(&self, prefix: &str, out: &mut StateDict) {
        out.insert(prefixed(prefix, "embedding.weight"), self.embedding.clone());
        if let Some(fusion) = &self.fusion {
            fusion.write_state(&prefixed(prefix, "fusion"), out);
        }
    }

    fn load_state_dict(&mut self, sd: &StateDict, prefix: &str) -> svod_tensor::error::Result<()> {
        self.embedding = get_tensor(sd, &prefixed(prefix, "embedding.weight"))?;
        if let Some(fusion) = &mut self.fusion {
            fusion.load_state_dict(sd, &prefixed(prefix, "fusion"))?;
        }
        self.weigh()
    }
}
