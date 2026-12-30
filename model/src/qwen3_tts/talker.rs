//! The talker: the Qwen3 stack that generates codec frames, the text and
//! codec tables around it, and the code predictor that fills each frame's
//! other 15 codebooks.
//!
//! A frame is 16 codebooks. The stack is fed one token per frame — the sum of
//! the 16 codebooks' embeddings plus the pad embedding — and its head picks
//! codebook 0 of the next frame. The code predictor, a 5-layer stack reading
//! the talker's last hidden state and codebook 0, generates the other 15 one
//! token each, every step scored by its own head.
//!
//! Both stacks are fed projections rather than tokens of their own, so their
//! `embed_tokens` tables are the one-row placeholders of
//! `Qwen3Model::empty_stack`; the checkpoint's tables live here.

use snafu::ensure;
use svod_dtype::DType;
use svod_ir::SInt;
use svod_tensor::Tensor;
use svod_tensor::nn::{Embedding, Layer, Linear, Module, StateDict, get_tensor, prefixed};
use svod_tk::ops::{self, Act};

use crate::qwen3::{Qwen3Model, last_token};

use super::config::{CodePredictorConfig, TalkerConfig, TtsConfig};
use super::error::{ConfigSnafu, Result};

/// Loads under the checkpoint's `talker.` prefix.
#[derive(Clone)]
pub struct Talker {
    pub config: TalkerConfig,
    /// The text ids of the prompt's control tokens `[tts_bos, tts_eos,
    /// tts_pad]`.
    pub tts_bos_token_id: usize,
    pub tts_eos_token_id: usize,
    pub tts_pad_token_id: usize,
    stack: Qwen3Model,
    /// `model.text_embedding.weight` `[text_vocab_size, text_hidden_size]`:
    /// every text token enters through it and [`Self::text_projection`].
    pub text_embedding: Embedding,
    /// `text_projection.linear_fc1` then `linear_fc2`, with biases:
    /// `fc2(silu(fc1(x)))`.
    pub text_projection: [Linear; 2],
    /// `model.codec_embedding.weight` `[vocab_size, hidden_size]`: the
    /// stack's own tokens — codebook 0 and the control codes.
    pub codec_embedding: Embedding,
    /// `codec_head.weight` `[vocab_size, hidden_size]`, no bias: codebook 0
    /// of the next frame.
    pub codec_head: Linear,
    pub code_predictor: CodePredictor,
    /// [`Self::text`] of `[tts_pad_token_id]`, `(1, 1, D)`: added to every
    /// generated frame. The reference's `trailing_text_hidden`, which its
    /// non-streaming prompt holds at the pad.
    tts_pad_embed: Tensor,
}

impl Talker {
    pub fn empty(config: &TtsConfig, dtype: DType) -> Result<Self> {
        let talker = config.talker_config.clone();
        ensure!(
            talker.num_code_groups >= 2 && talker.num_code_groups == talker.code_predictor_config.num_code_groups,
            ConfigSnafu { message: "talker and predictor must agree on at least two codebooks".to_string() }
        );
        let stack = Qwen3Model::empty_stack(talker.stack_config(dtype.clone()))?;
        let text_embedding = Embedding::with_dims(talker.text_vocab_size, talker.text_hidden_size, dtype.clone());
        let text_projection = [
            Linear::with_dims(talker.text_hidden_size, talker.text_hidden_size, true, dtype.clone()),
            Linear::with_dims(talker.text_hidden_size, talker.hidden_size, true, dtype.clone()),
        ];
        // Keep this lazy: loading a checkpoint replaces the initial weights.
        let tts_pad_embed = pad_embed(&text_embedding, &text_projection, config.tts_pad_token_id)?;
        Ok(Self {
            stack,
            text_embedding,
            text_projection,
            codec_embedding: Embedding::with_dims(talker.vocab_size, talker.hidden_size, dtype.clone()),
            codec_head: Linear::with_dims(talker.hidden_size, talker.vocab_size, false, dtype.clone()),
            code_predictor: CodePredictor::empty(&talker.code_predictor_config, talker.hidden_size, dtype)?,
            tts_pad_embed,
            tts_bos_token_id: config.tts_bos_token_id,
            tts_eos_token_id: config.tts_eos_token_id,
            tts_pad_token_id: config.tts_pad_token_id,
            config: talker,
        })
    }

    /// Text tokens `ids (..., N)` → the prompt's embeddings `(..., D)`: the
    /// table, then the projection.
    pub fn text(&self, ids: &Tensor) -> Result<Tensor> {
        project_text(&self.text_embedding, &self.text_projection, ids)
    }

    /// The dtype both stacks compute in.
    pub(crate) fn dtype(&self) -> DType {
        self.stack.config.dtype.clone()
    }

    /// The prompt `embeds (B, L, D)` → the logits of its last token
    /// `(B, vocab_size)`, in f32 as the reference reads them to sample —
    /// codebook 0 of the first frame —, that last hidden state `(B, 1, D)` the
    /// code predictor reads, and the stack's caches `(B, L, layers·Hkv, Dh)`.
    pub fn prefill(&self, embeds: &Tensor) -> Result<(Tensor, Tensor, Tensor, Tensor)> {
        let (h, k, v) = self.stack.forward_embeds_with_kv(embeds)?;
        let past_hidden = seq_last(&h)?;
        let logits = self.codec_head.forward(&past_hidden)?.cast(DType::Float32);
        Ok((logits, past_hidden.try_unsqueeze(1)?, k, v))
    }

    /// One generated frame — `code0 (B, 1)` and `codes (B, 15)` are its 16
    /// codebooks — at the position `key_lens (B)`, the cached positions each
    /// row attends in `k_cache`/`v_cache (B, cap, layers·Hkv, Dh)`. → the
    /// logits of the next frame's codebook 0 `(B, vocab_size)`, in f32, the
    /// hidden state `(B, 1, D)`, and the frame's `(B, 1, layers·Hkv, Dh)` keys
    /// and values.
    pub fn step(
        &self,
        code0: &Tensor,
        codes: &Tensor,
        k_cache: &Tensor,
        v_cache: &Tensor,
        key_lens: &Tensor,
    ) -> Result<(Tensor, Tensor, Tensor, Tensor)> {
        let embeds = self.codebook_sum(code0, codes)?.try_add(&self.tts_pad_embed)?;
        let (h, k, v) = self.stack.forward_step(&embeds, k_cache, v_cache, key_lens)?;
        let logits = self.codec_head.forward(&h.try_squeeze(Some(1))?)?.cast(DType::Float32);
        Ok((logits, h, k, v))
    }

    /// A frame's summed codebook embeddings, before the text pad, `(B, 1, D)`.
    pub(crate) fn codebook_sum(&self, code0: &Tensor, codes: &Tensor) -> Result<Tensor> {
        let groups = self.config.num_code_groups - 1;
        let vocab = self.config.code_predictor_config.vocab_size;
        // Codebook `i + 1`'s rows follow codebook `i`'s in the predictor's
        // flat table.
        let offsets: Vec<i32> = (0..groups).map(|i| i as i32 * vocab as i32).collect();
        let flat = codes.try_add(&Tensor::from_slice(&offsets).try_reshape([1isize, groups as isize])?)?;
        let first = self.codec_embedding.forward(code0)?;
        let rest = self.code_predictor.codec_embeddings.forward(&flat)?;
        // Round to the model dtype only after all 16 codebooks have contributed.
        Ok(Tensor::cat(&[&first, &rest], 1)?.sum_with().axes(1).keepdim(true).call()?)
    }
}

fn project_text(embedding: &Embedding, [fc1, fc2]: &[Linear; 2], ids: &Tensor) -> Result<Tensor> {
    let x = embedding.forward(ids)?;
    let x =
        ops::linear(&x, &fc1.weight, ops::Linear { bias: fc1.bias.as_ref(), act: Act::Silu, ..Default::default() })?;
    Ok(ops::linear(&x, &fc2.weight, ops::Linear { bias: fc2.bias.as_ref(), ..Default::default() })?)
}

fn pad_embed(embedding: &Embedding, projection: &[Linear; 2], pad: usize) -> Result<Tensor> {
    let ids = Tensor::from_slice([pad as i64]).try_reshape([1isize, 1])?;
    project_text(embedding, projection, &ids)
}

impl Talker {
    pub fn state_dict(&self, prefix: &str) -> StateDict {
        let mut out = StateDict::new();
        self.write_state(prefix, &mut out);
        out
    }

    pub fn write_state(&self, prefix: &str, out: &mut StateDict) {
        self.stack.write_stack_state(&prefixed(prefix, "model"), out);
        out.insert(prefixed(prefix, "model.text_embedding.weight"), self.text_embedding.weight.clone());
        for (fc, name) in self.text_projection.iter().zip(["linear_fc1", "linear_fc2"]) {
            fc.write_state(&prefixed(prefix, &format!("text_projection.{name}")), out);
        }
        out.insert(prefixed(prefix, "model.codec_embedding.weight"), self.codec_embedding.weight.clone());
        self.codec_head.write_state(&prefixed(prefix, "codec_head"), out);
        self.code_predictor.write_state(&prefixed(prefix, "code_predictor"), out);
    }

    /// Loads the checkpoint's `talker.*` keys under `prefix`; fails on the
    /// first missing one.
    pub fn load_state_dict(&mut self, sd: &StateDict, prefix: &str) -> Result<()> {
        self.stack.load_stack_state_dict(sd, &prefixed(prefix, "model"))?;
        self.text_embedding.weight = get_tensor(sd, &prefixed(prefix, "model.text_embedding.weight"))?;
        for (fc, name) in self.text_projection.iter_mut().zip(["linear_fc1", "linear_fc2"]) {
            fc.load_state_dict(sd, &prefixed(prefix, &format!("text_projection.{name}")))?;
        }
        self.codec_embedding.weight = get_tensor(sd, &prefixed(prefix, "model.codec_embedding.weight"))?;
        self.codec_head.load_state_dict(sd, &prefixed(prefix, "codec_head"))?;
        self.code_predictor.load_state_dict(sd, &prefixed(prefix, "code_predictor"))?;
        self.tts_pad_embed = pad_embed(&self.text_embedding, &self.text_projection, self.tts_pad_token_id)?;
        self.tts_pad_embed.realize()?;
        Ok(())
    }
}

/// The hidden state of each row's last token: `(B, L, D)` → `(B, D)`.
fn seq_last(hidden: &Tensor) -> Result<Tensor> {
    let b = hidden.dim(0)?;
    let len = Tensor::from_lazy(hidden.dim(1)?.to_uop(DType::Int32)).try_reshape([1isize, 1])?;
    let lens = len.try_expand([b, SInt::Const(1)])?;
    Ok(last_token(hidden, &lens)?)
}

/// The sub-talker: a small Qwen3 stack over the projection of the talker's
/// last hidden state and codebook 0, generating codebooks 1..15 of a frame
/// one token each, every step scored by its own head.
///
/// The 15 embedding tables are stored flattened into one `[15·vocab, D]`
/// table — a step selects its row by `(step − 2)·vocab + code` — and the 15
/// heads stacked `[15, vocab, hidden]`: one graph serves every step, which it
/// reads off the cache length. Every row of a batch runs the same step.
#[derive(Clone)]
pub struct CodePredictor {
    pub config: CodePredictorConfig,
    stack: Qwen3Model,
    /// `model.codec_embedding.{i}.weight` `[vocab, D]` over `i`, flattened;
    /// entry `i` embeds codebook `i + 1`.
    pub codec_embeddings: Embedding,
    /// `lm_head.{i}.weight` `[vocab, hidden]` over `i`; entry `i` scores
    /// codebook `i + 1`.
    pub lm_heads: Tensor,
    /// `small_to_mtp_projection`: the talker's hidden size → this stack's.
    pub projection: Linear,
}

impl CodePredictor {
    fn empty(config: &CodePredictorConfig, talker_hidden: usize, dtype: DType) -> Result<Self> {
        let groups = config.num_code_groups - 1;
        Ok(Self {
            stack: Qwen3Model::empty_stack(config.stack_config(dtype.clone()))?,
            codec_embeddings: Embedding::with_dims(groups * config.vocab_size, talker_hidden, dtype.clone()),
            lm_heads: crate::init::fan_in_uniform(
                &[groups, config.vocab_size, config.hidden_size],
                config.hidden_size,
                dtype.clone(),
            ),
            projection: Linear::with_dims(talker_hidden, config.hidden_size, true, dtype),
            config: config.clone(),
        })
    }

    /// The frame's first forward: `inputs (B, 2, D)` is the talker's last
    /// hidden state over codebook 0's embedding. → the logits of codebook 1
    /// `(B, vocab)` and the caches `(B, 2, layers·Hkv, Dh)`.
    pub fn prefill(&self, inputs: &Tensor) -> Result<(Tensor, Tensor, Tensor)> {
        let (h, k, v) = self.stack.forward_embeds_with_kv(&self.projection.forward(inputs)?)?;
        Ok((self.score(&seq_last(&h)?, &Tensor::from_slice([0i32]))?, k, v))
    }

    /// The step at cache length `key_lens` — `2..=15`, the position its token
    /// takes, every row the same — over `code (B, 1)`, codebook `key_lens − 1`'s
    /// sample, scoring codebook `key_lens`. → the logits `(B, vocab)` and
    /// the token's `(B, 1, layers·Hkv, Dh)` keys and values.
    pub fn step(
        &self,
        code: &Tensor,
        k_cache: &Tensor,
        v_cache: &Tensor,
        key_lens: &Tensor,
    ) -> Result<(Tensor, Tensor, Tensor)> {
        // Row `(key_lens − 2)·vocab + code` of the flat table.
        let vocab = self.config.vocab_size as i32;
        let table = key_lens.narrow(0, 0, 1)?.try_sub(2i32)?.try_mul(vocab)?.try_reshape([1isize, 1])?;
        let embeds = self.codec_embeddings.forward(&table.try_add(code)?)?;
        let input = self.projection.forward(&embeds)?;
        let (h, k, v) = self.stack.forward_step(&input, k_cache, v_cache, key_lens)?;
        let head = key_lens.narrow(0, 0, 1)?.try_sub(1i32)?;
        Ok((self.score(&h.try_squeeze(Some(1))?, &head)?, k, v))
    }

    /// `h (B, hidden)` through head `which ()`, the step's → `(B, vocab)` in
    /// f32: the step's row of the heads seen as `[steps, vocab·hidden]`.
    fn score(&self, h: &Tensor, which: &Tensor) -> Result<Tensor> {
        let groups = self.config.num_code_groups - 1;
        let (vocab, hidden) = (self.config.vocab_size, self.config.hidden_size);
        let head = self.lm_heads.try_reshape([groups as isize, (vocab * hidden) as isize])?.embedding(which)?;
        let head = head.try_reshape([vocab as isize, hidden as isize])?;
        Ok(ops::linear(h, &head, ops::Linear::default())?.cast(DType::Float32))
    }
}

impl CodePredictor {
    pub fn write_state(&self, prefix: &str, out: &mut StateDict) {
        self.stack.write_stack_state(&prefixed(prefix, "model"), out);
        let groups = self.config.num_code_groups - 1;
        let vocab = self.config.vocab_size;
        for i in 0..groups {
            out.insert(
                prefixed(prefix, &format!("model.codec_embedding.{i}.weight")),
                self.codec_embeddings.weight.narrow(0, i * vocab, vocab).expect("flat embedding table"),
            );
            out.insert(
                prefixed(prefix, &format!("lm_head.{i}.weight")),
                self.lm_heads.narrow(0, i, 1).expect("stacked heads").try_squeeze(Some(0)).expect("one head"),
            );
        }
        self.projection.write_state(&prefixed(prefix, "small_to_mtp_projection"), out);
    }

    pub fn load_state_dict(&mut self, sd: &StateDict, prefix: &str) -> Result<()> {
        self.stack.load_stack_state_dict(sd, &prefixed(prefix, "model"))?;
        let groups = self.config.num_code_groups - 1;
        let tables: Vec<_> = (0..groups)
            .map(|i| get_tensor(sd, &prefixed(prefix, &format!("model.codec_embedding.{i}.weight"))))
            .collect::<svod_tensor::error::Result<_>>()?;
        let heads: Vec<_> = (0..groups)
            .map(|i| get_tensor(sd, &prefixed(prefix, &format!("lm_head.{i}.weight"))))
            .collect::<svod_tensor::error::Result<_>>()?;
        // One buffer each: the steps index rows across the tables.
        self.codec_embeddings.weight = Tensor::cat(&tables.iter().collect::<Vec<_>>(), 0)?.contiguous();
        self.codec_embeddings.weight.realize()?;
        self.lm_heads = Tensor::stack(&heads.iter().collect::<Vec<_>>(), 0)?.contiguous();
        self.lm_heads.realize()?;
        Ok(self.projection.load_state_dict(sd, &prefixed(prefix, "small_to_mtp_projection"))?)
    }
}
