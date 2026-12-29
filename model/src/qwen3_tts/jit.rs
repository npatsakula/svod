//! JIT wrappers of the talker. The generator assembles the prompt embeddings
//! from token ids, then runs a shared stack over them for the first logits,
//! last hidden state and K/V caches. The step graph runs one frame
//! against those caches. The code predictor has its own prefill and step over
//! the caches of one frame. A batch's rows prefill one at a time — each into
//! its own cache row — and step together.

use svod_dtype::DType;
use svod_macros::jit_wrapper;
use svod_tensor::Tensor;
use svod_tensor::jit::{self, shrink_axis};
use svod_tensor::nn::Layer;

use super::decoder::{CHUNK_SIZE, LEFT_CONTEXT, SpeechDecoder};
use super::prompt::{Prompt, embeds};
use super::talker::Talker;

/// Capacities the prompt's two id inputs are prepared at and shrunk to per
/// request: the lead (instruct over the assistant prompt's three opening
/// tokens) and the text.
pub const LEAD_CAP: usize = 1024;
pub const BODY_CAP: usize = 2048;

/// Maximum prompt length: the lead, the body and the fixed tokens of a named language.
pub const PROMPT_CAP: usize = LEAD_CAP + BODY_CAP + 8;

/// The code predictor's cache: the two tokens of a frame's prefill and its
/// 14 steps.
pub const CODE_PREDICTOR_CAPACITY: usize = 16;

/// Maximum frames a [`DecoderChunkJit`] takes: a chunk and its left context.
pub const DECODER_CHUNK: usize = CHUNK_SIZE + LEFT_CONTEXT;

/// Keep a graph on first use of its prompt variant or decoder capacity.
pub(super) fn prepare_once<J>(slot: &mut Option<J>, prepare: impl FnOnce() -> jit::Result<J>) -> jit::Result<&mut J> {
    Ok(match slot {
        Some(jit) => jit,
        None => slot.insert(prepare()?),
    })
}

// The prompt's language: none for `Auto`, the input where declared.
macro_rules! language {
    () => {
        None
    };
    ($language:ident) => {
        Some($language)
    };
}

// The public single-graph prefills and the generator's embedding-only
// variants take the same prompt inputs, with a language id unless `Auto`.
macro_rules! prompt_graph {
    ($name:ident $(, $language:ident)? => $forward:ident($($out:ident),+)) => {
        jit_wrapper! {
            $name(Talker) {
                lead_ids: Tensor,
                body_ids: Tensor,
                speaker: Tensor,
                $($language: Tensor,)?
                vars {
                    lead: (3, LEAD_CAP),
                    body: (1, BODY_CAP),
                },

                outputs { $($out),+ }

                build(lead_ids, body_ids, speaker, $($language,)? lead, body) {
                    let lead_ids = shrink_axis(lead_ids, 1, &lead)?;
                    let body_ids = shrink_axis(body_ids, 1, &body)?;
                    let prompt = Prompt {
                        lead_ids: &lead_ids,
                        body_ids: &body_ids,
                        speaker,
                        language: language!($($language)?),
                    };
                    $forward(model, &prompt)
                }
            }
        }
    };
}

fn prefill(model: &Talker, prompt: &Prompt<'_>) -> super::error::Result<(Tensor, Tensor, Tensor, Tensor)> {
    model.prefill(&embeds(model, prompt)?)
}

prompt_graph!(TalkerPrefillJit => prefill(logits, past_hidden, k, v));
prompt_graph!(TalkerPrefillLangJit, language => prefill(logits, past_hidden, k, v));
prompt_graph!(TalkerPrefillEmbedsJit => embeds(embeds));
prompt_graph!(TalkerPrefillLangEmbedsJit, language => embeds(embeds));

// The stack needs a single bounded sequence variable for tk kernels, not
// the prompt graph's compound `lead + body + 7 (or 8)`. Both variants feed
// this graph one row at a time.
jit_wrapper! {
    TalkerStackJit(Talker) {
        embeds: Tensor,
        vars { length: (1, PROMPT_CAP.min(model.config.max_position_embeddings)) },

        outputs { logits, past_hidden, k, v }

        build(embeds, length) {
            model.prefill(&shrink_axis(embeds, 1, &length)?)
        }
    }
}

// One frame of every row: `code0 [B, 1]`, `codes [B, 15]`, the rows' cache
// lengths `key_lens [B]` (their positions) and the caches
// `[B, cap, layers·Hkv, Dh]` → the next frame's logits `[B, vocab]`, the
// hidden state `[B, 1, D]`, and the frame's `[B, 1, layers·Hkv, Dh]` keys
// and values, for the host to append at `key_lens`. The attention reads a
// row's cache over its `key_lens` live keys alone: the capacity a generator
// prepares costs nothing per frame.
jit_wrapper! {
    TalkerStepJit(Talker) {
        code0: Tensor,
        codes: Tensor,
        key_lens: Tensor,
        k_cache: Tensor,
        v_cache: Tensor,

        outputs { logits, past_hidden, k, v }

        build(code0, codes, key_lens, k_cache, v_cache) {
            model.step(code0, codes, k_cache, v_cache, key_lens)
        }
    }
}

// The code predictor over a frame's first two tokens: the talker's last
// hidden state `[B, 1, D]` over codebook 0's embedding → codebook 1's logits
// `[B, vocab]` and the frame's caches `[B, 2, layers·Hkv, Dh]`.
jit_wrapper! {
    CodePredictorPrefillJit(Talker) {
        past_hidden: Tensor,
        code0: Tensor,

        outputs { logits, k, v }

        build(past_hidden, code0) {
            let inputs = Tensor::cat(&[past_hidden, &model.codec_embedding.forward(code0)?], 1)?;
            model.code_predictor.prefill(&inputs)
        }
    }
}

// One step of every row's frame at the same cache length `key_lens` —
// `2..=15` — over `code [B, 1]`: the next codebook's logits `[B, vocab]` and
// the token's `[B, 1, layers·Hkv, Dh]` keys and values.
jit_wrapper! {
    CodePredictorStepJit(Talker) {
        code: Tensor,
        key_lens: Tensor,
        k_cache: Tensor,
        v_cache: Tensor,

        outputs { logits, k, v }

        build(code, key_lens, k_cache, v_cache) {
            model.code_predictor.step(code, k_cache, v_cache, key_lens)
        }
    }
}

// One chunk of frames, including left context, → its samples in f32.
// The decoder is causal: a chunk shorter than the graph's capacity can
// be right-padded and its samples trimmed.
jit_wrapper! {
    DecoderChunkJit(SpeechDecoder) {
        codes: Tensor,

        outputs { wav }

        build(codes) {
            let wav = model.forward_chunk(codes)?.cast(DType::Float32);
            Ok::<_, super::error::Error>(wav)
        }
    }
}
