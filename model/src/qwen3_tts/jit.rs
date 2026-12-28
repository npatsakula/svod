//! JIT wrappers of the talker. The prefill graphs assemble the prompt from
//! token ids and run the stack over it, producing the first logits, the last
//! hidden state and the stack's K/V caches; the step graph runs one frame
//! against those caches. The code predictor has its own prefill and step over
//! the caches of one frame. A batch's rows prefill one at a time — each into
//! its own cache row — and step together.

use svod_dtype::DType;
use svod_macros::jit_wrapper;
use svod_tensor::Tensor;
use svod_tensor::jit::shrink_axis;
use svod_tensor::nn::Layer;

use super::decoder::{CHUNK_SIZE, LEFT_CONTEXT, SpeechDecoder};
use super::prompt::{self, Prompt};
use super::talker::Talker;

/// Capacities the prompt's two id inputs are prepared at and shrunk to per
/// request: the lead (instruct over the assistant prompt's three opening
/// tokens) and the text.
pub const LEAD_CAP: usize = 1024;
pub const BODY_CAP: usize = 2048;

/// The code predictor's cache: the two tokens of a frame's prefill and its
/// 14 steps.
pub const CODE_PREDICTOR_CAPACITY: usize = 16;

/// Frames a [`DecoderChunkJit`] takes: a chunk and its left context.
pub const DECODER_CHUNK: usize = CHUNK_SIZE + LEFT_CONTEXT;

// The prompt's language: none for `Auto`, the input where declared.
macro_rules! language {
    () => {
        None
    };
    ($language:ident) => {
        Some(&$language)
    };
}

// `jit_wrapper!` for one prefill variant: without a language input (`Auto`),
// or with the named one.
macro_rules! prefill {
    ($name:ident $(, $language:ident)?) => {
        // The prompt — lead, text, speaker and, where declared, the language
        // — → the logits of its last token `[1, vocab]`, the last hidden
        // state `[1, 1, D]`, and the caches `[1, L, layers·Hkv, Dh]`.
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

                outputs { logits, past_hidden, k, v }

                build(lead_ids, body_ids, speaker, $($language,)? lead, body) {
                    let lead_ids = shrink_axis(lead_ids, 1, &lead)?;
                    let body_ids = shrink_axis(body_ids, 1, &body)?;
                    let prompt = Prompt {
                        lead_ids: &lead_ids,
                        body_ids: &body_ids,
                        speaker: &speaker,
                        language: language!($($language)?),
                    };
                    model.prefill(&prompt::embeds(model, &prompt)?)
                }
            }
        }
    };
}
prefill!(TalkerPrefillJit);
prefill!(TalkerPrefillLangJit, language);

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

// The prompt embeddings of the `Auto` prefill graph on their own — the
// assembly of `prompt::embeds` under the symbolic lead and body lengths —,
// for a test against the eager prompt.
#[cfg(test)]
jit_wrapper! {
    TalkerPrefillEmbedsJit(Talker) {
        lead_ids: Tensor,
        body_ids: Tensor,
        speaker: Tensor,
        vars {
            lead: (3, LEAD_CAP),
            body: (1, BODY_CAP),
        },

        outputs { embeds }

        build(lead_ids, body_ids, speaker, lead, body) {
            let lead_ids = shrink_axis(lead_ids, 1, &lead)?;
            let body_ids = shrink_axis(body_ids, 1, &body)?;
            prompt::embeds(model, &Prompt { lead_ids: &lead_ids, body_ids: &body_ids, speaker, language: None })
        }
    }
}

// One chunk of frames → its samples: `SpeechDecoder::forward` over the
// chunk shape of `chunked_decode`, CHUNK_SIZE frames with LEFT_CONTEXT before
// them, in f32 for the host. Every chunk runs through this one graph: a
// shorter one is right-padded — the decoder is causal — and its samples
// trimmed.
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
