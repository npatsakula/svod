//! The talker's prompt: the embeddings the stack prefills on, assembled
//! from the text and codec tables as the reference's `generate` does for a
//! CustomVoice request.
//!
//! ```text
//! [instruct] role×3 [pad+nothink] [pad+think_bos] [pad+think_eos] [pad+speaker]
//!            [bos+codec_pad] [text₀+codec_pad] … [text_T₋₁+codec_pad] [eos+codec_pad] [pad+codec_bos]
//! ```
//!
//! `role` is the projection of the assistant prompt's first three tokens and
//! `instruct` the projection of a whole instruct prompt; a language other than
//! `Auto` replaces `[nothink, think_bos, think_eos]` by `[think, think_bos,
//! language, think_eos]`. The text tokens ride on the codec pad, every
//! control embedding on a codec token: the stack sees both streams summed.

use svod_tensor::Tensor;
use svod_tensor::nn::Layer;

use super::error::Result;
use super::talker::Talker;

/// The request's pieces. `lead_ids (1, Ni + 3)` is the instruct prompt's ids
/// (when there is one) followed by the assistant prompt's first three tokens
/// — the same projection reads both, so they are one input; `body_ids (1, T)`
/// is the text to speak; `speaker (1)` its codec id; `language (1)` the codec
/// id announcing the language, `None` for `Auto`.
pub(crate) struct Prompt<'a> {
    pub lead_ids: &'a Tensor,
    pub body_ids: &'a Tensor,
    pub speaker: &'a Tensor,
    pub language: Option<&'a Tensor>,
}

fn ids(v: &[usize]) -> Result<Tensor> {
    Ok(Tensor::from_slice(v.iter().map(|&i| i as i64).collect::<Vec<_>>()).try_reshape([1isize, v.len() as isize])?)
}

/// `ids` as a `(1, N)` int32 row.
#[cfg(test)]
pub(crate) fn ids_row(ids: &[i32]) -> Tensor {
    Tensor::from_slice(ids).try_reshape([1isize, ids.len() as isize]).expect("ids row")
}

/// The prompt's embeddings `(1, L, D)`.
pub(crate) fn embeds(talker: &Talker, prompt: &Prompt<'_>) -> Result<Tensor> {
    let c = &talker.config;
    let d = c.hidden_size;
    let codec = |v: &[usize]| -> Result<Tensor> { Ok(talker.codec_embedding.forward(&ids(v)?)?) };
    // `[tts_bos, tts_eos, tts_pad]` through table and projection.
    let controls = talker.text(&ids(&[talker.tts_bos_token_id, talker.tts_eos_token_id, talker.tts_pad_token_id])?)?;
    let (bos, eos, pad) = (controls.narrow(1, 0, 1)?, controls.narrow(1, 1, 1)?, controls.narrow(1, 2, 1)?);

    let codec0 = match prompt.language {
        None => codec(&[c.codec_nothink_id, c.codec_think_bos_id, c.codec_think_eos_id])?,
        Some(language) => {
            let think = ids(&[c.codec_think_id, c.codec_think_bos_id])?;
            talker.codec_embedding.forward(&Tensor::cat(&[&think, language, &ids(&[c.codec_think_eos_id])?], 1)?)?
        }
    };
    let speaker = talker.codec_embedding.forward(prompt.speaker)?;
    let codec1 = codec(&[c.codec_pad_id, c.codec_bos_id])?;
    let codec_input = Tensor::cat(&[&codec0, &speaker, &codec1], 1)?;
    let n = codec_input.dim_const(1)?;
    // `[pad × (n − 2), bos] + codec_input[:, :-1]`: the controls lead the
    // codec tokens by one.
    let mid = Tensor::cat(&[&pad.try_expand([1isize, (n - 2) as isize, d as isize])?, &bos], 1)?
        .try_add(&codec_input.narrow(1, 0, n - 1)?)?;

    let pad_codec = codec(&[c.codec_pad_id])?;
    let body = Tensor::cat(&[&talker.text(prompt.body_ids)?, &eos], 1)?.try_add(&pad_codec)?;
    let tail = pad.try_add(&codec(&[c.codec_bos_id])?)?;
    Ok(Tensor::cat(&[&talker.text(prompt.lead_ids)?, &mid, &body, &tail], 1)?)
}
