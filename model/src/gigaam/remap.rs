//! Checkpoint keys to the model's own layout: the `model.` prefix off, the
//! checkpoint's redundant nesting flattened, and what the model keeps once
//! left single. Strict: a key this does not place is an error, never a skip.

use crate::state::StateDict;

use super::GigaAmConfig;
use super::error::{Error, Result};

/// Every key of a GigaAM checkpoint to where the model keeps it.
pub fn remap_checkpoint(sd: StateDict, config: &GigaAmConfig) -> Result<StateDict> {
    // Where each stack's layers begin, counted over every stack: the FiLM
    // projections are keyed by such a layer index in the checkpoint.
    let mut bounds = Vec::with_capacity(config.encoder.stacks.len());
    let mut first = 0;
    for stack in &config.encoder.stacks {
        bounds.push((first, first + stack.layers));
        first += stack.layers;
    }
    // The rotary tables by head width, in the order the stacks first name one.
    let mut widths: Vec<usize> = Vec::new();
    for width in config.encoder.stacks.iter().map(|stack| stack.head_dim) {
        if !widths.contains(&width) {
            widths.push(width);
        }
    }
    let mut out = StateDict::new();
    for (key, tensor) in sd {
        if let Some(key) = remap_key(&key, &bounds, &widths)? {
            out.insert(key, tensor);
        }
    }
    Ok(out)
}

/// Where one checkpoint key lives, or `None` for what the model derives itself.
fn remap_key(key: &str, stack_bounds: &[(usize, usize)], widths: &[usize]) -> Result<Option<String>> {
    let name = key.strip_prefix("model.").ok_or_else(|| unknown(key))?;
    let parts: Vec<&str> = name.split('.').collect();
    Ok(Some(match parts.as_slice() {
        // The front end's filterbank and window: derived.
        ["preprocessor", ..] => return Ok(None),
        // The rotary tables every stack reads are the encoder's own bank; a
        // stack's copy of it is the same table saved again.
        ["encoder", "encoder", "rope_bank", "tables", table, param @ ("cos" | "sin")] => {
            let width = table
                .strip_prefix("ed")
                .and_then(|rest| rest.split_once('_'))
                .and_then(|(width, _)| width.parse().ok());
            let rope = widths.iter().position(|&d| Some(d) == width).ok_or_else(|| unknown(key))?;
            format!("encoder.rope.{rope}.{param}")
        }
        ["encoder", "encoder", "encoders", _, "rope_bank", ..] => return Ok(None),
        ["encoder", "encoder_embed", rest @ ..] => format!("encoder.frontend.{}", rest.join(".")),
        ["encoder", "encoder", "out_norm", param] => format!("encoder.out_norm.{param}"),
        ["encoder", "language_film", "projections", layer, param] => {
            let layer: usize = layer.parse().map_err(|_| unknown(key))?;
            let (stack, local) = stack_of(layer, stack_bounds).ok_or_else(|| unknown(key))?;
            format!("encoder.stacks.{stack}.film.{local}.{param}")
        }
        ["encoder", "encoder", "encoders", stack, rest @ ..] => format!("encoder.stacks.{stack}.{}", rest.join(".")),
        ["heads", head, rest @ ..] => format!("heads.{head}.{}", head_key(rest).ok_or_else(|| unknown(key))?),
        ["language_embedding", "weight"] => "language.embedding.weight".to_string(),
        ["language_fusion", "kernel", "0", param] => format!("language.fusion.in_proj.{param}"),
        ["language_fusion", "kernel", "3", param] => format!("language.fusion.out_proj.{param}"),
        _ => return Err(unknown(key)),
    }))
}

/// The stack a layer counted over every stack is in, and its index there, where
/// `bounds` are the layers `[first, last)` of every stack in turn.
fn stack_of(layer: usize, stack_bounds: &[(usize, usize)]) -> Option<(usize, usize)> {
    let stack = stack_bounds.iter().rposition(|&(first, _)| first <= layer)?;
    (layer < stack_bounds[stack].1).then_some((stack, layer - stack_bounds[stack].0))
}

/// The rest of a head's key: the CTC projection's own, or an RNN-T predictor's
/// and joint's. `joint_net.0` is the ReLU and holds nothing.
fn head_key(parts: &[&str]) -> Option<String> {
    Some(match parts {
        ["decoder_layers", "0", param] => (*param).to_string(),
        ["decoder", "embed", "weight"] => "predictor.embed".to_string(),
        ["decoder", "lstm", param] => format!("predictor.{}", lstm_param(param)?),
        ["joint", sub @ ("enc" | "pred"), "weight"] => format!("joint.{sub}_w"),
        ["joint", sub @ ("enc" | "pred"), "bias"] => format!("joint.{sub}_b"),
        ["joint", "joint_net", "1", "weight"] => "joint.out_w".to_string(),
        ["joint", "joint_net", "1", "bias"] => "joint.out_b".to_string(),
        _ => return None,
    })
}

/// A PyTorch LSTM parameter, `weight_ih_l0`, to the predictor's `lstm.0.w_ih`.
fn lstm_param(token: &str) -> Option<String> {
    let (name, layer) = token.rsplit_once("_l")?;
    if layer.is_empty() || !layer.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let name = match name {
        "weight_ih" => "w_ih",
        "weight_hh" => "w_hh",
        "bias_ih" => "b_ih",
        "bias_hh" => "b_hh",
        _ => return None,
    };
    Some(format!("lstm.{layer}.{name}"))
}

fn unknown(key: &str) -> Error {
    Error::CheckpointConfig { message: format!("checkpoint key {key:?} is no GigaAM one this model knows") }
}
