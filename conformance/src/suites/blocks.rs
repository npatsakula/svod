//! Neural-network block conformance suite: RMSNorm, LayerNorm, 2-layer SiLU MLP,
//! SDPA with boolean mask, repeated residual+norm+shared-scalar-broadcast guard,
//! and batched mini transformer block.

use svod_tensor::Tensor;
use svod_tensor::nn::{Layer, LayerNorm, Linear, RmsNorm};

use crate::capabilities::{BackendCapabilities, DTypeSet, Requirements};
use crate::runner::ConformanceCase;
use crate::suites::{check_against_cpu, primary_float, tensor_float, tensor_float_from_slice};

pub fn cases() -> Vec<ConformanceCase> {
    vec![
        ConformanceCase::new("blocks::rmsnorm", Requirements::any_float(), rmsnorm),
        ConformanceCase::new("blocks::layernorm", Requirements::any_float(), layernorm),
        ConformanceCase::new("blocks::silu_mlp_2layer", Requirements::any_float(), silu_mlp_2layer),
        ConformanceCase::new(
            "blocks::sdpa_bool_mask",
            Requirements::any_float().with_dtypes(DTypeSet::BOOL),
            sdpa_bool_mask,
        ),
        ConformanceCase::new(
            "blocks::repeated_residual_norm_shared_scalar",
            Requirements::any_float(),
            repeated_residual_norm_shared_scalar,
        ),
        ConformanceCase::new(
            "blocks::batched_mini_transformer",
            Requirements::any_float().with_dtypes(DTypeSet::BOOL),
            batched_mini_transformer,
        ),
        ConformanceCase::new("blocks::multi_branch_avg_pool", Requirements::any_float(), multi_branch_avg_pool),
    ]
}

fn rmsnorm(caps: &BackendCapabilities) -> Result<(), String> {
    let dtype = primary_float(caps)?;
    check_against_cpu(caps, &dtype, "blocks::rmsnorm", || {
        let x = tensor_float(&dtype, &[2, 6, 16], 501, -2.0, 2.0)?;
        let w = tensor_float(&dtype, &[16], 502, 0.5, 1.5)?;
        RmsNorm::new(w, 1e-5).forward(&x).map_err(|e| e.to_string())
    })
}

fn layernorm(caps: &BackendCapabilities) -> Result<(), String> {
    let dtype = primary_float(caps)?;
    check_against_cpu(caps, &dtype, "blocks::layernorm", || {
        let x = tensor_float(&dtype, &[2, 6, 16], 503, -2.0, 2.0)?;
        let w = tensor_float(&dtype, &[16], 504, 0.5, 1.5)?;
        let b = tensor_float(&dtype, &[16], 505, -0.25, 0.25)?;
        LayerNorm::new(w, Some(b), 1e-5).forward(&x).map_err(|e| e.to_string())
    })
}

fn silu_mlp_2layer(caps: &BackendCapabilities) -> Result<(), String> {
    let dtype = primary_float(caps)?;
    check_against_cpu(caps, &dtype, "blocks::silu_mlp_2layer", || {
        let x = tensor_float(&dtype, &[2, 6, 16], 506, -1.0, 1.0)?;
        let fc1 = Linear::new(
            tensor_float(&dtype, &[32, 16], 507, -0.4, 0.4)?,
            Some(tensor_float(&dtype, &[32], 508, -0.1, 0.1)?),
        );
        let fc2 = Linear::new(
            tensor_float(&dtype, &[16, 32], 509, -0.4, 0.4)?,
            Some(tensor_float(&dtype, &[16], 510, -0.1, 0.1)?),
        );
        let h = fc1.forward(&x).and_then(|t| t.silu()).map_err(|e| e.to_string())?;
        fc2.forward(&h).map_err(|e| e.to_string())
    })
}

fn sdpa_bool_mask(caps: &BackendCapabilities) -> Result<(), String> {
    let dtype = primary_float(caps)?;
    check_against_cpu(caps, &dtype, "blocks::sdpa_bool_mask", || {
        let q = tensor_float(&dtype, &[2, 2, 6, 8], 511, -0.8, 0.8)?;
        let k = tensor_float(&dtype, &[2, 2, 6, 8], 512, -0.8, 0.8)?;
        let v = tensor_float(&dtype, &[2, 2, 6, 8], 513, -0.8, 0.8)?;
        // Boolean attn_mask: true = masked OUT (strictly upper triangular).
        let mut mask_vals = Vec::with_capacity(36);
        for qi in 0..6 {
            for ki in 0..6 {
                mask_vals.push(ki > qi);
            }
        }
        let mask = Tensor::from_slice(mask_vals).try_reshape([1, 1, 6, 6]).map_err(|e| e.to_string())?;
        q.scaled_dot_product_attention().key(&k).value(&v).attn_mask(&mask).call().map_err(|e| e.to_string())
    })
}

/// Regression guard for shared-scalar broadcast across repeated residual+norm layers
/// (e.g., ANE `H16C` shared-tile corruption when a single scalar broadcast feeds
/// multiple downstream residual/norm subgraphs).
fn repeated_residual_norm_shared_scalar(caps: &BackendCapabilities) -> Result<(), String> {
    let dtype = primary_float(caps)?;
    check_against_cpu(caps, &dtype, "blocks::repeated_residual_norm_shared_scalar", || {
        let x0 = tensor_float(&dtype, &[2, 8, 16], 520, -1.5, 1.5)?;
        let shared_scale = tensor_float_from_slice(&dtype, &[0.35], &[1, 1, 1])?;
        let norm1 = RmsNorm::new(tensor_float(&dtype, &[16], 521, 0.6, 1.4)?, 1e-5);
        let proj1 = Linear::new(tensor_float(&dtype, &[16, 16], 522, -0.3, 0.3)?, None);
        let norm2 = RmsNorm::new(tensor_float(&dtype, &[16], 523, 0.6, 1.4)?, 1e-5);
        let proj2 = Linear::new(tensor_float(&dtype, &[16, 16], 524, -0.3, 0.3)?, None);

        // Layer 1: x1 = x0 + shared_scale * proj1(silu(norm1(x0)))
        let h1 =
            norm1.forward(&x0).and_then(|t| t.silu()).and_then(|t| proj1.forward(&t)).map_err(|e| e.to_string())?;
        let x1 = x0.try_add(&h1.try_mul(&shared_scale).map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;

        // Layer 2: x2 = x1 + shared_scale * proj2(silu(norm2(x1)))
        let h2 =
            norm2.forward(&x1).and_then(|t| t.silu()).and_then(|t| proj2.forward(&t)).map_err(|e| e.to_string())?;
        x1.try_add(&h2.try_mul(&shared_scale).map_err(|e| e.to_string())?).map_err(|e| e.to_string())
    })
}

fn batched_mini_transformer(caps: &BackendCapabilities) -> Result<(), String> {
    let dtype = primary_float(caps)?;
    check_against_cpu(caps, &dtype, "blocks::batched_mini_transformer", || {
        // B=4, T=6, H=2, D=8 (embed=16, ffn=32)
        let x = tensor_float(&dtype, &[4, 6, 16], 530, -0.8, 0.8)?;

        let attn_norm = RmsNorm::new(tensor_float(&dtype, &[16], 531, 0.7, 1.3)?, 1e-5);
        let wq = Linear::new(tensor_float(&dtype, &[16, 16], 532, -0.25, 0.25)?, None);
        let wk = Linear::new(tensor_float(&dtype, &[16, 16], 533, -0.25, 0.25)?, None);
        let wv = Linear::new(tensor_float(&dtype, &[16, 16], 534, -0.25, 0.25)?, None);
        let wo = Linear::new(tensor_float(&dtype, &[16, 16], 535, -0.25, 0.25)?, None);

        let h = attn_norm.forward(&x).map_err(|e| e.to_string())?;
        let q = wq.forward(&h).and_then(|t| t.split_heads(2)).map_err(|e| e.to_string())?;
        let k = wk.forward(&h).and_then(|t| t.split_heads(2)).map_err(|e| e.to_string())?;
        let v = wv.forward(&h).and_then(|t| t.split_heads(2)).map_err(|e| e.to_string())?;
        let attn = q
            .scaled_dot_product_attention()
            .key(&k)
            .value(&v)
            .is_causal(true)
            .call()
            .and_then(|t| t.merge_heads())
            .and_then(|t| wo.forward(&t))
            .map_err(|e| e.to_string())?;
        let x1 = x.try_add(&attn).map_err(|e| e.to_string())?;

        let ffn_norm = RmsNorm::new(tensor_float(&dtype, &[16], 536, 0.7, 1.3)?, 1e-5);
        let fc1 = Linear::new(
            tensor_float(&dtype, &[32, 16], 537, -0.25, 0.25)?,
            Some(tensor_float(&dtype, &[32], 538, -0.1, 0.1)?),
        );
        let fc2 = Linear::new(
            tensor_float(&dtype, &[16, 32], 539, -0.25, 0.25)?,
            Some(tensor_float(&dtype, &[16], 540, -0.1, 0.1)?),
        );
        let ffn_out = ffn_norm
            .forward(&x1)
            .and_then(|t| fc1.forward(&t))
            .and_then(|t| t.silu())
            .and_then(|t| fc2.forward(&t))
            .map_err(|e| e.to_string())?;
        x1.try_add(&ffn_out).map_err(|e| e.to_string())
    })
}

/// Regression guard for multi-branch 4D conv/residual feeding `avg_pool2d`:
/// catches `flatten_bufferize` failures when an offloaded ND subgraph output
/// feeds an unclaimed CPU reduction/pooling stage.
fn multi_branch_avg_pool(caps: &BackendCapabilities) -> Result<(), String> {
    let dtype = primary_float(caps)?;
    check_against_cpu(caps, &dtype, "blocks::multi_branch_avg_pool", || {
        let x = tensor_float(&dtype, &[1, 4, 4, 4], 550, -1.0, 1.0)?;
        let w = tensor_float(&dtype, &[4, 4, 3, 3], 551, -0.4, 0.4)?;
        let b = tensor_float(&dtype, &[4], 552, -0.2, 0.2)?;
        let branch_a = x.conv2d().weight(&w).bias(&b).padding(&[(1, 1), (1, 1)]).call().map_err(|e| e.to_string())?;
        let branch_b = x.relu().map_err(|e| e.to_string())?;
        let merged = branch_a.try_add(&branch_b).map_err(|e| e.to_string())?;
        merged.avg_pool2d().kernel_size(&[2, 2]).call().map_err(|e| e.to_string())
    })
}
