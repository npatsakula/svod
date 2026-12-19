//! LayerNorm and RMSNorm over the last dim, optionally after a residual add.

use snafu::{ResultExt, ensure};
use svod_dtype::DType;
use svod_ir::SInt;
use svod_tensor::Tensor;

use super::config::Planner;
use super::shape::{self, extent, shape_of};
use super::{GraphSnafu, LaunchSnafu, Result, ShapeSnafu, Tuner, batch_of, fmt_shape, output_shaped, typed};
use crate::kernels::rows::{Norm, NormCfg, NormSpec, norm as kernel};
use crate::launch;
use crate::lower::Lowering;
use crate::tune::TuneStore;

/// `(x - mean)·rsqrt(var + eps)·w + b` over the last dim of `x`.
pub fn layer_norm(x: &Tensor, w: &Tensor, b: Option<&Tensor>, eps: f64) -> Result<Tensor> {
    Ok(norm(Norm::Layer, x, None, w, b, eps)?.1)
}

/// `(x + residual, layer_norm(x + residual))`, the sum rounded to the input type first.
pub fn add_layer_norm(
    x: &Tensor,
    residual: &Tensor,
    w: &Tensor,
    b: Option<&Tensor>,
    eps: f64,
) -> Result<(Tensor, Tensor)> {
    let (sum, y) = norm(Norm::Layer, x, Some(residual), w, b, eps)?;
    Ok((sum.expect("a fused sum"), y))
}

/// `x·rsqrt(mean(x²) + eps)·w` over the last dim of `x`.
pub fn rms_norm(x: &Tensor, w: &Tensor, eps: f64) -> Result<Tensor> {
    Ok(norm(Norm::Rms, x, None, w, None, eps)?.1)
}

/// `(x + residual, rms_norm(x + residual))`, the sum rounded to the input type first.
pub fn add_rms_norm(x: &Tensor, residual: &Tensor, w: &Tensor, eps: f64) -> Result<(Tensor, Tensor)> {
    let (sum, y) = norm(Norm::Rms, x, Some(residual), w, None, eps)?;
    Ok((sum.expect("a fused sum"), y))
}

fn norm(
    kind: Norm,
    x: &Tensor,
    residual: Option<&Tensor>,
    w: &Tensor,
    b: Option<&Tensor>,
    eps: f64,
) -> Result<(Option<Tensor>, Tensor)> {
    let op = op(kind);
    let shape = |t: &Tensor| shape_of(t).context(GraphSnafu { op });
    let xs = shape(x)?;
    let shape_err = |operand, got: &[SInt], expected: String| ShapeSnafu { op, operand, got: fmt_shape(got), expected };
    let d = xs.last().ok_or_else(|| shape_err("x", &xs, "[..., D]".into()).build())?;
    for (operand, t) in [("w", Some(w)), ("b", b)] {
        if let Some(t) = t {
            let got = shape(t)?;
            ensure!(got == [d.clone()], shape_err(operand, &got, format!("[{d}]")));
        }
    }
    if let Some(r) = residual {
        let got = shape(r)?;
        ensure!(got == xs, shape_err("residual", &got, fmt_shape(&xs)));
    }

    let ext = extent(&xs);
    let planner = super::planner(&x.device());
    let dtypes: Vec<_> = [Some(x), residual, Some(w), b].into_iter().flatten().map(Tensor::dtype).collect();
    let Some(cfgs) = super::kernel(op, shape::norm(planner.as_deref(), &dtypes, ext.as_ref())) else {
        return graph(kind, x, residual, w, b, eps).context(GraphSnafu { op });
    };
    let (ext, planner) = (ext.expect("planned"), planner.expect("planned"));
    let (batches, rows, d, live_axis) = shape::row_partition(&ext).expect("planned");
    let live_rows = live_axis.and_then(|(ax, inner)| shape::live_dim(&xs[ax]).and_then(|ld| ld.scale_by(inner)));
    let var = xs.first().cloned().filter(|d| !d.is_const());
    let (batch, residual_, bias) = (batch_of(&var, batches), residual.is_some(), b.is_some());
    let spec = NormSpec { norm: kind, rows, d, batch, live_rows, eps, residual: residual_, bias, cfg: cfgs[0] };
    let spec = tuned(TuneStore::global(), &planner, x.dtype(), &cfgs, spec);
    super::ran(op, op, spec.cfg);
    let out = output_shaped(&xs, x.dtype()).context(GraphSnafu { op })?;
    let sum = residual.map(|_| output_shaped(&xs, x.dtype())).transpose().context(GraphSnafu { op })?;
    let ins: Vec<&Tensor> = [Some(x), residual, Some(w), b, Some(&out), sum.as_ref()].into_iter().flatten().collect();
    let at = ins.len() - 1 - usize::from(sum.is_some());
    let mut outs = launch::graph_launch_all(typed!(x.dtype(), kernel, &spec), &Lowering::new(&planner.device), &ins)
        .context(LaunchSnafu { op })?;
    let sum = sum.map(|_| outs.pop().expect("the sum"));
    Ok((sum, outs.swap_remove(at)))
}

fn op(kind: Norm) -> &'static str {
    match kind {
        Norm::Layer => "layer_norm",
        Norm::Rms => "rms_norm",
    }
}

/// `spec` under the config the norm op launches for its shape: the
/// tuner's pick among `ranked`, through `store`.
pub fn tuned(store: &TuneStore, planner: &Planner, dtype: DType, ranked: &[NormCfg], spec: NormSpec) -> NormSpec {
    let shape = [spec.batch.capacity(), spec.rows, spec.d];
    let build = |cfg| vec![(typed!(dtype, kernel, &NormSpec { cfg, ..spec.clone() }), Lowering::new(&planner.device))];
    let cfg = match &spec.live_rows {
        Some(live_rows) => {
            let salt = (&spec.batch, spec.norm, spec.residual, spec.bias, live_rows);
            Tuner::new(store, &planner.device, dtype.clone(), &shape, salt, build).tuned(
                op(spec.norm),
                ranked,
                <[_]>::to_vec,
            )
        }
        None => {
            let salt = (&spec.batch, spec.norm, spec.residual, spec.bias);
            Tuner::new(store, &planner.device, dtype.clone(), &shape, salt, build).tuned(
                op(spec.norm),
                ranked,
                <[_]>::to_vec,
            )
        }
    };
    NormSpec { cfg, ..spec }
}

pub(crate) fn graph(
    kind: Norm,
    x: &Tensor,
    residual: Option<&Tensor>,
    w: &Tensor,
    b: Option<&Tensor>,
    eps: f64,
) -> svod_tensor::error::Result<(Option<Tensor>, Tensor)> {
    let sum = residual.map(|r| x.try_add(r)).transpose()?;
    let x = sum.as_ref().unwrap_or(x);
    let y = match kind {
        Norm::Layer => x.layernorm_with().eps(eps).weight(w).maybe_bias(b).call()?,
        Norm::Rms => x.rms_norm_with().eps(eps).weight(w).call()?,
    };
    Ok((sum, y))
}
