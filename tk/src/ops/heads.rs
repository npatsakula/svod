//! A fused `[q | k | v]` projection into sequence-major heads, `q` and `k`
//! RMS-normalized over the head and rotated.

use snafu::{ResultExt, ensure};
use svod_dtype::DType;
use svod_ir::SInt;
use svod_tensor::Tensor;

use super::config::Planner;
use super::shape::{self, extent, shape_of};
use super::{
    GraphSnafu, HeadsSnafu, LaunchSnafu, Result, ShapeSnafu, Tuner, batch_of, fmt_shape, output_shaped, typed,
};
use crate::kernels::heads::{HeadsSpec, Rope, heads as kernel};
use crate::kernels::rows::NormCfg;
use crate::launch;
use crate::lower::Lowering;
use crate::tune::TuneStore;

#[derive(Clone, Copy, Debug)]
pub struct Qkv<'a> {
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    /// `[head_dim]` RMSNorm weights for `q` and for `k`, sharing `eps`.
    pub q_norm: Option<&'a Tensor>,
    pub k_norm: Option<&'a Tensor>,
    pub eps: f64,
    /// Rotary `(cos, sin)` of `[1, T, 1, head_dim / 2]` by position or
    /// `[B, T, 1, head_dim / 2]` by token, applied to `q` and `k` after the
    /// norm, pairing the head's halves.
    pub rope: Option<(&'a Tensor, &'a Tensor)>,
}

const OP: &str = "heads";

/// `qkv [B, T, (heads + 2·kv_heads)·head_dim]` → `(q [B, T, heads, head_dim],
/// k, v [B, T, kv_heads, head_dim])`.
pub fn heads(qkv: &Tensor, opts: Qkv) -> Result<(Tensor, Tensor, Tensor)> {
    let Qkv { heads, kv_heads, head_dim: d, q_norm, k_norm, eps, rope } = opts;
    let shape = |t: &Tensor| shape_of(t).context(GraphSnafu { op: OP });
    let xs = shape(qkv)?;
    let shape_err =
        |operand, got: &[SInt], expected: String| ShapeSnafu { op: OP, operand, got: fmt_shape(got), expected };
    ensure!(kv_heads > 0 && heads.is_multiple_of(kv_heads), HeadsSnafu { op: OP, heads, kv_heads });
    let slots = heads + 2 * kv_heads;
    let width = format!("[B, T, {slots}·{d}]");
    ensure!(xs.len() == 3 && xs[2] == SInt::Const(slots * d), shape_err("qkv", &xs, width));
    for (operand, w) in [("q norm", q_norm), ("k norm", k_norm)] {
        if let Some(w) = w {
            let got = shape(w)?;
            ensure!(got == [SInt::Const(d)], shape_err(operand, &got, format!("[{d}]")));
        }
    }
    if let Some((cos, sin)) = rope {
        let got = shape(cos)?;
        let table = |b: &SInt| vec![b.clone(), xs[1].clone(), SInt::Const(1), SInt::Const(d / 2)];
        let fits = got == table(&SInt::Const(1)) || got == table(&xs[0]);
        ensure!(
            fits,
            shape_err("cos", &got, format!("{} or {}", fmt_shape(&table(&SInt::Const(1))), fmt_shape(&table(&xs[0]))))
        );
        let sin_shape = shape(sin)?;
        ensure!(sin_shape == got, shape_err("sin", &sin_shape, fmt_shape(&got)));
    }

    let ext = extent(&xs);
    let planner = super::planner(&qkv.device());
    // A weight or table off the stream dtype keeps the graph, as the norms do.
    let (cos, sin) = rope.unzip();
    let dtypes: Vec<DType> = [Some(qkv), q_norm, k_norm, cos, sin].into_iter().flatten().map(Tensor::dtype).collect();
    let plan = shape::heads(planner.as_deref(), &dtypes, ext.as_ref(), d);
    let Some(cfgs) = super::kernel(OP, plan) else { return graph(qkv, opts).context(GraphSnafu { op: OP }) };
    let (ext, planner) = (ext.expect("planned"), planner.expect("planned"));
    let (b, t) = (ext.dims[0], ext.dims[1]);
    let var = xs.first().cloned().filter(|d| !d.is_const());
    let batch = batch_of(&var, b);
    let live_t = shape::live_dim(&xs[1]);
    let per_batch = rope.is_some_and(|(cos, _)| cos.shape().is_ok_and(|s| s[0] != SInt::Const(1)));
    let rope_spec = rope.map(|_| Rope { per_batch });
    let spec = HeadsSpec {
        batch,
        t,
        live_t,
        heads,
        kv_heads,
        d,
        q_norm: q_norm.is_some(),
        k_norm: k_norm.is_some(),
        eps,
        rope: rope_spec,
        cfg: cfgs[0],
    };
    let spec = tuned(TuneStore::global(), &planner, qkv.dtype(), &cfgs, spec);
    super::ran(OP, "heads", spec.cfg);
    let q = output_shaped(&[xs[0].clone(), xs[1].clone(), SInt::Const(heads), SInt::Const(d)], qkv.dtype())
        .context(GraphSnafu { op: OP })?;
    let k = output_shaped(&[xs[0].clone(), xs[1].clone(), SInt::Const(kv_heads), SInt::Const(d)], qkv.dtype())
        .context(GraphSnafu { op: OP })?;
    let v = output_shaped(&[xs[0].clone(), xs[1].clone(), SInt::Const(kv_heads), SInt::Const(d)], qkv.dtype())
        .context(GraphSnafu { op: OP })?;
    let ins: Vec<&Tensor> =
        [Some(qkv), q_norm, k_norm, cos, sin, Some(&q), Some(&k), Some(&v)].into_iter().flatten().collect();
    let mut outs = launch::graph_launch_all(typed!(qkv.dtype(), kernel, &spec), &Lowering::new(&planner.device), &ins)
        .context(LaunchSnafu { op: OP })?;
    let v = outs.pop().expect("v");
    let k = outs.pop().expect("k");
    let q = outs.pop().expect("q");
    Ok((q, k, v))
}

/// `spec` under the config [`heads`] launches for its shape: the tuner's
/// pick among `ranked`, through `store`.
pub fn tuned(store: &TuneStore, planner: &Planner, dtype: DType, ranked: &[NormCfg], spec: HeadsSpec) -> HeadsSpec {
    let shape = [spec.batch.capacity(), spec.t, spec.heads, spec.kv_heads, spec.d];
    let build = |cfg| vec![(typed!(dtype, kernel, &HeadsSpec { cfg, ..spec.clone() }), Lowering::new(&planner.device))];
    let cfg = match &spec.live_t {
        Some(live_t) => {
            let salt = (&spec.batch, spec.q_norm, spec.k_norm, spec.rope, live_t);
            Tuner::new(store, &planner.device, dtype.clone(), &shape, salt, build).tuned(OP, ranked, <[_]>::to_vec)
        }
        None => {
            let salt = (&spec.batch, spec.q_norm, spec.k_norm, spec.rope);
            Tuner::new(store, &planner.device, dtype.clone(), &shape, salt, build).tuned(OP, ranked, <[_]>::to_vec)
        }
    };
    HeadsSpec { cfg, ..spec }
}

/// The split, head views, norms and rotations as graph ops.
pub(crate) fn graph(qkv: &Tensor, opts: Qkv) -> svod_tensor::error::Result<(Tensor, Tensor, Tensor)> {
    let Qkv { heads, kv_heads, head_dim: d, q_norm, k_norm, eps, rope } = opts;
    let (b, t) = (qkv.dim(0)?, qkv.dim(1)?);
    let parts = qkv.split(&[heads * d, kv_heads * d, kv_heads * d], -1)?;
    let head = |part: &Tensor, n: usize, w: Option<&Tensor>, rotate: bool| -> svod_tensor::error::Result<Tensor> {
        let mut x = part.try_reshape([b.clone(), t.clone(), SInt::Const(n), SInt::Const(d)])?;
        if let Some(w) = w {
            x = x.rms_norm_with().eps(eps).weight(w).call()?;
        }
        if let (true, Some((cos, sin))) = (rotate, rope) {
            x = x.apply_rotary_emb(cos, sin, false)?;
        }
        Ok(x)
    };
    Ok((
        head(&parts[0], heads, q_norm, true)?,
        head(&parts[1], kv_heads, k_norm, true)?,
        head(&parts[2], kv_heads, None, false)?,
    ))
}
