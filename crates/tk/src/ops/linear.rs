//! `scale·act(x·wᵀ + bias) + residual`, or `scale·act(gate)·up + residual`
//! off a gated weight; a fused projection's first heads rotated.

use std::fmt::Debug;
use std::ops::Range;

use snafu::{ResultExt, ensure};
use svod_dtype::DType;
use svod_ir::SInt;
use svod_tensor::Tensor;

use super::config::{self, GemmProblem, Planner, Tiled, distinct_configs};
use super::shape::{self, Plan, extent, shape_of};
use super::{
    Act, DEVICE_TEST, DtypeSnafu, GraphSnafu, LaunchSnafu, Result, ShapeSnafu, Tuner, assigned, bound, channels,
    fmt_shape, kernel_buffer, output_shaped, typed, window_into,
};
use crate::ir::Schedule;
use crate::kernels::gemm::{Epilogue, GemmCfg, GemmSpec, Rope, Scale, Store, TailSpec, gemm, gemm_packed, gemm_tail};
use crate::kernels::{Admits, Admitted, Batch, FlatRows, LiveRows, PerBatch, Windows};
use crate::launch;
use crate::lower::Lowering;
use crate::tune::{Candidate, CandidateStep, TuneStore};

#[derive(Clone, Copy, Debug, Default)]
pub struct Linear<'a> {
    /// `[N]` (`[2N]` gated).
    pub bias: Option<&'a Tensor>,
    pub act: Act,
    /// `w` is `[2N, K]`, gate rows over up rows, and the output is
    /// `act(gate)·up`: SwiGLU with [`Act::Silu`], GeGLU with [`Act::Gelu`].
    pub gated: bool,
    /// `[lead..., N]`, added last.
    pub residual: Option<&'a Tensor>,
    /// Multiplies the activated (gated) value before the residual add:
    /// `x + 0.5·ffn(x)` is `residual: Some(x), scale: Some(0.5)`.
    pub scale: Option<f32>,
    /// Rotates the output's first heads after the bias, before anything
    /// else; a kernel carries it with a bias alone.
    pub rope: Option<Rotary<'a>>,
    /// `out=`: the output stored into channels `at..at + N` of this
    /// `[lead..., C]` tensor, which the op returns after the store.
    pub into: Option<(&'a Tensor, usize)>,
}

/// A rotary embedding of the output's first `heads` heads of `head_dim`
/// columns by `(cos, sin)` tables of `[1, T, 1, head_dim / 2]`, row `t` of
/// `x [B, T, K]` at position `t`, or of `[B, T, 1, head_dim / 2]` by token, as
/// `apply_rotary_emb` rotates split halves: a fused projection's queries and
/// keys turned in place, its values after them stored as they are.
#[derive(Clone, Copy, Debug)]
pub struct Rotary<'a> {
    pub cos: &'a Tensor,
    pub sin: &'a Tensor,
    pub heads: usize,
    pub head_dim: usize,
    /// A `[heads·head_dim]` weight and an `eps`: each turned head is
    /// RMS-normalized over `head_dim` before the turn.
    pub norm: Option<(&'a Tensor, f64)>,
}

const OP: &str = "linear";

/// `x [lead..., K]` · `w [N, K]`ᵀ → `[lead..., N]` with the epilogue `opts`.
/// An `x` or a residual that is a channel slice of a kernel's output is read
/// in place, and an `into` buffer is stored in place.
pub fn linear(x: &Tensor, w: &Tensor, opts: Linear) -> Result<Tensor> {
    let shape = |t: &Tensor| shape_of(t).context(GraphSnafu { op: OP });
    let (xs, ws) = (shape(x)?, shape(w)?);
    let shape_err =
        |operand, got: &[SInt], expected: String| ShapeSnafu { op: OP, operand, got: fmt_shape(got), expected };
    let k = xs.last().ok_or_else(|| shape_err("x", &xs, "[..., K]".into()).build())?;
    ensure!(ws.len() == 2 && ws[1] == *k, shape_err("w", &ws, format!("[N, {k}]")));
    ensure!(w.dtype() == x.dtype(), DtypeSnafu { op: OP, operand: "w", got: w.dtype(), want: x.dtype() });
    let n = match (opts.gated, ws[0].as_const()) {
        (true, Some(rows)) if rows.is_multiple_of(2) => SInt::Const(rows / 2),
        (true, _) => return shape_err("w", &ws, format!("[2N, {k}]")).fail(),
        (false, _) => ws[0].clone(),
    };
    if let Some(bias) = opts.bias {
        let got = shape(bias)?;
        ensure!(got == [ws[0].clone()], shape_err("bias", &got, format!("[{}]", ws[0])));
    }
    let out: Vec<SInt> = xs[..xs.len() - 1].iter().cloned().chain([n.clone()]).collect();
    if let Some(residual) = opts.residual {
        let got = shape(residual)?;
        ensure!(got == out, shape_err("residual", &got, fmt_shape(&out)));
    }
    if let Some(Rotary { cos, sin, heads, head_dim, norm }) = opts.rope {
        ensure!(xs.len() == 3 && !opts.gated, shape_err("x", &xs, "[B, T, K] under a plain weight".into()));
        let fits = head_dim > 0 && head_dim.is_multiple_of(2) && n.as_const().is_some_and(|n| heads * head_dim <= n);
        ensure!(fits, shape_err("w", &ws, format!("[≥ {heads}·{head_dim}, {k}] of even heads")));
        let table = vec![SInt::Const(1), xs[1].clone(), SInt::Const(1), SInt::Const(head_dim / 2)];
        for (operand, t) in [("cos", cos), ("sin", sin)] {
            let got = shape(t)?;
            let by_token = got[1..] == table[1..] && got.first() == xs.first();
            ensure!(got == table || by_token, shape_err(operand, &got, fmt_shape(&table)));
        }
        if let Some((weight, _)) = norm {
            let got = shape(weight)?;
            ensure!(got == [SInt::Const(heads * head_dim)], shape_err("norm", &got, format!("[{heads}·{head_dim}]")));
        }
    }

    let cw = match (opts.into, n.as_const()) {
        (Some((into, at)), Some(_)) => match window_into(OP, into, at, &out, &x.dtype())? {
            Some(w) => Some(w),
            None => {
                let y = linear(x, w, Linear { into: None, ..opts })?;
                return assigned(into, at, &y).context(GraphSnafu { op: OP });
            }
        },
        (Some(_), None) => return graph(x, w, opts).context(GraphSnafu { op: OP }),
        (None, _) => None,
    };

    let ext = extent(&xs);
    let planner = super::planner(&x.device());
    let dtypes: Vec<_> =
        [Some(x), Some(w), opts.bias, opts.residual].into_iter().flatten().map(Tensor::dtype).collect();
    // The rope joins once the tables' positions are known.
    let epilogue = Epilogue {
        bias: opts.bias.is_some(),
        act: opts.act,
        gated: opts.gated,
        residual: opts.residual.is_some(),
        scale: opts.scale.map(Scale::new),
        out_f32: false,
        rope: None,
    };
    let plan = match n.as_const() {
        Some(n) => shape::linear(planner.as_deref(), &dtypes, ext.as_ref(), n, &epilogue),
        None => Plan::Graph(shape::Fallback::Symbolic),
    };
    let Some(cfgs) = super::kernel(OP, plan) else { return graph(x, w, opts).context(GraphSnafu { op: OP }) };
    let (ext, planner) = (ext.expect("planned"), planner.expect("planned"));
    // The lead dims are the rows of one GEMM: of every batch at capacity,
    // a bound batch's or sequence's live rows taken from among them (a
    // flattened partition); a static shape is one batch of every row.
    let (m, k, flat_axis) = shape::flat_partition(&ext).expect("planned");
    let live = flat_axis.map(|axis| LiveRows::Flat(flat_rows(&xs, axis)));
    let flat = live.as_ref().and_then(LiveRows::flat);
    let n = n.as_const().expect("planned");
    // A turn runs alone after the bias: beside an activation, a residual or
    // a scale the whole linear runs on the graph, which rotates before them.
    // Its tables ride the stream dtype; tiles that hold no whole heads are
    // refused by the ranking ([`GemmProblem::claim`]), so an empty one — or
    // tables off the dtype — means the plain kernel and the graph's rotation.
    if opts.rope.is_some() && !(opts.act == Act::None && opts.residual.is_none() && opts.scale.is_none()) {
        return graph(x, w, opts).context(GraphSnafu { op: OP });
    }
    // A flattened turn reads its tables per batch, `seq` a batch's row capacity.
    let rope = rope_for_linear(
        opts.rope,
        x.dtype(),
        &ext,
        flat.as_ref().map_or(1, |f| f.batch.capacity()),
        flat.as_ref().map_or(m, |f| f.cap_per_batch),
        flat.is_some(),
    );
    let cfgs: Vec<GemmCfg> = match rope {
        Some(rope) => planner.gemm_ranked(1, m, n, k, &Epilogue { rope: Some(rope), ..epilogue }).to_vec(),
        None => cfgs.to_vec(),
    };
    let epilogue = Epilogue { rope, ..epilogue };
    // A tail split runs a static row count; a live row count also refuses
    // TMA bulk fills/stores (`NotBulk::VariableBound`), as a flattened
    // partition does at admission ([`ShapeRejected::Live`]). Insert the top
    // distinct short-sequence candidates right after the first
    // `config::FIRST` distinct full-capacity tile representatives so
    // `SVOD_TK_TUNE=0` stays on full-capacity order while tuning can weigh
    // balanced tiles within `SHORTLIST` ([`live_ranked`] pairs them below).
    let (cfgs, paired) = match flat {
        Some(flat) => {
            let sanitize = |c: &GemmCfg| {
                (!matches!(c.schedule, Schedule::Bulk { .. }) && c.store != Store::Bulk)
                    .then_some(GemmCfg { tail: None, ..*c })
            };
            let full_cfgs: Vec<GemmCfg> = cfgs.iter().filter_map(sanitize).collect();
            let full_spec = GemmSpec {
                m,
                n,
                k,
                batch: Batch::Static(1),
                live: Some(LiveRows::Flat(flat.clone())),
                epilogue,
                windows: Windows::default(),
            };
            let short_cfgs: Vec<GemmCfg> = match short_live_spec(&full_spec) {
                Some(short) => planner
                    .gemm_ranked(1, short.m, n, k, &short.epilogue)
                    .iter()
                    .filter_map(sanitize)
                    .filter(|c| full_spec.problem().admit(&planner, c).is_ok())
                    .collect(),
                None => vec![],
            };
            (merge_live_cfgs(&full_cfgs, &short_cfgs), true)
        }
        None => (cfgs, false),
    };
    if let Some(r) = opts.rope.filter(|_| rope.is_none() || cfgs.is_empty()) {
        // `rope` is `None` when its tables were refused (`tables` above), `cfgs` empty when no tile carries the turn.
        let why = if rope.is_none() {
            "tables off the stream dtype, or by token with incompatible shape or bound"
        } else {
            "no tile turns"
        };
        tracing::debug!(target: super::PLAN, op = OP, "graph rotation: {why}");
        let y = linear(x, w, Linear { rope: None, into: None, ..opts })?;
        let y = turned(&y, r).context(GraphSnafu { op: OP })?;
        return match opts.into {
            Some((into, at)) => assigned(into, at, &y).context(GraphSnafu { op: OP }),
            None => Ok(y),
        };
    }
    let ((x, xw), residual) = (bound(x), opts.residual.map(bound));
    let (residual, rw) = (residual.as_ref().map(|(r, _)| r), residual.as_ref().and_then(|(_, w)| *w));
    let can_pack = xw.is_none() && cw.is_none() && epilogue.rope.is_none();
    let x_scalar = x.dtype().base();
    let acc_scalar = if x_scalar == svod_dtype::ScalarDType::Int8 {
        svod_dtype::ScalarDType::Int32
    } else {
        svod_dtype::ScalarDType::Float32
    };
    let cfgs: Vec<GemmCfg> = cfgs
        .into_iter()
        .filter(|c| !c.packed || (can_pack && planner.device.target.panel_pack(c.core, x_scalar, acc_scalar).is_some()))
        .collect();
    let windows = Windows { a: xw, residual: rw, c: cw };
    let spec_full = GemmSpec { m, n, k, batch: Batch::Static(1), live, epilogue, windows };
    let spec = if paired {
        tune(TuneStore::global(), &planner, x.dtype(), &cfgs, (OP, salt(&spec_full)), spec_full.clone())
    } else {
        tuned(TuneStore::global(), &planner, x.dtype(), &cfgs, spec_full)
    };
    super::ran(OP, "gemm", spec.cfg());
    let y = match opts.into {
        Some((into, _)) => into.clone(),
        None => output_shaped(&out, x.dtype()).context(GraphSnafu { op: OP })?,
    };
    // The tables bind only where the kernel turns: `epilogue.rope` is the
    // kernel's own word for it (`opts.rope` may have fallen back to the
    // graph's rotation).
    let turn = spec.epilogue.rope.zip(opts.rope).map(|(_, r)| r);
    let (cos, sin, norm) = (turn.map(|r| r.cos), turn.map(|r| r.sin), turn.and_then(|r| r.norm).map(|(w, _)| w));
    let ranges = Ranges { x: channels(xw, k), residual: channels(rw, n), y: channels(cw, n) };
    if spec.cfg().packed {
        let (a_pack, b_pack) = super::pack::pack_dense_pair(
            spec.cfg().core,
            &x,
            w,
            m,
            n,
            k,
            spec.cfg().tile[0],
            spec.cfg().tile[1],
            if spec.epilogue.gated { 2 } else { 1 },
            spec.live.as_ref(),
            &planner.device,
        )
        .context(GraphSnafu { op: OP })?;
        let prog = typed!(&x.dtype(), gemm_packed, &spec, f32);
        let lowering = spec.cfg().lowering(&planner.device);
        let Ranges { residual: rc, y: yc, .. } = ranges;
        let ins = [Some(&a_pack), Some(&b_pack), opts.bias, residual, Some(&y)];
        return launched(prog, &lowering, &ins, [None, None, None, rc, yc]);
    }
    let mut programs = programs(&spec, &x.dtype(), &planner);
    match tail(&spec, &planner) {
        Some(tail) => launched_tail(programs, &tail, [&x, w], opts.bias, residual, &y, &ranges),
        None => {
            let CandidateStep::Tk(prog, lowering) = programs.remove(0) else {
                unreachable!("unpacked GEMM candidate starts with a TK program");
            };
            let Ranges { x: xc, residual: rc, y: yc } = ranges;
            let ins = [Some(&x), Some(w), opts.bias, residual, cos, sin, norm, Some(&y)];
            launched(prog, &lowering, &ins, [xc, None, None, rc, None, None, None, yc])
        }
    }
}

/// `x [lead..., K]`'s varying axes (`axis`, of [`shape::flat_partition`]) as
/// a GEMM's flattened rows: the batch a static count or its scaled variable,
/// the sequence axis's live rows (scaled by the `inner` static rows a
/// sequence row spans), a batch without one its whole static capacity.
pub(crate) fn flat_rows(xs: &[SInt], axis: shape::FlatAxis) -> FlatRows {
    let batch = match axis.batch_var {
        true => PerBatch::Dim(shape::live_dim(&xs[0]).expect("planned")),
        false => PerBatch::Static(axis.batch_capacity),
    };
    let per_batch = match axis.seq_axis {
        Some(ax) => PerBatch::Dim(shape::live_dim(&xs[ax]).expect("planned").scale_by(axis.inner).expect("planned")),
        None => PerBatch::Static(axis.cap_per_batch),
    };
    FlatRows { batch, per_batch, cap_per_batch: axis.cap_per_batch }
}

/// Tables by token hold a row per output row: flat `[B·L, Dh/2]` when batch
/// and length are static, or `[batches, seq, Dh/2]` with `per_batch` when
/// either axis is live and `m == seq` (`m` a flattened partition's
/// `cap_per_batch`, `batches` its batch capacity, `live_rows` whether the
/// rows are the partition's live ones).
pub(crate) fn rope_for_linear(
    rope: Option<Rotary<'_>>,
    dtype: DType,
    ext: &shape::Extent,
    batches: usize,
    m: usize,
    live_rows: bool,
) -> Option<Rope> {
    let r = rope?;
    let by_token = r.cos.dim(0).is_ok_and(|b| b != SInt::Const(1));
    let per_batch = by_token && (batches > 1 || ext.leading_var());
    let stream = [Some(r.cos), Some(r.sin), r.norm.map(|(w, _)| w)];
    let layout_ok = if per_batch {
        m == ext.dims[ext.dims.len() - 2]
            && r.cos.dim(0).ok().and_then(|d| d.vmax()) == Some(batches)
            && r.cos.dim(1).ok().and_then(|d| d.vmax()) == Some(m)
    } else {
        !(by_token && live_rows)
    };
    if !stream.into_iter().flatten().all(|t| t.dtype() == dtype) || !layout_ok {
        return None;
    }
    let seq = if by_token && !per_batch { m } else { ext.dims[ext.dims.len() - 2] };
    Some(Rope {
        heads: r.heads,
        head_dim: r.head_dim,
        seq,
        per_batch,
        norm: r.norm.map(|(_, eps)| Scale::new(eps as f32)),
    })
}

/// The channels of their buffers a GEMM's windowed operands touch.
#[derive(Default)]
pub(crate) struct Ranges {
    x: Option<Range<usize>>,
    residual: Option<Range<usize>>,
    y: Option<Range<usize>>,
}

/// `prog` launched over the operands present, each beside its channels.
fn launched<const N: usize>(
    prog: crate::ir::Program,
    lowering: &Lowering,
    ins: &[Option<&Tensor>; N],
    ranges: [Option<Range<usize>>; N],
) -> Result<Tensor> {
    let (ins, ranges): (Vec<&Tensor>, Vec<_>) = ins.iter().zip(ranges).filter_map(|(t, r)| Some(((*t)?, r))).unzip();
    launch::graph_launch_ranged(prog, lowering, &ins, &ranges).context(LaunchSnafu { op: OP })
}

/// A tail split's programs ([`gemm_tail`]) launched in order over the
/// operands `[x, w]` and the epilogue's into `y`: the whole waves' tiles
/// into `y`, the tail's partials, then their merge into the rest of `y`;
/// windowed operands beside the channels `ranges` names.
pub(crate) fn launched_tail(
    programs: Candidate,
    tail: &TailSpec,
    [x, w]: [&Tensor; 2],
    bias: Option<&Tensor>,
    residual: Option<&Tensor>,
    y: &Tensor,
    ranges: &Ranges,
) -> Result<Tensor> {
    let Ranges { x: xc, residual: rc, y: yc } = ranges;
    let mut programs = programs.into_iter();
    let mut next = |what| match programs.next().expect(what) {
        CandidateStep::Tk(p, l) => (p, l),
        CandidateStep::Raw(_) => unreachable!("tail split programs are TK programs"),
    };
    let y = match tail.plan.waves {
        Some(_) => {
            let (prog, lowering) = next("the waves");
            let ins = [Some(x), Some(w), bias, residual, Some(y)];
            launched(prog, &lowering, &ins, [xc.clone(), None, None, rc.clone(), yc.clone()])?
        }
        None => y.clone(),
    };
    let partial = kernel_buffer(&[SInt::Const(tail.partials())], DType::Float32).context(GraphSnafu { op: OP })?;
    let (prog, lowering) = next("the tail's partials");
    let partial = launched(prog, &lowering, &[Some(x), Some(w), Some(&partial)], [xc.clone(), None, None])?;
    let (prog, lowering) = next("the merge");
    launched(prog, &lowering, &[Some(&partial), bias, residual, Some(&y)], [None, None, rc.clone(), yc.clone()])
}

/// The programs `spec` launches in order with their lowerings: its pre-packed
/// `[pack, gemm_packed]` pair, its unpacked GEMM, or its tail split's
/// ([`gemm_tail`]).
pub fn programs(spec: &Admitted<GemmSpec>, dtype: &DType, planner: &Planner) -> Candidate {
    let lowering = spec.cfg().lowering(&planner.device);
    if spec.cfg().packed {
        let pack = super::pack::pack_dense_pair_raw(spec, dtype.base(), &planner.device)
            .expect("an admitted packed GEMM has a panel packer");
        return vec![CandidateStep::Raw(pack), CandidateStep::Tk(typed!(dtype, gemm_packed, spec, f32), lowering)];
    }
    let Some(tail) = tail(spec, planner) else {
        return vec![CandidateStep::Tk(typed!(dtype, gemm, spec, f32), lowering)];
    };
    let mut programs: Vec<_> =
        typed!(dtype, gemm_tail, &tail, f32).into_iter().map(|p| CandidateStep::Tk(p, lowering.clone())).collect();
    if let Some(CandidateStep::Tk(_, l)) = programs.last_mut() {
        *l = Lowering::new(&planner.device);
    }
    programs
}

/// The tail split `spec`'s config runs, as the planner plans it for the shape.
fn tail<'t>(spec: &Admitted<'t, GemmSpec>, planner: &Planner) -> Option<TailSpec<'t>> {
    let cfg = spec.cfg();
    cfg.tail.filter(|_| spec.batch == Batch::Static(1) && spec.live.is_none())?;
    let plan = spec.problem().tail_plan(planner, &cfg).expect("an admitted tail split runs its problem");
    Some(TailSpec { gemm: spec.clone(), plan })
}

/// Keeps the top `config::FIRST` distinct full-capacity tile representatives
/// first (so `SVOD_TK_TUNE=0` walks full-capacity order cleanly), places up to
/// `config::FIRST` distinct short-capacity tile representatives right behind
/// them so they remain reachable within `SHORTLIST`, then appends the remaining
/// full-capacity and short-capacity configs.
pub(crate) fn merge_live_cfgs(full: &[GemmCfg], short: &[GemmCfg]) -> Vec<GemmCfg> {
    if short.is_empty() {
        return distinct_configs(full);
    }
    let mut head_tiles = Vec::new();
    let mut split = full.len();
    for (i, c) in full.iter().enumerate() {
        if c.represents() {
            let tile = c.tile();
            if !head_tiles.contains(&tile) {
                if head_tiles.len() == config::FIRST {
                    split = i;
                    break;
                }
                head_tiles.push(tile);
            }
        }
    }
    let mut short_tiles = Vec::new();
    let mut short_head = Vec::new();
    let mut short_tail = Vec::new();
    for c in short {
        let tile = c.tile();
        if c.represents()
            && !head_tiles.contains(&tile)
            && !short_tiles.contains(&tile)
            && short_tiles.len() < config::FIRST
        {
            short_tiles.push(tile);
            short_head.push(*c);
        } else {
            short_tail.push(*c);
        }
    }
    let mut out = Vec::with_capacity(full.len() + short.len());
    out.extend_from_slice(&full[..split]);
    out.extend(short_head);
    out.extend_from_slice(&full[split..]);
    out.extend(short_tail);
    distinct_configs(&out)
}

/// The configs of `ranked` both problems admit: what a GEMM with live rows
/// tunes beside its paired shorter-sequence spec, which must lower under the
/// one config.
fn admitted_by_both(planner: &Planner, full: &GemmProblem, short: &GemmProblem, ranked: &[GemmCfg]) -> Vec<GemmCfg> {
    ranked.iter().copied().filter(|c| full.admit(planner, c).is_ok() && short.admit(planner, c).is_ok()).collect()
}

/// For a GEMM with live rows and a paired shorter-sequence spec
/// ([`short_live_spec`]), restricts `ranked` to configs admitted by both the
/// full problem and the short problem (falling back to no pairing only if
/// that intersection is empty).
pub(crate) fn live_ranked(planner: &Planner, spec: &GemmSpec, ranked: &[GemmCfg]) -> (Option<GemmSpec>, Vec<GemmCfg>) {
    let Some(short) = short_live_spec(spec) else {
        return (None, ranked.to_vec());
    };
    let both = admitted_by_both(planner, &spec.problem(), &short.problem(), ranked);
    if both.is_empty() { (None, ranked.to_vec()) } else { (Some(short), both) }
}

/// A representative shorter-sequence static spec paired with a GEMM of live
/// rows during tuning, mirroring `attention::timed_keys`: tiles that tie at
/// full capacity are separated by their efficiency on short live sequences.
/// A flattened partition's `m` is every batch's rows, so a quarter of it
/// stands for the shorter live `b·l` (never clamped to 128); a per-batch
/// count's is a batch's, clamped as before.
pub(crate) fn short_live_spec(spec: &GemmSpec) -> Option<GemmSpec> {
    let short_m = match spec.live.as_ref()? {
        LiveRows::Flat(_) => (spec.m / 4).max(64).min(spec.m),
        LiveRows::PerBatch(_) => (spec.m / 4).clamp(64, 128).min(spec.m),
    };
    if short_m >= spec.m {
        return None;
    }
    let short_batch = match &spec.batch {
        Batch::Var(v) => Batch::Static((v.max as usize / 2).max(1)),
        other => other.clone(),
    };
    let short_epilogue =
        Epilogue { rope: spec.epilogue.rope.map(|r| Rope { seq: r.seq.min(short_m), ..r }), ..spec.epilogue };
    Some(GemmSpec { m: short_m, batch: short_batch, live: None, epilogue: short_epilogue, ..spec.clone() })
}

/// The tune key's salt of a spec's live rows, beside its batch and
/// epilogue: a static GEMM's none, a per-batch count's under `live_m_q4`
/// with it, a flattened partition's under `flat_v1` with it, so no two of
/// them share a key.
pub(crate) fn salt<'a>(spec: &'a GemmSpec) -> Box<dyn Debug + 'a> {
    match &spec.live {
        None => Box::new((&spec.batch, &spec.epilogue)),
        Some(LiveRows::PerBatch(ld)) => Box::new(("live_m_q4", &spec.batch, &spec.epilogue, ld)),
        Some(LiveRows::Flat(flat)) => Box::new(("flat_v1", &spec.batch, &spec.epilogue, flat)),
    }
}

/// `spec` under the config [`linear`] launches for its shape and epilogue:
/// the tuner's pick among `ranked` (the planner's ranking for `spec`),
/// through `store`, admitted, its key salted by its live rows ([`salt`]).
pub fn tuned<'t>(
    store: &TuneStore,
    planner: &'t Planner,
    dtype: DType,
    ranked: &[GemmCfg],
    spec: GemmSpec,
) -> Admitted<'t, GemmSpec> {
    tune(store, planner, dtype, ranked, (OP, salt(&spec)), spec.clone())
}

/// [`tuned`] as the device tests and GEMM probes tune: under the kernel's
/// name and [`DEVICE_TEST`], a per-batch count's or a flattened partition's
/// key carrying it as before.
pub fn probed<'t>(
    store: &TuneStore,
    planner: &'t Planner,
    dtype: DType,
    ranked: &[GemmCfg],
    spec: GemmSpec,
) -> Admitted<'t, GemmSpec> {
    let live = spec.live.clone();
    match &live {
        None => tune(store, planner, dtype, ranked, ("gemm", DEVICE_TEST), spec),
        Some(LiveRows::PerBatch(ld)) => tune(store, planner, dtype, ranked, ("gemm", (DEVICE_TEST, ld)), spec),
        Some(LiveRows::Flat(flat)) => {
            tune(store, planner, dtype, ranked, ("gemm", (DEVICE_TEST, "flat_v1", flat)), spec)
        }
    }
}

fn tune<'t>(
    store: &TuneStore,
    planner: &'t Planner,
    dtype: DType,
    ranked: &[GemmCfg],
    (op, salt): (&'static str, impl Debug),
    spec: GemmSpec,
) -> Admitted<'t, GemmSpec> {
    let (short, ranked) = live_ranked(planner, &spec, ranked);
    tune_with(store, planner, dtype, &ranked, (op, salt), spec, short)
}

fn tune_with<'t>(
    store: &TuneStore,
    planner: &'t Planner,
    dtype: DType,
    ranked: &[GemmCfg],
    (op, salt): (&'static str, impl Debug),
    spec: GemmSpec,
    short: Option<GemmSpec>,
) -> Admitted<'t, GemmSpec> {
    let shape = [spec.batch.capacity(), spec.m, spec.n, spec.k];
    let problem = spec.problem();
    let short_problem = short.as_ref().map(GemmSpec::problem);
    let build = |cfg: GemmCfg| {
        let mut out = programs(&spec.clone().admit_ranked(planner, cfg), &dtype, planner);
        if let Some(short) = &short {
            out.extend(programs(&short.clone().admit_ranked(planner, cfg), &dtype, planner));
        }
        out
    };
    let cfg = Tuner::new(store, &planner.device, dtype.clone(), &shape, salt, build)
        .floored(|cfg| {
            let floor = planner.floor_of(&problem, cfg);
            match short_problem.as_ref() {
                Some(sp) => floor.zip(planner.floor_of(sp, cfg)).map(|(a, b)| a + b),
                None => floor,
            }
        })
        .tuned(op, ranked, <[_]>::to_vec);
    spec.admit_ranked(planner, cfg)
}

/// The generic graph of the same op; the input is materialized, since a lazy
/// producer would be recomputed per output tile of the GEMM.
pub(crate) fn graph(x: &Tensor, w: &Tensor, opts: Linear) -> svod_tensor::error::Result<Tensor> {
    let y = x.contiguous().linear().weight(w).maybe_bias(opts.bias).call()?;
    let y = match opts.rope {
        Some(rope) => turned(&y, rope)?,
        None => y,
    };
    let y = if opts.gated {
        let n = y.dim_const(-1)? / 2;
        let halves = y.split(&[n, n], -1)?;
        activate(&halves[0], opts.act)?.try_mul(&halves[1])?
    } else {
        activate(&y, opts.act)?
    };
    let y = match opts.scale {
        Some(scale) => y.try_mul(scale)?,
        None => y,
    };
    let y = match opts.residual {
        Some(r) => y.try_add(r)?,
        None => y,
    };
    match opts.into {
        Some((into, at)) => assigned(into, at, &y),
        None => Ok(y),
    }
}

/// `y [B, T, N]` with its first heads normed and rotated as `rope` says.
fn turned(y: &Tensor, rope: Rotary) -> svod_tensor::error::Result<Tensor> {
    let Rotary { cos, sin, heads, head_dim, norm } = rope;
    let (b, t, n) = (y.dim(0)?, y.dim(1)?, y.dim_const(2)?);
    let width = heads * head_dim;
    let turn = |part: &Tensor| -> svod_tensor::error::Result<Tensor> {
        let split = [b.clone(), t.clone(), SInt::Const(heads), SInt::Const(head_dim)];
        let part = part.try_reshape(split)?;
        let part = match norm {
            Some((w, eps)) => part.rms_norm(-1, eps)?.try_mul(&w.try_reshape([heads, head_dim])?)?,
            None => part,
        };
        part.apply_rotary_emb(cos, sin, false)?.try_reshape([b.clone(), t.clone(), width.into()])
    };
    if width == n {
        return turn(y);
    }
    let parts = y.split(&[width, n - width], -1)?;
    Tensor::cat(&[&turn(&parts[0])?, &parts[1]], -1)
}

fn activate(t: &Tensor, act: Act) -> svod_tensor::error::Result<Tensor> {
    match act {
        Act::None => Ok(t.clone()),
        Act::Gelu => t.gelu_exact(),
        Act::Silu => t.silu(),
    }
}
