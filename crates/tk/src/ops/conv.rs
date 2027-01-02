//! `y = scale·act(x ⊛ w + bias) + residual` over channels-last operands.

use std::ops::Range;

use snafu::{ResultExt, ensure};
use svod_dtype::{DType, ScalarDType};
use svod_ir::SInt;
use svod_tensor::Tensor;

use super::config::Planner;
use super::shape::{self, Plan, extent, shape_of};
use super::{
    Act, DtypeSnafu, GraphSnafu, LaunchSnafu, Linear, Result, ShapeSnafu, Tuner, assigned, batch_of, bound, channels,
    fmt_shape, kernel_buffer, output, window_into,
};
use crate::build::{BF16, F16, F32};
use crate::kernels::conv::{ConvCfg, ConvGeom, ConvSpec};
use crate::kernels::gemm::{Epilogue, Scale};
use crate::kernels::{Admits, Admitted, Batch, Windows};
use crate::launch;
use crate::tune::TuneStore;

#[derive(Clone, Debug)]
pub struct Conv<'a> {
    /// `[sh, sw]`.
    pub stride: [usize; 2],
    /// Zeros before and after the input along `[h, w]`.
    pub pad: [usize; 2],
    pub dilation: [usize; 2],
    /// Channel groups; `w` is `[Cout, kh, kw, Cin / groups]`.
    pub groups: usize,
    /// `[Cout]`, a folded norm included.
    pub bias: Option<&'a Tensor>,
    pub act: Act,
    /// `[B, Ho, Wo, Cout]` in the output type, added last.
    pub residual: Option<&'a Tensor>,
    /// Multiplies the activated value, before the residual add.
    pub scale: Option<f32>,
    /// The output type: the input's (`None`) or `Float32`, the accumulator unrounded.
    pub out_dtype: Option<DType>,
    /// `out=`: the output stored into channels `at..at + Cout` of this
    /// `[B, Ho, Wo, C]` tensor, which the op returns after the store.
    pub into: Option<(&'a Tensor, usize)>,
}

impl Default for Conv<'_> {
    fn default() -> Self {
        Self {
            stride: [1, 1],
            pad: [0, 0],
            dilation: [1, 1],
            groups: 1,
            bias: None,
            act: Act::None,
            residual: None,
            scale: None,
            out_dtype: None,
            into: None,
        }
    }
}

const OP: &str = "conv2d";

/// `x [B, H, W, Cin]` ⊛ `w [Cout, kh, kw, Cin / groups]` → `[B, Ho, Wo, Cout]`
/// with the epilogue `opts`; `B` may be a bound batch variable. An `x` or a
/// residual that is a channel slice of a kernel's output is read in place,
/// and an `into` buffer is stored in place.
pub fn conv2d(x: &Tensor, w: &Tensor, opts: Conv) -> Result<Tensor> {
    let shape = |t: &Tensor| shape_of(t).context(GraphSnafu { op: OP });
    let (xs, ws) = (shape(x)?, shape(w)?);
    let shape_err =
        |operand, got: &[SInt], expected: String| ShapeSnafu { op: OP, operand, got: fmt_shape(got), expected };
    ensure!(xs.len() == 4, shape_err("x", &xs, "[B, H, W, Cin]".into()));
    let dims = |s: &[SInt]| s.iter().map(SInt::as_const).collect::<Option<Vec<usize>>>();
    let (Some(xd), Some(wd)) = (dims(&xs[1..]), dims(&ws)) else {
        return graph(x, w, opts).context(GraphSnafu { op: OP });
    };
    let [h, wi, cin] = [xd[0], xd[1], xd[2]];
    let groups = opts.groups.max(1);
    let expected = format!("[Cout, kh, kw, {}]", cin / groups);
    ensure!(
        wd.len() == 4 && cin.is_multiple_of(groups) && wd[3] * groups == cin && wd[0].is_multiple_of(groups),
        shape_err("w", &ws, expected)
    );
    ensure!(w.dtype() == x.dtype(), DtypeSnafu { op: OP, operand: "w", got: w.dtype(), want: x.dtype() });
    let geom = ConvGeom {
        h,
        w: wi,
        cin,
        cout: wd[0],
        kernel: [wd[1], wd[2]],
        stride: opts.stride,
        pad: opts.pad,
        dilation: opts.dilation,
    };
    let [ho, wo] = geom.out_hw();
    if let Some(bias) = opts.bias {
        let got = shape(bias)?;
        ensure!(got == [SInt::Const(geom.cout)], shape_err("bias", &got, format!("[{}]", geom.cout)));
    }
    let out: Vec<SInt> = [xs[0].clone(), ho.into(), wo.into(), geom.cout.into()].into();
    if let Some(residual) = opts.residual {
        let got = shape(residual)?;
        ensure!(got == out, shape_err("residual", &got, fmt_shape(&out)));
    }
    let out_dtype = opts.out_dtype.clone().unwrap_or(x.dtype());
    let cw = match opts.into {
        Some((into, at)) => match window_into(OP, into, at, &out, &out_dtype)? {
            Some(w) => Some(w),
            None => {
                let y = conv2d(x, w, Conv { into: None, ..opts })?;
                return assigned(into, at, &y).context(GraphSnafu { op: OP });
            }
        },
        None => None,
    };

    // A pointwise convolution is a linear layer over the pixels.
    let pointwise = geom.kernel == [1, 1] && geom.stride == [1, 1] && geom.pad == [0, 0] && groups == 1;
    if pointwise && out_dtype == x.dtype() {
        let w2 = w.try_reshape([geom.cout as isize, cin as isize]).context(GraphSnafu { op: OP })?;
        let (bias, residual, into) = (opts.bias, opts.residual, opts.into);
        let lin = Linear { bias, act: opts.act, residual, scale: opts.scale, into, ..Linear::default() };
        return super::linear(x, &w2, lin);
    }

    let ext = extent(&xs);
    let planner = super::planner(&x.device());
    let dtypes: Vec<DType> = [Some(x), Some(w), opts.bias].into_iter().flatten().map(Tensor::dtype).collect();
    let residual_dtype = opts.residual.map(Tensor::dtype);
    let epilogue = Epilogue {
        bias: opts.bias.is_some(),
        act: opts.act,
        gated: false,
        residual: opts.residual.is_some(),
        scale: opts.scale.map(Scale::new),
        out_f32: out_dtype != x.dtype(),
        rope: None,
    };
    let plan_of = |g: &ConvGeom| {
        let residual = residual_dtype.clone();
        shape::conv2d(planner.as_deref(), &dtypes, out_dtype.clone(), residual, ext.as_ref(), g, groups, &epilogue)
    };
    let plan = plan_of(&geom);
    // Zero channels add nothing: a stem's few channels pad to the least run
    // the target's reduction tiles plan a kernel for.
    if groups == 1 && !cin.is_multiple_of(shape::CONV_CIN) {
        let runs = [1, 2, 4].map(|r| cin.next_multiple_of(r * shape::CONV_CIN));
        let padded = runs.into_iter().find(|&c| matches!(plan_of(&ConvGeom { cin: c, ..geom }), Plan::Kernel(_)));
        if let Some(padded) = padded {
            let pad = [(0, 0), (0, 0), (0, 0), (0, (padded - cin) as isize)];
            let (x, w) = (x.try_pad(&pad), w.try_pad(&pad));
            return conv2d(&x.context(GraphSnafu { op: OP })?, &w.context(GraphSnafu { op: OP })?, opts);
        }
    }
    let Some(cfgs) = super::kernel(OP, plan) else { return graph(x, w, opts).context(GraphSnafu { op: OP }) };
    let (ext, planner) = (ext.expect("planned"), planner.expect("planned"));
    let var = xs.first().cloned().filter(|d| !d.is_const());
    let images = ext.dims[0];
    let ((x, xw), residual) = (bound(x), opts.residual.map(bound));
    let (residual, rw) = (residual.as_ref().map(|(r, _)| r), residual.as_ref().and_then(|(_, w)| *w));
    let windows = Windows { a: xw, residual: rw, c: cw };
    let spec = ConvSpec { batch: batch_of(&var, images), geom, epilogue, split: 1, windows };
    let spec = tuned(TuneStore::global(), &planner, x.dtype(), &cfgs, spec);
    super::ran(OP, "conv", ConvCfg { gemm: spec.cfg(), split: spec.split });
    let mut programs = programs(&spec, &x.dtype(), &planner).into_iter();
    let y = match opts.into {
        Some((into, _)) => into.clone(),
        None => output(&[images, ho, wo, geom.cout], &var, out_dtype).context(GraphSnafu { op: OP })?,
    };
    let crate::tune::CandidateStep::Tk(prog, lowering) = programs.next().expect("the convolution") else {
        unreachable!("convolution programs are TK programs");
    };
    let (xc, outs) = (channels(xw, cin), [channels(rw, geom.cout), channels(cw, geom.cout)]);
    let launch = |prog, lowering: &_, ins: [Option<&Tensor>; 5], ranges: [Option<Range<usize>>; 5]| {
        let (ins, ranges): (Vec<&Tensor>, Vec<_>) =
            ins.into_iter().zip(ranges).filter_map(|(t, r)| Some((t?, r))).unzip();
        launch::graph_launch_ranged(prog, lowering, &ins, &ranges).context(LaunchSnafu { op: OP })
    };
    let [rc, yc] = outs;
    let Some(crate::tune::CandidateStep::Tk(merge, merge_lowering)) = programs.next() else {
        let ins = [Some(&x), Some(w), opts.bias, residual, Some(&y)];
        return launch(prog, &lowering, ins, [xc, None, None, rc, yc]);
    };
    let partial = kernel_buffer(&[SInt::Const(spec.split * images * ho * wo * geom.cout)], DType::Float32)
        .context(GraphSnafu { op: OP })?;
    let partial =
        launch(prog, &lowering, [Some(&x), Some(w), Some(&partial), None, None], [xc, None, None, None, None])?;
    let ins = [Some(&partial), opts.bias, residual, Some(&y), None];
    launch(merge, &merge_lowering, ins, [None, None, rc, yc, None])
}

pub fn programs(spec: &Admitted<ConvSpec>, dtype: &DType, planner: &Planner) -> crate::tune::Candidate {
    let progs = match dtype.scalar() {
        Some(ScalarDType::BFloat16) => spec.programs::<BF16>(&planner.device),
        Some(ScalarDType::Float16) => spec.programs::<F16>(&planner.device),
        Some(ScalarDType::Float32) => spec.programs::<F32>(&planner.device),
        other => unreachable!("{other:?} has no kernel"),
    };
    progs.into_iter().map(crate::tune::CandidateStep::from).collect()
}

/// `spec` under the config and split [`conv2d`] launches for its geometry,
/// batch and epilogue: the tuner's pick among `ranked` (the planner's
/// ranking for `spec`) and their splits, through `store`, admitted; `spec`'s
/// own split is replaced by the pick's.
pub fn tuned<'t>(
    store: &TuneStore,
    planner: &'t Planner,
    dtype: DType,
    ranked: &[ConvCfg],
    spec: ConvSpec,
) -> Admitted<'t, ConvSpec> {
    let g = spec.geom;
    let images = spec.batch.capacity();
    let key = [
        images,
        g.h,
        g.w,
        g.cin,
        g.cout,
        g.kernel[0],
        g.kernel[1],
        g.stride[0],
        g.stride[1],
        g.pad[0],
        g.pad[1],
        g.dilation[0],
        g.dilation[1],
    ];
    let bound = matches!(spec.batch, Batch::Var(_));
    let (batches, m) = shape::conv_grid(&shape::Extent { dims: vec![images], vars: vec![bound] }, &g);
    let expand = |admitted: &[ConvCfg]| {
        let mut list = planner.conv_splits(batches, m, &g, admitted);
        // Grid z is the batch's when it is bound.
        list.retain(|c| c.split == 1 || !bound);
        list
    };
    let problem = spec.problem();
    let build = |c: ConvCfg| {
        programs(&ConvSpec { split: c.split, ..spec.clone() }.admit_ranked(planner, c.gemm), &dtype, planner)
    };
    let cfg = Tuner::new(store, &planner.device, dtype.clone(), &key, (&spec.batch, spec.epilogue), build)
        .floored(|c| planner.claim_of(&problem, &c.gemm).ok().map(|claim| planner.floor(&claim)))
        .tuned(OP, ranked, expand);
    ConvSpec { split: cfg.split, ..spec }.admit_ranked(planner, cfg.gemm)
}

/// The graph's convolution of the same op: NCHW views, the accumulator,
/// bias, activation, scale and residual at f32, one cast to the output type.
pub(crate) fn graph(x: &Tensor, w: &Tensor, opts: Conv) -> svod_tensor::error::Result<Tensor> {
    let padding = opts.pad.map(|p| (p as isize, p as isize));
    let y = x
        .contiguous()
        .try_permute(&[0, 3, 1, 2])?
        .conv2d()
        .weight(&w.try_permute(&[0, 3, 1, 2])?)
        .maybe_bias(opts.bias)
        .groups(opts.groups.max(1))
        .stride(&opts.stride)
        .dilation(&opts.dilation)
        .padding(&padding)
        .acc_dtype(DType::Float32)
        .call()?;
    let y = match opts.act {
        Act::None => y,
        Act::Gelu => y.gelu_exact()?,
        Act::Silu => y.silu()?,
    };
    let y = match opts.scale {
        Some(scale) => y.try_mul(scale)?,
        None => y,
    };
    let y = y.try_permute(&[0, 2, 3, 1])?;
    let y = match opts.residual {
        Some(r) => y.try_add(r.cast(DType::Float32))?,
        None => y,
    };
    let y = y.cast(opts.out_dtype.unwrap_or(x.dtype()));
    match opts.into {
        Some((into, at)) => assigned(into, at, &y),
        None => Ok(y),
    }
}
