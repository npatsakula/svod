//! Implicit-GEMM 2-D convolution over channels-last operands: the GEMM with
//! a gathered A operand. `M` is the output pixels, `N` the output channels
//! and `K = kh·kw·cin` walked tap-major, one pipeline over every tap.

use super::gemm::{Epilogue, GemmCfg, GemmSpec, SplitMergeSpec, Tiles, mainloop_gemm, split_merge};
use super::{Admits, Admitted, Batch, Spec, Window, Windows};
use crate::atoms::Device;
use crate::build::*;
use crate::ir::*;
use crate::lower::Lowering;
use crate::ops::config::{ConvProblem, Planner, Rejected};
use crate::ops::shape::{Extent, conv_grid};

/// Shapes of one image's convolution.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ConvGeom {
    /// Input `[h, w, cin]`.
    pub h: usize,
    pub w: usize,
    pub cin: usize,
    pub cout: usize,
    /// `[kh, kw]`.
    pub kernel: [usize; 2],
    pub stride: [usize; 2],
    /// Zeros before and after the input along each spatial axis.
    pub pad: [usize; 2],
    pub dilation: [usize; 2],
}

impl ConvGeom {
    /// Output `[ho, wo]`; zero where the dilated kernel overhangs the padded input.
    pub fn out_hw(&self) -> [usize; 2] {
        let extent = |i: usize| {
            let (len, span) = ([self.h, self.w][i] + 2 * self.pad[i], self.dilation[i] * (self.kernel[i] - 1) + 1);
            if len < span { 0 } else { (len - span) / self.stride[i] + 1 }
        };
        [extent(0), extent(1)]
    }

    /// The same geometry padded `pad` on both axes.
    pub fn with_pad(self, pad: usize) -> Self {
        Self { pad: [pad, pad], ..self }
    }

    /// The reduction dim `kh·kw·cin`.
    pub fn k(&self) -> usize {
        self.kernel[0] * self.kernel[1] * self.cin
    }
}

/// A convolution; a kernel runs it under its GEMM body's config admitted
/// for it ([`ConvSpec::admitted`]).
#[derive(Clone, Debug, PartialEq)]
pub struct ConvSpec {
    /// A static batch folds into `M`; a bound one walks grid z.
    pub batch: Batch,
    pub geom: ConvGeom,
    pub epilogue: Epilogue,
    /// Reduction splits over grid z (a static batch only): the kernel writes
    /// f32 partials and [`split_merge`] adds them under the epilogue.
    pub split: usize,
    /// The input's (`a`: a pixel's `cin` channels), the residual's and the
    /// output's windows, a pixel a row.
    pub windows: Windows,
}

/// A convolution's tile config and reduction split, as the tune store picks them.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ConvCfg {
    pub gemm: GemmCfg,
    pub split: usize,
}

/// Search bound: the tile of the split merge, f32 rows in natural layouts,
/// one pick the lattice does not search.
const MERGE_TILE: [usize; 2] = [32, 32];

impl Spec for ConvSpec {
    type Cfg = GemmCfg;
}

impl Admits for ConvSpec {
    type Problem = ConvProblem;

    fn problem(&self) -> ConvProblem {
        let bound = matches!(self.batch, Batch::Var(_));
        let (batches, m) = conv_grid(&Extent { dims: vec![self.batch.capacity()], vars: vec![bound] }, &self.geom);
        ConvProblem::new(batches, m, &self.geom, &self.epilogue)
    }
}

impl ConvSpec {
    /// `cfg`'s GEMM body [admitted](Admitted) for this convolution on
    /// `planner`, or why it is not; its split is the tuner's.
    pub fn admitted(self, planner: &Planner, cfg: GemmCfg) -> Result<Admitted<'_, Self>, Rejected> {
        self.admit(planner, cfg)
    }

    /// The GEMM this convolution is: rows, columns, reduction and grid batch.
    pub fn gemm(&self) -> GemmSpec {
        let [ho, wo] = self.geom.out_hw();
        let (m, batch) = match self.batch {
            Batch::Static(n) => (n * ho * wo, Batch::Static(1)),
            ref var => (ho * wo, var.clone()),
        };
        GemmSpec {
            m,
            n: self.geom.cout,
            k: self.geom.k(),
            batch,
            live_m: None,
            flat: None,
            epilogue: self.epilogue,
            windows: self.windows,
        }
    }

    /// The merge of a split convolution.
    pub fn merge(&self) -> SplitMergeSpec {
        let gemm = self.gemm();
        SplitMergeSpec {
            m: gemm.m,
            n: gemm.n,
            split: self.split,
            epilogue: self.epilogue,
            tile: MERGE_TILE,
            parts: None,
            windows: self.windows.outputs(),
        }
    }
}

impl<'t> Admitted<'t, ConvSpec> {
    /// The GEMM this convolution is, under the convolution's config.
    pub fn gemm(&self) -> Admitted<'t, GemmSpec> {
        self.map(|conv| conv.gemm())
    }

    /// The programs to launch in order with their lowerings: the convolution,
    /// or its partials and their merge.
    pub fn programs<T: Half>(&self, device: &Device) -> Vec<(Program, Lowering)> {
        let mut out = vec![(conv::<T>(self), self.cfg().lowering(device))];
        if self.split > 1 {
            let merge = self.merge();
            out.push((split_merge::<T>(&merge), Lowering::new(device)));
        }
        out
    }
}

/// Parameters in order: `x [batch, h, w, cin]`, `w [cout, kh, kw, cin]`,
/// `bias [cout]` if any, `residual [batch, ho, wo, cout]` if any,
/// `y [batch, ho, wo, cout]`; split, only `x`, `w` and the f32 partials
/// `[split, batch·ho·wo, cout]`. `cin` must be a multiple of `bk`, so a K
/// step never straddles two taps.
pub fn conv<T: Half>(spec: &Admitted<ConvSpec>) -> Program {
    let (g, cfg) = (spec.geom, spec.cfg());
    let gemm = spec.gemm();
    let bk = cfg.tile[2];
    assert!(g.cin.is_multiple_of(bk), "cin is a multiple of bk");
    let images = match spec.batch {
        Batch::Static(n) => n,
        Batch::Var(_) => 1,
    };
    let (m, slices, shape) = (gemm.m, cfg.slices(), Shape::new(cfg.tile[0], bk));
    let w = spec.windows.a(g.cin);
    let image = w.elems(g.h * g.w);
    mainloop_gemm::<T>("conv", &gemm, images * image, Tiles::Grid, spec.split, |_k, x, bb, row0| {
        let base = w.from(bb.clone().map_or(Sc::from(0), |b| b * image));
        Box::new(move |k, step: Sc<'_>, koff| {
            let v = im2col_view(k, x, &g, w, m, base.clone(), row0.clone(), step.clone(), shape);
            if slices == 1 { v } else { k.at(v, 0, koff - step * bk) }
        })
    })
}

/// The `[bm, bk]` A tile of K step `step` for output rows `row0..row0 + bm`
/// of `m`: tap `step / (cin/bk)` at channel `(step % (cin/bk))·bk`, every
/// row's input pixel read where it lies inside the image and zero in the
/// padding or past `m`, a pixel's channels `w.ld` apart from the next's
/// (`base` holds the window's offset). The row decode reads only the row
/// and the block, so the lowering lists it once; a step adds the tap's offset.
#[allow(clippy::too_many_arguments)]
pub fn im2col_view<'k, T: Elem>(
    k: &mut Kernel<'k>,
    x: ParamRef<'k, T, In>,
    g: &ConvGeom,
    w: Window,
    m: usize,
    base: Sc<'k>,
    row0: Sc<'k>,
    step: Sc<'k>,
    shape: Shape,
) -> Gmem<'k, T> {
    let [ho, wo] = g.out_hw();
    let (bk, kw, [sh, sw], [ph, pw], [dh, dw]) = (shape.cols, g.kernel[1], g.stride, g.pad, g.dilation);
    let spt = g.cin / bk;
    let tap = step.clone() / spt;
    let c0 = (step % spt) * bk;
    let (ky, kx) = (tap.clone() / kw * dh, tap % kw * dw);
    let i = row0 + k.row();
    let rem = i.clone() % (ho * wo);
    let (iy0, ix0) = (rem.clone() / wo * sh - ph as i64, rem % wo * sw - pw as i64);
    let start = ((i.clone() / (ho * wo) * g.h + iy0.clone()) * g.w + ix0.clone()) * w.ld;
    let (iy, ix) = (iy0 + ky.clone(), ix0 + kx.clone());
    let inside = |v: Sc<'k>, len: usize| Sc::from(0).le(v.clone()).and(v.lt(len));
    let mut valid = inside(iy, g.h).and(inside(ix, g.w));
    if !m.is_multiple_of(shape.rows) {
        valid = valid.and(i.lt(m));
    }
    let offset = base + (ky * g.w + kx) * w.ld + c0;
    k.gather(x, offset, start, Some(valid), shape, None)
}
