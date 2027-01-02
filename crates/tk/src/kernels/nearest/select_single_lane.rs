//! Single-lane CPU top-k selection from a score matrix (`nearest_select_for(_, true)`).

use super::bitonic::{before, finished};
use super::{LANES, SelectSpec, share_stride};
use crate::build::*;
use crate::ir::*;
use crate::kernels::{bound, launched};

const CHUNK: usize = 16;

fn if_keep<'k>(
    k: &mut Kernel<'k>,
    cond: Regs<'k, Bool>,
    st: Vec<Regs<'k, F32>>,
    f: impl FnOnce(&mut Kernel<'k>, Vec<Regs<'k, F32>>) -> Vec<Regs<'k, F32>>,
) -> Vec<Regs<'k, F32>> {
    let kept = st.clone();
    k.if_any(cond, |k| f(k, st), kept)
}

fn reduce_blocks<'k>(
    k: &mut Kernel<'k>,
    n: usize,
    op: ReduceOp,
    mut f: impl FnMut(&mut Kernel<'k>, usize) -> Regs<'k, F32>,
) -> Regs<'k, F32> {
    let comb = if op == ReduceOp::Max { BinaryOp::Max } else { BinaryOp::Min };
    (0..n)
        .fold(None, |a, b| {
            let v = f(k, b);
            let m = k.reduce(v, Axis::Row, op);
            Some(a.map_or(m, |c| k.binary(c, m, comb)))
        })
        .expect("block")
}

struct SelectCtx<'a, 'k> {
    spec: &'a SelectSpec,
    row0: Sc<'k>,
    base: Sc<'k>,
    last: Sc<'k>,
    range: [Sc<'k>; 3],
    live_k: Sc<'k>,
    k_is_live: bool,
    views: (Gmem<'k, F32, In>, Gmem<'k, F32, In>),
    outs: (Gmem<'k, F32, Out>, Gmem<'k, I32, Out>),
    lists: Option<(ParamRef<'k, F32, In>, ParamRef<'k, I32, In>)>,
    bounded: Option<(ParamRef<'k, F32, In>, Regs<'k, F32>)>,
}

impl<'k> SelectCtx<'_, 'k> {
    fn beats(&self, k: &mut Kernel<'k>, c: [Regs<'k, F32>; 2], t: [Regs<'k, F32>; 2], fast_lt: bool) -> Regs<'k, Bool> {
        let mut p = if fast_lt { k.compare(c[0], t[0], CmpOp::Lt) } else { before(k, c, t) };
        if let Some((_, bv)) = self.bounded {
            let w = k.compare(c[0], bv, CmpOp::Le);
            p = k.binary(p, w, BinaryOp::And);
        }
        p
    }

    fn load_chunk(&self, k: &mut Kernel<'k>, off: Sc<'k>) -> Regs<'k, F32> {
        let at = k.at(self.views.0, self.row0.clone(), off);
        k.load(at)
    }

    fn load_scalar_pair(&self, k: &mut Kernel<'k>, col: Sc<'k>) -> (Regs<'k, F32>, Regs<'k, F32>) {
        let at = k.at(self.views.1, self.row0.clone(), col.clone());
        (k.load(at), k.splat::<F32>(Shape::new(1, 1), self.base.clone() + col))
    }

    fn write_out(&self, k: &mut Kernel<'k>, slot: Sc<'k>, s: Regs<'k, F32>, i: Regs<'k, I32>) {
        let (sa, ia) = (k.at(self.outs.0, self.row0.clone(), slot.clone()), k.at(self.outs.1, self.row0.clone(), slot));
        k.store(sa, s);
        k.store(ia, i);
    }

    fn store_slot(&self, k: &mut Kernel<'k>, slot: Sc<'k>, score: Regs<'k, F32>, idx_f32: Regs<'k, F32>) {
        let [s] = match self.spec.shares {
            1 => k.select_if(self.last.clone().eq(0), |_| [score], |k| [finished(k, score, self.spec.metric)]),
            _ => [score],
        };
        let i = k.cast::<F32, I32>(idx_f32);
        self.write_out(k, slot, s, i);
    }

    fn finish_tail(&self, k: &mut Kernel<'k>) {
        if !self.k_is_live {
            return;
        }
        let one = Shape::new(1, 1);
        let (inf1, neg1) = (k.fill::<F32>(one, Const::Float(f64::INFINITY)), k.fill::<I32>(one, Const::Int(-1)));
        let _ = k.loop_vec::<F32>(Sc::from(self.spec.k) - self.live_k.clone(), vec![], |k, d, _| {
            self.write_out(k, self.live_k.clone() + d, inf1, neg1);
            vec![]
        });
    }

    /// Shared `group_min` filter + chunk-min gate + scalar-remainder scan driver.
    #[allow(clippy::too_many_arguments)]
    fn drive_scan(
        &self,
        k: &mut Kernel<'k>,
        [col0, full, rem]: &[Sc<'k>; 3],
        fast_lt: bool,
        thresh_off: usize,
        init: Vec<Regs<'k, F32>>,
        on_near: impl Fn(&mut Kernel<'k>, Sc<'k>, [Regs<'k, F32>; 3], Vec<Regs<'k, F32>>) -> Vec<Regs<'k, F32>>,
        offer: impl Fn(&mut Kernel<'k>, Regs<'k, F32>, Regs<'k, F32>, Vec<Regs<'k, F32>>) -> Vec<Regs<'k, F32>>,
    ) -> Vec<Regs<'k, F32>> {
        let (one, group) = (Shape::new(1, 1), self.spec.filter.unwrap_or(CHUNK));
        let (inf1, mins_g) =
            (self.bounded.map(|_| k.fill::<F32>(one, Const::Float(f64::INFINITY))), self.spec.groups().unwrap_or(0));
        let scan_chunk = |k: &mut Kernel<'k>, j0: Sc<'k>, st: Vec<Regs<'k, F32>>| {
            let s = self.load_chunk(k, j0.clone());
            let (low, fi) =
                (k.reduce(s, Axis::Row, ReduceOp::Min), k.splat::<F32>(one, self.base.clone() + j0.clone()));
            let near = self.beats(k, [low, fi], [st[thresh_off], st[thresh_off + 1]], fast_lt);
            if_keep(k, near, st, |k, st| on_near(k, j0, [s, low, fi], st))
        };
        let mut carried = k.loop_vec(full.clone(), init, |k, ci, st| {
            let j0 = col0.clone() + ci * CHUNK;
            let Some((mins, bv)) = self.bounded else { return scan_chunk(k, j0, st) };
            let mv = k.view(mins, 0, [mins_g, 1], one, [None, None]);
            let group_low = if group.is_multiple_of(CHUNK) {
                let at = k.at(mv, self.row0.clone(), j0.clone() / group);
                k.load(at)
            } else {
                let g0 = j0.clone() / group;
                let gc = (j0.clone() + (CHUNK - 1)) / group - g0.clone() + 1;
                k.loop_vec(gc, vec![inf1.expect("inf1")], |k, dg, acc| {
                    let at = k.at(mv, self.row0.clone(), g0.clone() + dg);
                    let v = k.load(at);
                    vec![k.binary(acc[0], v, BinaryOp::Min)]
                })[0]
            };
            let reads = k.compare(group_low, bv, CmpOp::Le);
            if_keep(k, reads, st, |k, st| scan_chunk(k, j0.clone(), st))
        });
        if !self.spec.cols.is_multiple_of(CHUNK) {
            carried = k.loop_vec(rem.clone(), carried, |k, t, st| {
                let (v, idx) = self.load_scalar_pair(k, col0.clone() + full.clone() * CHUNK + t);
                offer(k, v, idx, st)
            });
        }
        carried
    }

    /// Path 1: pure vectorized 16-wide min + argmin scan for unfiltered `k = 1`.
    fn run_top1(&self, k: &mut Kernel<'k>) {
        let (cs, [col0, full, rem]) = (Shape::new(1, CHUNK), &self.range);
        let (bs0, bi0) = (k.fill::<F32>(cs, Const::Float(f64::INFINITY)), k.fill::<F32>(cs, Const::Float(-1.0)));
        let col_i32 = k.coord(cs, Axis::Col);
        let col_lanes = k.cast::<I32, F32>(col_i32);
        let [best_s, best_i] = k.loop_(full.clone(), [bs0, bi0], |k, step, [bs, bi]| {
            let off = col0.clone() + step * CHUNK;
            let s = self.load_chunk(k, off.clone());
            let (lt, base_s) = (k.compare(s, *bs, CmpOp::Lt), k.splat::<F32>(cs, self.base.clone() + off));
            let idx = k.binary(col_lanes, base_s, BinaryOp::Add);
            [k.where_(lt, s, *bs).into(), k.where_(lt, idx, *bi).into()]
        });
        let [mut low, mut idx] = k.argmin_lane(*best_s, *best_i);
        if !self.spec.cols.is_multiple_of(CHUNK) {
            let [l, i] = k.loop_(rem.clone(), [low, idx], |k, t, [low, bi]| {
                let (s, ci) = self.load_scalar_pair(k, col0.clone() + full.clone() * CHUNK + t);
                let lt = k.compare(s, *low, CmpOp::Lt);
                [k.where_(lt, s, *low).into(), k.where_(lt, ci, *bi).into()]
            });
            (low, idx) = (*l, *i);
        }
        self.store_slot(k, Sc::from(0), low, idx);
    }

    /// Path 2: register-resident SIMD unsorted top-k for `top <= 32`.
    fn run_regs(&self, k: &mut Kernel<'k>) {
        let (top, cols, first, cs) = (self.spec.k, self.spec.cols, self.spec.first, Shape::new(1, CHUNK));
        let blocks = top.div_ceil(CHUNK);
        let (inf16, neg1_16) = (k.fill::<F32>(cs, Const::Float(f64::INFINITY)), k.fill::<F32>(cs, Const::Float(-1.0)));
        let col_i32 = k.coord(cs, Axis::Col);
        let (col_f32, active): (Vec<_>, Vec<_>) = (0..blocks)
            .map(|b| {
                let (base_b, left) = (
                    k.fill::<I32>(cs, Const::Int((b * CHUNK) as i64)),
                    k.splat::<I32>(cs, self.live_k.clone() - b * CHUNK),
                );
                let c = k.binary(col_i32, base_b, BinaryOp::Add);
                (k.cast::<I32, F32>(c), k.compare(col_i32, left, CmpOp::Lt))
            })
            .unzip();
        let all_active = !self.k_is_live && top.is_multiple_of(CHUNK);
        let seed_direct = first && self.spec.filter.is_none() && all_active && self.spec.shares == 1 && cols >= top;
        let range = if seed_direct {
            [Sc::from(top), Sc::from((cols - top) / CHUNK), Sc::from((cols - top) % CHUNK)]
        } else {
            self.range.clone()
        };
        let carry = (!first).then(|| {
            let (si, ii) = self.lists.expect("the lists to carry");
            (
                k.view(si, 0, [top, 1], cs, [None, bound(top, CHUNK)]),
                k.view(ii, 0, [top, 1], cs, [None, bound(top, CHUNK)]),
            )
        });
        let base_s = seed_direct.then(|| k.splat::<F32>(cs, self.base.clone()));
        let (list_s0, list_i0): (Vec<_>, Vec<_>) = if first && !seed_direct {
            (vec![inf16; blocks], vec![neg1_16; blocks])
        } else {
            (0..blocks)
                .map(|b| {
                    let (mask, s, i) = if let Some((sv, iv)) = carry {
                        let (sa, ia) = (k.at(sv, self.row0.clone(), b * CHUNK), k.at(iv, self.row0.clone(), b * CHUNK));
                        let (s, ri) = (k.load(sa), k.load(ia));
                        (active[b], s, k.cast::<I32, F32>(ri))
                    } else {
                        let s = self.load_chunk(k, Sc::from(b * CHUNK));
                        let (fin, idx) = (
                            k.compare(s, inf16, CmpOp::Lt),
                            k.binary(col_f32[b], base_s.expect("base"), BinaryOp::Add),
                        );
                        (fin, s, idx)
                    };
                    (k.where_(mask, s, inf16), k.where_(mask, i, neg1_16))
                })
                .unzip()
        };

        let extremum = |k: &mut Kernel<'k>, ss: &[Regs<'k, F32>], ii: &[Regs<'k, F32>], op: ReduceOp| {
            let pad =
                k.fill::<F32>(cs, Const::Float(if op == ReduceOp::Max { f64::NEG_INFINITY } else { f64::INFINITY }));
            let ext_s =
                reduce_blocks(k, blocks, op, |k, b| if all_active { ss[b] } else { k.where_(active[b], ss[b], pad) });
            let at_ext: Vec<_> = (0..blocks)
                .map(|b| {
                    let eq = k.compare(ss[b], ext_s, CmpOp::Eq);
                    if all_active { eq } else { k.binary(active[b], eq, BinaryOp::And) }
                })
                .collect();
            let ext_i = reduce_blocks(k, blocks, op, |k, b| k.where_(at_ext[b], ii[b], pad));
            let ext_col = reduce_blocks(k, blocks, ReduceOp::Min, |k, b| {
                let eq_i = k.compare(ii[b], ext_i, CmpOp::Eq);
                let is_e = k.binary(at_ext[b], eq_i, BinaryOp::And);
                k.where_(is_e, col_f32[b], inf16)
            });
            [ext_s, ext_i, ext_col]
        };
        let set_slot =
            |k: &mut Kernel<'k>, st: &[Regs<'k, F32>], col, [ns, ni]: [Regs<'k, F32>; 2]| -> (Vec<_>, Vec<_>) {
                (0..blocks)
                    .map(|b| {
                        let hit = k.compare(col_f32[b], col, CmpOp::Eq);
                        (k.where_(hit, ns, st[b]), k.where_(hit, ni, st[blocks + b]))
                    })
                    .unzip()
            };
        // Flat carry layout: `[scores[0..blocks], indices[0..blocks], tau, tau_i, worst_col]`.
        let replace_worst = |k: &mut Kernel<'k>, v, idx, raw: &[Regs<'k, F32>]| {
            let (v16, i16) = (k.splat_reg(v, cs), k.splat_reg(idx, cs));
            let (ns, ni) = set_slot(k, raw, raw[2 * blocks + 2], [v16, i16]);
            let nw = extremum(k, &ns, &ni, ReduceOp::Max);
            ns.into_iter().chain(ni).chain(nw).collect::<Vec<_>>()
        };
        let offer = |k: &mut Kernel<'k>, v, idx, raw: Vec<Regs<'k, F32>>| {
            let take = self.beats(k, [v, idx], [raw[2 * blocks], raw[2 * blocks + 1]], first);
            if_keep(k, take, raw, |k, raw| replace_worst(k, v, idx, &raw))
        };
        let extract_one = |k: &mut Kernel<'k>, cur_s, cur_low, fi, st: Vec<Regs<'k, F32>>| {
            let at_low = k.compare(cur_s, cur_low, CmpOp::Eq);
            let masked = k.where_(at_low, col_f32[0], inf16);
            let c_min = k.reduce(masked, Axis::Row, ReduceOp::Min);
            let idx = k.binary(c_min, fi, BinaryOp::Add);
            let next_st = if first { replace_worst(k, cur_low, idx, &st) } else { offer(k, cur_low, idx, st) };
            let taken = k.compare(col_f32[0], c_min, CmpOp::Eq);
            let next_s = k.where_(taken, inf16, cur_s);
            (next_s, k.reduce(next_s, Axis::Row, ReduceOp::Min), next_st)
        };
        let on_near = |k: &mut Kernel<'k>, _: Sc<'k>, [s, low, fi]: [Regs<'k, F32>; 3], raw: Vec<Regs<'k, F32>>| {
            let (s1, low2, st1) = extract_one(k, s, low, fi, raw);
            let more = self.beats(k, [low2, fi], [st1[2 * blocks], st1[2 * blocks + 1]], first);
            if_keep(k, more, st1, |k, mut init_m| {
                init_m.extend([s1, low2]);
                let out = k.loop_vec(CHUNK - 1, init_m, |k, _, state| {
                    let n_st = state.len() - 2;
                    let go = self.beats(k, [state[n_st + 1], fi], [state[2 * blocks], state[2 * blocks + 1]], first);
                    if_keep(k, go, state, |k, state| {
                        let (ns, nl, mut nst) =
                            extract_one(k, state[n_st], state[n_st + 1], fi, state[..n_st].to_vec());
                        nst.extend([ns, nl]);
                        nst
                    })
                });
                out[..out.len() - 2].to_vec()
            })
        };

        let init_w = extremum(k, &list_s0, &list_i0, ReduceOp::Max);
        let init = list_s0.into_iter().chain(list_i0).chain(init_w).collect();
        let carried = self.drive_scan(k, &range, first, 2 * blocks, init, on_near, offer);
        let _ = k.loop_vec(self.live_k.clone(), carried[..2 * blocks].to_vec(), |k, p, st| {
            let (ss, ii) = st.split_at(blocks);
            let [min_s, min_i, min_col] = extremum(k, ss, ii, ReduceOp::Min);
            self.store_slot(k, p, min_s, min_i);
            let (ns, ni) = set_slot(k, &st, min_col, [inf16, neg1_16]);
            ns.into_iter().chain(ni).collect()
        });
        self.finish_tail(k);
    }

    /// Path 3: `Smem`-resident sorted insertion-pass top-k for `top > 32`.
    fn run_smem(&self, k: &mut Kernel<'k>) {
        let (one, last_slot) = (Shape::new(1, 1), self.live_k.clone() - 1);
        let (list_s, list_i) = (k.smem::<F32>("list_s", self.spec.k), k.smem::<F32>("list_i", self.spec.k));
        k.each_warp(|k| {
            let load_pair = |k: &mut Kernel<'k>, p: Sc<'k>| {
                let (vs, vi) = (k.smem_view(list_s, p.clone(), one), k.smem_view(list_i, p, one));
                [k.load(vs), k.load(vi)]
            };
            let store_pair = |k: &mut Kernel<'k>, p: Sc<'k>, s, i| {
                let (vs, vi) = (k.smem_view(list_s, p.clone(), one), k.smem_view(list_i, p, one));
                k.store(vs, s);
                k.store(vi, i);
            };
            let fill = self
                .spec
                .first
                .then(|| (k.fill::<F32>(one, Const::Float(f64::INFINITY)), k.fill::<F32>(one, Const::Float(-1.0))));
            let carry = (!self.spec.first).then(|| {
                let (si, ii) = self.lists.expect("the lists to carry");
                (k.view(si, 0, [self.spec.k, 1], one, [None, None]), k.view(ii, 0, [self.spec.k, 1], one, [None, None]))
            });
            let _ = k.loop_vec::<F32>(self.live_k.clone(), vec![], |k, p, _| {
                let (s, i) = match carry {
                    None => fill.expect("fill"),
                    Some((sv, iv)) => {
                        let (sa, ia) = (k.at(sv, self.row0.clone(), p.clone()), k.at(iv, self.row0.clone(), p.clone()));
                        let (s, ri) = (k.load(sa), k.load(ia));
                        (s, k.cast::<I32, F32>(ri))
                    }
                };
                store_pair(k, p, s, i);
                vec![]
            });
            let offer = |k: &mut Kernel<'k>, v, idx, st: Vec<Regs<'k, F32>>| {
                let take = self.beats(k, [v, idx], [st[0], st[1]], false);
                if_keep(k, take, st, |k, _| {
                    let _ = k.loop_vec(self.live_k.clone(), vec![v, idx], |k, p, cur| {
                        let [ss, si] = load_pair(k, p.clone());
                        let ahead = before(k, [cur[0], cur[1]], [ss, si]);
                        let (ns, ni) = (k.where_(ahead, cur[0], ss), k.where_(ahead, cur[1], si));
                        store_pair(k, p, ns, ni);
                        vec![k.where_(ahead, ss, cur[0]), k.where_(ahead, si, cur[1])]
                    });
                    load_pair(k, last_slot.clone()).to_vec()
                })
            };
            let on_near = |k: &mut Kernel<'k>, j0: Sc<'k>, _, st: Vec<Regs<'k, F32>>| {
                k.loop_vec(CHUNK, st, |k, c, st| {
                    let (v, idx) = self.load_scalar_pair(k, j0.clone() + c);
                    offer(k, v, idx, st)
                })
            };
            let init = load_pair(k, last_slot.clone()).to_vec();
            let _ = self.drive_scan(k, &self.range, false, 0, init, on_near, offer);
            let _ = k.loop_vec::<F32>(self.live_k.clone(), vec![], |k, p, _| {
                let [s, i] = load_pair(k, p.clone());
                self.store_slot(k, p, s, i);
                vec![]
            });
            self.finish_tail(k);
        });
    }
}

pub(super) fn select_body_single_lane<'k>(k: &mut Kernel<'k>, spec: &SelectSpec) {
    let SelectSpec { n, cols, k: top, first, cfg, ref live, wide, filter, shares, .. } = *spec;
    assert!(cfg.fits(top), "{cfg:?} lists {top}");
    assert!(wide.is_power_of_two() && 2 * wide <= cfg.queue.max(2), "{wide} scores a lane a step of {cfg:?}");
    let (width, steps) = (LANES * wide, spec.steps());
    assert!(shares == 1 || (first && (1..=steps).contains(&shares)), "{shares} shares of {steps} steps");

    let (scores, chunk) = (k.input::<F32>("scores", n * cols), k.input::<I32>("chunk", 2));
    let lists = (!first).then(|| (k.input::<F32>("score_in", n * top), k.input::<I32>("index_in", n * top)));
    let filtered = spec.groups().map(|g| (k.input::<F32>("mins", n * g), k.input::<F32>("bound", n * top)));
    let (parts, names) =
        if shares > 1 { (shares * share_stride(n), ["score_part", "index_part"]) } else { (n, ["score", "index"]) };
    let (score_out, index_out) = (k.output::<F32>(names[0], parts * top), k.output::<I32>(names[1], parts * top));
    let ((base, last), (rows_live, k_live)) =
        ((k.load_scalar(chunk, 0), k.load_scalar(chunk, 1)), (live.rows(k, n), live.k(k)));

    k.grid([launched(&rows_live, n, 1), Sc::from(shares), Sc::from(1)]);
    k.warps(1);
    let (row0, per) = (k.block(0), steps.div_ceil(shares));
    let (step0, count) = if shares == 1 {
        (Sc::from(0), Sc::from(steps))
    } else {
        let s0 = k.block(1) * per;
        (s0.clone(), (Sc::from(steps) - s0).min(per))
    };
    let out_base = if shares > 1 { k.block(1) * (share_stride(n) * top) } else { Sc::from(0) };
    let col0 = step0.clone() * width;
    let len = (((step0 + count) * width).min(cols) - col0.clone()).max(0);
    let full = len.clone() / CHUNK;
    let (one, cs) = (Shape::new(1, 1), Shape::new(1, CHUNK));
    let live_k = k_live.clone().unwrap_or_else(|| Sc::from(top));
    let bounded = filtered.map(|(mins, bound_in)| {
        let bv = k.view(bound_in, 0, [top, 1], one, [None, None]);
        let at = k.at(bv, row0.clone(), live_k.clone() - 1);
        (mins, k.load(at))
    });
    let ctx = SelectCtx {
        spec,
        row0,
        base,
        last,
        range: [col0, full.clone(), len - full * CHUNK],
        live_k,
        k_is_live: k_live.is_some(),
        views: (k.view(scores, 0, [cols, 1], cs, [None, None]), k.view(scores, 0, [cols, 1], one, [None, None])),
        outs: (
            k.view(score_out, out_base.clone(), [top, 1], one, [None, None]),
            k.view(index_out, out_base, [top, 1], one, [None, None]),
        ),
        lists,
        bounded,
    };

    if top == 1 && first && filter.is_none() && !ctx.k_is_live {
        ctx.run_top1(k);
    } else if top <= 32 {
        ctx.run_regs(k);
    } else {
        ctx.run_smem(k);
    }
}
