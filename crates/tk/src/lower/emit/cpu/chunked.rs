//! Unified chunked / rolled SIMD tile emitter and memory-transfer engine for
//! single-lane CPU targets (`wave == 1`).

use std::sync::Arc;

use smallvec::{SmallVec, smallvec};
use svod_dtype::{DType, ScalarDType};
use svod_ir::{ConstValue, UOp};

use crate::ir::{Axis, BinaryOp, Const, Laid, Place, ReduceOp, Round, ScalarId, TileOp, UnaryOp, ValId};
use crate::layout as frag;
use crate::layout::Dim::{Col, Row};
use crate::layouts::{Pick, TileLayout};
use crate::lower::{Result, UnsupportedSnafu};

use super::super::*;

const ROLL_THRESHOLD: u32 = 32;

/// How an operand tile is accessed relative to the destination chunk loop.
enum OperandAccess {
    Full(ValId, Arc<UOp>, bool),
    ScalarSplat(Arc<UOp>),
    RowVec(Arc<UOp>),
    ColVec(Arc<UOp>),
}

/// Chunk metadata (`reg_off`, optional unrolled `static_j`, optional 2D `(row, col)`).
struct TileChunk {
    reg_off: Arc<UOp>,
    static_j: Option<u32>,
    coord: Option<(Arc<UOp>, Arc<UOp>)>,
}

enum ChunkMode<'a> {
    Linear(u32),
    RowMajor(&'a TileLayout),
}

fn is_row_major_single_warp(l: &TileLayout) -> bool {
    let [fm, fn_] = l.frag_shape();
    l.frag == frag::row_major_regs(fm, fn_) && l.warps.out_size(Row) == 1 && l.warps.out_size(Col) == 1
}

fn row_span(l: &TileLayout) -> u32 {
    let [fm, fn_] = l.frag_shape();
    if fm == 1 { l.reps[1] * fn_ } else { fn_ }
}

fn matches_bcast(l: &TileLayout, jvec: &[u32], by_col: bool) -> bool {
    jvec.iter().enumerate().all(|(i, &j)| {
        let (r, c) = l.coord(0, 0, i as u32);
        j == if by_col { c } else { r }
    })
}

fn scale_off(idx: &Arc<UOp>, w: u32) -> Arc<UOp> {
    if w == 1 { idx.clone() } else { mul(idx, &c32(i64::from(w))) }
}

fn lane_off(base: &Arc<UOp>, e: u32) -> Arc<UOp> {
    if e == 0 { base.clone() } else { add(base, &c32(i64::from(e))) }
}

impl Emit<'_> {
    /// Visit `w`-wide tile chunks in linear (unrolled `< 32` / rolled `>= 32`)
    /// or 2D `row_major_regs(fm, fn_)` mode with `on_row_start` / `on_row_end`
    /// hooks guaranteeing SSA dominance of row-hoisted values across sibling loops.
    fn for_tile_chunks<S>(
        &mut self,
        mode: ChunkMode<'_>,
        w: u32,
        mut on_row_start: impl FnMut(&mut Self, &Arc<UOp>) -> S,
        mut on_chunk: impl FnMut(&mut Self, &TileChunk, &mut S),
        mut on_row_end: impl FnMut(&mut Self, &Arc<UOp>, S),
    ) {
        match mode {
            ChunkMode::Linear(regs) => {
                let zero = c32(0);
                let mut st = on_row_start(self, &zero);
                if regs < ROLL_THRESHOLD {
                    for j in (0..regs).step_by(w as usize) {
                        let c = TileChunk { reg_off: c32(i64::from(j)), static_j: Some(j), coord: None };
                        on_chunk(self, &c, &mut st);
                    }
                } else {
                    let i = self.open_range(c32(i64::from(regs / w)));
                    let c = TileChunk { reg_off: scale_off(&i, w), static_j: None, coord: None };
                    on_chunk(self, &c, &mut st);
                    self.close_range(i);
                }
                on_row_end(self, &zero, st);
            }
            ChunkMode::RowMajor(l) => {
                let ([fm, fn_], [rm, rn]) = (l.frag_shape(), l.reps);
                if fm == 1 {
                    let cols = rn * fn_;
                    let rr = (rm > 1).then(|| self.open_range(c32(i64::from(rm))));
                    let row = rr.clone().unwrap_or_else(|| c32(0));
                    let mut st = on_row_start(self, &row);
                    let cc = self.open_range(c32(i64::from(cols / w)));
                    let col = scale_off(&cc, w);
                    let reg_off = if rm > 1 { add(&mul(&row, &c32(i64::from(cols))), &col) } else { col.clone() };
                    on_chunk(self, &TileChunk { reg_off, static_j: None, coord: Some((row.clone(), col)) }, &mut st);
                    self.close_range(cc);
                    on_row_end(self, &row, st);
                    if let Some(rr) = rr {
                        self.close_range(rr);
                    }
                    return;
                }
                let tile_elems = i64::from(fm * fn_);
                for rr in 0..rm {
                    let r = self.open_range(c32(i64::from(fm)));
                    let (row, row_off) = (add(&c32(i64::from(rr * fm)), &r), self.hoist(mul(&r, &c32(i64::from(fn_)))));
                    let mut st = on_row_start(self, &row);
                    for rc in 0..rn {
                        let (rep_base, col_base) =
                            (c32(i64::from(rr * rn + rc) * tile_elems), c32(i64::from(rc * fn_)));
                        let cc = (w < fn_).then(|| self.open_range(c32(i64::from(fn_ / w))));
                        let (reg_off, col) = match &cc {
                            None => (add(&rep_base, &row_off), col_base),
                            Some(cc) => {
                                let co = scale_off(cc, w);
                                (add(&rep_base, &add(&row_off, &co)), add(&col_base, &co))
                            }
                        };
                        let c = TileChunk { reg_off, static_j: None, coord: Some((row.clone(), col)) };
                        on_chunk(self, &c, &mut st);
                        if let Some(cc) = cc {
                            self.close_range(cc);
                        }
                    }
                    on_row_end(self, &row, st);
                    self.close_range(r);
                }
            }
        }
    }

    fn max_access_width(&self, dtype: ScalarDType, cap: u32, ok: impl Fn(u32) -> bool) -> u32 {
        let mut w = (self.access_bytes() / dtype.bytes() as u32).max(1).min(cap);
        while w > 1 && !ok(w) {
            w /= 2;
        }
        w
    }

    fn full_op(&mut self, v: ValId) -> OperandAccess {
        OperandAccess::Full(v, self.reg_buf(v), self.value(v).dtype == ScalarDType::Bool)
    }

    /// Resolve `N` operands as linear (`Full` or `ScalarSplat`) without emitting
    /// any UOps unless all `N` operands match, then emit a `w`-wide linear loop.
    fn emit_linear<const N: usize>(
        &mut self,
        dst: ValId,
        srcs: [ValId; N],
        regs: u32,
        w: u32,
        mut f: impl FnMut(&mut Self, [Arc<UOp>; N]) -> Arc<UOp>,
    ) -> bool {
        let (ds, rolled) = (self.value(dst).shape, regs >= ROLL_THRESHOLD);
        let mut bcasts = [false; N];
        for (i, &v) in srcs.iter().enumerate() {
            let vs = self.value(v).shape;
            bcasts[i] = if vs == ds && self.layout(v) == self.layout(dst) {
                false
            } else if vs.elems() == 1 {
                true
            } else {
                return false;
            };
        }
        let ops: [OperandAccess; N] = std::array::from_fn(|i| {
            if bcasts[i] {
                let s = if rolled {
                    let b = self.reg_buf(srcs[i]);
                    self.mem_load(&b, &c32(0), 1, None)
                } else {
                    self.reg_load(srcs[i], 0)
                };
                let vec = self.splat_vec(s, w);
                OperandAccess::ScalarSplat(if rolled && w > 1 { self.push(vec) } else { vec })
            } else {
                self.full_op(srcs[i])
            }
        });
        let dbuf = self.reg_buf(dst);
        self.for_tile_chunks(
            ChunkMode::Linear(regs),
            w,
            |_, _| {},
            |this, c, _| {
                let args = std::array::from_fn(|i| this.load_chunk(&ops[i], c, w));
                let out = f(this, args);
                this.store_chunk(dst, &dbuf, c, w, out);
            },
            |_, _, _| {},
        );
        if !(self.value(dst).dtype == ScalarDType::Bool && !rolled) {
            self.slots.retain(|&(id, _), _| id != dbuf.id);
        }
        true
    }

    /// Load a `w`-wide chunk from `op`, stacking `w` scalar lanes for `Bool` predicates.
    fn load_chunk(&mut self, op: &OperandAccess, c: &TileChunk, w: u32) -> Arc<UOp> {
        match op {
            OperandAccess::ScalarSplat(v) => v.clone(),
            OperandAccess::Full(val, buf, true) if w > 1 => UOp::stack(
                (0..w)
                    .map(|e| match c.static_j {
                        Some(j) => self.reg_load(*val, j + e),
                        None => self.mem_load(buf, &lane_off(&c.reg_off, e), 1, None),
                    })
                    .collect(),
            ),
            OperandAccess::Full(_, buf, _) => self.mem_load(buf, &c.reg_off, w, None),
            OperandAccess::RowVec(buf) => self.mem_load(buf, &c.coord.as_ref().expect("row coord").1, w, None),
            OperandAccess::ColVec(_) => unreachable!("ColVec hoisted in on_row_start"),
        }
    }

    /// Store a `w`-wide chunk into `dbuf`, expanding `<w x i1>` comparisons into
    /// `w` scalar byte stores so LLVM never bit-packs `i1`.
    fn store_chunk(&mut self, dst: ValId, dbuf: &Arc<UOp>, c: &TileChunk, w: u32, val: Arc<UOp>) {
        if self.value(dst).dtype == ScalarDType::Bool && w > 1 {
            if let Some(j) = c.static_j {
                self.reg_store(dst, j, (0..w as usize).map(|e| elem(&val, e, w as usize)).collect());
            } else {
                for e in 0..w {
                    self.mem_store_wide(dbuf, &lane_off(&c.reg_off, e), 1, elem(&val, e as usize, w as usize));
                }
            }
        } else {
            self.mem_store_wide(dbuf, &c.reg_off, w, val);
        }
    }

    fn cpu_apply_binary(&mut self, x: Arc<UOp>, y: Arc<UOp>, a_dt: ScalarDType, f: BinaryOp, w: u32) -> Arc<UOp> {
        match f {
            BinaryOp::Add => x.try_add(&y).expect("binary add"),
            BinaryOp::Sub => self.vec_sub(&x, &y, a_dt, w),
            BinaryOp::Mul | BinaryOp::Scale => x.try_mul(&y).expect("binary mul"),
            BinaryOp::Div if x.dtype().is_float() => self.quotient(&x, &y),
            BinaryOp::Div => x.try_cdiv(&y).expect("binary div"),
            BinaryOp::Max => x.try_max(&y).expect("binary max"),
            BinaryOp::Min => self.vec_min(&x, &y, a_dt, w),
            BinaryOp::Lt => x.try_cmplt(&y).expect("binary lt"),
            BinaryOp::Le => x.try_cmple(&y).expect("binary le"),
            BinaryOp::Eq => x.try_cmpeq(&y).expect("binary eq"),
            BinaryOp::Ne => x.try_cmpne(&y).expect("binary ne"),
            BinaryOp::And => x.try_and_op(&y).expect("binary and"),
            BinaryOp::Or => x.try_or_op(&y).expect("binary or"),
        }
    }

    /// Lower a register `TileOp` on single-lane CPU (`wave == 1`) using unified
    /// chunked/rolled SIMD vectorization. Returns `Ok(true)` when handled.
    pub(in crate::lower::emit) fn try_emit_cpu_let(&mut self, dst: ValId, op: &TileOp<Laid>) -> Result<bool> {
        if !self.low.device.target.is_single_lane() {
            return Ok(false);
        }
        let d_dt = self.value(dst).dtype;
        let dtype = DType::Scalar(d_dt);
        let regs = self.layout(dst).regs();
        let rolled = regs >= ROLL_THRESHOLD;
        match *op {
            TileOp::Fill(_) | TileOp::Splat(_) if rolled => {
                let v = match *op {
                    TileOp::Fill(Const::Int(i)) => UOp::const_(dtype, ConstValue::Int(i)),
                    TileOp::Fill(Const::Float(f)) => UOp::const_(dtype, ConstValue::Float(f)),
                    TileOp::Splat(id) => self.sc(id).cast(dtype),
                    _ => unreachable!(),
                };
                let w = self.cpu_vec_width(d_dt, regs);
                let vec_v = if w == 1 { v } else { self.hoist_zero(self.splat_vec(v, w)) };
                Ok(self.emit_linear(dst, [], regs, w, |_, []| vec_v.clone()))
            }
            TileOp::Coord(axis) if rolled => Ok(self.try_cpu_coord(dst, axis, dtype)),
            TileOp::Unary { src, f } if rolled || regs >= 4 => {
                // Log2 lowers to libm in streaming mode, so keep it scalar.
                let w = if matches!(f, UnaryOp::Log2) { 1 } else { self.cpu_vec_width(d_dt, regs) };
                Ok((rolled || w > 1)
                    && self.emit_linear(dst, [src], regs, w, |this, [x]| match f {
                        UnaryOp::Neg => this.vec_neg(&x, d_dt, w),
                        UnaryOp::Exp2 => this.exp2_wide(&x, w as usize),
                        UnaryOp::Log2 => x.try_log2().expect("log2"),
                        UnaryOp::Recip => UOp::try_reciprocal(&x).expect("recip"),
                        UnaryOp::Sqrt => x.try_sqrt().expect("sqrt"),
                        UnaryOp::Rsqrt => x.try_rsqrt().expect("rsqrt"),
                        UnaryOp::Abs => x.abs(),
                        UnaryOp::Not => x.not(),
                    }))
            }
            TileOp::Binary { a, b, f } if f != BinaryOp::Scale && (rolled || regs >= 4) => {
                Ok(self.try_cpu_binary(dst, a, b, f, regs))
            }
            TileOp::Cast { src, to, round } => self.try_cpu_cast(dst, src, to, round, regs),
            TileOp::Where { pred, a, b } if rolled || regs >= 4 => {
                let w = self.cpu_vec_width(d_dt, regs);
                Ok((rolled || w > 1)
                    && self.emit_linear(dst, [pred, a, b], regs, w, |_, [p, x, y]| {
                        UOp::try_where(p, x, y).expect("cpu where")
                    }))
            }
            TileOp::MulAdd { a, b, c } if rolled || regs >= 4 => {
                let w = self.cpu_vec_width(d_dt, regs);
                Ok((rolled || w > 1)
                    && self.emit_linear(dst, [a, b, c], regs, w, |_, [x, y, z]| {
                        UOp::try_mulacc(x, y, z).expect("cpu mul-add")
                    }))
            }
            TileOp::Move { src } if rolled || regs >= 4 => {
                let w = self.cpu_vec_width(d_dt, regs);
                Ok((rolled || w > 1) && self.emit_linear(dst, [src], regs, w, |_, [x]| x))
            }
            _ => Ok(false),
        }
    }

    fn try_cpu_coord(&mut self, dst: ValId, axis: Axis, dtype: DType) -> bool {
        let l = self.layout(dst).clone();
        if !is_row_major_single_warp(&l) {
            return false;
        }
        let w = self.cpu_vec_width(self.value(dst).dtype, row_span(&l));
        let ramp = (axis == Axis::Col && w > 1).then(|| {
            let elems: SmallVec<[Arc<UOp>; 4]> =
                (0..w).map(|k| UOp::const_(dtype.clone(), ConstValue::Int(i64::from(k)))).collect();
            self.hoist_zero(UOp::stack(elems))
        });
        let dbuf = self.reg_buf(dst);
        self.for_tile_chunks(
            ChunkMode::RowMajor(&l),
            w,
            |this, row| (axis == Axis::Row).then(|| this.splat_vec(row.cast(dtype.clone()), w)),
            |this, chunk, row_val| {
                let val = row_val.clone().unwrap_or_else(|| {
                    let col = &chunk.coord.as_ref().expect("coord").1;
                    let base = this.splat_vec(col.cast(dtype.clone()), w);
                    let col_v = ramp.as_ref().map_or(base.clone(), |r| base.try_add(r).expect("coord col"));
                    if matches!(col.op(), svod_ir::Op::Const(..)) { this.hoist_zero(col_v) } else { col_v }
                });
                this.mem_store_wide(&dbuf, &chunk.reg_off, w, val);
            },
            |_, _, _| {},
        );
        self.slots.retain(|&(id, _), _| id != dbuf.id);
        true
    }

    fn try_cpu_binary(&mut self, dst: ValId, a: ValId, b: ValId, f: BinaryOp, regs: u32) -> bool {
        let (a_dt, b_dt) = (self.value(a).dtype, self.value(b).dtype);
        let in_bool = a_dt == ScalarDType::Bool || b_dt == ScalarDType::Bool;
        let rolled = regs >= ROLL_THRESHOLD;
        let w_lin = if in_bool { 1 } else { self.cpu_vec_width(a_dt, regs) };
        if (rolled || (w_lin > 1 && f != BinaryOp::Div))
            && self.emit_linear(dst, [a, b], regs, w_lin, |this, [x, y]| this.cpu_apply_binary(x, y, a_dt, f, w_lin))
        {
            return true;
        }
        let l_dst = self.layout(dst).clone();
        if !(rolled && is_row_major_single_warp(&l_dst)) {
            return false;
        }
        let w = if in_bool { 1 } else { self.cpu_vec_width(a_dt, row_span(&l_dst)) };
        let (ja, jb) = (self.operand_regs(dst, a), self.operand_regs(dst, b));
        let is_id = |j: &[u32]| j.iter().enumerate().all(|(i, &x)| i as u32 == x);
        let (a_id, b_id, sa, sb) = (is_id(&ja), is_id(&jb), self.value(a).shape, self.value(b).shape);
        let (op_a, op_b) = if a_id && sb.rows == 1 && matches_bcast(&l_dst, &jb, true) {
            (self.full_op(a), OperandAccess::RowVec(self.reg_buf(b)))
        } else if b_id && sa.rows == 1 && matches_bcast(&l_dst, &ja, true) {
            (OperandAccess::RowVec(self.reg_buf(a)), self.full_op(b))
        } else if a_id && sb.cols == 1 && matches_bcast(&l_dst, &jb, false) {
            (self.full_op(a), OperandAccess::ColVec(self.reg_buf(b)))
        } else {
            return false;
        };
        let dbuf = self.reg_buf(dst);
        self.for_tile_chunks(
            ChunkMode::RowMajor(&l_dst),
            w,
            |this, row| {
                let OperandAccess::ColVec(ref buf) = op_b else { return (f, None) };
                let y_s = this.mem_load(buf, row, 1, None);
                let y = this.splat_vec(y_s, w);
                let y = if w > 1 { this.push(y) } else { y };
                // Materialize `-y` at row scope so sibling `rc` loops share one dominating SSA value.
                if f == BinaryOp::Sub && w > 1 {
                    let ny = this.vec_neg(&y, a_dt, w);
                    (BinaryOp::Add, Some(this.push(ny)))
                } else {
                    if f == BinaryOp::Min && a_dt.is_float() {
                        let ny = this.vec_neg(&y, a_dt, w);
                        this.push(ny);
                    }
                    (f, Some(y))
                }
            },
            |this, chunk, (f_eff, col_b)| {
                let x = this.load_chunk(&op_a, chunk, w);
                let y = col_b.clone().unwrap_or_else(|| this.load_chunk(&op_b, chunk, w));
                let z = this.cpu_apply_binary(x, y, a_dt, *f_eff, w);
                this.store_chunk(dst, &dbuf, chunk, w, z);
            },
            |_, _, _| {},
        );
        self.slots.retain(|&(id, _), _| id != dbuf.id);
        true
    }

    fn try_cpu_cast(&mut self, dst: ValId, src: ValId, to: ScalarDType, round: Round, regs: u32) -> Result<bool> {
        let from = self.value(src).dtype;
        if from == to {
            let (r_src, r_dst) = (self.root(src), self.root(dst));
            if !self.phis.contains(&r_src) && !self.phis.contains(&r_dst) {
                let buf = self.reg_buf(src);
                self.regs.insert(r_dst, buf);
                return Ok(true);
            }
            let w = self.cpu_vec_width(to, regs);
            return Ok((regs >= ROLL_THRESHOLD || w > 1) && self.emit_linear(dst, [src], regs, w, |_, [x]| x));
        }
        if round == Round::Zero && (from != ScalarDType::Float32 || to != ScalarDType::BFloat16) {
            return UnsupportedSnafu { what: format!("truncating cast {from:?} -> {to:?}") }.fail();
        }
        if from == ScalarDType::Bool || to == ScalarDType::Bool {
            return Ok(false);
        }
        let w =
            if regs >= 4 { self.cpu_vec_width(if from.bytes() >= to.bytes() { from } else { to }, regs) } else { 1 };
        if regs < ROLL_THRESHOLD && w <= 1 && round == Round::Nearest {
            return Ok(false);
        }
        Ok(self.emit_linear(dst, [src], regs, w, |this, [x]| {
            if round == Round::Zero {
                let shift16 = this.splat_const(ScalarDType::UInt32, ConstValue::UInt(16), w);
                x.bitcast(DType::UInt32).try_shr_op(&shift16).expect("shr").cast(DType::UInt16).bitcast(DType::BFloat16)
            } else {
                x.cast(DType::Scalar(to))
            }
        }))
    }

    // ---- Reductions ---------------------------------------------------------

    fn tree_reduce(&mut self, mut vals: Vec<Arc<UOp>>, dt: ScalarDType, f: BinaryOp, w: u32) -> Arc<UOp> {
        while vals.len() > 1 {
            vals = vals
                .chunks(2)
                .map(|c| {
                    c.get(1).map_or_else(|| c[0].clone(), |b| self.cpu_apply_binary(c[0].clone(), b.clone(), dt, f, w))
                })
                .collect();
        }
        vals.pop().expect("non-empty reduction")
    }

    fn hreduce(&mut self, v: Arc<UOp>, dt: ScalarDType, f: BinaryOp, w: u32) -> Arc<UOp> {
        if w == 1 { v } else { self.tree_reduce((0..w as usize).map(|k| elem(&v, k, w as usize)).collect(), dt, f, 1) }
    }

    /// SIMD row/column reduction for single-lane CPU targets (`wave == 1`).
    pub(in crate::lower::emit) fn try_emit_cpu_reduce(
        &mut self,
        dst: ValId,
        src: ValId,
        axis: Axis,
        f: ReduceOp,
        ls: &TileLayout,
        ld: &TileLayout,
    ) -> bool {
        let (from, to) = (self.value(src).dtype, self.value(dst).dtype);
        if !(self.low.device.target.is_single_lane()
            && from == to
            && matches!(from, ScalarDType::Float32 | ScalarDType::Int32))
        {
            return false;
        }
        let (bin, init) = match f {
            ReduceOp::Sum => (BinaryOp::Add, 0.0),
            ReduceOp::Max => (BinaryOp::Max, f64::NEG_INFINITY),
            ReduceOp::Min => (BinaryOp::Min, f64::INFINITY),
        };
        if axis == Axis::Row
            && from == ScalarDType::Float32
            && ls.regs() >= ROLL_THRESHOLD
            && is_row_major_single_warp(ls)
            && ld.regs() == ls.reps[0] * ls.frag_shape()[0]
            && (0..ld.regs()).all(|r| ld.coord(0, 0, r) == (r, 0))
        {
            let w = self.cpu_vec_width(ScalarDType::Float32, row_span(ls));
            let (sbuf, dbuf, acc_buf) =
                (self.reg_buf(src), self.reg_buf(dst), self.alloc_vec_acc(ScalarDType::Float32, w));
            let init_vec = self.splat_const(ScalarDType::Float32, ConstValue::Float(init), w);
            self.for_tile_chunks(
                ChunkMode::RowMajor(ls),
                w,
                |this, _| this.mem_store_wide(&acc_buf, &c32(0), w, init_vec.clone()),
                |this, chunk, _| {
                    let (x, cur) =
                        (this.mem_load(&sbuf, &chunk.reg_off, w, None), this.mem_load(&acc_buf, &c32(0), w, None));
                    let next = this.cpu_apply_binary(cur, x, ScalarDType::Float32, bin, w);
                    this.mem_store_wide(&acc_buf, &c32(0), w, next);
                },
                |this, row, _| {
                    let acc = this.mem_load(&acc_buf, &c32(0), w, None);
                    let reduced = this.hreduce(acc, ScalarDType::Float32, bin, w);
                    this.mem_store_wide(&dbuf, row, 1, reduced);
                },
            );
            self.slots.retain(|&(id, _), _| id != dbuf.id);
            return true;
        }

        let key = |l: &TileLayout, j| if axis == Axis::Row { l.coord(0, 0, j).0 } else { l.coord(0, 0, j).1 };
        for jd in 0..ld.regs() {
            let want = key(ld, jd);
            let m: Vec<u32> = (0..ls.regs()).filter(|&j| key(ls, j) == want).collect();
            let w = if m.len() >= 4 && m.windows(2).all(|p| p[1] == p[0] + 1) {
                self.cpu_vec_width(from, m.len() as u32)
            } else {
                1
            };
            let scalar = if w > 1 {
                let sbuf = self.reg_buf(src);
                let vecs = (0..m.len() as u32 / w)
                    .map(|c| self.mem_load(&sbuf, &c32(i64::from(m[0] + c * w)), w, None))
                    .collect();
                let v = self.tree_reduce(vecs, from, bin, w);
                self.hreduce(v, from, bin, w)
            } else {
                m[1..].iter().fold(self.reg_load(src, m[0]), |acc, &j| {
                    let x = self.reg_load(src, j);
                    self.cpu_apply_binary(acc, x, from, bin, 1)
                })
            };
            self.reg_store(dst, jd, vec![scalar]);
        }
        true
    }

    // ---- Memory transfers & register permutations ---------------------------

    /// Compact rolled row loop for global → L1d (`Smem`) chunk fills on single-lane targets.
    pub(in crate::lower::emit) fn try_cpu_fill_chunks(
        &mut self,
        d: &View,
        s: &View,
        cols: i64,
        bounds: [Option<ScalarId>; 2],
        threads: i64,
    ) -> bool {
        if !(self.low.device.target.is_single_lane() && threads == 1 && self.halves(d).is_none()) {
            return false;
        }
        let wide = i64::from(self.max_access_width(d.dtype, u32::MAX, |w| {
            cols % i64::from(w) == 0 && bounds[1].is_none_or(|b| multiple_of(self.prog, b, i64::from(w)))
        }));
        let row = self.open_range(c32(d.shape.rows as i64));
        let src_row = bounds[0].map_or_else(
            || row.clone(),
            |b| {
                let bound = self.sc(b);
                let last =
                    bound.try_sub(&bound.const_like(1)).expect("bound").try_max(&bound.const_like(0)).expect("floor");
                self.hoist(
                    UOp::try_where(row.try_cmplt(&last).expect("cmp"), self.widened(row.clone()), last).expect("clamp"),
                )
            },
        );
        let n_chunks = cols / wide;
        let cc_loop = (n_chunks > 8).then(|| self.open_range(c32(n_chunks)));
        for cc in 0..if cc_loop.is_some() { 1 } else { n_chunks } {
            let col = cc_loop.as_ref().map_or_else(|| c32(cc * wide), |r| mul(r, &c32(wide)));
            let (src_off, _) = self.address(s, &Coord::plain(src_row.clone(), col.clone()));
            let gate = self.inside(s, &Coord::plain(row.clone(), col.clone()));
            let (dst_off, _) = self.address(d, &Coord::plain(row.clone(), col));
            let v = self.mem_load(&s.buf, &src_off, wide as u32, gate.as_ref());
            self.mem_store_wide(&d.buf, &dst_off, wide as u32, v);
        }
        if let Some(cc) = cc_loop {
            self.close_range(cc);
        }
        self.close_range(row);
        true
    }

    fn try_cpu_transfer_regs(&mut self, is_load: bool, view: &View, reg_val: ValId, l: &TileLayout) -> bool {
        let [fm, fn_] = l.frag_shape();
        if !(self.low.device.target.is_single_lane()
            && view.dtype != ScalarDType::Bool
            && l.regs() >= ROLL_THRESHOLD
            && self.along(view) == (Axis::Col, true)
            && self.halves(view).is_none()
            && matches!(view.place, Some(Place::Global { period: None, .. } | Place::Smem { .. }))
            && l.frag == frag::row_major_regs(fm, fn_))
        {
            return false;
        }
        let span = row_span(l);
        let col_bound = match &view.place {
            Some(Place::Global { bounds: [_, Some(b)], .. }) => Some(*b),
            _ => None,
        };
        let w = self.max_access_width(view.dtype, span, |w| {
            span.is_multiple_of(w) && col_bound.is_none_or(|b| multiple_of(self.prog, b, i64::from(w)))
        });
        let reg_buf = self.reg_buf(reg_val);
        let gathered = matches!(view.place, Some(Place::Global { rows: Some(_), .. }));
        self.for_tile_chunks(
            ChunkMode::RowMajor(l),
            w,
            |_, _| {},
            |this, chunk, _| {
                let (row, col) = chunk.coord.as_ref().expect("coord");
                let (off, gate) = this.address(view, &Coord::plain(row.clone(), col.clone()));
                if is_load {
                    let v = if gathered && let Some(g) = gate.as_ref() {
                        let safe =
                            this.hoist(UOp::try_where(g.clone(), off.clone(), off.const_like(0)).expect("safe off"));
                        let loaded = this.mem_load(&view.buf, &safe, w, None);
                        this.zeroed(g, loaded)
                    } else {
                        this.mem_load(&view.buf, &off, w, gate.as_ref())
                    };
                    this.mem_store_wide(&reg_buf, &chunk.reg_off, w, v);
                } else {
                    let val = this.mem_load(&reg_buf, &chunk.reg_off, w, None);
                    let if_ = gate.map(|g| {
                        let tag = this.next_tag();
                        this.push(UOp::if_(g, smallvec![]).rtag(Some(smallvec![tag as usize])))
                    });
                    this.mem_store_wide(&view.buf, &off, w, val);
                    if let Some(if_) = if_ {
                        this.push(UOp::endif(if_));
                    }
                }
            },
            |_, _, _| {},
        );
        if is_load {
            self.slots.retain(|&(id, _), _| id != reg_buf.id);
        }
        true
    }

    pub(in crate::lower::emit) fn try_cpu_load_regs(
        &mut self,
        dst: ValId,
        s: &View,
        l: &TileLayout,
        l2_only: bool,
    ) -> bool {
        !l2_only && self.try_cpu_transfer_regs(true, s, dst, l)
    }

    pub(in crate::lower::emit) fn try_cpu_store_regs(&mut self, d: &View, src: ValId, l: &TileLayout) -> bool {
        self.try_cpu_transfer_regs(false, d, src, l)
    }

    pub(in crate::lower::emit) fn try_cpu_moved_permute(
        &mut self,
        dst: ValId,
        src: ValId,
        moves: &[(Vec<Pick>, u64)],
    ) -> bool {
        if !self.low.device.target.is_single_lane()
            || !moves.iter().all(|(p, first)| *first == 0 && p.len() == 1 && p[0].mask == 0)
        {
            return false;
        }
        let perm: Vec<u32> = moves.iter().map(|(p, _)| p[0].reg).collect();
        self.cpu_reg_permute(dst, src, &perm);
        true
    }

    /// Run-batched vector register permutation for single-lane targets.
    pub(in crate::lower::emit) fn cpu_reg_permute(&mut self, dst: ValId, src: ValId, perm: &[u32]) {
        let max_w = self.cpu_vec_width(self.value(dst).dtype, 64) as usize;
        let mut jd = 0usize;
        while jd < perm.len() {
            let js = perm[jd];
            let mut w = 1usize << max_w.min(perm.len() - jd).ilog2();
            while w > 1 && !(1..w).all(|k| perm[jd + k] == js + k as u32) {
                w /= 2;
            }
            if w > 1 {
                let v = self.reg_load_vec(src, js, w as u32);
                self.reg_store_vec(dst, jd as u32, w as u32, v);
            } else {
                let v = self.reg_load(src, js);
                self.reg_store(dst, jd as u32, vec![v]);
            }
            jd += w;
        }
    }
}
