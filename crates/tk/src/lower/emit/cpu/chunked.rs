//! Unified chunked / rolled SIMD tile emitter and memory-transfer engine for
//! single-lane CPU targets (`wave == 1`).
//!
//! Replaces separate small-tile (`regs < 32`), rolled (`regs >= 32`), and
//! load/store copy emitters with two layout-driven iteration primitives:
//! - [`Emit::for_linear_chunks`]: contiguous `0..regs` chunks (unrolled for
//!   `regs < 32`, rolled loop for `regs >= 32`).
//! - [`Emit::for_row_major_rows`]: row-grouped 2D `row_major_regs(fm, fn_)`
//!   iteration (`fm == 1` flat and `[rm, rn, fm, fn_]` tiled) with a per-row
//!   setup hook that guarantees SSA dominance across sibling column tiles.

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

/// Direction for [`Emit::try_cpu_transfer_regs`].
#[derive(Clone, Copy, PartialEq, Eq)]
enum TransferDir {
    Load,
    Store,
}

/// Resolved linear operand: either contiguous tile buffer or hoisted scalar splat.
enum LinearOperand {
    Full(Arc<UOp>),
    Splat(Arc<UOp>),
}

/// Coordinates of one `w`-wide chunk visited by [`Emit::for_row_major_rows`].
struct RowChunk {
    /// Linear offset inside the register tile buffer.
    reg_off: Arc<UOp>,
    /// Logical column index in `[0, rn * fn_)`.
    col: Arc<UOp>,
}

/// Verify that `v` is either same-shape & same-layout as `dst`, or a `[1, 1]`
/// scalar broadcast. Returns `Some(is_bcast)` when linear lowering applies.
fn linear_operand_mode(emit: &Emit<'_>, dst: ValId, v: ValId) -> Option<bool> {
    let ds = emit.value(dst).shape;
    let vs = emit.value(v).shape;
    if vs == ds {
        (emit.layout(v) == emit.layout(dst)).then_some(false)
    } else if vs.elems() == 1 {
        Some(true)
    } else {
        None
    }
}

/// Check that `l` is a single-warp `row_major_regs(fm, fn_)` tile layout.
fn is_row_major_single_warp(l: &TileLayout) -> bool {
    let [fm, fn_] = l.frag_shape();
    l.frag == frag::row_major_regs(fm, fn_) && l.warps.out_size(Row) == 1 && l.warps.out_size(Col) == 1
}

/// Build an identity `<0, 1, ..., w-1>` ramp vector of `dtype`.
fn build_ramp(emit: &mut Emit<'_>, dtype: &DType, w: u32) -> Option<Arc<UOp>> {
    (w > 1).then(|| {
        let elems: SmallVec<[Arc<UOp>; 4]> =
            (0..w).map(|k| UOp::const_(dtype.clone(), ConstValue::Int(i64::from(k)))).collect();
        emit.hoist_zero(UOp::stack(elems))
    })
}

impl Emit<'_> {
    // ---- Unified iteration primitives ---------------------------------------

    /// Visit `0..regs` in `w`-wide chunks: unrolled when `regs < ROLL_THRESHOLD`,
    /// rolled `Op::Range` when `regs >= ROLL_THRESHOLD`.
    fn for_linear_chunks(&mut self, regs: u32, w: u32, mut body: impl FnMut(&mut Self, &Arc<UOp>, Option<u32>)) {
        if regs < ROLL_THRESHOLD {
            for j in (0..regs).step_by(w as usize) {
                let off = c32(i64::from(j));
                body(self, &off, Some(j));
            }
        } else {
            let i = self.open_range(c32(i64::from(regs / w)));
            let off = if w == 1 { i.clone() } else { mul(&i, &c32(i64::from(w))) };
            body(self, &off, None);
            self.close_range(i);
        }
    }

    /// Visit every row of a single-warp `row_major_regs(fm, fn_)` tile in
    /// `w`-wide contiguous column chunks, running `on_row_start(this, &row)`
    /// once per row before opening any sibling `rc`/`cc` loops (guaranteeing
    /// SSA dominance of row-hoisted values) and `on_row_end(this, &row, state)`
    /// after all columns of that row finish.
    fn for_row_major_rows<S>(
        &mut self,
        l: &TileLayout,
        w: u32,
        mut on_row_start: impl FnMut(&mut Self, &Arc<UOp>) -> S,
        mut on_chunk: impl FnMut(&mut Self, &Arc<UOp>, &RowChunk, &mut S),
        mut on_row_end: impl FnMut(&mut Self, &Arc<UOp>, S),
    ) {
        let [fm, fn_] = l.frag_shape();
        let [rm, rn] = l.reps;
        if fm == 1 {
            let cols = rn * fn_;
            let rr_range = (rm > 1).then(|| self.open_range(c32(i64::from(rm))));
            let row = rr_range.clone().unwrap_or_else(|| c32(0));
            let mut state = on_row_start(self, &row);
            let cc = self.open_range(c32(i64::from(cols / w)));
            let col = if w == 1 { cc.clone() } else { mul(&cc, &c32(i64::from(w))) };
            let reg_off = if rm > 1 { add(&mul(&row, &c32(i64::from(cols))), &col) } else { col.clone() };
            on_chunk(self, &row, &RowChunk { reg_off, col }, &mut state);
            self.close_range(cc);
            on_row_end(self, &row, state);
            if let Some(rr_range) = rr_range {
                self.close_range(rr_range);
            }
            return;
        }
        let tile_elems = i64::from(fm * fn_);
        for rr in 0..rm {
            let r = self.open_range(c32(i64::from(fm)));
            let row = add(&c32(i64::from(rr * fm)), &r);
            let row_off = self.hoist(mul(&r, &c32(i64::from(fn_))));
            let mut state = on_row_start(self, &row);
            for rc in 0..rn {
                let rep_base = i64::from(rr * rn + rc) * tile_elems;
                let col_base = i64::from(rc * fn_);
                if w == fn_ {
                    let chunk = RowChunk { reg_off: add(&c32(rep_base), &row_off), col: c32(col_base) };
                    on_chunk(self, &row, &chunk, &mut state);
                } else {
                    let cc = self.open_range(c32(i64::from(fn_ / w)));
                    let c_off = if w == 1 { cc.clone() } else { mul(&cc, &c32(i64::from(w))) };
                    let chunk = RowChunk {
                        reg_off: add(&c32(rep_base), &add(&row_off, &c_off)),
                        col: add(&c32(col_base), &c_off),
                    };
                    on_chunk(self, &row, &chunk, &mut state);
                    self.close_range(cc);
                }
            }
            on_row_end(self, &row, state);
            self.close_range(r);
        }
    }

    // ---- Shared operand load / bool-safe store helpers ----------------------

    fn resolve_linear_operand(&mut self, v: ValId, is_bcast: bool, w: u32, rolled: bool) -> LinearOperand {
        if is_bcast {
            let s = if rolled {
                let buf = self.reg_buf(v);
                self.mem_load(&buf, &c32(0), 1, None)
            } else {
                self.reg_load(v, 0)
            };
            let vec = self.splat_vec(s, w);
            LinearOperand::Splat(if rolled && w > 1 { self.push(vec) } else { vec })
        } else {
            LinearOperand::Full(self.reg_buf(v))
        }
    }

    fn load_linear_operand(&mut self, op: &LinearOperand, off: &Arc<UOp>, w: u32) -> Arc<UOp> {
        match op {
            LinearOperand::Splat(v) => v.clone(),
            LinearOperand::Full(buf) => self.mem_load(buf, off, w, None),
        }
    }

    fn load_bool_pred(
        &mut self,
        op: &LinearOperand,
        off: &Arc<UOp>,
        static_j: Option<u32>,
        pred: ValId,
        w: u32,
    ) -> Arc<UOp> {
        match op {
            LinearOperand::Splat(v) => v.clone(),
            LinearOperand::Full(buf) if w == 1 => self.mem_load(buf, off, 1, None),
            LinearOperand::Full(buf) => {
                let lanes: SmallVec<[Arc<UOp>; 4]> = (0..w)
                    .map(|e| match static_j {
                        Some(j) => self.reg_load(pred, j + e),
                        None => {
                            let lane_off = if e == 0 { off.clone() } else { add(off, &c32(i64::from(e))) };
                            self.mem_load(buf, &lane_off, 1, None)
                        }
                    })
                    .collect();
                UOp::stack(lanes)
            }
        }
    }

    /// Store a `w`-wide vector into `dbuf` at `off`, expanding `<w x i1>`
    /// comparisons into `w` scalar byte stores so LLVM never bit-packs `i1`.
    fn store_tile_chunk(
        &mut self,
        dst: ValId,
        dbuf: &Arc<UOp>,
        off: &Arc<UOp>,
        static_j: Option<u32>,
        w: u32,
        val: Arc<UOp>,
    ) {
        if self.value(dst).dtype == ScalarDType::Bool && w > 1 {
            if let Some(j) = static_j {
                let vals = (0..w as usize).map(|e| elem(&val, e, w as usize)).collect();
                self.reg_store(dst, j, vals);
            } else {
                for e in 0..w {
                    let lane_off = if e == 0 { off.clone() } else { add(off, &c32(i64::from(e))) };
                    self.mem_store_wide(dbuf, &lane_off, 1, elem(&val, e as usize, w as usize));
                }
            }
        } else {
            self.mem_store_wide(dbuf, off, w, val);
        }
    }

    fn cpu_apply_binary(&mut self, x: Arc<UOp>, y: Arc<UOp>, a_dtype: ScalarDType, f: BinaryOp, w: u32) -> Arc<UOp> {
        match f {
            BinaryOp::Add => x.try_add(&y).expect("binary add"),
            BinaryOp::Sub => self.vec_sub(&x, &y, a_dtype, w),
            BinaryOp::Mul | BinaryOp::Scale => x.try_mul(&y).expect("binary mul"),
            BinaryOp::Div if x.dtype().is_float() => self.quotient(&x, &y),
            BinaryOp::Div => x.try_cdiv(&y).expect("binary div"),
            BinaryOp::Max => x.try_max(&y).expect("binary max"),
            BinaryOp::Min => self.vec_min(&x, &y, a_dtype, w),
            BinaryOp::Lt => x.try_cmplt(&y).expect("binary lt"),
            BinaryOp::Le => x.try_cmple(&y).expect("binary le"),
            BinaryOp::Eq => x.try_cmpeq(&y).expect("binary eq"),
            BinaryOp::Ne => x.try_cmpne(&y).expect("binary ne"),
            BinaryOp::And => x.try_and_op(&y).expect("binary and"),
            BinaryOp::Or => x.try_or_op(&y).expect("binary or"),
        }
    }

    fn cpu_apply_cast(
        &mut self,
        x: Arc<UOp>,
        from: ScalarDType,
        to: ScalarDType,
        round: Round,
        w: u32,
    ) -> Result<Arc<UOp>> {
        if round == Round::Zero {
            if from == ScalarDType::Float32 && to == ScalarDType::BFloat16 {
                let shift16 = self.splat_const(ScalarDType::UInt32, ConstValue::UInt(16), w);
                return Ok(x
                    .bitcast(DType::UInt32)
                    .try_shr_op(&shift16)
                    .expect("shr")
                    .cast(DType::UInt16)
                    .bitcast(DType::BFloat16));
            }
            return UnsupportedSnafu { what: format!("truncating cast {from:?} -> {to:?}") }.fail();
        }
        // `CpuTargetHooks::render_uop` lowers all CPU `BFloat16` `Round::Nearest`
        // casts via NaN-preserving integer IEEE RNE / bit-shift.
        Ok(x.cast(DType::Scalar(to)))
    }

    fn cpu_reduce_combine(&mut self, x: Arc<UOp>, y: Arc<UOp>, dtype: ScalarDType, f: ReduceOp, w: u32) -> Arc<UOp> {
        match f {
            ReduceOp::Sum => x.try_add(&y).expect("reduce sum"),
            ReduceOp::Max => x.try_max(&y).expect("reduce max"),
            ReduceOp::Min => self.vec_min(&x, &y, dtype, w),
        }
    }

    // ---- Main `TileOp` entry point ------------------------------------------

    /// Lower a register `TileOp` on single-lane CPU (`wave == 1`) using unified
    /// chunked/rolled SIMD vectorization. Returns `Ok(true)` when handled.
    pub(in crate::lower::emit) fn try_emit_cpu_let(&mut self, dst: ValId, op: &TileOp<Laid>) -> Result<bool> {
        if !self.low.device.target.is_single_lane() {
            return Ok(false);
        }
        let dtype = DType::Scalar(self.value(dst).dtype);
        let regs = self.layout(dst).regs();
        let rolled = regs >= ROLL_THRESHOLD;
        match *op {
            TileOp::Fill(c) if rolled => {
                let v = match c {
                    Const::Int(i) => UOp::const_(dtype, ConstValue::Int(i)),
                    Const::Float(f) => UOp::const_(dtype, ConstValue::Float(f)),
                };
                self.cpu_emit_splat_fill(dst, v, regs);
                Ok(true)
            }
            TileOp::Splat(id) if rolled => {
                let v = self.sc(id).cast(dtype);
                self.cpu_emit_splat_fill(dst, v, regs);
                Ok(true)
            }
            TileOp::Coord(axis) if rolled => Ok(self.try_cpu_coord(dst, axis, dtype)),
            TileOp::Unary { src, f } if rolled || regs >= 4 => Ok(self.try_cpu_unary(dst, src, f, regs)),
            TileOp::Binary { a, b, f } if f != BinaryOp::Scale && (rolled || regs >= 4) => {
                Ok(self.try_cpu_binary(dst, a, b, f, regs))
            }
            TileOp::Cast { src, to, round } => self.try_cpu_cast(dst, src, to, round, regs),
            TileOp::Where { pred, a, b } if rolled || regs >= 4 => Ok(self.try_cpu_where(dst, pred, a, b, regs)),
            TileOp::MulAdd { a, b, c } if rolled || regs >= 4 => Ok(self.try_cpu_mul_add(dst, a, b, c, regs)),
            TileOp::Move { src } if rolled || regs >= 4 => Ok(self.try_cpu_move(dst, src, regs)),
            _ => Ok(false),
        }
    }

    fn cpu_emit_splat_fill(&mut self, dst: ValId, v: Arc<UOp>, regs: u32) {
        let w = self.cpu_vec_width(self.value(dst).dtype, regs);
        let dbuf = self.reg_buf(dst);
        let vec_v = if w == 1 { v } else { self.hoist_zero(self.splat_vec(v, w)) };
        self.for_linear_chunks(regs, w, |this, off, _| this.mem_store_wide(&dbuf, off, w, vec_v.clone()));
        self.slots.retain(|&(id, _), _| id != dbuf.id);
    }

    fn try_cpu_coord(&mut self, dst: ValId, axis: Axis, dtype: DType) -> bool {
        let l = self.layout(dst).clone();
        if !is_row_major_single_warp(&l) {
            return false;
        }
        let [fm, fn_] = l.frag_shape();
        let row_span = if fm == 1 { l.reps[1] * fn_ } else { fn_ };
        let w = self.cpu_vec_width(self.value(dst).dtype, row_span);
        let ramp = if axis == Axis::Col { build_ramp(self, &dtype, w) } else { None };
        let dbuf = self.reg_buf(dst);
        self.for_row_major_rows(
            &l,
            w,
            |this, row| (axis == Axis::Row).then(|| this.splat_vec(row.cast(dtype.clone()), w)),
            |this, _, chunk, row_val| {
                let val = match row_val {
                    Some(v) => v.clone(),
                    None => {
                        let base = this.splat_vec(chunk.col.cast(dtype.clone()), w);
                        let col_v = match &ramp {
                            Some(r) => base.try_add(r).expect("coord col"),
                            None => base,
                        };
                        if matches!(chunk.col.op(), svod_ir::Op::Const(..)) { this.hoist_zero(col_v) } else { col_v }
                    }
                };
                this.mem_store_wide(&dbuf, &chunk.reg_off, w, val);
            },
            |_, _, _| {},
        );
        self.slots.retain(|&(id, _), _| id != dbuf.id);
        true
    }

    fn try_cpu_unary(&mut self, dst: ValId, src: ValId, f: UnaryOp, regs: u32) -> bool {
        let d_dtype = self.value(dst).dtype;
        // Log2 lowers to libm in streaming mode, so keep it scalar.
        let w = if matches!(f, UnaryOp::Log2) { 1 } else { self.cpu_vec_width(d_dtype, regs) };
        if regs < ROLL_THRESHOLD && w <= 1 {
            return false;
        }
        let (sbuf, dbuf) = (self.reg_buf(src), self.reg_buf(dst));
        self.for_linear_chunks(regs, w, |this, off, _| {
            let x = this.mem_load(&sbuf, off, w, None);
            let y = match f {
                UnaryOp::Neg => this.vec_neg(&x, d_dtype, w),
                UnaryOp::Exp2 => this.exp2_wide(&x, w as usize),
                UnaryOp::Log2 => x.try_log2().expect("log2"),
                UnaryOp::Recip => UOp::try_reciprocal(&x).expect("recip"),
                UnaryOp::Sqrt => x.try_sqrt().expect("sqrt"),
                UnaryOp::Rsqrt => x.try_rsqrt().expect("rsqrt"),
                UnaryOp::Abs => x.abs(),
                UnaryOp::Not => x.not(),
            };
            this.mem_store_wide(&dbuf, off, w, y);
        });
        self.slots.retain(|&(id, _), _| id != dbuf.id);
        true
    }

    fn try_cpu_binary(&mut self, dst: ValId, a: ValId, b: ValId, f: BinaryOp, regs: u32) -> bool {
        let (a_dtype, b_dtype, d_dtype) = (self.value(a).dtype, self.value(b).dtype, self.value(dst).dtype);
        let in_bool = a_dtype == ScalarDType::Bool || b_dtype == ScalarDType::Bool;
        let rolled = regs >= ROLL_THRESHOLD;

        // 1. Linear same-shape or `[1, 1]` scalar broadcast (unified small & rolled).
        if let (Some(a_bcast), Some(b_bcast)) = (linear_operand_mode(self, dst, a), linear_operand_mode(self, dst, b)) {
            let w = if in_bool { 1 } else { self.cpu_vec_width(a_dtype, regs) };
            if !rolled && (w <= 1 || f == BinaryOp::Div) {
                return false;
            }
            let op_a = self.resolve_linear_operand(a, a_bcast, w, rolled);
            let op_b = self.resolve_linear_operand(b, b_bcast, w, rolled);
            let dbuf = self.reg_buf(dst);
            self.for_linear_chunks(regs, w, |this, off, static_j| {
                let x = this.load_linear_operand(&op_a, off, w);
                let y = this.load_linear_operand(&op_b, off, w);
                let z = this.cpu_apply_binary(x, y, a_dtype, f, w);
                this.store_tile_chunk(dst, &dbuf, off, static_j, w, z);
            });
            if !(d_dtype == ScalarDType::Bool && !rolled) {
                self.slots.retain(|&(id, _), _| id != dbuf.id);
            }
            return true;
        }
        if !rolled {
            return false;
        }

        let l_dst = self.layout(dst).clone();
        if !is_row_major_single_warp(&l_dst) {
            return false;
        }
        let [fm, fn_] = l_dst.frag_shape();
        let [rm, rn] = l_dst.reps;
        let row_span = if fm == 1 { rn * fn_ } else { fn_ };
        let w = if in_bool { 1 } else { self.cpu_vec_width(a_dtype, row_span) };
        let (ja, jb) = (self.operand_regs(dst, a), self.operand_regs(dst, b));
        let a_ident = ja.iter().enumerate().all(|(i, &j)| i as u32 == j);
        let b_ident = jb.iter().enumerate().all(|(i, &j)| i as u32 == j);
        let tile_elems = (fm * fn_) as usize;

        // 2. Row-broadcast `[rows, cols] op [1, cols]` (or swapped).
        let row_side = if a_ident && self.value(b).shape.rows == 1 {
            Some((a, b, &jb, false))
        } else if b_ident && self.value(a).shape.rows == 1 {
            Some((b, a, &ja, true))
        } else {
            None
        };
        if let Some((tile_v, vec_v, jvec, swapped)) = row_side {
            let linear_vec = (0..rm as usize).all(|rr| {
                (0..rn as usize).all(|rc| {
                    let base = (rr * rn as usize + rc) * tile_elems;
                    (0..fm as usize).all(|r| {
                        (0..fn_ as usize).all(|c| jvec[base + r * fn_ as usize + c] == (rc * fn_ as usize + c) as u32)
                    })
                })
            });
            if linear_vec {
                let (tbuf, vbuf, dbuf) = (self.reg_buf(tile_v), self.reg_buf(vec_v), self.reg_buf(dst));
                self.for_row_major_rows(
                    &l_dst,
                    w,
                    |_, _| {},
                    |this, _, chunk, _| {
                        let x = this.mem_load(&tbuf, &chunk.reg_off, w, None);
                        let y = this.mem_load(&vbuf, &chunk.col, w, None);
                        let z = if swapped {
                            this.cpu_apply_binary(y, x, a_dtype, f, w)
                        } else {
                            this.cpu_apply_binary(x, y, a_dtype, f, w)
                        };
                        this.store_tile_chunk(dst, &dbuf, &chunk.reg_off, None, w, z);
                    },
                    |_, _, _| {},
                );
                self.slots.retain(|&(id, _), _| id != dbuf.id);
                return true;
            }
        }

        // 3. Column-broadcast `[rows, cols] op [rows, 1]`.
        if a_ident && self.value(b).shape.cols == 1 {
            let linear_col = (0..rm as usize).all(|rr| {
                (0..rn as usize).all(|rc| {
                    let base = (rr * rn as usize + rc) * tile_elems;
                    (0..fm as usize).all(|r| {
                        let want = (rr * fm as usize + r) as u32;
                        (0..fn_ as usize).all(|c| jb[base + r * fn_ as usize + c] == want)
                    })
                })
            });
            if linear_col {
                let (abuf, bbuf, dbuf) = (self.reg_buf(a), self.reg_buf(b), self.reg_buf(dst));
                self.for_row_major_rows(
                    &l_dst,
                    w,
                    |this, row| {
                        let y_s = this.mem_load(&bbuf, row, 1, None);
                        let y = this.splat_vec(y_s, w);
                        let y = if w > 1 { this.push(y) } else { y };
                        // Materialize `-y` at row scope so sibling `rc` loops
                        // share one dominating SSA value.
                        if f == BinaryOp::Sub && w > 1 {
                            let ny = this.vec_neg(&y, a_dtype, w);
                            (BinaryOp::Add, this.push(ny))
                        } else {
                            if f == BinaryOp::Min && a_dtype.is_float() {
                                let ny = this.vec_neg(&y, a_dtype, w);
                                this.push(ny);
                            }
                            (f, y)
                        }
                    },
                    |this, _, chunk, (f_eff, y_eff)| {
                        let x = this.mem_load(&abuf, &chunk.reg_off, w, None);
                        let z = this.cpu_apply_binary(x, y_eff.clone(), a_dtype, *f_eff, w);
                        this.store_tile_chunk(dst, &dbuf, &chunk.reg_off, None, w, z);
                    },
                    |_, _, _| {},
                );
                self.slots.retain(|&(id, _), _| id != dbuf.id);
                return true;
            }
        }
        false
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
            return Ok(self.try_cpu_move(dst, src, regs));
        }
        if round == Round::Zero && (from != ScalarDType::Float32 || to != ScalarDType::BFloat16) {
            return UnsupportedSnafu { what: format!("truncating cast {from:?} -> {to:?}") }.fail();
        }
        if from == ScalarDType::Bool || to == ScalarDType::Bool {
            return Ok(false);
        }
        let widest = if from.bytes() >= to.bytes() { from } else { to };
        let w = if regs >= 4 { self.cpu_vec_width(widest, regs) } else { 1 };
        if regs < ROLL_THRESHOLD && w <= 1 && round == Round::Nearest {
            return Ok(false);
        }
        let (sbuf, dbuf) = (self.reg_buf(src), self.reg_buf(dst));
        let mut err = None;
        self.for_linear_chunks(regs, w, |this, off, _| {
            if err.is_some() {
                return;
            }
            let x = this.mem_load(&sbuf, off, w, None);
            match this.cpu_apply_cast(x, from, to, round, w) {
                Ok(y) => this.mem_store_wide(&dbuf, off, w, y),
                Err(e) => err = Some(e),
            }
        });
        if let Some(e) = err {
            return Err(e);
        }
        self.slots.retain(|&(id, _), _| id != dbuf.id);
        Ok(true)
    }

    fn try_cpu_where(&mut self, dst: ValId, pred: ValId, a: ValId, b: ValId, regs: u32) -> bool {
        let rolled = regs >= ROLL_THRESHOLD;
        let d_dtype = self.value(dst).dtype;
        let w = if d_dtype == ScalarDType::Bool { 1 } else { self.cpu_vec_width(d_dtype, regs) };
        if !rolled && w <= 1 {
            return false;
        }
        let (Some(p_bcast), Some(a_bcast), Some(b_bcast)) = (
            linear_operand_mode(self, dst, pred),
            linear_operand_mode(self, dst, a),
            linear_operand_mode(self, dst, b),
        ) else {
            return false;
        };
        let op_p = self.resolve_linear_operand(pred, p_bcast, w, rolled);
        let op_a = self.resolve_linear_operand(a, a_bcast, w, rolled);
        let op_b = self.resolve_linear_operand(b, b_bcast, w, rolled);
        let dbuf = self.reg_buf(dst);
        self.for_linear_chunks(regs, w, |this, off, static_j| {
            let p = this.load_bool_pred(&op_p, off, static_j, pred, w);
            let x = this.load_linear_operand(&op_a, off, w);
            let y = this.load_linear_operand(&op_b, off, w);
            let z = UOp::try_where(p, x, y).expect("cpu where");
            this.mem_store_wide(&dbuf, off, w, z);
        });
        self.slots.retain(|&(id, _), _| id != dbuf.id);
        true
    }

    fn try_cpu_mul_add(&mut self, dst: ValId, a: ValId, b: ValId, c: ValId, regs: u32) -> bool {
        let rolled = regs >= ROLL_THRESHOLD;
        let d_dtype = self.value(dst).dtype;
        let w = self.cpu_vec_width(d_dtype, regs);
        if !rolled && w <= 1 {
            return false;
        }
        let (Some(a_bcast), Some(b_bcast), Some(c_bcast)) =
            (linear_operand_mode(self, dst, a), linear_operand_mode(self, dst, b), linear_operand_mode(self, dst, c))
        else {
            return false;
        };
        let op_a = self.resolve_linear_operand(a, a_bcast, w, rolled);
        let op_b = self.resolve_linear_operand(b, b_bcast, w, rolled);
        let op_c = self.resolve_linear_operand(c, c_bcast, w, rolled);
        let dbuf = self.reg_buf(dst);
        self.for_linear_chunks(regs, w, |this, off, _| {
            let x = this.load_linear_operand(&op_a, off, w);
            let y = this.load_linear_operand(&op_b, off, w);
            let z = this.load_linear_operand(&op_c, off, w);
            let out = UOp::try_mulacc(x, y, z).expect("cpu mul-add");
            this.mem_store_wide(&dbuf, off, w, out);
        });
        self.slots.retain(|&(id, _), _| id != dbuf.id);
        true
    }

    fn try_cpu_move(&mut self, dst: ValId, src: ValId, regs: u32) -> bool {
        let w = self.cpu_vec_width(self.value(dst).dtype, regs);
        if regs < ROLL_THRESHOLD && w <= 1 {
            return false;
        }
        let (sbuf, dbuf) = (self.reg_buf(src), self.reg_buf(dst));
        self.for_linear_chunks(regs, w, |this, off, _| {
            let x = this.mem_load(&sbuf, off, w, None);
            this.mem_store_wide(&dbuf, off, w, x);
        });
        self.slots.retain(|&(id, _), _| id != dbuf.id);
        true
    }

    // ---- Reductions ---------------------------------------------------------

    fn tree_reduce(&mut self, mut vals: Vec<Arc<UOp>>, dtype: ScalarDType, f: ReduceOp, w: u32) -> Arc<UOp> {
        while vals.len() > 1 {
            let mut next = Vec::with_capacity(vals.len().div_ceil(2));
            let mut it = vals.into_iter();
            while let Some(a) = it.next() {
                if let Some(b) = it.next() {
                    next.push(self.cpu_reduce_combine(a, b, dtype, f, w));
                } else {
                    next.push(a);
                }
            }
            vals = next;
        }
        vals.pop().expect("non-empty reduction")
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
        let [fm, fn_] = ls.frag_shape();
        let [rm, rn] = ls.reps;
        if axis == Axis::Row
            && from == ScalarDType::Float32
            && ls.regs() >= ROLL_THRESHOLD
            && is_row_major_single_warp(ls)
            && ld.regs() == rm * fm
            && (0..ld.regs()).all(|r| ld.coord(0, 0, r) == (r, 0))
        {
            let row_w = if fm == 1 { rn * fn_ } else { fn_ };
            let w = self.cpu_vec_width(ScalarDType::Float32, row_w);
            let (sbuf, dbuf) = (self.reg_buf(src), self.reg_buf(dst));
            let acc_buf = self.alloc_vec_acc(ScalarDType::Float32, w);
            let init_val = ConstValue::Float(match f {
                ReduceOp::Sum => 0.0,
                ReduceOp::Max => f64::NEG_INFINITY,
                ReduceOp::Min => f64::INFINITY,
            });
            let init_vec = self.splat_const(ScalarDType::Float32, init_val, w);
            self.for_row_major_rows(
                ls,
                w,
                |this, _| this.mem_store_wide(&acc_buf, &c32(0), w, init_vec.clone()),
                |this, _, chunk, _| {
                    let x = this.mem_load(&sbuf, &chunk.reg_off, w, None);
                    let cur = this.mem_load(&acc_buf, &c32(0), w, None);
                    let next = this.cpu_reduce_combine(cur, x, ScalarDType::Float32, f, w);
                    this.mem_store_wide(&acc_buf, &c32(0), w, next);
                },
                |this, row, _| {
                    let acc = this.mem_load(&acc_buf, &c32(0), w, None);
                    let lanes =
                        if w == 1 { vec![acc] } else { (0..w as usize).map(|k| elem(&acc, k, w as usize)).collect() };
                    let reduced = this.tree_reduce(lanes, ScalarDType::Float32, f, 1);
                    this.mem_store_wide(&dbuf, row, 1, reduced);
                },
            );
            self.slots.retain(|&(id, _), _| id != dbuf.id);
            return true;
        }

        let key = |l: &TileLayout, j: u32| {
            let (r, c) = l.coord(0, 0, j);
            if axis == Axis::Row { r } else { c }
        };
        for jd in 0..ld.regs() {
            let want = key(ld, jd);
            let members: Vec<u32> = (0..ls.regs()).filter(|&j| key(ls, j) == want).collect();
            debug_assert!(!members.is_empty());
            if members.len() >= 4 && members.windows(2).all(|p| p[1] == p[0] + 1) {
                let n = members.len() as u32;
                let w = self.cpu_vec_width(from, n);
                if w > 1 {
                    let sbuf = self.reg_buf(src);
                    let base = members[0];
                    let vecs: Vec<Arc<UOp>> =
                        (0..n / w).map(|c| self.mem_load(&sbuf, &c32(i64::from(base + c * w)), w, None)).collect();
                    let v = self.tree_reduce(vecs, from, f, w);
                    let lanes = (0..w as usize).map(|k| elem(&v, k, w as usize)).collect();
                    let scalar = self.tree_reduce(lanes, from, f, 1);
                    self.reg_store(dst, jd, vec![scalar]);
                    continue;
                }
            }
            let mut acc = self.reg_load(src, members[0]);
            for &j in &members[1..] {
                let x = self.reg_load(src, j);
                acc = self.cpu_reduce_combine(acc, x, from, f, 1);
            }
            self.reg_store(dst, jd, vec![acc]);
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
        let max_bytes = i64::from(self.access_bytes());
        let mut wide = (max_bytes / d.dtype.bytes() as i64).max(1);
        let col_fits = |w: i64| cols % w == 0 && bounds[1].is_none_or(|b| multiple_of(self.prog, b, w));
        while wide > 1 && !col_fits(wide) {
            wide /= 2;
        }
        let row = self.open_range(c32(d.shape.rows as i64));
        let src_row = match bounds[0] {
            Some(b) => {
                let bound = self.sc(b);
                let last =
                    bound.try_sub(&bound.const_like(1)).expect("bound").try_max(&bound.const_like(0)).expect("floor");
                let over = row.try_cmplt(&last).expect("cmp");
                self.hoist(UOp::try_where(over, self.widened(row.clone()), last).expect("clamp"))
            }
            None => row.clone(),
        };
        let n_chunks = cols / wide;
        let emit_chunk = |this: &mut Self, col: Arc<UOp>| {
            let (src_off, _) = this.address(s, &Coord::plain(src_row.clone(), col.clone()));
            let gate = this.inside(s, &Coord::plain(row.clone(), col.clone()));
            let (dst_off, _) = this.address(d, &Coord::plain(row.clone(), col));
            let v = this.mem_load(&s.buf, &src_off, wide as u32, gate.as_ref());
            this.mem_store_wide(&d.buf, &dst_off, wide as u32, v);
        };
        if n_chunks <= 8 {
            for cc in 0..n_chunks {
                emit_chunk(self, c32(cc * wide));
            }
        } else {
            let cc = self.open_range(c32(n_chunks));
            emit_chunk(self, mul(&cc, &c32(wide)));
            self.close_range(cc);
        }
        self.close_range(row);
        true
    }

    /// Unified rolled load/store between global/`Smem` views and large single-lane
    /// `row_major_regs` register tiles.
    fn try_cpu_transfer_regs(&mut self, dir: TransferDir, view: &View, reg_val: ValId, l: &TileLayout) -> bool {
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
        let ragged = |w: u32| match &view.place {
            Some(Place::Global { bounds: [_, Some(b)], .. }) => {
                self.along(view).0 == Axis::Col && !multiple_of(self.prog, *b, i64::from(w))
            }
            _ => false,
        };
        let row_span = if fm == 1 { l.reps[1] * fn_ } else { fn_ };
        let mut w = (self.access_bytes() / view.dtype.bytes() as u32).max(1).min(row_span);
        while w > 1 && (!row_span.is_multiple_of(w) || ragged(w)) {
            w /= 2;
        }
        let reg_buf = self.reg_buf(reg_val);
        let gathered = matches!(view.place, Some(Place::Global { rows: Some(_), .. }));
        self.for_row_major_rows(
            l,
            w,
            |_, _| {},
            |this, row, chunk, _| {
                let (off, gate) = this.address(view, &Coord::plain(row.clone(), chunk.col.clone()));
                match dir {
                    TransferDir::Load => {
                        let v = if gathered && let Some(g) = gate.as_ref() {
                            let safe = this
                                .hoist(UOp::try_where(g.clone(), off.clone(), off.const_like(0)).expect("safe off"));
                            let loaded = this.mem_load(&view.buf, &safe, w, None);
                            this.zeroed(g, loaded)
                        } else {
                            this.mem_load(&view.buf, &off, w, gate.as_ref())
                        };
                        this.mem_store_wide(&reg_buf, &chunk.reg_off, w, v);
                    }
                    TransferDir::Store => {
                        let val = this.mem_load(&reg_buf, &chunk.reg_off, w, None);
                        match gate {
                            Some(g) => {
                                let tag = this.next_tag();
                                let if_ = this.push(UOp::if_(g, smallvec![]).rtag(Some(smallvec![tag as usize])));
                                this.mem_store_wide(&view.buf, &off, w, val);
                                this.push(UOp::endif(if_));
                            }
                            None => this.mem_store_wide(&view.buf, &off, w, val),
                        }
                    }
                }
            },
            |_, _, _| {},
        );
        if dir == TransferDir::Load {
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
        !l2_only && self.try_cpu_transfer_regs(TransferDir::Load, s, dst, l)
    }

    pub(in crate::lower::emit) fn try_cpu_store_regs(&mut self, d: &View, src: ValId, l: &TileLayout) -> bool {
        self.try_cpu_transfer_regs(TransferDir::Store, d, src, l)
    }

    /// Fast single-lane path for pure register permutations (`flip` / `deal` on `wave == 1`).
    pub(in crate::lower::emit) fn try_cpu_moved_permute(
        &mut self,
        dst: ValId,
        src: ValId,
        moves: &[(Vec<Pick>, u64)],
    ) -> bool {
        if !self.low.device.target.is_single_lane() {
            return false;
        }
        if !moves.iter().all(|(picks, first)| *first == 0 && picks.len() == 1 && picks[0].mask == 0) {
            return false;
        }
        let perm: Vec<u32> = moves.iter().map(|(picks, _)| picks[0].reg).collect();
        self.cpu_reg_permute(dst, src, &perm);
        true
    }

    /// Run-batched vector register permutation for single-lane targets.
    pub(in crate::lower::emit) fn cpu_reg_permute(&mut self, dst: ValId, src: ValId, perm: &[u32]) {
        let max_w = self.cpu_vec_width(self.value(dst).dtype, 64);
        let mut jd = 0usize;
        while jd < perm.len() {
            let js = perm[jd];
            let mut w = 1usize;
            if max_w > 1 {
                let cap = (max_w as usize).min(perm.len() - jd);
                let mut cand = cap.next_power_of_two();
                if cand > cap {
                    cand /= 2;
                }
                while cand > 1 {
                    if (1..cand).all(|k| perm[jd + k] == js + k as u32) {
                        w = cand;
                        break;
                    }
                    cand /= 2;
                }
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
