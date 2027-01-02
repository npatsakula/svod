//! SIMD tile operations and reductions for single-lane CPU targets (`wave == 1`).
//!
//! Large register tiles (`regs >= 32`) are lowered as compact rolled vector
//! loops, while small register tiles (`4 <= regs < 32`) emit unrolled SIMD
//! vector chunks — both sharing the same NaN-safe float `Min` and `bf16` cast
//! primitives.

use std::sync::Arc;

use svod_dtype::{AddrSpace, DType, ScalarDType};
use svod_ir::{ConstValue, UOp};

use crate::ir::{Axis, BinaryOp, Const, Laid, ReduceOp, Round, TileOp, UnaryOp, ValId};
use crate::layout as frag;
use crate::layout::Dim::{Col, Row};
use crate::layouts::TileLayout;
use crate::lower::{Result, UnsupportedSnafu};

use super::super::*;

impl Emit<'_> {
    /// Try lowering a register `TileOp` via CPU SIMD vectorization (unrolled
    /// chunks for small tiles `regs < 32`, rolled loops for large tiles
    /// `regs >= 32`). Returns `Ok(true)` when handled, `Ok(false)` to fall
    /// through to the generic elementwise emitter.
    pub(in crate::lower::emit) fn try_emit_cpu_let(&mut self, dst: ValId, op: &TileOp<Laid>) -> Result<bool> {
        if !self.low.device.target.is_single_lane() {
            return Ok(false);
        }
        let dtype = DType::Scalar(self.value(dst).dtype);
        let regs = self.layout(dst).regs();
        if regs < 32 {
            return match *op {
                TileOp::Binary { a, b, f } if regs >= 4 && f != BinaryOp::Scale => {
                    Ok(self.try_cpu_small_binary(dst, a, b, f, regs))
                }
                TileOp::Cast { src, to, round } => self.try_cpu_small_cast(dst, src, to, round, regs),
                TileOp::Where { pred, a, b } if regs >= 4 => Ok(self.try_cpu_small_where(dst, pred, a, b, regs)),
                TileOp::MulAdd { a, b, c } if regs >= 4 => Ok(self.try_cpu_small_mul_add(dst, a, b, c, regs)),
                TileOp::Move { src } if regs >= 4 => Ok(self.try_cpu_small_move(dst, src, regs)),
                _ => Ok(false),
            };
        }
        match *op {
            TileOp::Fill(c) => {
                let v = match c {
                    Const::Int(i) => UOp::const_(dtype, ConstValue::Int(i)),
                    Const::Float(f) => UOp::const_(dtype, ConstValue::Float(f)),
                };
                self.cpu_emit_splat_fill(dst, v, regs);
                Ok(true)
            }
            TileOp::Splat(id) => {
                let v = self.sc(id).cast(dtype);
                self.cpu_emit_splat_fill(dst, v, regs);
                Ok(true)
            }
            TileOp::Coord(axis) => Ok(self.try_cpu_coord(dst, axis, dtype)),
            TileOp::Unary { src, f } => {
                self.cpu_emit_unary(dst, src, f, regs);
                Ok(true)
            }
            TileOp::Binary { a, b, f } if f != BinaryOp::Scale => Ok(self.try_cpu_binary(dst, a, b, f, regs)),
            TileOp::Cast { src, to, round } => self.try_cpu_cast(dst, src, to, round, regs),
            TileOp::Where { pred, a, b } => Ok(self.try_cpu_where(dst, pred, a, b, regs)),
            TileOp::MulAdd { a, b, c } => Ok(self.try_cpu_mul_add(dst, a, b, c, regs)),
            TileOp::Move { src } => {
                self.cpu_emit_move(dst, src, regs);
                Ok(true)
            }
            _ => Ok(false),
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

    /// Unified CPU cast primitive for both scalar (`w == 1`) and vector (`w > 1`)
    /// values: uses NaN-preserving 32-bit integer IEEE round-to-nearest-even for
    /// `f32 -> bf16` and integer shift for `bf16 -> f32` (avoiding raw `<w x bfloat>`
    /// conversion ops in streaming SVE mode), and rejects unsupported `Round::Zero`
    /// casts (such as `Float16`).
    pub(super) fn cpu_cast_vec(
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
                let bits = x.bitcast(DType::UInt32);
                return Ok(bits.try_shr_op(&shift16).expect("shr").cast(DType::UInt16).bitcast(DType::BFloat16));
            }
            return UnsupportedSnafu { what: format!("truncating cast {from:?} -> {to:?}") }.fail();
        }
        match (from, to) {
            (ScalarDType::Float32, ScalarDType::BFloat16) => {
                // Exact IEEE-754 round-to-nearest-even f32 -> bf16 with NaN
                // preservation: detect `(bits & 0x7FFF_FFFF) > 0x7F80_0000` and
                // quietize to `(bits >> 16) | 0x0040` so NaNs never wrap to
                // `±Inf` or `±0.0`.
                let bits = x.bitcast(DType::UInt32);
                let shift16 = self.splat_const(ScalarDType::UInt32, ConstValue::UInt(16), w);
                let one = self.splat_const(ScalarDType::UInt32, ConstValue::UInt(1), w);
                let bias = self.splat_const(ScalarDType::UInt32, ConstValue::UInt(0x7FFF), w);
                let abs_mask = self.splat_const(ScalarDType::UInt32, ConstValue::UInt(0x7FFF_FFFF), w);
                let exp_mask = self.splat_const(ScalarDType::UInt32, ConstValue::UInt(0x7F80_0000), w);
                let qnan_bit = self.splat_const(ScalarDType::UInt32, ConstValue::UInt(0x0040), w);
                let hi = bits.try_shr_op(&shift16).expect("shr");
                let lsb = hi.try_and_op(&one).expect("and");
                let rounded = bits
                    .try_add(&bias)
                    .expect("add bias")
                    .try_add(&lsb)
                    .expect("add lsb")
                    .try_shr_op(&shift16)
                    .expect("shr");
                let abs_bits = bits.try_and_op(&abs_mask).expect("abs bits");
                let is_nan = exp_mask.try_cmplt(&abs_bits).expect("is nan");
                let nan_val = hi.try_or_op(&qnan_bit).expect("qnan");
                let out = UOp::try_where(is_nan, nan_val, rounded).expect("bf16 nan select");
                Ok(out.cast(DType::UInt16).bitcast(DType::BFloat16))
            }
            (ScalarDType::BFloat16, ScalarDType::Float32) => {
                let shift16 = self.splat_const(ScalarDType::UInt32, ConstValue::UInt(16), w);
                Ok(x.bitcast(DType::UInt16)
                    .cast(DType::UInt32)
                    .try_shl_op(&shift16)
                    .expect("shl")
                    .bitcast(DType::Float32))
            }
            (ScalarDType::BFloat16, other) if other != ScalarDType::BFloat16 => {
                let f32_val = self.cpu_cast_vec(x, ScalarDType::BFloat16, ScalarDType::Float32, Round::Nearest, w)?;
                Ok(f32_val.cast(DType::Scalar(other)))
            }
            (other, ScalarDType::BFloat16) if other != ScalarDType::BFloat16 => {
                let f32_val = x.cast(DType::Float32);
                self.cpu_cast_vec(f32_val, ScalarDType::Float32, ScalarDType::BFloat16, Round::Nearest, w)
            }
            _ => Ok(x.cast(DType::Scalar(to))),
        }
    }

    // ---- Small-tile (`regs < 32`) vectorized emission -----------------------

    /// Vectorized `w`-wide emission for small single-lane CPU `Binary` tiles
    /// (`4 <= regs < 32`), supporting same-shape and `[1, 1]` scalar-broadcast
    /// operands as well as float/int comparisons into `Bool`.
    fn try_cpu_small_binary(&mut self, dst: ValId, a: ValId, b: ValId, f: BinaryOp, regs: u32) -> bool {
        let a_dtype = self.value(a).dtype;
        let d_dtype = self.value(dst).dtype;
        if a_dtype == ScalarDType::Bool || matches!(f, BinaryOp::Div | BinaryOp::Scale) {
            return false;
        }
        let w = self.cpu_vec_width(a_dtype, regs);
        if w <= 1 {
            return false;
        }
        let ds = self.value(dst).shape;
        let (sa, sb) = (self.value(a).shape, self.value(b).shape);
        let a_bcast = sa.elems() == 1;
        let b_bcast = sb.elems() == 1;
        if !((sa == ds || a_bcast) && (sb == ds || b_bcast)) {
            return false;
        }
        if (sa == ds && self.layout(a) != self.layout(dst)) || (sb == ds && self.layout(b) != self.layout(dst)) {
            return false;
        }
        let (abuf, bbuf, dbuf) = (self.reg_buf(a), self.reg_buf(b), self.reg_buf(dst));
        let a_splat = a_bcast.then(|| {
            let s = self.reg_load(a, 0);
            self.splat_vec(s, w)
        });
        let b_splat = b_bcast.then(|| {
            let s = self.reg_load(b, 0);
            self.splat_vec(s, w)
        });
        for j in (0..regs).step_by(w as usize) {
            let off = c32(j as i64);
            let x = a_splat.clone().unwrap_or_else(|| self.mem_load(&abuf, &off, w, None));
            let y = b_splat.clone().unwrap_or_else(|| self.mem_load(&bbuf, &off, w, None));
            let z = self.cpu_apply_binary(x, y, a_dtype, f, w);
            if d_dtype == ScalarDType::Bool {
                let vals = (0..w as usize).map(|e| elem(&z, e, w as usize)).collect();
                self.reg_store(dst, j, vals);
            } else {
                self.mem_store_wide(&dbuf, &off, w, z);
            }
        }
        if d_dtype != ScalarDType::Bool {
            self.slots.retain(|&(id, _), _| id != dbuf.id);
        }
        true
    }

    /// Vectorized `w`-wide emission for small single-lane CPU `Cast` tiles
    /// (`regs < 32`), routed through [`Self::cpu_cast_vec`] so `bf16` rounding
    /// and `Round::Zero` checks are identical across small and large tiles.
    fn try_cpu_small_cast(&mut self, dst: ValId, src: ValId, to: ScalarDType, round: Round, regs: u32) -> Result<bool> {
        let from = self.value(src).dtype;
        if from == to {
            let (r_src, r_dst) = (self.root(src), self.root(dst));
            if !self.phis.contains(&r_src) && !self.phis.contains(&r_dst) {
                let buf = self.reg_buf(src);
                self.regs.insert(r_dst, buf);
                return Ok(true);
            }
            if regs >= 4 && self.try_cpu_small_move(dst, src, regs) {
                return Ok(true);
            }
            return Ok(false);
        }
        if round == Round::Zero && (from != ScalarDType::Float32 || to != ScalarDType::BFloat16) {
            return UnsupportedSnafu { what: format!("truncating cast {from:?} -> {to:?}") }.fail();
        }
        if from == ScalarDType::Bool || to == ScalarDType::Bool {
            return Ok(false);
        }
        let widest = if from.bytes() >= to.bytes() { from } else { to };
        let w = if regs >= 4 { self.cpu_vec_width(widest, regs) } else { 1 };
        if w > 1 {
            let (sbuf, dbuf) = (self.reg_buf(src), self.reg_buf(dst));
            for j in (0..regs).step_by(w as usize) {
                let off = c32(j as i64);
                let x = self.mem_load(&sbuf, &off, w, None);
                let y = self.cpu_cast_vec(x, from, to, round, w)?;
                self.mem_store_wide(&dbuf, &off, w, y);
            }
            self.slots.retain(|&(id, _), _| id != dbuf.id);
            return Ok(true);
        }
        if from == ScalarDType::BFloat16 || to == ScalarDType::BFloat16 {
            for j in 0..regs {
                let x = self.reg_load(src, j);
                let y = self.cpu_cast_vec(x, from, to, round, 1)?;
                self.reg_store(dst, j, vec![y]);
            }
            return Ok(true);
        }
        Ok(false)
    }

    /// Vectorized `w`-wide emission for small single-lane CPU `Where` tiles
    /// (`4 <= regs < 32`), packing scalar `Bool` predicates into an SSA
    /// `<w x i1>` vector (never stored bit-packed to memory).
    fn try_cpu_small_where(&mut self, dst: ValId, pred: ValId, a: ValId, b: ValId, regs: u32) -> bool {
        let d_dtype = self.value(dst).dtype;
        if d_dtype == ScalarDType::Bool {
            return false;
        }
        let w = self.cpu_vec_width(d_dtype, regs);
        if w <= 1 {
            return false;
        }
        let ds = self.value(dst).shape;
        let (sp, sa, sb) = (self.value(pred).shape, self.value(a).shape, self.value(b).shape);
        let (p_bcast, a_bcast, b_bcast) = (sp.elems() == 1, sa.elems() == 1, sb.elems() == 1);
        if !((sp == ds || p_bcast) && (sa == ds || a_bcast) && (sb == ds || b_bcast)) {
            return false;
        }
        if (sp == ds && self.layout(pred) != self.layout(dst))
            || (sa == ds && self.layout(a) != self.layout(dst))
            || (sb == ds && self.layout(b) != self.layout(dst))
        {
            return false;
        }
        let (abuf, bbuf, dbuf) = (self.reg_buf(a), self.reg_buf(b), self.reg_buf(dst));
        let p_splat = p_bcast.then(|| {
            let s = self.reg_load(pred, 0);
            self.splat_vec(s, w)
        });
        let a_splat = a_bcast.then(|| {
            let s = self.reg_load(a, 0);
            self.splat_vec(s, w)
        });
        let b_splat = b_bcast.then(|| {
            let s = self.reg_load(b, 0);
            self.splat_vec(s, w)
        });
        for j in (0..regs).step_by(w as usize) {
            let off = c32(j as i64);
            let p = p_splat.clone().unwrap_or_else(|| {
                let lanes: smallvec::SmallVec<[Arc<UOp>; 16]> = (0..w).map(|e| self.reg_load(pred, j + e)).collect();
                UOp::stack(lanes.into_iter().collect())
            });
            let x = a_splat.clone().unwrap_or_else(|| self.mem_load(&abuf, &off, w, None));
            let y = b_splat.clone().unwrap_or_else(|| self.mem_load(&bbuf, &off, w, None));
            let z = UOp::try_where(p, x, y).expect("small cpu where");
            self.mem_store_wide(&dbuf, &off, w, z);
        }
        self.slots.retain(|&(id, _), _| id != dbuf.id);
        true
    }

    /// Vectorized `w`-wide emission for small single-lane CPU `MulAdd` tiles
    /// (`4 <= regs < 32`), supporting same-shape and `[1, 1]` broadcast inputs.
    fn try_cpu_small_mul_add(&mut self, dst: ValId, a: ValId, b: ValId, c: ValId, regs: u32) -> bool {
        let d_dtype = self.value(dst).dtype;
        if d_dtype == ScalarDType::Bool {
            return false;
        }
        let w = self.cpu_vec_width(d_dtype, regs);
        if w <= 1 {
            return false;
        }
        let ds = self.value(dst).shape;
        let (sa, sb, sc) = (self.value(a).shape, self.value(b).shape, self.value(c).shape);
        let (a_bcast, b_bcast, c_bcast) = (sa.elems() == 1, sb.elems() == 1, sc.elems() == 1);
        if !((sa == ds || a_bcast) && (sb == ds || b_bcast) && (sc == ds || c_bcast)) {
            return false;
        }
        if (sa == ds && self.layout(a) != self.layout(dst))
            || (sb == ds && self.layout(b) != self.layout(dst))
            || (sc == ds && self.layout(c) != self.layout(dst))
        {
            return false;
        }
        let (abuf, bbuf, cbuf, dbuf) = (self.reg_buf(a), self.reg_buf(b), self.reg_buf(c), self.reg_buf(dst));
        let a_splat = a_bcast.then(|| {
            let s = self.reg_load(a, 0);
            self.splat_vec(s, w)
        });
        let b_splat = b_bcast.then(|| {
            let s = self.reg_load(b, 0);
            self.splat_vec(s, w)
        });
        let c_splat = c_bcast.then(|| {
            let s = self.reg_load(c, 0);
            self.splat_vec(s, w)
        });
        for j in (0..regs).step_by(w as usize) {
            let off = c32(j as i64);
            let x = a_splat.clone().unwrap_or_else(|| self.mem_load(&abuf, &off, w, None));
            let y = b_splat.clone().unwrap_or_else(|| self.mem_load(&bbuf, &off, w, None));
            let z = c_splat.clone().unwrap_or_else(|| self.mem_load(&cbuf, &off, w, None));
            let out = UOp::try_mulacc(x, y, z).expect("small cpu mul-add");
            self.mem_store_wide(&dbuf, &off, w, out);
        }
        self.slots.retain(|&(id, _), _| id != dbuf.id);
        true
    }

    fn try_cpu_small_move(&mut self, dst: ValId, src: ValId, regs: u32) -> bool {
        let w = self.cpu_vec_width(self.value(dst).dtype, regs);
        if w <= 1 {
            return false;
        }
        let (sbuf, dbuf) = (self.reg_buf(src), self.reg_buf(dst));
        for j in (0..regs).step_by(w as usize) {
            let off = c32(j as i64);
            let x = self.mem_load(&sbuf, &off, w, None);
            self.mem_store_wide(&dbuf, &off, w, x);
        }
        self.slots.retain(|&(id, _), _| id != dbuf.id);
        true
    }

    // ---- Large-tile (`regs >= 32`) rolled SIMD emission ---------------------

    fn cpu_emit_splat_fill(&mut self, dst: ValId, v: Arc<UOp>, regs: u32) {
        let w = self.cpu_vec_width(self.value(dst).dtype, regs);
        let buf = self.reg_buf(dst);
        let vec_v = if w == 1 { v } else { self.hoist_zero(self.splat_vec(v, w)) };
        let i = self.open_range(c32((regs / w) as i64));
        let off = if w == 1 { i.clone() } else { mul(&i, &c32(w as i64)) };
        self.mem_store_wide(&buf, &off, w, vec_v);
        self.close_range(i);
        self.slots.retain(|&(id, _), _| id != buf.id);
    }

    fn try_cpu_coord(&mut self, dst: ValId, axis: Axis, dtype: DType) -> bool {
        let l = self.layout(dst).clone();
        let [fm, fn_] = l.frag_shape();
        if l.frag != frag::row_major_regs(fm, fn_) || l.warps.out_size(Row) != 1 || l.warps.out_size(Col) != 1 {
            return false;
        }
        let [rm, rn] = l.reps;
        let dbuf = self.reg_buf(dst);
        let d_scalar = self.value(dst).dtype;
        if fm == 1 && rn > 4 {
            let cols = rn * fn_;
            let w = self.cpu_vec_width(d_scalar, cols);
            let ramp = (axis == Axis::Col && w > 1).then(|| {
                let elems: smallvec::SmallVec<[Arc<UOp>; 16]> =
                    (0..w).map(|k| UOp::const_(dtype.clone(), ConstValue::Int(k as i64))).collect();
                self.hoist_zero(UOp::stack(elems.into_iter().collect()))
            });
            let rr_range = (rm > 1).then(|| self.open_range(c32(rm as i64)));
            let rr = rr_range.clone().unwrap_or_else(|| c32(0));
            let cc = self.open_range(c32((cols / w) as i64));
            let c_off = if w == 1 { cc.clone() } else { mul(&cc, &c32(w as i64)) };
            let off = if rm > 1 { add(&mul(&rr, &c32(cols as i64)), &c_off) } else { c_off.clone() };
            let val = match axis {
                Axis::Row => self.splat_vec(rr.cast(dtype.clone()), w),
                Axis::Col => {
                    let s = c_off.cast(dtype.clone());
                    match &ramp {
                        Some(ramp) => self.splat_vec(s, w).try_add(ramp).expect("coord col"),
                        None => s,
                    }
                }
            };
            self.mem_store_wide(&dbuf, &off, w, val);
            self.close_range(cc);
            if let Some(rr_range) = rr_range {
                self.close_range(rr_range);
            }
        } else {
            let w = self.cpu_vec_width(d_scalar, fn_);
            let ramp = (axis == Axis::Col && w > 1).then(|| {
                let elems: smallvec::SmallVec<[Arc<UOp>; 16]> =
                    (0..w).map(|k| UOp::const_(dtype.clone(), ConstValue::Int(k as i64))).collect();
                self.hoist_zero(UOp::stack(elems.into_iter().collect()))
            });
            let tile_elems = (fm * fn_) as i64;
            for rr in 0..rm {
                for rc in 0..rn {
                    let rep_base = ((rr * rn + rc) as i64) * tile_elems;
                    let r = self.open_range(c32(fm as i64));
                    if w == fn_ {
                        let off = add(&c32(rep_base), &mul(&r, &c32(fn_ as i64)));
                        let val = match axis {
                            Axis::Row => self.splat_vec(add(&c32((rr * fm) as i64), &r).cast(dtype.clone()), w),
                            Axis::Col => {
                                let base = self.splat_const(d_scalar, ConstValue::Int((rc * fn_) as i64), w);
                                match &ramp {
                                    Some(ramp) => self.hoist(base.try_add(ramp).expect("coord col")),
                                    None => base,
                                }
                            }
                        };
                        self.mem_store_wide(&dbuf, &off, w, val);
                    } else {
                        let cc = self.open_range(c32((fn_ / w) as i64));
                        let c_off = if w == 1 { cc.clone() } else { mul(&cc, &c32(w as i64)) };
                        let off = add(&c32(rep_base), &add(&mul(&r, &c32(fn_ as i64)), &c_off));
                        let val = match axis {
                            Axis::Row => self.splat_vec(add(&c32((rr * fm) as i64), &r).cast(dtype.clone()), w),
                            Axis::Col => {
                                let s = add(&c32((rc * fn_) as i64), &c_off).cast(dtype.clone());
                                match &ramp {
                                    Some(ramp) => self.splat_vec(s, w).try_add(ramp).expect("coord col"),
                                    None => s,
                                }
                            }
                        };
                        self.mem_store_wide(&dbuf, &off, w, val);
                        self.close_range(cc);
                    }
                    self.close_range(r);
                }
            }
        }
        self.slots.retain(|&(id, _), _| id != dbuf.id);
        true
    }

    fn cpu_emit_unary(&mut self, dst: ValId, src: ValId, f: UnaryOp, regs: u32) {
        let d_dtype = self.value(dst).dtype;
        let sbuf = self.reg_buf(src);
        let dbuf = self.reg_buf(dst);
        // Log2 lowers to a libm call in streaming mode, so keep it scalar;
        // Exp2 uses our inline streaming-safe vector polynomial and all other
        // unary ops vectorize directly.
        let w = if matches!(f, UnaryOp::Log2) { 1 } else { self.cpu_vec_width(d_dtype, regs) };
        let i = self.open_range(c32((regs / w) as i64));
        let off = if w == 1 { i.clone() } else { mul(&i, &c32(w as i64)) };
        let x = self.mem_load(&sbuf, &off, w, None);
        let y = match f {
            UnaryOp::Neg => self.vec_neg(&x, d_dtype, w),
            UnaryOp::Exp2 => self.exp2_wide(&x, w as usize),
            UnaryOp::Log2 => x.try_log2().expect("log2"),
            UnaryOp::Recip => UOp::try_reciprocal(&x).expect("recip"),
            UnaryOp::Sqrt => x.try_sqrt().expect("sqrt"),
            UnaryOp::Rsqrt => x.try_rsqrt().expect("rsqrt"),
            UnaryOp::Abs => x.abs(),
            UnaryOp::Not => x.not(),
        };
        self.mem_store_wide(&dbuf, &off, w, y);
        self.close_range(i);
        self.slots.retain(|&(id, _), _| id != dbuf.id);
    }

    /// Store a `w`-wide vector value into `dbuf` at `off`, expanding `<w x i1>`
    /// comparisons into `w` scalar byte stores when `d_dtype == Bool` so LLVM
    /// never bit-packs `<w x i1>` in memory.
    fn cpu_store_vec(&mut self, dbuf: &Arc<UOp>, off: &Arc<UOp>, d_dtype: ScalarDType, w: u32, val: Arc<UOp>) {
        if d_dtype == ScalarDType::Bool && w > 1 {
            for e in 0..w {
                let lane_off = if e == 0 { off.clone() } else { add(off, &c32(e as i64)) };
                self.mem_store_wide(dbuf, &lane_off, 1, elem(&val, e as usize, w as usize));
            }
        } else {
            self.mem_store_wide(dbuf, off, w, val);
        }
    }

    fn try_cpu_binary(&mut self, dst: ValId, a: ValId, b: ValId, f: BinaryOp, regs: u32) -> bool {
        let (ja, jb) = (self.operand_regs(dst, a), self.operand_regs(dst, b));
        let a_ident = ja.iter().enumerate().all(|(i, &j)| i as u32 == j);
        let b_ident = jb.iter().enumerate().all(|(i, &j)| i as u32 == j);
        let a_bcast = self.value(a).shape.elems() == 1 && ja.iter().all(|&j| j == 0);
        let b_bcast = self.value(b).shape.elems() == 1 && jb.iter().all(|&j| j == 0);
        let (a_dtype, b_dtype, d_dtype) = (self.value(a).dtype, self.value(b).dtype, self.value(dst).dtype);
        let in_bool = a_dtype == ScalarDType::Bool || b_dtype == ScalarDType::Bool;

        if a_ident && b_ident {
            let w = if in_bool { 1 } else { self.cpu_vec_width(a_dtype, regs) };
            let (abuf, bbuf, dbuf) = (self.reg_buf(a), self.reg_buf(b), self.reg_buf(dst));
            let i = self.open_range(c32((regs / w) as i64));
            let off = if w == 1 { i.clone() } else { mul(&i, &c32(w as i64)) };
            let x = self.mem_load(&abuf, &off, w, None);
            let y = self.mem_load(&bbuf, &off, w, None);
            let z = self.cpu_apply_binary(x, y, a_dtype, f, w);
            self.cpu_store_vec(&dbuf, &off, d_dtype, w, z);
            self.close_range(i);
            self.slots.retain(|&(id, _), _| id != dbuf.id);
            return true;
        }

        // Scalar-broadcast `[rows, cols] op [1, 1]` or `[1, 1] op [rows, cols]`.
        if (a_ident && b_bcast) || (b_ident && a_bcast) {
            let w = if in_bool { 1 } else { self.cpu_vec_width(a_dtype, regs) };
            let (abuf, bbuf, dbuf) = (self.reg_buf(a), self.reg_buf(b), self.reg_buf(dst));
            let a_splat = a_bcast.then(|| {
                let s = self.mem_load(&abuf, &c32(0), 1, None);
                let v = self.splat_vec(s, w);
                if w > 1 { self.push(v) } else { v }
            });
            let b_splat = b_bcast.then(|| {
                let s = self.mem_load(&bbuf, &c32(0), 1, None);
                let v = self.splat_vec(s, w);
                if w > 1 { self.push(v) } else { v }
            });
            let i = self.open_range(c32((regs / w) as i64));
            let off = if w == 1 { i.clone() } else { mul(&i, &c32(w as i64)) };
            let x = a_splat.unwrap_or_else(|| self.mem_load(&abuf, &off, w, None));
            let y = b_splat.unwrap_or_else(|| self.mem_load(&bbuf, &off, w, None));
            let z = self.cpu_apply_binary(x, y, a_dtype, f, w);
            self.cpu_store_vec(&dbuf, &off, d_dtype, w, z);
            self.close_range(i);
            self.slots.retain(|&(id, _), _| id != dbuf.id);
            return true;
        }

        let l_dst = self.layout(dst).clone();
        let [fm, fn_] = l_dst.frag_shape();
        let [rm, rn] = l_dst.reps;
        let tile_elems = (fm * fn_) as usize;

        // Row-broadcast `[rows, cols] op [1, cols]` with contiguous rows (`fm == 1`).
        if a_ident && self.value(b).shape.rows == 1 && fm == 1 && l_dst.frag == frag::row_major_regs(1, fn_) {
            let cols = (rn * fn_) as usize;
            if (0..rm as usize).all(|rr| (0..cols).all(|c| jb[rr * cols + c] == c as u32)) {
                let w = if in_bool { 1 } else { self.cpu_vec_width(a_dtype, cols as u32) };
                let (abuf, bbuf, dbuf) = (self.reg_buf(a), self.reg_buf(b), self.reg_buf(dst));
                let rr_range = (rm > 1).then(|| self.open_range(c32(rm as i64)));
                let rr = rr_range.clone().unwrap_or_else(|| c32(0));
                let cc = self.open_range(c32((cols as u32 / w) as i64));
                let c_off = if w == 1 { cc.clone() } else { mul(&cc, &c32(w as i64)) };
                let a_off = if rm > 1 { add(&mul(&rr, &c32(cols as i64)), &c_off) } else { c_off.clone() };
                let x = self.mem_load(&abuf, &a_off, w, None);
                let y = self.mem_load(&bbuf, &c_off, w, None);
                let z = self.cpu_apply_binary(x, y, a_dtype, f, w);
                self.cpu_store_vec(&dbuf, &a_off, d_dtype, w, z);
                self.close_range(cc);
                if let Some(rr_range) = rr_range {
                    self.close_range(rr_range);
                }
                self.slots.retain(|&(id, _), _| id != dbuf.id);
                return true;
            }
        }

        // Row-broadcast `[bm, bn] op [1, bn]` or `[1, bn] op [bm, bn]` over tiled `[rm, rn, fm, fn_]`.
        let row_bcast_side = if a_ident && self.value(b).shape.rows == 1 {
            Some((a, b, &jb, false))
        } else if b_ident && self.value(a).shape.rows == 1 {
            Some((b, a, &ja, true))
        } else {
            None
        };
        if let Some((tile_v, vec_v, jvec, swapped)) = row_bcast_side
            && fn_ >= 4
            && !in_bool
            && (0..(rm * rn) as usize).all(|rep| {
                let base = rep * tile_elems;
                let b0 = jvec[base];
                (0..fm as usize).all(|r| (0..fn_ as usize).all(|c| jvec[base + r * fn_ as usize + c] == b0 + c as u32))
            })
        {
            let w = self.cpu_vec_width(a_dtype, fn_);
            let (tbuf, vbuf, dbuf) = (self.reg_buf(tile_v), self.reg_buf(vec_v), self.reg_buf(dst));
            for rep in 0..(rm * rn) as usize {
                let b0 = jvec[rep * tile_elems] as i64;
                if w == fn_ {
                    let y = self.mem_load(&vbuf, &c32(b0), w, None);
                    let r = self.open_range(c32(fm as i64));
                    let off = add(&c32((rep * tile_elems) as i64), &mul(&r, &c32(fn_ as i64)));
                    let x = self.mem_load(&tbuf, &off, w, None);
                    let z = if swapped {
                        self.cpu_apply_binary(y, x, a_dtype, f, w)
                    } else {
                        self.cpu_apply_binary(x, y, a_dtype, f, w)
                    };
                    self.cpu_store_vec(&dbuf, &off, d_dtype, w, z);
                    self.close_range(r);
                } else {
                    let r = self.open_range(c32(fm as i64));
                    let cc = self.open_range(c32((fn_ / w) as i64));
                    let c_off = if w == 1 { cc.clone() } else { mul(&cc, &c32(w as i64)) };
                    let b_off = add(&c32(b0), &c_off);
                    let a_off = add(&c32((rep * tile_elems) as i64), &add(&mul(&r, &c32(fn_ as i64)), &c_off));
                    let x = self.mem_load(&tbuf, &a_off, w, None);
                    let y = self.mem_load(&vbuf, &b_off, w, None);
                    let z = if swapped {
                        self.cpu_apply_binary(y, x, a_dtype, f, w)
                    } else {
                        self.cpu_apply_binary(x, y, a_dtype, f, w)
                    };
                    self.cpu_store_vec(&dbuf, &a_off, d_dtype, w, z);
                    self.close_range(cc);
                    self.close_range(r);
                }
            }
            self.slots.retain(|&(id, _), _| id != dbuf.id);
            return true;
        }

        // Column-broadcast `[rows, cols] op [rows, 1]` (e.g. `x * inv`, `s - m_exp`, `o * corr`).
        if a_ident && self.value(b).shape.cols == 1 && l_dst.frag == frag::row_major_regs(fm, fn_) {
            let col_bcast_linear = (0..rm as usize).all(|rr| {
                (0..rn as usize).all(|rc| {
                    let base = (rr * rn as usize + rc) * tile_elems;
                    (0..fm as usize).all(|r| {
                        let want = (rr * fm as usize + r) as u32;
                        (0..fn_ as usize).all(|c| jb[base + r * fn_ as usize + c] == want)
                    })
                })
            });
            if col_bcast_linear {
                let (abuf, bbuf, dbuf) = (self.reg_buf(a), self.reg_buf(b), self.reg_buf(dst));
                if fm == 1 {
                    let cols = rn * fn_;
                    let w = if in_bool { 1 } else { self.cpu_vec_width(a_dtype, cols) };
                    let rr_range = (rm > 1).then(|| self.open_range(c32(rm as i64)));
                    let rr = rr_range.clone().unwrap_or_else(|| c32(0));
                    let y_s = self.mem_load(&bbuf, &rr, 1, None);
                    let y = self.splat_vec(y_s, w);
                    let y = if w > 1 { self.push(y) } else { y };
                    let cc = self.open_range(c32((cols / w) as i64));
                    let c_off = if w == 1 { cc.clone() } else { mul(&cc, &c32(w as i64)) };
                    let off = if rm > 1 { add(&mul(&rr, &c32(cols as i64)), &c_off) } else { c_off };
                    let x = self.mem_load(&abuf, &off, w, None);
                    let z = self.cpu_apply_binary(x, y, a_dtype, f, w);
                    self.cpu_store_vec(&dbuf, &off, d_dtype, w, z);
                    self.close_range(cc);
                    if let Some(rr_range) = rr_range {
                        self.close_range(rr_range);
                    }
                } else {
                    let w = if in_bool { 1 } else { self.cpu_vec_width(a_dtype, fn_) };
                    for rr in 0..rm {
                        let r = self.open_range(c32(fm as i64));
                        let row_idx = add(&c32((rr * fm) as i64), &r);
                        let y_s = self.mem_load(&bbuf, &row_idx, 1, None);
                        let y = self.splat_vec(y_s, w);
                        let y = if w > 1 { self.push(y) } else { y };
                        let row_off = self.hoist(mul(&r, &c32(fn_ as i64)));
                        // Materialize any `y`-only subexpression (`-y` for `Sub`/`Min`) at
                        // `r`'s level before opening sibling `rc` loops so hash-consed
                        // `UOp`s emitted in `rc = 0`'s inner loop dominate all `rc > 0` uses.
                        let (f_eff, y_eff) = if f == BinaryOp::Sub && w > 1 {
                            let ny = self.vec_neg(&y, a_dtype, w);
                            (BinaryOp::Add, self.push(ny))
                        } else {
                            if f == BinaryOp::Min && a_dtype.is_float() {
                                let ny = self.vec_neg(&y, a_dtype, w);
                                self.push(ny);
                            }
                            (f, y)
                        };
                        for rc in 0..rn {
                            let rep_base = ((rr * rn + rc) as usize * tile_elems) as i64;
                            if w == fn_ {
                                let off = add(&c32(rep_base), &row_off);
                                let x = self.mem_load(&abuf, &off, w, None);
                                let z = self.cpu_apply_binary(x, y_eff.clone(), a_dtype, f_eff, w);
                                self.cpu_store_vec(&dbuf, &off, d_dtype, w, z);
                            } else {
                                let cc = self.open_range(c32((fn_ / w) as i64));
                                let c_off = if w == 1 { cc.clone() } else { mul(&cc, &c32(w as i64)) };
                                let off = add(&c32(rep_base), &add(&row_off, &c_off));
                                let x = self.mem_load(&abuf, &off, w, None);
                                let z = self.cpu_apply_binary(x, y_eff.clone(), a_dtype, f_eff, w);
                                self.cpu_store_vec(&dbuf, &off, d_dtype, w, z);
                                self.close_range(cc);
                            }
                        }
                        self.close_range(r);
                    }
                }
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
            self.cpu_emit_move(dst, src, regs);
            return Ok(true);
        }
        if round == Round::Zero && (from != ScalarDType::Float32 || to != ScalarDType::BFloat16) {
            return UnsupportedSnafu { what: format!("truncating cast {from:?} -> {to:?}") }.fail();
        }
        if from == ScalarDType::Bool || to == ScalarDType::Bool {
            return Ok(false);
        }
        let widest = if from.bytes() >= to.bytes() { from } else { to };
        let w = self.cpu_vec_width(widest, regs);
        let (sbuf, dbuf) = (self.reg_buf(src), self.reg_buf(dst));
        let i = self.open_range(c32((regs / w) as i64));
        let off = if w == 1 { i.clone() } else { mul(&i, &c32(w as i64)) };
        let x = self.mem_load(&sbuf, &off, w, None);
        let y = self.cpu_cast_vec(x, from, to, round, w)?;
        self.mem_store_wide(&dbuf, &off, w, y);
        self.close_range(i);
        self.slots.retain(|&(id, _), _| id != dbuf.id);
        Ok(true)
    }

    fn try_cpu_where(&mut self, dst: ValId, pred: ValId, a: ValId, b: ValId, regs: u32) -> bool {
        let (jp, ja, jb) = (self.operand_regs(dst, pred), self.operand_regs(dst, a), self.operand_regs(dst, b));
        let p_ident = jp.iter().enumerate().all(|(i, &j)| i as u32 == j);
        let a_ident = ja.iter().enumerate().all(|(i, &j)| i as u32 == j);
        let b_ident = jb.iter().enumerate().all(|(i, &j)| i as u32 == j);
        let p_bcast = self.value(pred).shape.elems() == 1 && jp.iter().all(|&j| j == 0);
        let a_bcast = self.value(a).shape.elems() == 1 && ja.iter().all(|&j| j == 0);
        let b_bcast = self.value(b).shape.elems() == 1 && jb.iter().all(|&j| j == 0);
        if !((p_ident || p_bcast) && (a_ident || a_bcast) && (b_ident || b_bcast)) {
            return false;
        }
        let d_dtype = self.value(dst).dtype;
        let w = if d_dtype == ScalarDType::Bool { 1 } else { self.cpu_vec_width(d_dtype, regs) };
        let (pbuf, abuf, bbuf, dbuf) = (self.reg_buf(pred), self.reg_buf(a), self.reg_buf(b), self.reg_buf(dst));
        let p_splat = p_bcast.then(|| {
            let s = self.mem_load(&pbuf, &c32(0), 1, None);
            let v = self.splat_vec(s, w);
            if w > 1 { self.push(v) } else { v }
        });
        let a_splat = a_bcast.then(|| {
            let s = self.mem_load(&abuf, &c32(0), 1, None);
            let v = self.splat_vec(s, w);
            if w > 1 { self.push(v) } else { v }
        });
        let b_splat = b_bcast.then(|| {
            let s = self.mem_load(&bbuf, &c32(0), 1, None);
            let v = self.splat_vec(s, w);
            if w > 1 { self.push(v) } else { v }
        });
        let i = self.open_range(c32((regs / w) as i64));
        let off = if w == 1 { i.clone() } else { mul(&i, &c32(w as i64)) };
        let p = p_splat.unwrap_or_else(|| {
            if w == 1 {
                self.mem_load(&pbuf, &off, 1, None)
            } else {
                let lanes: smallvec::SmallVec<[Arc<UOp>; 16]> = (0..w)
                    .map(|e| {
                        let lane_off = if e == 0 { off.clone() } else { add(&off, &c32(e as i64)) };
                        self.mem_load(&pbuf, &lane_off, 1, None)
                    })
                    .collect();
                UOp::stack(lanes.into_iter().collect())
            }
        });
        let x = a_splat.unwrap_or_else(|| self.mem_load(&abuf, &off, w, None));
        let y = b_splat.unwrap_or_else(|| self.mem_load(&bbuf, &off, w, None));
        let z = UOp::try_where(p, x, y).expect("where");
        self.mem_store_wide(&dbuf, &off, w, z);
        self.close_range(i);
        self.slots.retain(|&(id, _), _| id != dbuf.id);
        true
    }

    fn try_cpu_mul_add(&mut self, dst: ValId, a: ValId, b: ValId, c: ValId, regs: u32) -> bool {
        let (ja, jb, jc) = (self.operand_regs(dst, a), self.operand_regs(dst, b), self.operand_regs(dst, c));
        if !(ja.iter().enumerate().all(|(i, &j)| i as u32 == j)
            && jb.iter().enumerate().all(|(i, &j)| i as u32 == j)
            && jc.iter().enumerate().all(|(i, &j)| i as u32 == j))
        {
            return false;
        }
        let w = self.cpu_vec_width(self.value(dst).dtype, regs);
        let (abuf, bbuf, cbuf, dbuf) = (self.reg_buf(a), self.reg_buf(b), self.reg_buf(c), self.reg_buf(dst));
        let i = self.open_range(c32((regs / w) as i64));
        let off = if w == 1 { i.clone() } else { mul(&i, &c32(w as i64)) };
        let x = self.mem_load(&abuf, &off, w, None);
        let y = self.mem_load(&bbuf, &off, w, None);
        let z = self.mem_load(&cbuf, &off, w, None);
        let out = UOp::try_mulacc(x, y, z).expect("mul-add");
        self.mem_store_wide(&dbuf, &off, w, out);
        self.close_range(i);
        self.slots.retain(|&(id, _), _| id != dbuf.id);
        true
    }

    fn cpu_emit_move(&mut self, dst: ValId, src: ValId, regs: u32) {
        let w = self.cpu_vec_width(self.value(dst).dtype, regs);
        let (sbuf, dbuf) = (self.reg_buf(src), self.reg_buf(dst));
        let i = self.open_range(c32((regs / w) as i64));
        let off = if w == 1 { i.clone() } else { mul(&i, &c32(w as i64)) };
        let x = self.mem_load(&sbuf, &off, w, None);
        self.mem_store_wide(&dbuf, &off, w, x);
        self.close_range(i);
        self.slots.retain(|&(id, _), _| id != dbuf.id);
    }

    fn cpu_reduce_combine(&mut self, x: Arc<UOp>, y: Arc<UOp>, dtype: ScalarDType, f: ReduceOp, w: u32) -> Arc<UOp> {
        match f {
            ReduceOp::Sum => x.try_add(&y).expect("reduce sum"),
            ReduceOp::Max => x.try_max(&y).expect("reduce max"),
            ReduceOp::Min => self.vec_min(&x, &y, dtype, w),
        }
    }

    /// SIMD row/column reduction for single-lane CPU targets (`wave == 1`):
    /// - Large row-major `Float32` tiles (`regs >= 32`): rolled vector loop
    ///   accumulating in a native vector register, then tree-reducing `w` lanes.
    /// - Small `Float32` and all `Int32` tiles: contiguous SIMD tree reduction
    ///   for each destination register with NaN-ignoring float `Min` and exact
    ///   integer `Min`.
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
            && ls.regs() >= 32
            && ls.frag == frag::row_major_regs(fm, fn_)
            && ls.warps.out_size(Row) == 1
            && ls.warps.out_size(Col) == 1
            && ld.regs() == rm * fm
            && (0..ld.regs()).all(|r| ld.coord(0, 0, r) == (r, 0))
        {
            let row_w = if fm == 1 { rn * fn_ } else { fn_ };
            let w = self.cpu_vec_width(ScalarDType::Float32, row_w);
            let (sbuf, dbuf) = (self.reg_buf(src), self.reg_buf(dst));
            let acc_buf = UOp::committed_buffer(self.reg_slot, w as usize, DType::Float32, AddrSpace::Reg);
            self.reg_slot += 1;
            let acc_buf = self.hoist(acc_buf);
            let init_val = ConstValue::Float(match f {
                ReduceOp::Sum => 0.0,
                ReduceOp::Max => f64::NEG_INFINITY,
                ReduceOp::Min => f64::INFINITY,
            });
            let init_vec = self.splat_const(ScalarDType::Float32, init_val, w);
            let finish_row = |e: &mut Self, dst_idx: &Arc<UOp>| {
                let acc = e.mem_load(&acc_buf, &c32(0), w, None);
                let mut vals: Vec<Arc<UOp>> =
                    if w == 1 { vec![acc] } else { (0..w as usize).map(|k| elem(&acc, k, w as usize)).collect() };
                while vals.len() > 1 {
                    let mut next = Vec::with_capacity(vals.len() / 2);
                    for pair in vals.as_chunks::<2>().0 {
                        next.push(e.cpu_reduce_combine(pair[0].clone(), pair[1].clone(), ScalarDType::Float32, f, 1));
                    }
                    vals = next;
                }
                e.mem_store_wide(&dbuf, dst_idx, 1, vals.pop().expect("reduced scalar"));
            };
            if fm == 1 {
                let cols = rn * fn_;
                let rr_range = (rm > 1).then(|| self.open_range(c32(rm as i64)));
                let rr = rr_range.clone().unwrap_or_else(|| c32(0));
                self.mem_store_wide(&acc_buf, &c32(0), w, init_vec);
                let cc = self.open_range(c32((cols / w) as i64));
                let c_off = if w == 1 { cc.clone() } else { mul(&cc, &c32(w as i64)) };
                let off = if rm > 1 { add(&mul(&rr, &c32(cols as i64)), &c_off) } else { c_off };
                let x = self.mem_load(&sbuf, &off, w, None);
                let cur = self.mem_load(&acc_buf, &c32(0), w, None);
                let next = self.cpu_reduce_combine(cur, x, ScalarDType::Float32, f, w);
                self.mem_store_wide(&acc_buf, &c32(0), w, next);
                self.close_range(cc);
                finish_row(self, &rr);
                if let Some(rr_range) = rr_range {
                    self.close_range(rr_range);
                }
            } else {
                let tile_elems = (fm * fn_) as i64;
                for rr in 0..rm {
                    let r = self.open_range(c32(fm as i64));
                    let row_off = self.hoist(mul(&r, &c32(fn_ as i64)));
                    self.mem_store_wide(&acc_buf, &c32(0), w, init_vec.clone());
                    for rc in 0..rn {
                        let rep_base = ((rr * rn + rc) as i64) * tile_elems;
                        if w == fn_ {
                            let off = add(&c32(rep_base), &row_off);
                            let x = self.mem_load(&sbuf, &off, w, None);
                            let cur = self.mem_load(&acc_buf, &c32(0), w, None);
                            let next = self.cpu_reduce_combine(cur, x, ScalarDType::Float32, f, w);
                            self.mem_store_wide(&acc_buf, &c32(0), w, next);
                        } else {
                            let cc = self.open_range(c32((fn_ / w) as i64));
                            let c_off = if w == 1 { cc.clone() } else { mul(&cc, &c32(w as i64)) };
                            let off = add(&c32(rep_base), &add(&row_off, &c_off));
                            let x = self.mem_load(&sbuf, &off, w, None);
                            let cur = self.mem_load(&acc_buf, &c32(0), w, None);
                            let next = self.cpu_reduce_combine(cur, x, ScalarDType::Float32, f, w);
                            self.mem_store_wide(&acc_buf, &c32(0), w, next);
                            self.close_range(cc);
                        }
                    }
                    let row_idx = add(&c32((rr * fm) as i64), &r);
                    finish_row(self, &row_idx);
                    self.close_range(r);
                }
            }
            self.slots.retain(|&(id, _), _| id != dbuf.id);
            return true;
        }

        // Small `Float32` and all `Int32` reductions on single-lane CPU: SIMD
        // tree reduction when members are contiguous, scalar fold otherwise.
        let key = |l: &TileLayout, j: u32| {
            let (r, c) = l.coord(0, 0, j);
            if axis == Axis::Row { r } else { c }
        };
        for jd in 0..ld.regs() {
            let want = key(ld, jd);
            let members: Vec<u32> = (0..ls.regs()).filter(|&j| key(ls, j) == want).collect();
            debug_assert!(!members.is_empty());
            if members.len() >= 4 && members.windows(2).all(|w| w[1] == w[0] + 1) {
                let n = members.len() as u32;
                let w = self.cpu_vec_width(from, n);
                if w > 1 {
                    let sbuf = self.reg_buf(src);
                    let base = members[0];
                    let mut vecs: Vec<Arc<UOp>> =
                        (0..n / w).map(|c| self.mem_load(&sbuf, &c32((base + c * w) as i64), w, None)).collect();
                    while vecs.len() > 1 {
                        let mut next = Vec::with_capacity(vecs.len().div_ceil(2));
                        let mut it = vecs.into_iter();
                        while let Some(a) = it.next() {
                            if let Some(b) = it.next() {
                                next.push(self.cpu_reduce_combine(a, b, from, f, w));
                            } else {
                                next.push(a);
                            }
                        }
                        vecs = next;
                    }
                    let v = vecs.pop().expect("reduced vector");
                    let mut lanes: Vec<Arc<UOp>> = (0..w as usize).map(|k| elem(&v, k, w as usize)).collect();
                    while lanes.len() > 1 {
                        let mut next = Vec::with_capacity(lanes.len().div_ceil(2));
                        let mut it = lanes.into_iter();
                        while let Some(a) = it.next() {
                            if let Some(b) = it.next() {
                                next.push(self.cpu_reduce_combine(a, b, from, f, 1));
                            } else {
                                next.push(a);
                            }
                        }
                        lanes = next;
                    }
                    self.reg_store(dst, jd, vec![lanes.pop().expect("reduced scalar")]);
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
}
