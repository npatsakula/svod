//! Rolled SIMD memory copies (chunk fills, loads, stores, and register
//! permutations) for single-lane CPU targets (`wave == 1`).

use smallvec::smallvec;
use svod_dtype::ScalarDType;
use svod_ir::UOp;

use crate::ir::{Axis, Place, ScalarId, ValId};
use crate::layout as frag;
use crate::layouts::{Pick, TileLayout};

use super::super::*;

impl Emit<'_> {
    /// Compact rolled row loop for global → L1d (`Smem`) chunk fills on
    /// single-lane targets.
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
        let max_bytes = self.access_bytes() as i64;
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
        if n_chunks <= 8 {
            for cc in 0..n_chunks {
                let col = c32(cc * wide);
                let (src_off, _) = self.address(s, &Coord::plain(src_row.clone(), col.clone()));
                let gate = self.inside(s, &Coord::plain(row.clone(), col.clone()));
                let (dst_off, _) = self.address(d, &Coord::plain(row.clone(), col));
                let v = self.mem_load(&s.buf, &src_off, wide as u32, gate.as_ref());
                self.mem_store_wide(&d.buf, &dst_off, wide as u32, v);
            }
        } else {
            let cc = self.open_range(c32(n_chunks));
            let col = mul(&cc, &c32(wide));
            let (src_off, _) = self.address(s, &Coord::plain(src_row, col.clone()));
            let gate = self.inside(s, &Coord::plain(row.clone(), col.clone()));
            let (dst_off, _) = self.address(d, &Coord::plain(row.clone(), col));
            let v = self.mem_load(&s.buf, &src_off, wide as u32, gate.as_ref());
            self.mem_store_wide(&d.buf, &dst_off, wide as u32, v);
            self.close_range(cc);
        }
        self.close_range(row);
        true
    }

    /// Compact rolled load for large single-lane register tiles.
    pub(in crate::lower::emit) fn try_cpu_load_regs(
        &mut self,
        dst: ValId,
        s: &View,
        l: &TileLayout,
        l2_only: bool,
    ) -> bool {
        let [fm, fn_] = l.frag_shape();
        if !(self.low.device.target.is_single_lane()
            && !l2_only
            && s.dtype != ScalarDType::Bool
            && l.regs() >= 32
            && self.along(s) == (Axis::Col, true)
            && self.halves(s).is_none()
            && matches!(s.place, Some(Place::Global { period: None, .. } | Place::Smem { .. }))
            && l.frag == frag::row_major_regs(fm, fn_))
        {
            return false;
        }
        let ragged = |w: u32| match &s.place {
            Some(Place::Global { bounds: [_, Some(b)], .. }) => {
                self.along(s).0 == Axis::Col && !multiple_of(self.prog, *b, i64::from(w))
            }
            _ => false,
        };
        let access_bytes = self.access_bytes();
        let [rm, rn] = l.reps;
        if fm == 1 && rn > 4 {
            let cols = rn * fn_;
            let max_w = (access_bytes / s.dtype.bytes() as u32).max(1).min(cols);
            let mut w = max_w;
            while w > 1 && (!cols.is_multiple_of(w) || ragged(w)) {
                w /= 2;
            }
            let dst_buf = self.reg_buf(dst);
            let rr_range = (rm > 1).then(|| self.open_range(c32(rm as i64)));
            let row = rr_range.clone().unwrap_or_else(|| c32(0));
            let cc = self.open_range(c32((cols / w) as i64));
            let col = if w == 1 { cc.clone() } else { mul(&cc, &c32(w as i64)) };
            let (off, gate) = self.address(s, &Coord::plain(row.clone(), col.clone()));
            let v = self.mem_load(&s.buf, &off, w, gate.as_ref());
            let d_off = if rm > 1 { add(&mul(&row, &c32(cols as i64)), &col) } else { col };
            self.mem_store_wide(&dst_buf, &d_off, w, v);
            self.close_range(cc);
            if let Some(rr_range) = rr_range {
                self.close_range(rr_range);
            }
            self.slots.retain(|&(id, _), _| id != dst_buf.id);
            return true;
        }
        let max_w = (access_bytes / s.dtype.bytes() as u32).max(1).min(fn_);
        let mut w = max_w;
        while w > 1 && (!fn_.is_multiple_of(w) || ragged(w)) {
            w /= 2;
        }
        let dst_buf = self.reg_buf(dst);
        let (fm_i, fn_i) = (fm as i64, fn_ as i64);
        let tile_elems = fm_i * fn_i;
        for rr in 0..rm {
            for rc in 0..rn {
                let rep_base = ((rr * rn + rc) as i64) * tile_elems;
                let r = self.open_range(c32(fm_i));
                let row = add(&c32((rr * fm) as i64), &r);
                if w == fn_ {
                    let col = c32((rc * fn_) as i64);
                    let (off, gate) = self.address(s, &Coord::plain(row, col));
                    let v = self.mem_load(&s.buf, &off, w, gate.as_ref());
                    let d_off = add(&c32(rep_base), &mul(&r, &c32(fn_i)));
                    self.mem_store_wide(&dst_buf, &d_off, w, v);
                } else {
                    let cc = self.open_range(c32((fn_ / w) as i64));
                    let c_off = if w == 1 { cc.clone() } else { mul(&cc, &c32(w as i64)) };
                    let col = add(&c32((rc * fn_) as i64), &c_off);
                    let (off, gate) = self.address(s, &Coord::plain(row, col));
                    let v = self.mem_load(&s.buf, &off, w, gate.as_ref());
                    let d_off = add(&c32(rep_base), &add(&mul(&r, &c32(fn_i)), &c_off));
                    self.mem_store_wide(&dst_buf, &d_off, w, v);
                    self.close_range(cc);
                }
                self.close_range(r);
            }
        }
        self.slots.retain(|&(id, _), _| id != dst_buf.id);
        true
    }

    /// Compact rolled store for large single-lane register tiles.
    pub(in crate::lower::emit) fn try_cpu_store_regs(&mut self, d: &View, src: ValId, l: &TileLayout) -> bool {
        let [fm, fn_] = l.frag_shape();
        if !(self.low.device.target.is_single_lane()
            && d.dtype != ScalarDType::Bool
            && l.regs() >= 32
            && self.along(d) == (Axis::Col, true)
            && self.halves(d).is_none()
            && matches!(d.place, Some(Place::Global { period: None, .. } | Place::Smem { .. }))
            && l.frag == frag::row_major_regs(fm, fn_))
        {
            return false;
        }
        let ragged = |w: u32| match &d.place {
            Some(Place::Global { bounds: [_, Some(b)], .. }) => {
                self.along(d).0 == Axis::Col && !multiple_of(self.prog, *b, i64::from(w))
            }
            _ => false,
        };
        let access_bytes = self.access_bytes();
        let [rm, rn] = l.reps;
        if fm == 1 && rn > 4 {
            let cols = rn * fn_;
            let max_w = (access_bytes / d.dtype.bytes() as u32).max(1).min(cols);
            let mut w = max_w;
            while w > 1 && (!cols.is_multiple_of(w) || ragged(w)) {
                w /= 2;
            }
            let src_buf = self.reg_buf(src);
            let rr_range = (rm > 1).then(|| self.open_range(c32(rm as i64)));
            let row = rr_range.clone().unwrap_or_else(|| c32(0));
            let cc = self.open_range(c32((cols / w) as i64));
            let col = if w == 1 { cc.clone() } else { mul(&cc, &c32(w as i64)) };
            let (off, gate) = self.address(d, &Coord::plain(row.clone(), col.clone()));
            let s_off = if rm > 1 { add(&mul(&row, &c32(cols as i64)), &col) } else { col };
            let val = self.mem_load(&src_buf, &s_off, w, None);
            match gate {
                Some(gate) => {
                    let tag = self.next_tag();
                    let if_ = self.push(UOp::if_(gate, smallvec![]).rtag(Some(smallvec![tag as usize])));
                    self.mem_store_wide(&d.buf, &off, w, val);
                    self.push(UOp::endif(if_));
                }
                None => self.mem_store_wide(&d.buf, &off, w, val),
            }
            self.close_range(cc);
            if let Some(rr_range) = rr_range {
                self.close_range(rr_range);
            }
            return true;
        }
        let max_w = (access_bytes / d.dtype.bytes() as u32).max(1).min(fn_);
        let mut w = max_w;
        while w > 1 && (!fn_.is_multiple_of(w) || ragged(w)) {
            w /= 2;
        }
        let src_buf = self.reg_buf(src);
        let (fm_i, fn_i) = (fm as i64, fn_ as i64);
        let tile_elems = fm_i * fn_i;
        for rr in 0..rm {
            for rc in 0..rn {
                let rep_base = ((rr * rn + rc) as i64) * tile_elems;
                let r = self.open_range(c32(fm_i));
                let row = add(&c32((rr * fm) as i64), &r);
                if w == fn_ {
                    let col = c32((rc * fn_) as i64);
                    let (off, gate) = self.address(d, &Coord::plain(row, col));
                    let s_off = add(&c32(rep_base), &mul(&r, &c32(fn_i)));
                    let val = self.mem_load(&src_buf, &s_off, w, None);
                    match gate {
                        Some(gate) => {
                            let tag = self.next_tag();
                            let if_ = self.push(UOp::if_(gate, smallvec![]).rtag(Some(smallvec![tag as usize])));
                            self.mem_store_wide(&d.buf, &off, w, val);
                            self.push(UOp::endif(if_));
                        }
                        None => self.mem_store_wide(&d.buf, &off, w, val),
                    }
                } else {
                    let cc = self.open_range(c32((fn_ / w) as i64));
                    let c_off = if w == 1 { cc.clone() } else { mul(&cc, &c32(w as i64)) };
                    let col = add(&c32((rc * fn_) as i64), &c_off);
                    let (off, gate) = self.address(d, &Coord::plain(row, col));
                    let s_off = add(&c32(rep_base), &add(&mul(&r, &c32(fn_i)), &c_off));
                    let val = self.mem_load(&src_buf, &s_off, w, None);
                    match gate {
                        Some(gate) => {
                            let tag = self.next_tag();
                            let if_ = self.push(UOp::if_(gate, smallvec![]).rtag(Some(smallvec![tag as usize])));
                            self.mem_store_wide(&d.buf, &off, w, val);
                            self.push(UOp::endif(if_));
                        }
                        None => self.mem_store_wide(&d.buf, &off, w, val),
                    }
                    self.close_range(cc);
                }
                self.close_range(r);
            }
        }
        true
    }

    /// Fast single-lane path for pure register permutations (`flip` / `deal` on
    /// `wave == 1`): emits run-batched SIMD vector copies via `cpu_reg_permute`.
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
