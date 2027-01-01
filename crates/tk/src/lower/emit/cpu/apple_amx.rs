//! Apple Silicon M1–M3 legacy AMX coprocessor tile orchestration for
//! [`AtomEmit::CpuAppleAmx`], delegating instruction encodings to
//! [`svod_cpu::isa::apple_amx`].

use std::sync::Arc;

use svod_cpu::isa::apple_amx;
use svod_dtype::{DType, ScalarDType};
use svod_ir::UOp;

use crate::atoms::MmaAtom;
use crate::ir::{Place, ValId};
use crate::layouts::Issue;
use crate::lower::{Result, UnsupportedSnafu};

use super::super::*;

impl Emit<'_> {
    /// Emit `AMX_SET` once at CPU kernel entry when the kernel uses Apple AMX.
    pub(super) fn emit_apple_amx_prologue(&mut self) {
        let t = self.next_tag();
        self.push(apple_amx::prologue_set(t));
    }

    /// Emit `AMX_CLR` once at CPU kernel exit when the kernel uses Apple AMX.
    pub(super) fn emit_apple_amx_epilogue(&mut self) {
        let t = self.next_tag();
        self.push(apple_amx::epilogue_clr(t));
    }

    /// Emit an Apple Silicon M1–M3 legacy AMX contraction over arbitrary
    /// `rm × rn` `16×16` f32 Z-tiles (tiled in chunks of at most 4 tiles).
    #[allow(clippy::too_many_arguments)]
    pub(in crate::lower::emit) fn cpu_apple_amx_mma(
        &mut self,
        dst: ValId,
        acc: ValId,
        a: ValId,
        b: ValId,
        a_t: bool,
        b_t: bool,
        atom: &MmaAtom,
        issue: &Issue,
        _version: u8,
    ) -> Result<()> {
        let [rm, rn] = issue.c.reps;
        let tile = 16i64;
        snafu::ensure!(
            !a_t && atom.m == 16 && atom.n == 16,
            UnsupportedSnafu { what: format!("Apple AMX {rm}×{rn} tiles (a_t={a_t}, b_t={b_t})") }
        );
        let va_dtype = self.value(a).dtype;
        let bk = self.value(a).shape.cols as i64;
        let a_is_reg = self.value(a).place == Place::Reg;
        let b_is_reg = self.value(b).place == Place::Reg;
        let (a_buf, a_off) = self.matrix_operand_buf(a);
        let (b_buf, b_off) = self.matrix_operand_buf(b);
        let a_pack = self.matrix_pack_buf(0, (rm as i64 * tile * bk) as usize);
        let b_pack = self.matrix_pack_buf(1, (rn as i64 * tile * bk) as usize);
        if a_is_reg {
            self.cpu_pack_f32_cols_reg(&a_buf, va_dtype, &a_pack, rm as i64, tile, bk / atom.k as i64, atom.k as i64);
        } else {
            self.cpu_pack_f32_cols(&a_buf, &a_off, va_dtype, &a_pack, rm as i64 * tile, bk);
        }
        if b_t {
            if b_is_reg {
                self.cpu_pack_f32_cols_reg(
                    &b_buf,
                    va_dtype,
                    &b_pack,
                    rn as i64,
                    tile,
                    bk / atom.k as i64,
                    atom.k as i64,
                );
            } else {
                self.cpu_pack_f32_cols(&b_buf, &b_off, va_dtype, &b_pack, rn as i64 * tile, bk);
            }
        } else {
            snafu::ensure!(!b_is_reg, UnsupportedSnafu { what: "Apple AMX untransposed Reg B operand" });
            self.cpu_pack_f32_rows(&b_buf, &b_off, va_dtype, &b_pack, bk, rn as i64 * tile);
        }

        let rm_c = rm.min(2);
        let rn_c = (4 / rm_c).min(rn);

        self.emit_cpu_microtiles(
            acc,
            dst,
            rm,
            rn,
            rm_c,
            rn_c,
            false,
            |this, i0, rm_cur, j0, rn_cur, acc_buf, dst_buf| {
                let acc_buf = acc_buf.expect("apple amx loads acc");
                let r = this.open_range(c32(tile));
                for ii in 0..rm_cur {
                    for jj in 0..rn_cur {
                        let cblock = (ii * rn_cur + jj) as i64;
                        let global_tile = ((i0 + ii) * rn + (j0 + jj)) as i64;
                        let ptr = this.access(acc_buf, &add(&c32(global_tile * tile * tile), &mul(&r, &c32(tile))), 1);
                        let z_row = add(&mul(&r, &c32(4)), &c32(cblock));
                        let t = this.next_tag();
                        this.push(apple_amx::ldz(ptr, z_row, t));
                    }
                }
                this.close_range(r);

                let ks = this.open_range(c32(bk));
                for ii in 0..rm_cur as i64 {
                    let off = add(&mul(&ks, &c32(rm as i64 * tile)), &c32((i0 as i64 + ii) * tile));
                    let ptr = this.access(&a_pack, &off, 1);
                    let t = this.next_tag();
                    this.push(apple_amx::ldy(ptr, ii as u64, t));
                }
                for jj in 0..rn_cur as i64 {
                    let off = add(&mul(&ks, &c32(rn as i64 * tile)), &c32((j0 as i64 + jj) * tile));
                    let ptr = this.access(&b_pack, &off, 1);
                    let t = this.next_tag();
                    this.push(apple_amx::ldx(ptr, jj as u64, t));
                }
                for ii in 0..rm_cur {
                    for jj in 0..rn_cur {
                        let t = this.next_tag();
                        this.push(apple_amx::fma32(ii, jj, ii * rn_cur + jj, t));
                    }
                }
                this.close_range(ks);

                let r = this.open_range(c32(tile));
                for ii in 0..rm_cur {
                    for jj in 0..rn_cur {
                        let cblock = (ii * rn_cur + jj) as i64;
                        let global_tile = ((i0 + ii) * rn + (j0 + jj)) as i64;
                        let ptr = this.access(dst_buf, &add(&c32(global_tile * tile * tile), &mul(&r, &c32(tile))), 1);
                        let z_row = add(&mul(&r, &c32(4)), &c32(cblock));
                        let t = this.next_tag();
                        this.push(apple_amx::stz(ptr, z_row, t));
                    }
                }
                this.close_range(r);
            },
        );
        Ok(())
    }

    fn cpu_pack_f32_cols(
        &mut self,
        src_buf: &Arc<UOp>,
        src_off: &Arc<UOp>,
        dtype: ScalarDType,
        pack_buf: &Arc<UOp>,
        rows: i64,
        cols: i64,
    ) {
        let r = self.open_range(c32(rows));
        let c = self.open_range(c32(cols));
        let v = self.mem_load(src_buf, &add(src_off, &add(&mul(&r, &c32(cols)), &c)), 1, None);
        let v = if dtype != ScalarDType::Float32 { v.cast(DType::Float32) } else { v };
        self.mem_store_wide(pack_buf, &add(&mul(&c, &c32(rows)), &r), 1, v);
        self.close_range(c);
        self.close_range(r);
    }

    #[allow(clippy::too_many_arguments)]
    fn cpu_pack_f32_cols_reg(
        &mut self,
        src_buf: &Arc<UOp>,
        dtype: ScalarDType,
        pack_buf: &Arc<UOp>,
        n_tiles: i64,
        tile: i64,
        rk: i64,
        fk: i64,
    ) {
        let rows = n_tiles * tile;
        for ti in 0..n_tiles {
            let k_rep = self.open_range(c32(rk));
            let r = self.open_range(c32(tile));
            let c = self.open_range(c32(fk));
            let rep_base = mul(&add(&c32(ti * rk), &k_rep), &c32(tile * fk));
            let v = self.mem_load(src_buf, &add(&rep_base, &add(&mul(&r, &c32(fk)), &c)), 1, None);
            let v = if dtype != ScalarDType::Float32 { v.cast(DType::Float32) } else { v };
            let d_off = add(&mul(&add(&mul(&k_rep, &c32(fk)), &c), &c32(rows)), &add(&c32(ti * tile), &r));
            self.mem_store_wide(pack_buf, &d_off, 1, v);
            self.close_range(c);
            self.close_range(r);
            self.close_range(k_rep);
        }
    }

    fn cpu_pack_f32_rows(
        &mut self,
        src_buf: &Arc<UOp>,
        src_off: &Arc<UOp>,
        dtype: ScalarDType,
        pack_buf: &Arc<UOp>,
        rows: i64,
        cols: i64,
    ) {
        let total = rows * cols;
        let w: u32 = if cols % 4 == 0 && total % 4 == 0 { 4 } else { 1 };
        let i = self.open_range(c32(total / i64::from(w)));
        let off = if w == 1 { i.clone() } else { mul(&i, &c32(i64::from(w))) };
        let v = self.mem_load(src_buf, &add(src_off, &off), w, None);
        let v = if dtype != ScalarDType::Float32 { v.cast(DType::Float32) } else { v };
        self.mem_store_wide(pack_buf, &off, w, v);
        self.close_range(i);
    }
}
