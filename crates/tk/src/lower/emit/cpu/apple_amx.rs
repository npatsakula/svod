//! Apple Silicon M1–M3 legacy AMX coprocessor lowering for
//! [`AtomEmit::CpuAppleAmx`].

use std::sync::Arc;

use smallvec::smallvec;
use svod_dtype::{DType, ScalarDType};
use svod_ir::UOp;

use crate::atoms::MmaAtom;
use crate::ir::{Place, Round, ValId};
use crate::layouts::Issue;
use crate::lower::{Result, UnsupportedSnafu};

use super::super::*;

impl Emit<'_> {
    /// Emit `AMX_SET` (`0x00201220`) once at CPU kernel entry when the kernel
    /// uses Apple Silicon legacy AMX.
    pub(super) fn emit_apple_amx_prologue(&mut self) {
        let t = self.next_tag();
        self.push(
            UOp::custom(
                smallvec![],
                "call void asm sideeffect \"nop\\0Anop\\0Anop\\0A.word 0x00201220\", \"~{{memory}}\"()".to_string(),
                DType::Void,
            )
            .rtag(Some(smallvec![t as usize])),
        );
    }

    /// Emit `AMX_CLR` (`0x00201221`) once at CPU kernel exit when the kernel
    /// uses Apple Silicon legacy AMX.
    pub(super) fn emit_apple_amx_epilogue(&mut self) {
        let t = self.next_tag();
        self.push(
            UOp::custom(
                smallvec![],
                "call void asm sideeffect \"nop\\0Anop\\0Anop\\0A.word 0x00201221\", \"~{{memory}}\"()".to_string(),
                DType::Void,
            )
            .rtag(Some(smallvec![t as usize])),
        );
    }

    /// Emit an Apple Silicon M1–M3 legacy AMX contraction over arbitrary
    /// `rm × rn` `16×16` f32 Z-tiles (tiled in chunks of at most 4 tiles).
    /// `AMX_SET` / `AMX_CLR` are hoisted to the kernel prologue/epilogue.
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

        let acc_buf = self.reg_buf(acc);
        let dst_buf = self.reg_buf(dst);

        let rm_c = rm.min(2);
        let rn_c = (4 / rm_c).min(rn);

        // AMX instruction encoding: `0x00201000 | (op << 5) | reg_idx`, where
        // `op`: 0=ldx, 1=ldy, 4=ldz, 5=stz, 12=fma32, 17=set/clr
        // (`AMX_SET=0x00201220`, `AMX_CLR=0x00201221` hoisted to prologue/epilogue).
        let mut i0 = 0u32;
        while i0 < rm {
            let rm_cur = (rm - i0).min(rm_c);
            let mut j0 = 0u32;
            while j0 < rn {
                let rn_cur = (rn - j0).min(rn_c);
                let r = self.open_range(c32(tile));
                for ii in 0..rm_cur {
                    for jj in 0..rn_cur {
                        let cblock = (ii * rn_cur + jj) as i64;
                        let global_tile = ((i0 + ii) * rn + (j0 + jj)) as i64;
                        let off = add(&c32(global_tile * tile * tile), &mul(&r, &c32(tile)));
                        let ptr = self.access(&acc_buf, &off, 1);
                        let z_row = add(&mul(&r, &c32(4)), &c32(cblock));
                        let t = self.next_tag();
                        let code = format!(
                            "%p{t} = ptrtoint ptr {{0}} to i64\n\
                             %zr{t} = zext i32 {{1}} to i64\n\
                             %zs{t} = shl i64 %zr{t}, 56\n\
                             %op{t} = or i64 %p{t}, %zs{t}\n\
                             call void asm sideeffect \"mov x0, $0\\0A.word 0x00201080\", \"r,~{{{{x0}}}},~{{{{memory}}}}\"(i64 %op{t})"
                        );
                        self.push(
                            UOp::custom(smallvec![ptr, z_row], code, DType::Void).rtag(Some(smallvec![t as usize])),
                        );
                    }
                }
                self.close_range(r);

                // In Apple AMX matrix mode, `fma32` computes
                // `Z[4*j + z_row][i] += Y[j] * X[i]` (`Y` = rows, `X` = cols):
                // load `a_pack` into `Y` via `ldy` (`0x00201020`) and `b_pack`
                // into `X` via `ldx` (`0x00201000`).
                let ks = self.open_range(c32(bk));
                for ii in 0..rm_cur as i64 {
                    let off = add(&mul(&ks, &c32(rm as i64 * tile)), &c32((i0 as i64 + ii) * tile));
                    let ptr = self.access(&a_pack, &off, 1);
                    let t = self.next_tag();
                    let reg_bits = (ii as u64) << 56;
                    let code = format!(
                        "%p{t} = ptrtoint ptr {{0}} to i64\n\
                         %op{t} = or i64 %p{t}, {reg_bits}\n\
                         call void asm sideeffect \"mov x0, $0\\0A.word 0x00201020\", \"r,~{{{{x0}}}},~{{{{memory}}}}\"(i64 %op{t})"
                    );
                    self.push(UOp::custom(smallvec![ptr], code, DType::Void).rtag(Some(smallvec![t as usize])));
                }
                for jj in 0..rn_cur as i64 {
                    let off = add(&mul(&ks, &c32(rn as i64 * tile)), &c32((j0 as i64 + jj) * tile));
                    let ptr = self.access(&b_pack, &off, 1);
                    let t = self.next_tag();
                    let reg_bits = (jj as u64) << 56;
                    let code = format!(
                        "%p{t} = ptrtoint ptr {{0}} to i64\n\
                         %op{t} = or i64 %p{t}, {reg_bits}\n\
                         call void asm sideeffect \"mov x0, $0\\0A.word 0x00201000\", \"r,~{{{{x0}}}},~{{{{memory}}}}\"(i64 %op{t})"
                    );
                    self.push(UOp::custom(smallvec![ptr], code, DType::Void).rtag(Some(smallvec![t as usize])));
                }
                for ii in 0..rm_cur {
                    for jj in 0..rn_cur {
                        let cblock = ii * rn_cur + jj;
                        // Bits 0..8 = Y byte offset (`ii*64`), bits 10..18 = X byte offset (`jj*64`), bits 20..25 = Z row.
                        let operand: u64 = ((ii as u64) * 64) | (((jj as u64) * 64) << 10) | ((cblock as u64) << 20);
                        let t = self.next_tag();
                        let code = format!(
                            "call void asm sideeffect \"mov x0, $0\\0A.word 0x00201180\", \"r,~{{{{x0}}}}\"(i64 {operand})"
                        );
                        self.push(UOp::custom(smallvec![], code, DType::Void).rtag(Some(smallvec![t as usize])));
                    }
                }
                self.close_range(ks);

                let r = self.open_range(c32(tile));
                for ii in 0..rm_cur {
                    for jj in 0..rn_cur {
                        let cblock = (ii * rn_cur + jj) as i64;
                        let global_tile = ((i0 + ii) * rn + (j0 + jj)) as i64;
                        let off = add(&c32(global_tile * tile * tile), &mul(&r, &c32(tile)));
                        let ptr = self.access(&dst_buf, &off, 1);
                        let z_row = add(&mul(&r, &c32(4)), &c32(cblock));
                        let t = self.next_tag();
                        let code = format!(
                            "%p{t} = ptrtoint ptr {{0}} to i64\n\
                             %zr{t} = zext i32 {{1}} to i64\n\
                             %zs{t} = shl i64 %zr{t}, 56\n\
                             %op{t} = or i64 %p{t}, %zs{t}\n\
                             call void asm sideeffect \"mov x0, $0\\0A.word 0x002010a0\", \"r,~{{{{x0}}}},~{{{{memory}}}}\"(i64 %op{t})"
                        );
                        self.push(
                            UOp::custom(smallvec![ptr, z_row], code, DType::Void).rtag(Some(smallvec![t as usize])),
                        );
                    }
                }
                self.close_range(r);
                j0 += rn_cur;
            }
            i0 += rm_cur;
        }

        self.slots.retain(|&(id, _), _| id != dst_buf.id);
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
        let s_off = add(src_off, &add(&mul(&r, &c32(cols)), &c));
        let v = self.mem_load(src_buf, &s_off, 1, None);
        let v = if dtype != ScalarDType::Float32 { v.cast(DType::Float32) } else { v };
        let d_off = add(&mul(&c, &c32(rows)), &r);
        self.mem_store_wide(pack_buf, &d_off, 1, v);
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
            let s_off = add(&rep_base, &add(&mul(&r, &c32(fk)), &c));
            let v = self.mem_load(src_buf, &s_off, 1, None);
            let v = if dtype != ScalarDType::Float32 { v.cast(DType::Float32) } else { v };
            let k_abs = add(&mul(&k_rep, &c32(fk)), &c);
            let r_abs = add(&c32(ti * tile), &r);
            let d_off = add(&mul(&k_abs, &c32(rows)), &r_abs);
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
        let s_off = add(src_off, &off);
        let v = self.mem_load(src_buf, &s_off, w, None);
        let v = if dtype != ScalarDType::Float32 {
            self.cpu_cast_vec(v, dtype, ScalarDType::Float32, Round::Nearest, w).expect("amx pack f32 cast")
        } else {
            v
        };
        self.mem_store_wide(pack_buf, &off, w, v);
        self.close_range(i);
    }
}
