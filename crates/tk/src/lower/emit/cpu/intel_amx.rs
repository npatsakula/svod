//! Intel AMX (`x86_amx` `.internal` tile intrinsics) tile orchestration for
//! [`AtomEmit::CpuIntelAmx`], delegating ISA intrinsics to [`svod_cpu::isa::intel_amx`].

use std::sync::Arc;

use svod_cpu::isa::{intel_amx, pack_16b_pair_to_u32};
use svod_dtype::ScalarDType;
use svod_ir::UOp;

use crate::atoms::MmaAtom;
use crate::ir::{Place, ValId};
use crate::layouts::Issue;
use crate::lower::{Result, UnsupportedSnafu};

use super::super::*;

impl Emit<'_> {
    /// Emit Intel AMX palette-1 tile configuration and `ldtilecfg` once at kernel entry.
    pub(super) fn emit_intel_amx_prologue(&mut self) {
        let cfg_buf = self.matrix_pack_buf(2, 16);
        let cfg_ptr = self.access(&cfg_buf, &c32(0), 1);
        let t = self.next_tag();
        self.push(intel_amx::prologue_ldtilecfg(cfg_ptr, t));
    }

    /// Emit `tilerelease` once at kernel exit.
    pub(super) fn emit_intel_amx_epilogue(&mut self) {
        let t = self.next_tag();
        self.push(intel_amx::epilogue_tilerelease(t));
    }

    /// Emit an Intel AMX contraction over arbitrary `rm × rn` `16×16` tiles
    /// (`tdpbf16ps` / `tdpfp16ps` / `tdpbssd`) using `2×2` register-resident
    /// accumulator tiling (`tmm0..tmm3` for C, `tmm4..tmm5` for A, `tmm6..tmm7` for B).
    #[allow(clippy::too_many_arguments)]
    pub(in crate::lower::emit) fn cpu_intel_amx_mma(
        &mut self,
        dst: ValId,
        acc: ValId,
        a: ValId,
        b: ValId,
        a_t: bool,
        b_t: bool,
        atom: &MmaAtom,
        issue: &Issue,
    ) -> Result<()> {
        let [rm, rn] = issue.c.reps;
        let tile = 16i64;
        snafu::ensure!(
            !a_t && atom.m == 16 && atom.n == 16,
            UnsupportedSnafu { what: format!("Intel AMX {rm}×{rn} tiles (a_t={a_t}, b_t={b_t})") }
        );
        let va_dtype = self.value(a).dtype;
        let elem_bytes = va_dtype.bytes() as i64;
        let vnni = 4 / elem_bytes;
        let k_tile = 64 / elem_bytes;
        let bk = self.value(a).shape.cols as i64;
        let bn = self.value(dst).shape.cols as i64;
        let k_blocks = bk / k_tile;
        snafu::ensure!(
            bk % k_tile == 0,
            UnsupportedSnafu { what: format!("Intel AMX bk={bk} not a multiple of {k_tile}") }
        );
        let Some(ops) = intel_amx::ops_for(va_dtype) else {
            return UnsupportedSnafu { what: format!("Intel AMX input dtype {va_dtype:?}") }.fail();
        };

        let a_is_reg = self.value(a).place == Place::Reg;
        let b_is_reg = self.value(b).place == Place::Reg;
        let (a_buf, a_off) = self.matrix_operand_buf(a);
        let (b_buf, b_off) = self.matrix_operand_buf(b);
        let b_pack = self.matrix_pack_buf(1, (k_blocks * rn as i64 * tile * tile) as usize);
        if b_is_reg {
            self.intel_amx_pack_b_vnni_reg(&b_buf, va_dtype, &b_pack, rn as i64, k_blocks, vnni, b_t);
        } else if b_t {
            self.intel_amx_pack_b_vnni(&b_buf, &b_off, va_dtype, &b_pack, rn as i64, k_blocks, bk, vnni);
        } else {
            self.intel_amx_pack_b_vnni_untransposed(&b_buf, &b_off, va_dtype, &b_pack, rn as i64, k_blocks, bn, vnni);
        }

        let a_stride_bytes = if a_is_reg { atom.k as i64 * elem_bytes } else { bk * elem_bytes };
        self.emit_cpu_microtiles(
            acc,
            dst,
            rm,
            rn,
            rm.min(2),
            rn.min(2),
            false,
            |this, i0, rm_cur, j0, rn_cur, acc_buf, dst_buf| {
                let acc_buf = acc_buf.expect("intel amx loads acc");
                let mut acc_ptrs = Vec::with_capacity((rm_cur * rn_cur) as usize);
                let mut dst_ptrs = Vec::with_capacity((rm_cur * rn_cur) as usize);
                for ii in 0..rm_cur {
                    for jj in 0..rn_cur {
                        let c_off = c32(((i0 + ii) * rn + (j0 + jj)) as i64 * tile * tile);
                        acc_ptrs.push(this.access(acc_buf, &c_off, 1));
                        dst_ptrs.push(this.access(dst_buf, &c_off, 1));
                    }
                }
                let mut b_ptrs = Vec::with_capacity((k_blocks * rn_cur as i64) as usize);
                let mut a_ptrs = Vec::with_capacity((k_blocks * rm_cur as i64) as usize);
                for kb in 0..k_blocks {
                    for jj in 0..rn_cur as i64 {
                        let b_word_off = c32((kb * rn as i64 + (j0 as i64 + jj)) * tile * tile);
                        b_ptrs.push(this.access(&b_pack, &b_word_off, 1));
                    }
                    for ii in 0..rm_cur as i64 {
                        let i = i0 as i64 + ii;
                        let a_elem_off = if a_is_reg {
                            c32((i * k_blocks + kb) * tile * k_tile)
                        } else {
                            add(&a_off, &c32(i * tile * bk + kb * k_tile))
                        };
                        a_ptrs.push(this.access(&a_buf, &a_elem_off, 1));
                    }
                }
                let t = this.next_tag();
                this.push(intel_amx::tile_mma_block(
                    ops,
                    rm_cur,
                    rn_cur,
                    k_blocks,
                    a_stride_bytes,
                    &acc_ptrs,
                    &dst_ptrs,
                    &b_ptrs,
                    &a_ptrs,
                    t,
                ));
            },
        );
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn intel_amx_pack_b_vnni_untransposed(
        &mut self,
        b_buf: &Arc<UOp>,
        b_off: &Arc<UOp>,
        dtype: ScalarDType,
        b_pack: &Arc<UOp>,
        rn: i64,
        k_blocks: i64,
        bn: i64,
        vnni: i64,
    ) {
        let tile = 16i64;
        let k_tile = tile * vnni;
        let kb = self.open_range(c32(k_blocks));
        let kb_k = self.hoist(mul(&kb, &c32(k_tile)));
        let kb_rn = self.hoist(mul(&kb, &c32(rn)));
        for j in 0..rn {
            let kr = self.open_range(c32(tile));
            let col = self.open_range(c32(tile));
            let c_abs = add(&c32(j * tile), &col);
            let k_base = add(&kb_k, &mul(&kr, &c32(vnni)));
            let dst_word = add(&mul(&add(&kb_rn, &c32(j)), &c32(tile * tile)), &add(&mul(&kr, &c32(tile)), &col));
            let dst_ptr = self.access(b_pack, &dst_word, 1);
            let t = self.next_tag();
            if dtype.bytes() == 2 {
                let p0 = self.access(b_buf, &add(b_off, &add(&mul(&k_base, &c32(bn)), &c_abs)), 1);
                let p1 = self.access(b_buf, &add(b_off, &add(&mul(&add(&k_base, &c32(1)), &c32(bn)), &c_abs)), 1);
                self.push(pack_16b_pair_to_u32(p0, p1, dst_ptr, t));
            } else {
                let p0 = self.access(b_buf, &add(b_off, &add(&mul(&k_base, &c32(bn)), &c_abs)), 1);
                let p1 = self.access(b_buf, &add(b_off, &add(&mul(&add(&k_base, &c32(1)), &c32(bn)), &c_abs)), 1);
                let p2 = self.access(b_buf, &add(b_off, &add(&mul(&add(&k_base, &c32(2)), &c32(bn)), &c_abs)), 1);
                let p3 = self.access(b_buf, &add(b_off, &add(&mul(&add(&k_base, &c32(3)), &c32(bn)), &c_abs)), 1);
                self.push(intel_amx::pack_i8_quad_to_u32(p0, p1, p2, p3, dst_ptr, t));
            }
            self.close_range(col);
            self.close_range(kr);
        }
        self.close_range(kb);
    }

    #[allow(clippy::too_many_arguments)]
    fn intel_amx_pack_b_vnni(
        &mut self,
        b_buf: &Arc<UOp>,
        b_off: &Arc<UOp>,
        _dtype: ScalarDType,
        b_pack: &Arc<UOp>,
        rn: i64,
        k_blocks: i64,
        bk: i64,
        vnni: i64,
    ) {
        let tile = 16i64;
        let k_tile = tile * vnni;
        let kb = self.open_range(c32(k_blocks));
        let kb_k = self.hoist(mul(&kb, &c32(k_tile)));
        let kb_rn = self.hoist(mul(&kb, &c32(rn)));
        for j in 0..rn {
            let kr = self.open_range(c32(tile));
            let col = self.open_range(c32(tile));
            let n_abs = add(&c32(j * tile), &col);
            let k_base = add(&kb_k, &mul(&kr, &c32(vnni)));
            let src_elem = add(b_off, &add(&mul(&n_abs, &c32(bk)), &k_base));
            let src_ptr = self.access(b_buf, &src_elem, 1);
            let dst_word = add(&mul(&add(&kb_rn, &c32(j)), &c32(tile * tile)), &add(&mul(&kr, &c32(tile)), &col));
            let t = self.next_tag();
            let word = self.push(svod_cpu::isa::simd_dot::load_k_word(src_ptr, 1, t));
            self.mem_store_wide(b_pack, &dst_word, 1, word);
            self.close_range(col);
            self.close_range(kr);
        }
        self.close_range(kb);
    }

    #[allow(clippy::too_many_arguments)]
    fn intel_amx_pack_b_vnni_reg(
        &mut self,
        b_buf: &Arc<UOp>,
        dtype: ScalarDType,
        b_pack: &Arc<UOp>,
        rn: i64,
        k_blocks: i64,
        vnni: i64,
        b_t: bool,
    ) {
        let tile = 16i64;
        let k_tile = tile * vnni;
        let kb = self.open_range(c32(k_blocks));
        let kb_rn = self.hoist(mul(&kb, &c32(rn)));
        for j in 0..rn {
            let tile_base = mul(&add(&c32(j * k_blocks), &kb), &c32(tile * k_tile));
            let kr = self.open_range(c32(tile));
            let col = self.open_range(c32(tile));
            let dst_word = add(&mul(&add(&kb_rn, &c32(j)), &c32(tile * tile)), &add(&mul(&kr, &c32(tile)), &col));
            if b_t {
                let src_elem = add(&tile_base, &add(&mul(&col, &c32(k_tile)), &mul(&kr, &c32(vnni))));
                let src_ptr = self.access(b_buf, &src_elem, 1);
                let t = self.next_tag();
                let word = self.push(svod_cpu::isa::simd_dot::load_k_word(src_ptr, 1, t));
                self.mem_store_wide(b_pack, &dst_word, 1, word);
            } else {
                let k_base = mul(&kr, &c32(vnni));
                let dst_ptr = self.access(b_pack, &dst_word, 1);
                let t = self.next_tag();
                if dtype.bytes() == 2 {
                    let p0 = self.access(b_buf, &add(&tile_base, &add(&mul(&k_base, &c32(tile)), &col)), 1);
                    let p1 =
                        self.access(b_buf, &add(&tile_base, &add(&mul(&add(&k_base, &c32(1)), &c32(tile)), &col)), 1);
                    self.push(pack_16b_pair_to_u32(p0, p1, dst_ptr, t));
                } else {
                    let p0 = self.access(b_buf, &add(&tile_base, &add(&mul(&k_base, &c32(tile)), &col)), 1);
                    let p1 =
                        self.access(b_buf, &add(&tile_base, &add(&mul(&add(&k_base, &c32(1)), &c32(tile)), &col)), 1);
                    let p2 =
                        self.access(b_buf, &add(&tile_base, &add(&mul(&add(&k_base, &c32(2)), &c32(tile)), &col)), 1);
                    let p3 =
                        self.access(b_buf, &add(&tile_base, &add(&mul(&add(&k_base, &c32(3)), &c32(tile)), &col)), 1);
                    self.push(intel_amx::pack_i8_quad_to_u32(p0, p1, p2, p3, dst_ptr, t));
                }
            }
            self.close_range(col);
            self.close_range(kr);
        }
        self.close_range(kb);
    }
}
