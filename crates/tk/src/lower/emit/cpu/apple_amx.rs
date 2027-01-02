//! Apple Silicon M1–M3 legacy AMX coprocessor tile orchestration for
//! [`AtomEmit::CpuAppleAmx`], delegating instruction encodings to
//! [`svod_cpu::isa::apple_amx`].
//!
//! Uses hardware in-AMX `ldz` + `extrv` + `sty` transpose across all widths and
//! dispatches to native generational instructions:
//! - `f32`: `fma32` (`2×2` × `16×16` Z-tiles) + `ldz`/`stz` + `fma32_zero`
//! - `f16` (M1+) and `bf16` (M2+): native `matfp` (`32×32` `f32` interleaved Z)
//!   + `ldzi`/`stzi` + single-instruction Z-zeroing
//! - `bf16` on M1 (`version < 2`): `f32`-cast fallback into `fma32`
//! - `i8 → i32` (M1+): native `matint` (`16×64` `i32` Z with `S2` shuffles)
//!   + `ldz`/`stz` + single-instruction Z-zeroing

use std::sync::Arc;

use svod_cpu::isa::apple_amx;
use svod_dtype::{DType, ScalarDType};
use svod_ir::UOp;

use crate::atoms::{AtomEmit, MmaAtom};
use crate::ir::{Orient, Place, Scalar, ValId};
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
    /// `rm × rn` `16×16` tiles.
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
        version: u8,
    ) -> Result<()> {
        let [rm, rn] = issue.c.reps;
        let tile = 16i64;
        snafu::ensure!(
            !a_t && atom.m == 16 && atom.n == 16,
            UnsupportedSnafu { what: format!("Apple AMX {rm}×{rn} tiles (a_t={a_t}, b_t={b_t})") }
        );
        let va_dtype = self.value(a).dtype;
        let bk = self.value(a).shape.cols as i64;
        let elem_bytes = va_dtype.bytes() as i64;
        let k_tile = 64 / elem_bytes;
        snafu::ensure!(
            bk % k_tile == 0,
            UnsupportedSnafu { what: format!("Apple AMX bk={bk} not a multiple of {k_tile}") }
        );

        // Fast path: explicitly pre-packed global panels `[K, bm|bn]` with Z
        // accumulator tiles kept resident across the entire K reduction.
        if b_t
            && matches!(self.value(a).place, Place::Global { packed: true, .. })
            && matches!(self.value(b).place, Place::Global { packed: true, .. })
        {
            let acc_init = (!self.zero_tiles.contains(&acc)).then(|| self.reg_buf(acc));
            let dst_buf = self.reg_buf(dst);
            self.apple_amx_packed_mma(a, b, acc_init.as_ref(), &dst_buf, None, rm, rn, bk, va_dtype, version)?;
            self.slots.retain(|&(id, _), _| id != dst_buf.id);
            return Ok(());
        }

        let a_is_reg = self.value(a).place == Place::Reg;
        let b_is_reg = self.value(b).place == Place::Reg;
        let (a_buf, a_off) = self.matrix_operand_buf(a);
        let (b_buf, b_off) = self.matrix_operand_buf(b);

        // M1 (version 1) lacks native AMX bf16 `matfp`; cast bf16 inputs to f32
        // and execute through `fma32` so M1 still accelerates bf16 on AMX.
        if va_dtype == ScalarDType::BFloat16 && version < 2 {
            return self.apple_amx_mma_f32_cast(
                dst,
                acc,
                &a_buf,
                &a_off,
                a_is_reg,
                &b_buf,
                &b_off,
                b_is_reg,
                b_t,
                rm,
                rn,
                bk,
                atom.k as i64,
            );
        }

        // Hardware in-AMX `ldz` + `extrv` + `sty` transpose packs each group of
        // `tpg = 4 / elem_bytes` 16-row tiles into `[n_groups, bk, 64B]` (16 f32 words/row).
        let tpg = 4 / elem_bytes;
        let a_groups = (rm as i64 + tpg - 1) / tpg;
        let a_pack = self.matrix_pack_buf(0, (a_groups * bk * tile) as usize);
        self.apple_amx_transpose_tiles(&a_buf, &a_off, a_is_reg, false, &a_pack, rm as i64, bk, elem_bytes);

        let b_direct = !b_t && !b_is_reg && (rn as i64) % tpg == 0;
        let b_pack = if b_direct {
            None
        } else {
            let b_groups = (rn as i64 + tpg - 1) / tpg;
            let buf = self.matrix_pack_buf(1, (b_groups * bk * tile) as usize);
            if b_t || b_is_reg {
                self.apple_amx_transpose_tiles(&b_buf, &b_off, b_is_reg, !b_t, &buf, rn as i64, bk, elem_bytes);
            } else {
                self.apple_amx_pad_b_rows(&b_buf, &b_off, &buf, rn as i64, bk, elem_bytes);
            }
            Some(buf)
        };

        match va_dtype {
            ScalarDType::Float32 => {
                self.apple_amx_exec_fma32(dst, acc, &a_pack, b_pack.as_ref(), &b_buf, &b_off, rm, rn, bk);
                Ok(())
            }
            ScalarDType::Float16 | ScalarDType::BFloat16 => {
                let is_bf16 = va_dtype == ScalarDType::BFloat16;
                self.apple_amx_exec_matfp16(dst, acc, &a_pack, b_pack.as_ref(), &b_buf, &b_off, rm, rn, bk, is_bf16);
                Ok(())
            }
            ScalarDType::Int8 => {
                self.apple_amx_exec_matint8(dst, acc, &a_pack, b_pack.as_ref(), &b_buf, &b_off, rm, rn, bk);
                Ok(())
            }
            other => UnsupportedSnafu { what: format!("Apple AMX input dtype {other:?}") }.fail(),
        }
    }

    /// Hardware in-AMX transpose via `ldz` + `extrv` + `sty`:
    /// packs `[n_tiles * 16, bk]` (from Smem or `Place::Reg`, with `kk_major`
    /// handling `!b_t` Reg B's `[rk, rn]` tile grid) into `[n_groups, bk, 64B]`.
    #[allow(clippy::too_many_arguments)]
    fn apple_amx_transpose_tiles(
        &mut self,
        src_buf: &Arc<UOp>,
        src_off: &Arc<UOp>,
        is_reg: bool,
        kk_major: bool,
        pack_buf: &Arc<UOp>,
        n_tiles: i64,
        bk: i64,
        elem_bytes: i64,
    ) {
        let tile = 16i64;
        let k_tile = 64 / elem_bytes;
        let k_blocks = bk / k_tile;
        let tpg = 4 / elem_bytes;
        let z_stride = elem_bytes;
        let n_groups = (n_tiles + tpg - 1) / tpg;

        for g in 0..n_groups {
            let group_tiles = (n_tiles - g * tpg).min(tpg);
            let kb = self.open_range(c32(k_blocks));
            let kb_k = self.hoist(mul(&kb, &c32(k_tile)));
            for s in 0..group_tiles {
                let ti = g * tpg + s;
                let r = self.open_range(c32(tile));
                let src_elem = if is_reg {
                    let tile_idx =
                        if kk_major { add(&mul(&kb, &c32(n_tiles)), &c32(ti)) } else { add(&c32(ti * k_blocks), &kb) };
                    mul(&add(&mul(&tile_idx, &c32(tile)), &r), &c32(k_tile))
                } else {
                    add(src_off, &add(&mul(&add(&c32(ti * tile), &r), &c32(bk)), &kb_k))
                };
                let ptr = self.access(src_buf, &src_elem, 1);
                let z_row = mul(&add(&c32(s * tile), &r), &c32(z_stride));
                let t = self.next_tag();
                self.push(apple_amx::ldz(ptr, z_row, t));
                self.close_range(r);
            }
            let c = self.open_range(c32(k_tile));
            let t_ex = self.next_tag();
            self.push(apple_amx::extrv_col_to_y(elem_bytes, c.clone(), 0, t_ex));
            let dst_word = mul(&add(&c32(g * bk), &add(&kb_k, &c)), &c32(tile));
            let dst_ptr = self.access(pack_buf, &dst_word, 1);
            let t_st = self.next_tag();
            self.push(apple_amx::sty(dst_ptr, 0, t_st));
            self.close_range(c);
            self.close_range(kb);
        }
    }

    /// Copy narrow untransposed Smem B rows (`rn % tpg != 0`) into 64B-padded
    /// `[n_groups, bk, 64B]` rows so `ldx` never reads past `b_buf`.
    #[allow(clippy::too_many_arguments)]
    fn apple_amx_pad_b_rows(
        &mut self,
        b_buf: &Arc<UOp>,
        b_off: &Arc<UOp>,
        b_pack: &Arc<UOp>,
        rn: i64,
        bk: i64,
        elem_bytes: i64,
    ) {
        let tile = 16i64;
        let tpg = 4 / elem_bytes;
        let n_groups = (rn + tpg - 1) / tpg;
        let bn = rn * tile;
        for g in 0..n_groups {
            let tiles_in_group = (rn - g * tpg).min(tpg);
            let copy_bytes = (tiles_in_group * tile * elem_bytes) as usize;
            let ks = self.open_range(c32(bk));
            let src_elem = add(b_off, &add(&mul(&ks, &c32(bn)), &c32(g * tpg * tile)));
            let src_ptr = self.access(b_buf, &src_elem, 1);
            let dst_word = mul(&add(&c32(g * bk), &ks), &c32(tile));
            let dst_ptr = self.access(b_pack, &dst_word, 1);
            let t = self.next_tag();
            self.push(apple_amx::memcpy_row(dst_ptr, src_ptr, copy_bytes, t));
            self.close_range(ks);
        }
    }

    /// Execute `f32 × f32 → f32` via `fma32` (`2×2` × `16×16` Z-tiles).
    #[allow(clippy::too_many_arguments)]
    fn apple_amx_exec_fma32(
        &mut self,
        dst: ValId,
        acc: ValId,
        a_pack: &Arc<UOp>,
        b_pack: Option<&Arc<UOp>>,
        b_buf: &Arc<UOp>,
        b_off: &Arc<UOp>,
        rm: u32,
        rn: u32,
        bk: i64,
    ) {
        let tile = 16i64;
        let bn = rn as i64 * tile;
        let rm_c = rm.min(2);
        let rn_c = (4 / rm_c).min(rn);
        self.emit_cpu_microtiles(
            acc,
            dst,
            rm,
            rn,
            rm_c,
            rn_c,
            true,
            |this, i0, rm_cur, j0, rn_cur, acc_buf, dst_buf| {
                if let Some(acc_buf) = acc_buf {
                    let r = this.open_range(c32(tile));
                    for ii in 0..rm_cur {
                        for jj in 0..rn_cur {
                            let cblock = (ii * rn_cur + jj) as i64;
                            let global_tile = ((i0 + ii) * rn + (j0 + jj)) as i64;
                            let ptr =
                                this.access(acc_buf, &add(&c32(global_tile * tile * tile), &mul(&r, &c32(tile))), 1);
                            let t = this.next_tag();
                            this.push(apple_amx::ldz(ptr, add(&mul(&r, &c32(4)), &c32(cblock)), t));
                        }
                    }
                    this.close_range(r);
                } else {
                    for cblock in 0..(rm_cur * rn_cur) {
                        let t = this.next_tag();
                        this.push(apple_amx::fma32_zero(cblock, t));
                    }
                }

                let ks = this.open_range(c32(bk));
                for ii in 0..rm_cur as i64 {
                    let word = mul(&add(&c32((i0 as i64 + ii) * bk), &ks), &c32(tile));
                    let ptr = this.access(a_pack, &word, 1);
                    let t = this.next_tag();
                    this.push(apple_amx::ldy(ptr, ii as u64, t));
                }
                for jj in 0..rn_cur as i64 {
                    let ptr = match b_pack {
                        Some(bp) => {
                            let word = mul(&add(&c32((j0 as i64 + jj) * bk), &ks), &c32(tile));
                            this.access(bp, &word, 1)
                        }
                        None => {
                            let elem = add(b_off, &add(&mul(&ks, &c32(bn)), &c32((j0 as i64 + jj) * tile)));
                            this.access(b_buf, &elem, 1)
                        }
                    };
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
                        let t = this.next_tag();
                        this.push(apple_amx::stz(ptr, add(&mul(&r, &c32(4)), &c32(cblock)), t));
                    }
                }
                this.close_range(r);
            },
        );
    }

    /// Execute native `f16`/`bf16 → f32` via `matfp` (`32×32` interleaved Z + `ldzi`/`stzi`).
    #[allow(clippy::too_many_arguments)]
    fn apple_amx_exec_matfp16(
        &mut self,
        dst: ValId,
        acc: ValId,
        a_pack: &Arc<UOp>,
        b_pack: Option<&Arc<UOp>>,
        b_buf: &Arc<UOp>,
        b_off: &Arc<UOp>,
        rm: u32,
        rn: u32,
        bk: i64,
        is_bf16: bool,
    ) {
        let tile = 16i64;
        let bn = rn as i64 * tile;
        self.emit_cpu_microtiles(
            acc,
            dst,
            rm,
            rn,
            rm.min(2),
            rn.min(2),
            true,
            |this, i0, rm_cur, j0, rn_cur, acc_buf, dst_buf| {
                if let Some(acc_buf) = acc_buf {
                    let r = this.open_range(c32(tile));
                    for ii in 0..rm_cur {
                        for jj in 0..rn_cur {
                            let global_tile = ((i0 + ii) * rn + (j0 + jj)) as i64;
                            let ptr =
                                this.access(acc_buf, &add(&c32(global_tile * tile * tile), &mul(&r, &c32(tile))), 1);
                            let row = add(&c32(ii as i64 * tile), &r);
                            let t = this.next_tag();
                            this.push(apple_amx::ldzi(ptr, row, jj as u64, t));
                        }
                    }
                    this.close_range(r);
                } else {
                    let t = this.next_tag();
                    this.push(apple_amx::matfp_16_f32(is_bf16, true, t));
                }

                let a_group = (i0 / 2) as i64;
                let b_group = (j0 / 2) as i64;
                let ks = this.open_range(c32(bk));
                let a_word = mul(&add(&c32(a_group * bk), &ks), &c32(tile));
                let a_ptr = this.access(a_pack, &a_word, 1);
                let ty = this.next_tag();
                this.push(apple_amx::ldy(a_ptr, 0, ty));
                let b_ptr = match b_pack {
                    Some(bp) => {
                        let b_word = mul(&add(&c32(b_group * bk), &ks), &c32(tile));
                        this.access(bp, &b_word, 1)
                    }
                    None => {
                        let elem = add(b_off, &add(&mul(&ks, &c32(bn)), &c32(j0 as i64 * tile)));
                        this.access(b_buf, &elem, 1)
                    }
                };
                let tx = this.next_tag();
                this.push(apple_amx::ldx(b_ptr, 0, tx));
                let tm = this.next_tag();
                this.push(apple_amx::matfp_16_f32(is_bf16, false, tm));
                this.close_range(ks);

                let r = this.open_range(c32(tile));
                for ii in 0..rm_cur {
                    for jj in 0..rn_cur {
                        let global_tile = ((i0 + ii) * rn + (j0 + jj)) as i64;
                        let ptr = this.access(dst_buf, &add(&c32(global_tile * tile * tile), &mul(&r, &c32(tile))), 1);
                        let row = add(&c32(ii as i64 * tile), &r);
                        let t = this.next_tag();
                        this.push(apple_amx::stzi(ptr, row, jj as u64, t));
                    }
                }
                this.close_range(r);
            },
        );
    }

    /// Execute native `i8 × i8 → i32` via `matint` (`16×64` Z + `S2` shuffles + direct `ldz`/`stz`).
    #[allow(clippy::too_many_arguments)]
    fn apple_amx_exec_matint8(
        &mut self,
        dst: ValId,
        acc: ValId,
        a_pack: &Arc<UOp>,
        b_pack: Option<&Arc<UOp>>,
        b_buf: &Arc<UOp>,
        b_off: &Arc<UOp>,
        rm: u32,
        rn: u32,
        bk: i64,
    ) {
        let tile = 16i64;
        let bn = rn as i64 * tile;
        self.emit_cpu_microtiles(
            acc,
            dst,
            rm,
            rn,
            1,
            rn.min(4),
            true,
            |this, i0, _rm_cur, j0, rn_cur, acc_buf, dst_buf| {
                if let Some(acc_buf) = acc_buf {
                    let r = this.open_range(c32(tile));
                    for jj in 0..rn_cur {
                        let global_tile = (i0 * rn + (j0 + jj)) as i64;
                        let ptr = this.access(acc_buf, &add(&c32(global_tile * tile * tile), &mul(&r, &c32(tile))), 1);
                        let t = this.next_tag();
                        this.push(apple_amx::ldz(ptr, add(&mul(&r, &c32(4)), &c32(jj as i64)), t));
                    }
                    this.close_range(r);
                } else {
                    let t = this.next_tag();
                    this.push(apple_amx::matint_i8_i32(0, true, t));
                }

                let a_group = (i0 / 4) as i64;
                let y_off_bytes = u64::from(i0 % 4) * 16;
                let b_group = (j0 / 4) as i64;
                let ks = this.open_range(c32(bk));
                let a_word = mul(&add(&c32(a_group * bk), &ks), &c32(tile));
                let a_ptr = this.access(a_pack, &a_word, 1);
                let ty = this.next_tag();
                this.push(apple_amx::ldy(a_ptr, 0, ty));
                let b_ptr = match b_pack {
                    Some(bp) => {
                        let b_word = mul(&add(&c32(b_group * bk), &ks), &c32(tile));
                        this.access(bp, &b_word, 1)
                    }
                    None => {
                        let elem = add(b_off, &add(&mul(&ks, &c32(bn)), &c32(j0 as i64 * tile)));
                        this.access(b_buf, &elem, 1)
                    }
                };
                let tx = this.next_tag();
                this.push(apple_amx::ldx(b_ptr, 0, tx));
                let tm = this.next_tag();
                this.push(apple_amx::matint_i8_i32(y_off_bytes, false, tm));
                this.close_range(ks);

                let r = this.open_range(c32(tile));
                for jj in 0..rn_cur {
                    let global_tile = (i0 * rn + (j0 + jj)) as i64;
                    let ptr = this.access(dst_buf, &add(&c32(global_tile * tile * tile), &mul(&r, &c32(tile))), 1);
                    let t = this.next_tag();
                    this.push(apple_amx::stz(ptr, add(&mul(&r, &c32(4)), &c32(jj as i64)), t));
                }
                this.close_range(r);
            },
        );
    }

    /// Fused pre-packed Apple AMX contraction storing Z directly into a
    /// contiguous non-ragged row-major `Float32` global view (`c_dst`),
    /// eliminating the `Place::Reg` accumulator stack bounce.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn try_cpu_apple_amx_mma_to_global(
        &mut self,
        c_dst: ValId,
        acc_in: ValId,
        a: ValId,
        b: ValId,
        a_t: bool,
        b_t: bool,
        orient: Orient,
        mma_dst: ValId,
    ) -> Result<bool> {
        let (va, vd, vc) = (self.value(a).clone(), self.value(mma_dst).clone(), self.value(c_dst).clone());
        let Some(atom) = self.low.device.target.mma_on(self.low.core, va.dtype, vd.dtype).cloned() else {
            return Ok(false);
        };
        let AtomEmit::CpuAppleAmx { version } = atom.emit else {
            return Ok(false);
        };
        if a_t || !b_t || vd.dtype != ScalarDType::Float32 || vc.dtype != ScalarDType::Float32 {
            return Ok(false);
        }
        if !matches!(va.place, Place::Global { packed: true, .. })
            || !matches!(self.value(b).place, Place::Global { packed: true, .. })
        {
            return Ok(false);
        }
        let Place::Global {
            param: pc,
            offset: c_off,
            stride: [s0, s1],
            bounds: [None, None],
            rows: None,
            period: None,
            packed: false,
        } = vc.place
        else {
            return Ok(false);
        };
        if !matches!(self.prog.scalar(s1), Scalar::Const(1)) {
            return Ok(false);
        }
        let bk = va.shape.cols as i64;
        let k_tile = 64 / va.dtype.bytes() as i64;
        if bk % k_tile != 0 || atom.m != 16 || atom.n != 16 {
            return Ok(false);
        }
        let Ok(issue) = atom.issue(orient, self.prog.warp_grid, vd.shape.rows, vd.shape.cols, bk as usize) else {
            return Ok(false);
        };
        let [rm, rn] = issue.c.reps;
        if rm > 2 || rn > 2 || rm * rn > 4 {
            return Ok(false);
        }

        let acc_init = (!self.zero_tiles.contains(&acc_in)).then(|| self.reg_buf(acc_in));
        let c_buf = self.params[pc.index()].clone();
        let c_base = self.sc(c_off);
        let ld = self.sc(s0);
        let dummy_dst = c_buf.clone();
        self.apple_amx_packed_mma(
            a,
            b,
            acc_init.as_ref(),
            &dummy_dst,
            Some((&c_buf, &c_base, &ld)),
            rm,
            rn,
            bk,
            va.dtype,
            version,
        )?;
        Ok(true)
    }

    /// Execute a full-K pre-packed Apple AMX contraction over global `[K, bm|bn]`
    /// panels, storing either to tiled `Place::Reg` `dst_buf` or directly to
    /// strided row-major `Float32` global output `direct_c = Some((buf, base, ld))`.
    #[allow(clippy::too_many_arguments)]
    fn apple_amx_packed_mma(
        &mut self,
        a: ValId,
        b: ValId,
        acc_init: Option<&Arc<UOp>>,
        dst_buf: &Arc<UOp>,
        direct_c: Option<(&Arc<UOp>, &Arc<UOp>, &Arc<UOp>)>,
        rm: u32,
        rn: u32,
        bk: i64,
        va_dtype: ScalarDType,
        version: u8,
    ) -> Result<()> {
        let tile = 16i64;
        let (Place::Global { param: pa, offset: a_off, .. }, Place::Global { param: pb, offset: b_off, .. }) =
            (self.value(a).place.clone(), self.value(b).place.clone())
        else {
            unreachable!("packed Apple AMX operands are global views");
        };
        let (a_buf, b_buf) = (self.params[pa.index()].clone(), self.params[pb.index()].clone());
        let (a_base, b_base) = (self.sc(a_off), self.sc(b_off));
        let (bm, bn) = (rm as i64 * tile, rn as i64 * tile);

        match va_dtype {
            ScalarDType::Float32 => {
                snafu::ensure!(rm * rn <= 4, UnsupportedSnafu { what: format!("packed Apple AMX f32 {rm}×{rn}") });
                if let Some(acc_buf) = acc_init {
                    let r = self.open_range(c32(tile));
                    for ii in 0..rm {
                        for jj in 0..rn {
                            let cblock = (ii * rn + jj) as i64;
                            let ptr = self.access(acc_buf, &add(&c32(cblock * tile * tile), &mul(&r, &c32(tile))), 1);
                            let t = self.next_tag();
                            self.push(apple_amx::ldz(ptr, add(&mul(&r, &c32(4)), &c32(cblock)), t));
                        }
                    }
                    self.close_range(r);
                } else {
                    for cblock in 0..(rm * rn) {
                        let t = self.next_tag();
                        self.push(apple_amx::fma32_zero(cblock, t));
                    }
                }

                // K is a multiple of 16, so unroll by 2 using Y[0..2*rm] and X[0..2*rn].
                let ks = self.open_unrollable_range(c32(bk / 2));
                let k0 = self.hoist(mul(&ks, &c32(2)));
                for u in 0..2i64 {
                    let ku = if u == 0 { k0.clone() } else { add(&k0, &c32(u)) };
                    let a_row = add(&a_base, &mul(&ku, &c32(bm)));
                    let b_row = add(&b_base, &mul(&ku, &c32(bn)));
                    let y_off = u as u32 * rm;
                    let x_off = u as u32 * rn;
                    for ii in 0..rm {
                        let ptr = self.ro_ptr(&a_buf, &add(&a_row, &c32(ii as i64 * tile)));
                        let t = self.next_tag();
                        self.push(apple_amx::ldy(ptr, u64::from(y_off + ii), t));
                    }
                    for jj in 0..rn {
                        let ptr = self.ro_ptr(&b_buf, &add(&b_row, &c32(jj as i64 * tile)));
                        let t = self.next_tag();
                        self.push(apple_amx::ldx(ptr, u64::from(x_off + jj), t));
                    }
                    for ii in 0..rm {
                        for jj in 0..rn {
                            let t = self.next_tag();
                            self.push(apple_amx::fma32(y_off + ii, x_off + jj, ii * rn + jj, t));
                        }
                    }
                }
                self.close_range(ks);

                let r = self.open_range(c32(tile));
                for ii in 0..rm {
                    for jj in 0..rn {
                        let cblock = (ii * rn + jj) as i64;
                        let ptr = match direct_c {
                            Some((c_buf, c_base, ld)) => {
                                let row_off = add(c_base, &mul(&add(&c32(ii as i64 * tile), &r), ld));
                                self.access(c_buf, &add(&row_off, &c32(jj as i64 * tile)), 1)
                            }
                            None => self.access(dst_buf, &add(&c32(cblock * tile * tile), &mul(&r, &c32(tile))), 1),
                        };
                        let t = self.next_tag();
                        self.push(apple_amx::stz(ptr, add(&mul(&r, &c32(4)), &c32(cblock)), t));
                    }
                }
                self.close_range(r);
                Ok(())
            }
            ScalarDType::Float16 | ScalarDType::BFloat16 if va_dtype == ScalarDType::Float16 || version >= 2 => {
                snafu::ensure!(
                    rm <= 2 && rn <= 2,
                    UnsupportedSnafu { what: format!("packed Apple AMX matfp {rm}×{rn}") }
                );
                let is_bf16 = va_dtype == ScalarDType::BFloat16;
                if let Some(acc_buf) = acc_init {
                    let r = self.open_range(c32(tile));
                    for ii in 0..rm {
                        for jj in 0..rn {
                            let global_tile = (ii * rn + jj) as i64;
                            let ptr =
                                self.access(acc_buf, &add(&c32(global_tile * tile * tile), &mul(&r, &c32(tile))), 1);
                            let row = add(&c32(ii as i64 * tile), &r);
                            let t = self.next_tag();
                            self.push(apple_amx::ldzi(ptr, row, jj as u64, t));
                        }
                    }
                    self.close_range(r);
                } else {
                    let t = self.next_tag();
                    self.push(apple_amx::matfp_16_f32(is_bf16, true, t));
                }

                if rm == 2 && rn == 2 {
                    // Exact 64B rows for both A and B; K % 32 == 0 so unroll by 4 across Y[0..4], X[0..4].
                    let ks = self.open_unrollable_range(c32(bk / 4));
                    let k0 = self.hoist(mul(&ks, &c32(4)));
                    for u in 0..4i64 {
                        let ku = if u == 0 { k0.clone() } else { add(&k0, &c32(u)) };
                        let a_ptr = self.ro_ptr(&a_buf, &add(&a_base, &mul(&ku, &c32(bm))));
                        let b_ptr = self.ro_ptr(&b_buf, &add(&b_base, &mul(&ku, &c32(bn))));
                        let ty = self.next_tag();
                        self.push(apple_amx::ldy(a_ptr, u as u64, ty));
                        let tx = self.next_tag();
                        self.push(apple_amx::ldx(b_ptr, u as u64, tx));
                    }
                    for u in 0..4u64 {
                        let tm = self.next_tag();
                        self.push(apple_amx::matfp_16_f32_regs(is_bf16, u, u, false, tm));
                    }
                    self.close_range(ks);
                } else {
                    // Narrow panel (`bm == 16` or `bn == 16` -> 32B/row): steps `0..bk-1`
                    // safely read 64B (upper 32B ignored); step `bk-1` pads into 64B scratch.
                    let ks = self.open_range(c32(bk - 1));
                    let a_ptr = self.ro_ptr(&a_buf, &add(&a_base, &mul(&ks, &c32(bm))));
                    let b_ptr = self.ro_ptr(&b_buf, &add(&b_base, &mul(&ks, &c32(bn))));
                    let ty = self.next_tag();
                    self.push(apple_amx::ldy(a_ptr, 0, ty));
                    let tx = self.next_tag();
                    self.push(apple_amx::ldx(b_ptr, 0, tx));
                    let tm = self.next_tag();
                    self.push(apple_amx::matfp_16_f32(is_bf16, false, tm));
                    self.close_range(ks);

                    let k_last = c32(bk - 1);
                    let a_last_src = self.ro_ptr(&a_buf, &add(&a_base, &mul(&k_last, &c32(bm))));
                    let a_last_ptr = if rm == 1 {
                        let sc = self.matrix_pack_buf(0, 16);
                        let sp = self.access(&sc, &c32(0), 1);
                        let tc = self.next_tag();
                        self.push(apple_amx::memcpy_row(sp.clone(), a_last_src, 32, tc));
                        sp
                    } else {
                        a_last_src
                    };
                    let b_last_src = self.ro_ptr(&b_buf, &add(&b_base, &mul(&k_last, &c32(bn))));
                    let b_last_ptr = if rn == 1 {
                        let sc = self.matrix_pack_buf(1, 16);
                        let sp = self.access(&sc, &c32(0), 1);
                        let tc = self.next_tag();
                        self.push(apple_amx::memcpy_row(sp.clone(), b_last_src, 32, tc));
                        sp
                    } else {
                        b_last_src
                    };
                    let ty = self.next_tag();
                    self.push(apple_amx::ldy(a_last_ptr, 0, ty));
                    let tx = self.next_tag();
                    self.push(apple_amx::ldx(b_last_ptr, 0, tx));
                    let tm = self.next_tag();
                    self.push(apple_amx::matfp_16_f32(is_bf16, false, tm));
                }

                let r = self.open_range(c32(tile));
                for ii in 0..rm {
                    for jj in 0..rn {
                        let global_tile = (ii * rn + jj) as i64;
                        let ptr = match direct_c {
                            Some((c_buf, c_base, ld)) => {
                                let row_off = add(c_base, &mul(&add(&c32(ii as i64 * tile), &r), ld));
                                self.access(c_buf, &add(&row_off, &c32(jj as i64 * tile)), 1)
                            }
                            None => {
                                self.access(dst_buf, &add(&c32(global_tile * tile * tile), &mul(&r, &c32(tile))), 1)
                            }
                        };
                        let row = add(&c32(ii as i64 * tile), &r);
                        let t = self.next_tag();
                        self.push(apple_amx::stzi(ptr, row, jj as u64, t));
                    }
                }
                self.close_range(r);
                Ok(())
            }
            ScalarDType::BFloat16 => {
                // M1 (`version < 2`) packed bf16: cast contiguous 16-element bf16 slices
                // to f32 in 4-wide NEON chunks and keep Z resident in `fma32` across full K.
                snafu::ensure!(rm * rn <= 4, UnsupportedSnafu { what: format!("packed Apple AMX M1 bf16 {rm}×{rn}") });
                if let Some(acc_buf) = acc_init {
                    let r = self.open_range(c32(tile));
                    for ii in 0..rm {
                        for jj in 0..rn {
                            let cblock = (ii * rn + jj) as i64;
                            let ptr = self.access(acc_buf, &add(&c32(cblock * tile * tile), &mul(&r, &c32(tile))), 1);
                            let t = self.next_tag();
                            self.push(apple_amx::ldz(ptr, add(&mul(&r, &c32(4)), &c32(cblock)), t));
                        }
                    }
                    self.close_range(r);
                } else {
                    for cblock in 0..(rm * rn) {
                        let t = self.next_tag();
                        self.push(apple_amx::fma32_zero(cblock, t));
                    }
                }

                let a_tmp = self.matrix_pack_buf(0, bm as usize);
                let b_tmp = self.matrix_pack_buf(1, bn as usize);
                let ks = self.open_range(c32(bk));
                let a_row = add(&a_base, &mul(&ks, &c32(bm)));
                let b_row = add(&b_base, &mul(&ks, &c32(bn)));
                for ii in 0..rm as i64 {
                    for ch in 0..4i64 {
                        let off_s = add(&a_row, &c32(ii * tile + ch * 4));
                        let v = self.mem_load(&a_buf, &off_s, 4, None).cast(DType::Float32.vec(4).expect("vec4"));
                        self.mem_store_wide(&a_tmp, &c32(ii * tile + ch * 4), 4, v);
                    }
                    let ptr = self.access(&a_tmp, &c32(ii * tile), 1);
                    let t = self.next_tag();
                    self.push(apple_amx::ldy(ptr, ii as u64, t));
                }
                for jj in 0..rn as i64 {
                    for ch in 0..4i64 {
                        let off_s = add(&b_row, &c32(jj * tile + ch * 4));
                        let v = self.mem_load(&b_buf, &off_s, 4, None).cast(DType::Float32.vec(4).expect("vec4"));
                        self.mem_store_wide(&b_tmp, &c32(jj * tile + ch * 4), 4, v);
                    }
                    let ptr = self.access(&b_tmp, &c32(jj * tile), 1);
                    let t = self.next_tag();
                    self.push(apple_amx::ldx(ptr, jj as u64, t));
                }
                for ii in 0..rm {
                    for jj in 0..rn {
                        let t = self.next_tag();
                        self.push(apple_amx::fma32(ii, jj, ii * rn + jj, t));
                    }
                }
                self.close_range(ks);

                let r = self.open_range(c32(tile));
                for ii in 0..rm {
                    for jj in 0..rn {
                        let cblock = (ii * rn + jj) as i64;
                        let ptr = match direct_c {
                            Some((c_buf, c_base, ld)) => {
                                let row_off = add(c_base, &mul(&add(&c32(ii as i64 * tile), &r), ld));
                                self.access(c_buf, &add(&row_off, &c32(jj as i64 * tile)), 1)
                            }
                            None => self.access(dst_buf, &add(&c32(cblock * tile * tile), &mul(&r, &c32(tile))), 1),
                        };
                        let t = self.next_tag();
                        self.push(apple_amx::stz(ptr, add(&mul(&r, &c32(4)), &c32(cblock)), t));
                    }
                }
                self.close_range(r);
                Ok(())
            }
            ScalarDType::Int8 => {
                snafu::ensure!(
                    rm <= 2 && rn <= 4 && direct_c.is_none(),
                    UnsupportedSnafu { what: format!("packed Apple AMX i8 {rm}×{rn}") }
                );
                let tail = if bm < 64 || bn < 64 { 3i64.min(bk) } else { 0 };
                for i0 in 0..rm {
                    if let Some(acc_buf) = acc_init {
                        let r = self.open_range(c32(tile));
                        for jj in 0..rn {
                            let global_tile = (i0 * rn + jj) as i64;
                            let ptr =
                                self.access(acc_buf, &add(&c32(global_tile * tile * tile), &mul(&r, &c32(tile))), 1);
                            let t = self.next_tag();
                            self.push(apple_amx::ldz(ptr, add(&mul(&r, &c32(4)), &c32(jj as i64)), t));
                        }
                        self.close_range(r);
                    } else {
                        let t = self.next_tag();
                        self.push(apple_amx::matint_i8_i32(0, true, t));
                    }

                    if bk > tail {
                        let ks = self.open_range(c32(bk - tail));
                        let a_ptr =
                            self.ro_ptr(&a_buf, &add(&a_base, &add(&mul(&ks, &c32(bm)), &c32(i0 as i64 * tile))));
                        let b_ptr = self.ro_ptr(&b_buf, &add(&b_base, &mul(&ks, &c32(bn))));
                        let ty = self.next_tag();
                        self.push(apple_amx::ldy(a_ptr, 0, ty));
                        let tx = self.next_tag();
                        self.push(apple_amx::ldx(b_ptr, 0, tx));
                        let tm = self.next_tag();
                        self.push(apple_amx::matint_i8_i32(0, false, tm));
                        self.close_range(ks);
                    }
                    if tail > 0 {
                        let a_sc = self.matrix_pack_buf(0, 16);
                        let b_sc = self.matrix_pack_buf(1, 16);
                        for tk in (bk - tail)..bk {
                            let a_src = self.ro_ptr(&a_buf, &add(&a_base, &c32(tk * bm + i0 as i64 * tile)));
                            let a_sp = self.access(&a_sc, &c32(0), 1);
                            let tc_a = self.next_tag();
                            self.push(apple_amx::memcpy_row(a_sp.clone(), a_src, 16, tc_a));
                            let b_src = self.ro_ptr(&b_buf, &add(&b_base, &c32(tk * bn)));
                            let b_ptr = if bn < 64 {
                                let b_sp = self.access(&b_sc, &c32(0), 1);
                                let tc_b = self.next_tag();
                                self.push(apple_amx::memcpy_row(b_sp.clone(), b_src, bn as usize, tc_b));
                                b_sp
                            } else {
                                b_src
                            };
                            let ty = self.next_tag();
                            self.push(apple_amx::ldy(a_sp, 0, ty));
                            let tx = self.next_tag();
                            self.push(apple_amx::ldx(b_ptr, 0, tx));
                            let tm = self.next_tag();
                            self.push(apple_amx::matint_i8_i32(0, false, tm));
                        }
                    }

                    let r = self.open_range(c32(tile));
                    for jj in 0..rn {
                        let global_tile = (i0 * rn + jj) as i64;
                        let ptr = self.access(dst_buf, &add(&c32(global_tile * tile * tile), &mul(&r, &c32(tile))), 1);
                        let t = self.next_tag();
                        self.push(apple_amx::stz(ptr, add(&mul(&r, &c32(4)), &c32(jj as i64)), t));
                    }
                    self.close_range(r);
                }
                Ok(())
            }
            other => UnsupportedSnafu { what: format!("packed Apple AMX input dtype {other:?}") }.fail(),
        }
    }

    /// M1 (`version < 2`) `bf16` fallback: software-cast operands to `f32` into
    /// `[n_tiles, bk, 16]` buffers and contract via `fma32`.
    #[allow(clippy::too_many_arguments)]
    fn apple_amx_mma_f32_cast(
        &mut self,
        dst: ValId,
        acc: ValId,
        a_buf: &Arc<UOp>,
        a_off: &Arc<UOp>,
        a_is_reg: bool,
        b_buf: &Arc<UOp>,
        b_off: &Arc<UOp>,
        b_is_reg: bool,
        b_t: bool,
        rm: u32,
        rn: u32,
        bk: i64,
        fk: i64,
    ) -> Result<()> {
        let tile = 16i64;
        let a_pack = self.matrix_pack_buf(0, (rm as i64 * bk * tile) as usize);
        let b_pack = self.matrix_pack_buf(1, (rn as i64 * bk * tile) as usize);
        self.apple_amx_cast_pack(a_buf, a_off, a_is_reg, false, true, &a_pack, rm as i64, bk, fk);
        self.apple_amx_cast_pack(b_buf, b_off, b_is_reg, !b_t, b_t || b_is_reg, &b_pack, rn as i64, bk, fk);
        self.apple_amx_exec_fma32(dst, acc, &a_pack, Some(&b_pack), b_buf, b_off, rm, rn, bk);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn apple_amx_cast_pack(
        &mut self,
        src_buf: &Arc<UOp>,
        src_off: &Arc<UOp>,
        is_reg: bool,
        kk_major: bool,
        transposed: bool,
        pack_buf: &Arc<UOp>,
        n_tiles: i64,
        bk: i64,
        fk: i64,
    ) {
        let tile = 16i64;
        let rk = bk / fk;
        let bn = n_tiles * tile;
        for ti in 0..n_tiles {
            if is_reg {
                let kb = self.open_range(c32(rk));
                let r = self.open_range(c32(tile));
                let c = self.open_range(c32(fk));
                let tile_idx = if kk_major { add(&mul(&kb, &c32(n_tiles)), &c32(ti)) } else { add(&c32(ti * rk), &kb) };
                let src_elem = add(&mul(&tile_idx, &c32(tile * fk)), &add(&mul(&r, &c32(fk)), &c));
                let v = self.mem_load(src_buf, &src_elem, 1, None).cast(DType::Float32);
                let ks = add(&mul(&kb, &c32(fk)), &c);
                let d_off = add(&mul(&add(&c32(ti * bk), &ks), &c32(tile)), &r);
                self.mem_store_wide(pack_buf, &d_off, 1, v);
                self.close_range(c);
                self.close_range(r);
                self.close_range(kb);
            } else {
                let ks = self.open_range(c32(bk));
                let r = self.open_range(c32(tile));
                let src_elem = if transposed {
                    add(src_off, &add(&mul(&add(&c32(ti * tile), &r), &c32(bk)), &ks))
                } else {
                    add(src_off, &add(&mul(&ks, &c32(bn)), &add(&c32(ti * tile), &r)))
                };
                let v = self.mem_load(src_buf, &src_elem, 1, None).cast(DType::Float32);
                let d_off = add(&mul(&add(&c32(ti * bk), &ks), &c32(tile)), &r);
                self.mem_store_wide(pack_buf, &d_off, 1, v);
                self.close_range(r);
                self.close_range(ks);
            }
        }
    }
}
