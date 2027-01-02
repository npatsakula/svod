//! ARM SME / SME2 (`fmopa` / `bfmopa` / `smopa`) hardware matrix-tile lowering
//! for [`AtomEmit::CpuArmSme`] (`Float32`, `Float16`, `BFloat16`, `Int8`).
//!
//! Self-contained: emits its own LLVM `declare ...`, `; fn_attr:`, and minimal
//! `; target_feature:` directives so `svod-codegen` stays completely
//! ISA-agnostic and `svod-cpu` merges base node + platform ABI features
//! automatically.

use std::fmt::Write;
use std::sync::Arc;

use smallvec::smallvec;
use svod_dtype::{DType, ScalarDType};
use svod_ir::UOp;

use crate::atoms::{AtomEmit, MmaAtom};
use crate::ir::{Orient, Place, Scalar, ValId};
use crate::layouts::Issue;
use crate::lower::{Result, UnsupportedSnafu};

use super::super::*;

/// Emit ARM SME function-level LLVM directives (`no-builtins`, streaming SVE
/// body, fresh ZA state, fixed `vscale_range`, and minimal ISA
/// `; target_feature:` list).
pub(crate) fn sme_fn_header(svl_bytes: usize, need_bf16: bool, need_fp16: bool) -> String {
    let vscale = (svl_bytes / 16).max(1);
    let mut feats = String::from("+sme");
    if need_bf16 {
        feats.push_str(",+bf16");
    }
    if need_fp16 {
        feats.push_str(",+fullfp16");
    }
    format!(
        "; fn_attr: \"no-builtins\"\n\
         ; fn_attr: \"aarch64_pstate_sm_body\"\n\
         ; fn_attr: \"aarch64_new_za\"\n\
         ; fn_attr: vscale_range({vscale},{vscale})\n\
         ; target_feature: {feats}\n"
    )
}

struct SmeOps {
    pg_ty: &'static str,
    ptrue: &'static str,
    ptrue_decl: &'static str,
    vec_ty: &'static str,
    mopa_fn: &'static str,
    mopa_decl: &'static str,
    zip_sfx: &'static str,
    zip_decls: &'static str,
}

fn sme_ops_for(dtype: ScalarDType) -> Result<SmeOps> {
    match dtype {
        ScalarDType::Float32 => Ok(SmeOps {
            pg_ty: "<vscale x 4 x i1>",
            ptrue: "@llvm.aarch64.sve.ptrue.nxv4i1(i32 31)",
            ptrue_decl: "declare <vscale x 4 x i1> @llvm.aarch64.sve.ptrue.nxv4i1(i32)\n",
            vec_ty: "<vscale x 4 x float>",
            mopa_fn: "@llvm.aarch64.sme.mopa.nxv4f32",
            mopa_decl: "declare void @llvm.aarch64.sme.mopa.nxv4f32(i32, <vscale x 4 x i1>, <vscale x 4 x i1>, <vscale x 4 x float>, <vscale x 4 x float>)\n",
            zip_sfx: "",
            zip_decls: "",
        }),
        ScalarDType::Float16 => Ok(SmeOps {
            pg_ty: "<vscale x 8 x i1>",
            ptrue: "@llvm.aarch64.sve.ptrue.nxv8i1(i32 31)",
            ptrue_decl: "declare <vscale x 8 x i1> @llvm.aarch64.sve.ptrue.nxv8i1(i32)\n",
            vec_ty: "<vscale x 8 x half>",
            mopa_fn: "@llvm.aarch64.sme.mopa.wide.nxv8f16",
            mopa_decl: "declare void @llvm.aarch64.sme.mopa.wide.nxv8f16(i32, <vscale x 8 x i1>, <vscale x 8 x i1>, <vscale x 8 x half>, <vscale x 8 x half>)\n",
            zip_sfx: "nxv8f16",
            zip_decls: concat!(
                "declare <vscale x 8 x half> @llvm.aarch64.sve.zip1.nxv8f16(<vscale x 8 x half>, <vscale x 8 x half>)\n",
                "declare <vscale x 8 x half> @llvm.aarch64.sve.zip2.nxv8f16(<vscale x 8 x half>, <vscale x 8 x half>)\n",
            ),
        }),
        ScalarDType::BFloat16 => Ok(SmeOps {
            pg_ty: "<vscale x 8 x i1>",
            ptrue: "@llvm.aarch64.sve.ptrue.nxv8i1(i32 31)",
            ptrue_decl: "declare <vscale x 8 x i1> @llvm.aarch64.sve.ptrue.nxv8i1(i32)\n",
            vec_ty: "<vscale x 8 x bfloat>",
            mopa_fn: "@llvm.aarch64.sme.mopa.wide.nxv8bf16",
            mopa_decl: "declare void @llvm.aarch64.sme.mopa.wide.nxv8bf16(i32, <vscale x 8 x i1>, <vscale x 8 x i1>, <vscale x 8 x bfloat>, <vscale x 8 x bfloat>)\n",
            zip_sfx: "nxv8bf16",
            zip_decls: concat!(
                "declare <vscale x 8 x bfloat> @llvm.aarch64.sve.zip1.nxv8bf16(<vscale x 8 x bfloat>, <vscale x 8 x bfloat>)\n",
                "declare <vscale x 8 x bfloat> @llvm.aarch64.sve.zip2.nxv8bf16(<vscale x 8 x bfloat>, <vscale x 8 x bfloat>)\n",
            ),
        }),
        ScalarDType::Int8 => Ok(SmeOps {
            pg_ty: "<vscale x 16 x i1>",
            ptrue: "@llvm.aarch64.sve.ptrue.nxv16i1(i32 31)",
            ptrue_decl: "declare <vscale x 16 x i1> @llvm.aarch64.sve.ptrue.nxv16i1(i32)\n",
            vec_ty: "<vscale x 16 x i8>",
            mopa_fn: "@llvm.aarch64.sme.smopa.wide.nxv16i8",
            mopa_decl: "declare void @llvm.aarch64.sme.smopa.wide.nxv16i8(i32, <vscale x 16 x i1>, <vscale x 16 x i1>, <vscale x 16 x i8>, <vscale x 16 x i8>)\n",
            zip_sfx: "",
            zip_decls: "",
        }),
        other => UnsupportedSnafu { what: format!("ARM SME input dtype {other:?}") }.fail(),
    }
}

const DECL_PTRUE_NXV4: &str = "declare <vscale x 4 x i1> @llvm.aarch64.sve.ptrue.nxv4i1(i32)\n";
const DECL_SME_ZERO: &str = "declare void @llvm.aarch64.sme.zero(i32)\n";
const DECL_SME_LD1W_H: &str = "declare void @llvm.aarch64.sme.ld1w.horiz(<vscale x 4 x i1>, ptr, i32, i32)\n";
const DECL_SME_ST1W_H: &str = "declare void @llvm.aarch64.sme.st1w.horiz(<vscale x 4 x i1>, ptr, i32, i32)\n";
const DECL_SME_ST1W_V: &str = "declare void @llvm.aarch64.sme.st1w.vert(<vscale x 4 x i1>, ptr, i32, i32)\n";

impl Emit<'_> {
    /// Emit an ARM SME (`fmopa` / `bfmopa` / `smopa`) contraction over arbitrary
    /// `rm × rn` ZA tiles (tiled in chunks of at most 4 hardware ZA tiles
    /// `za0.s..za3.s`).
    #[allow(clippy::too_many_arguments)]
    pub(in crate::lower::emit) fn cpu_arm_sme_mma(
        &mut self,
        dst: ValId,
        acc: ValId,
        a: ValId,
        b: ValId,
        a_t: bool,
        b_t: bool,
        atom: &MmaAtom,
        issue: &Issue,
        svl_bytes: u32,
    ) -> Result<()> {
        let tile = (svl_bytes / 4) as i64;
        let align = svl_bytes.min(64);
        let [rm, rn] = issue.c.reps;
        snafu::ensure!(!a_t, UnsupportedSnafu { what: format!("ARM SME {rm}×{rn} tiles (a_t={a_t}, b_t={b_t})") });
        let va_dtype = self.value(a).dtype;
        let elem_bytes = va_dtype.bytes() as i64;
        let k_per_step = 4 / elem_bytes; // 1 for f32, 2 for f16/bf16, 4 for i8
        let bk = self.value(a).shape.cols as i64;
        let bn = self.value(dst).shape.cols as i64;
        let k_steps = bk / k_per_step;
        let k_blocks = k_steps / tile;
        snafu::ensure!(
            bk % (tile * k_per_step) == 0 && atom.m as i64 == tile && atom.n as i64 == tile,
            UnsupportedSnafu { what: format!("ARM SME bk={bk} not a multiple of {}", tile * k_per_step) }
        );

        let ops = sme_ops_for(va_dtype)?;
        let header =
            sme_fn_header(svl_bytes as usize, va_dtype == ScalarDType::BFloat16, va_dtype == ScalarDType::Float16);

        // Fast path: explicitly pre-packed global panels `[k_steps, rm|rn, tile * k_per_step]`.
        if b_t
            && rm * rn <= 4
            && matches!(self.value(a).place, Place::Global { packed: true, .. })
            && matches!(self.value(b).place, Place::Global { packed: true, .. })
        {
            let acc_init = (!self.zero_tiles.contains(&acc)).then(|| self.reg_buf(acc));
            self.sme_packed_fmopa_loop(
                a,
                b,
                acc_init.as_ref(),
                rm,
                rn,
                tile,
                k_steps,
                k_per_step,
                va_dtype,
                svl_bytes,
            )?;
            let dst_buf = self.reg_buf(dst);
            self.sme_store_acc_chunk(&dst_buf, rn, 0, rm, 0, rn, tile);
            self.slots.retain(|&(id, _), _| id != dst_buf.id);
            return Ok(());
        }

        let a_is_reg = self.value(a).place == Place::Reg;
        let b_is_reg = self.value(b).place == Place::Reg;
        let (a_buf, a_off) = self.matrix_operand_buf(a);
        let (b_buf, b_off) = self.matrix_operand_buf(b);
        let a_pack = self.matrix_pack_buf(0, (rm as i64 * tile * k_steps) as usize);

        if a_is_reg {
            let fk = atom.k as i64;
            let rk = bk / fk;
            self.sme_pack_operand_reg(&a_buf, &a_pack, rm as i64, tile, rk, fk, k_per_step, &header);
        } else {
            self.sme_pack_operand(&a_buf, &a_off, &a_pack, rm as i64, tile, k_blocks, bk, k_per_step, &header);
        }

        let b_direct_f32 = !b_t && !b_is_reg && k_per_step == 1;
        let b_direct_zip = !b_t && !b_is_reg && k_per_step == 2 && rn.is_multiple_of(2);
        let b_pack = if !b_direct_f32 && !b_direct_zip {
            let buf = self.matrix_pack_buf(1, (rn as i64 * tile * k_steps) as usize);
            if b_t {
                if b_is_reg {
                    let fk = atom.k as i64;
                    let rk = bk / fk;
                    self.sme_pack_operand_reg(&b_buf, &buf, rn as i64, tile, rk, fk, k_per_step, &header);
                } else {
                    self.sme_pack_operand(&b_buf, &b_off, &buf, rn as i64, tile, k_blocks, bk, k_per_step, &header);
                }
            } else {
                snafu::ensure!(
                    !b_is_reg && k_per_step == 2,
                    UnsupportedSnafu { what: "ARM SME untransposed non-16-bit B operand" }
                );
                self.sme_pack_b_untransposed_16(&b_buf, &b_off, &buf, rn as i64, tile, k_steps, bn);
            }
            Some(buf)
        } else {
            None
        };

        let rm_c = if b_direct_zip && rn >= 2 && rm >= 2 { 2 } else { rm.min(2) };
        let mut rn_c = (4 / rm_c).min(rn);
        if b_direct_zip && rn_c > 1 && !rn_c.is_multiple_of(2) {
            rn_c -= 1;
        }
        let is_zero_acc = self.zero_tiles.contains(&acc);
        let acc_buf = (!is_zero_acc).then(|| self.reg_buf(acc));
        let dst_buf = self.reg_buf(dst);

        let mut i0 = 0u32;
        while i0 < rm {
            let rm_cur = (rm - i0).min(rm_c);
            let mut j0 = 0u32;
            while j0 < rn {
                let rn_cur = (rn - j0).min(rn_c);
                if let Some(ref acc_buf) = acc_buf {
                    self.sme_load_acc_chunk(acc_buf, rn, i0, rm_cur, j0, rn_cur, tile, &header);
                } else {
                    let tz = self.next_tag();
                    self.push(
                        UOp::custom(
                            smallvec![],
                            format!("{header}{DECL_SME_ZERO}call void @llvm.aarch64.sme.zero(i32 255)"),
                            DType::Void,
                        )
                        .rtag(Some(smallvec![tz as usize])),
                    );
                }

                let ks = self.open_range(c32(k_steps));
                let mut deps = smallvec::SmallVec::with_capacity((rm_cur + rn_cur * 2) as usize);
                for ii in 0..rm_cur as i64 {
                    let off = add(&mul(&ks, &c32(rm as i64 * tile)), &c32((i0 as i64 + ii) * tile));
                    deps.push(self.access(&a_pack, &off, 1));
                }
                let tag = self.next_tag();
                let zip_decls = if b_direct_zip { ops.zip_decls } else { "" };
                let mut code = format!(
                    "{header}{}{}{zip_decls}%pg{tag} = call {} {}\n",
                    ops.ptrue_decl, ops.mopa_decl, ops.pg_ty, ops.ptrue
                );
                for ii in 0..rm_cur {
                    let _ = writeln!(code, "%za{tag}_{ii} = load {}, ptr {{{ii}}}, align {align}", ops.vec_ty);
                }
                if let Some(ref b_pack) = b_pack {
                    for jj in 0..rn_cur as i64 {
                        let off = add(&mul(&ks, &c32(rn as i64 * tile)), &c32((j0 as i64 + jj) * tile));
                        let arg = deps.len();
                        deps.push(self.access(b_pack, &off, 1));
                        let _ = writeln!(code, "%zb{tag}_{jj} = load {}, ptr {{{arg}}}, align {align}", ops.vec_ty);
                    }
                } else if b_direct_f32 {
                    for jj in 0..rn_cur as i64 {
                        let off = add(&b_off, &add(&mul(&ks, &c32(bn)), &c32((j0 as i64 + jj) * tile)));
                        let arg = deps.len();
                        deps.push(self.access(&b_buf, &off, 1));
                        let _ = writeln!(code, "%zb{tag}_{jj} = load {}, ptr {{{arg}}}, align 16", ops.vec_ty);
                    }
                } else {
                    for pair in 0..(rn_cur / 2) as i64 {
                        let jj = pair * 2;
                        let col = (j0 as i64 + jj) * tile;
                        let row0 = mul(&ks, &c32(2 * bn));
                        let off0 = add(&b_off, &add(&row0, &c32(col)));
                        let off1 = add(&b_off, &add(&add(&row0, &c32(bn)), &c32(col)));
                        let arg0 = deps.len();
                        deps.push(self.access(&b_buf, &off0, 1));
                        let arg1 = deps.len();
                        deps.push(self.access(&b_buf, &off1, 1));
                        let _ = writeln!(
                            code,
                            "%r0_{tag}_{pair} = load {v}, ptr {{{arg0}}}, align 16\n\
                             %r1_{tag}_{pair} = load {v}, ptr {{{arg1}}}, align 16\n\
                             %zb{tag}_{jj} = call {v} @llvm.aarch64.sve.zip1.{z}({v} %r0_{tag}_{pair}, {v} %r1_{tag}_{pair})\n\
                             %zb{tag}_{jj1} = call {v} @llvm.aarch64.sve.zip2.{z}({v} %r0_{tag}_{pair}, {v} %r1_{tag}_{pair})",
                            v = ops.vec_ty,
                            z = ops.zip_sfx,
                            jj1 = jj + 1
                        );
                    }
                }
                for ii in 0..rm_cur {
                    for jj in 0..rn_cur {
                        let cblock = ii * rn_cur + jj;
                        let _ = writeln!(
                            code,
                            "call void {}(i32 {cblock}, {} %pg{tag}, {} %pg{tag}, {} %za{tag}_{ii}, {} %zb{tag}_{jj})",
                            ops.mopa_fn, ops.pg_ty, ops.pg_ty, ops.vec_ty, ops.vec_ty
                        );
                    }
                }
                self.push(UOp::custom(deps, code, DType::Void).rtag(Some(smallvec![tag as usize])));
                self.close_range(ks);

                self.sme_store_acc_chunk(&dst_buf, rn, i0, rm_cur, j0, rn_cur, tile);
                j0 += rn_cur;
            }
            i0 += rm_cur;
        }
        self.slots.retain(|&(id, _), _| id != dst_buf.id);
        Ok(())
    }

    /// Fused pre-packed ARM SME contraction that stores `za0..za{rm*rn-1}`
    /// directly into a contiguous non-ragged row-major `Float32` global view
    /// (`c_dst`), eliminating the `Place::Reg` accumulator stack bounce.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn try_cpu_arm_sme_mma_to_global(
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
        let AtomEmit::CpuArmSme { svl_bytes, .. } = atom.emit else {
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
        let tile = (svl_bytes / 4) as i64;
        let elem_bytes = va.dtype.bytes() as i64;
        let k_per_step = 4 / elem_bytes;
        let bk = va.shape.cols as i64;
        let k_steps = bk / k_per_step;
        if bk % (tile * k_per_step) != 0 || atom.m as i64 != tile || atom.n as i64 != tile {
            return Ok(false);
        }
        let Ok(issue) = atom.issue(orient, self.prog.warp_grid, vd.shape.rows, vd.shape.cols, bk as usize) else {
            return Ok(false);
        };
        let [rm, rn] = issue.c.reps;
        if rm * rn > 4 {
            return Ok(false);
        }

        let acc_init = (!self.zero_tiles.contains(&acc_in)).then(|| self.reg_buf(acc_in));
        self.sme_packed_fmopa_loop(a, b, acc_init.as_ref(), rm, rn, tile, k_steps, k_per_step, va.dtype, svl_bytes)?;

        let c_buf = self.params[pc.index()].clone();
        let c_base = self.sc(c_off);
        let ld = self.sc(s0);
        let r = self.open_range(c32(tile));
        let mut deps = smallvec::SmallVec::with_capacity((rm * rn) as usize + 1);
        for rr in 0..rm as i64 {
            let row = add(&c32(rr * tile), &r);
            let row_off = add(&c_base, &mul(&row, &ld));
            for rc in 0..rn as i64 {
                let off = add(&row_off, &c32(rc * tile));
                deps.push(self.access(&c_buf, &off, 1));
            }
        }
        let r_arg = (rm * rn) as usize;
        deps.push(r.clone());
        let t = self.next_tag();
        let mut code = format!(
            "{DECL_PTRUE_NXV4}{DECL_SME_ST1W_H}%pg{t} = call <vscale x 4 x i1> @llvm.aarch64.sve.ptrue.nxv4i1(i32 31)\n"
        );
        for cblock in 0..(rm * rn) {
            let _ = writeln!(
                code,
                "call void @llvm.aarch64.sme.st1w.horiz(<vscale x 4 x i1> %pg{t}, ptr {{{cblock}}}, i32 {cblock}, i32 {{{r_arg}}})"
            );
        }
        self.push(UOp::custom(deps, code, DType::Void).rtag(Some(smallvec![t as usize])));
        self.close_range(r);
        Ok(true)
    }

    #[allow(clippy::too_many_arguments)]
    fn sme_packed_fmopa_loop(
        &mut self,
        a: ValId,
        b: ValId,
        acc_init: Option<&Arc<UOp>>,
        rm: u32,
        rn: u32,
        tile: i64,
        k_steps: i64,
        k_per_step: i64,
        va_dtype: ScalarDType,
        svl_bytes: u32,
    ) -> Result<()> {
        let ops = sme_ops_for(va_dtype)?;
        let header =
            sme_fn_header(svl_bytes as usize, va_dtype == ScalarDType::BFloat16, va_dtype == ScalarDType::Float16);
        let align = svl_bytes.min(64);
        let (Place::Global { param: pa, offset: a_off, .. }, Place::Global { param: pb, offset: b_off, .. }) =
            (self.value(a).place.clone(), self.value(b).place.clone())
        else {
            unreachable!("packed SME operands are global views");
        };
        let a_buf = self.params[pa.index()].clone();
        let b_buf = self.params[pb.index()].clone();
        let a_base = self.sc(a_off);
        let b_base = self.sc(b_off);

        if let Some(acc_buf) = acc_init {
            self.sme_load_acc_chunk(acc_buf, rn, 0, rm, 0, rn, tile, &header);
        } else {
            let tz = self.next_tag();
            self.push(
                UOp::custom(
                    smallvec![],
                    format!("{header}{DECL_SME_ZERO}call void @llvm.aarch64.sme.zero(i32 255)"),
                    DType::Void,
                )
                .rtag(Some(smallvec![tz as usize])),
            );
        }

        let unroll = if k_steps % 2 == 0 { 2i64 } else { 1i64 };
        let ks = self.open_unrollable_range(c32(k_steps / unroll));
        let a_stride = rm as i64 * tile * k_per_step;
        let b_stride = rn as i64 * tile * k_per_step;
        let a_off_k = add(&a_base, &mul(&ks, &c32(a_stride * unroll)));
        let b_off_k = add(&b_base, &mul(&ks, &c32(b_stride * unroll)));
        let a_ptr = self.ro_ptr(&a_buf, &a_off_k);
        let b_ptr = self.ro_ptr(&b_buf, &b_off_k);
        let tag = self.next_tag();
        let mut code = format!("{}{}%pg{tag} = call {} {}\n", ops.ptrue_decl, ops.mopa_decl, ops.pg_ty, ops.ptrue);
        for u in 0..unroll {
            for i in 0..rm {
                let vidx = u * rm as i64 + i as i64;
                let ptr_name = if vidx == 0 {
                    "{0}".to_string()
                } else {
                    let p = format!("%ap{tag}_{u}_{i}");
                    let _ = writeln!(code, "{p} = getelementptr inbounds {}, ptr {{0}}, i64 {vidx}", ops.vec_ty);
                    p
                };
                let _ = writeln!(code, "%za{tag}_{u}_{i} = load {}, ptr {ptr_name}, align {align}", ops.vec_ty);
            }
            for j in 0..rn {
                let vidx = u * rn as i64 + j as i64;
                let ptr_name = if vidx == 0 {
                    "{1}".to_string()
                } else {
                    let p = format!("%bp{tag}_{u}_{j}");
                    let _ = writeln!(code, "{p} = getelementptr inbounds {}, ptr {{1}}, i64 {vidx}", ops.vec_ty);
                    p
                };
                let _ = writeln!(code, "%zb{tag}_{u}_{j} = load {}, ptr {ptr_name}, align {align}", ops.vec_ty);
            }
            for i in 0..rm {
                for j in 0..rn {
                    let cblock = i * rn + j;
                    let _ = writeln!(
                        code,
                        "call void {}(i32 {cblock}, {} %pg{tag}, {} %pg{tag}, {} %za{tag}_{u}_{i}, {} %zb{tag}_{u}_{j})",
                        ops.mopa_fn, ops.pg_ty, ops.pg_ty, ops.vec_ty, ops.vec_ty
                    );
                }
            }
        }
        self.push(UOp::custom(smallvec![a_ptr, b_ptr], code, DType::Void).rtag(Some(smallvec![tag as usize])));
        self.close_range(ks);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn sme_pack_operand(
        &mut self,
        src_buf: &Arc<UOp>,
        src_off: &Arc<UOp>,
        pack_buf: &Arc<UOp>,
        n_tiles: i64,
        tile: i64,
        k_blocks: i64,
        bk: i64,
        k_per_step: i64,
        header: &str,
    ) {
        let kb = self.open_range(c32(k_blocks));
        for ti in 0..n_tiles {
            let r = self.open_range(c32(tile));
            let row = add(&c32(ti * tile), &r);
            let col = mul(&kb, &c32(tile * k_per_step));
            let off = add(src_off, &add(&mul(&row, &c32(bk)), &col));
            let src_ptr = self.access(src_buf, &off, 1);
            let t = self.next_tag();
            let code = format!(
                "{header}{DECL_PTRUE_NXV4}{DECL_SME_LD1W_H}\
                 %pg{t} = call <vscale x 4 x i1> @llvm.aarch64.sve.ptrue.nxv4i1(i32 31)\n\
                 call void @llvm.aarch64.sme.ld1w.horiz(<vscale x 4 x i1> %pg{t}, ptr {{0}}, i32 0, i32 {{1}})"
            );
            self.push(UOp::custom(smallvec![src_ptr, r.clone()], code, DType::Void).rtag(Some(smallvec![t as usize])));
            self.close_range(r);

            let s = self.open_range(c32(tile));
            let k_step = add(&mul(&kb, &c32(tile)), &s);
            let pack_off = add(&mul(&k_step, &c32(n_tiles * tile)), &c32(ti * tile));
            let dst_ptr = self.access(pack_buf, &pack_off, 1);
            let t = self.next_tag();
            let code = format!(
                "{DECL_PTRUE_NXV4}{DECL_SME_ST1W_V}\
                 %pg{t} = call <vscale x 4 x i1> @llvm.aarch64.sve.ptrue.nxv4i1(i32 31)\n\
                 call void @llvm.aarch64.sme.st1w.vert(<vscale x 4 x i1> %pg{t}, ptr {{0}}, i32 0, i32 {{1}})"
            );
            self.push(UOp::custom(smallvec![dst_ptr, s.clone()], code, DType::Void).rtag(Some(smallvec![t as usize])));
            self.close_range(s);
        }
        self.close_range(kb);
    }

    #[allow(clippy::too_many_arguments)]
    fn sme_pack_operand_reg(
        &mut self,
        src_buf: &Arc<UOp>,
        pack_buf: &Arc<UOp>,
        n_tiles: i64,
        tile: i64,
        rk: i64,
        fk: i64,
        k_per_step: i64,
        header: &str,
    ) {
        let sub_kblocks = fk / (tile * k_per_step);
        let tile_elems = tile * fk;
        let k_rep = self.open_range(c32(rk));
        for ti in 0..n_tiles {
            for skb in 0..sub_kblocks {
                let rep_base = mul(&add(&c32(ti * rk), &k_rep), &c32(tile_elems));
                let r = self.open_range(c32(tile));
                let off = add(&rep_base, &add(&mul(&r, &c32(fk)), &c32(skb * tile * k_per_step)));
                let src_ptr = self.access(src_buf, &off, 1);
                let t = self.next_tag();
                let code = format!(
                    "{header}{DECL_PTRUE_NXV4}{DECL_SME_LD1W_H}\
                     %pg{t} = call <vscale x 4 x i1> @llvm.aarch64.sve.ptrue.nxv4i1(i32 31)\n\
                     call void @llvm.aarch64.sme.ld1w.horiz(<vscale x 4 x i1> %pg{t}, ptr {{0}}, i32 0, i32 {{1}})"
                );
                self.push(
                    UOp::custom(smallvec![src_ptr, r.clone()], code, DType::Void).rtag(Some(smallvec![t as usize])),
                );
                self.close_range(r);

                let s = self.open_range(c32(tile));
                let kb = add(&mul(&k_rep, &c32(sub_kblocks)), &c32(skb));
                let k_step = add(&mul(&kb, &c32(tile)), &s);
                let pack_off = add(&mul(&k_step, &c32(n_tiles * tile)), &c32(ti * tile));
                let dst_ptr = self.access(pack_buf, &pack_off, 1);
                let t = self.next_tag();
                let code = format!(
                    "{DECL_PTRUE_NXV4}{DECL_SME_ST1W_V}\
                     %pg{t} = call <vscale x 4 x i1> @llvm.aarch64.sve.ptrue.nxv4i1(i32 31)\n\
                     call void @llvm.aarch64.sme.st1w.vert(<vscale x 4 x i1> %pg{t}, ptr {{0}}, i32 0, i32 {{1}})"
                );
                self.push(
                    UOp::custom(smallvec![dst_ptr, s.clone()], code, DType::Void).rtag(Some(smallvec![t as usize])),
                );
                self.close_range(s);
            }
        }
        self.close_range(k_rep);
    }

    #[allow(clippy::too_many_arguments)]
    fn sme_pack_b_untransposed_16(
        &mut self,
        src_buf: &Arc<UOp>,
        src_off: &Arc<UOp>,
        pack_buf: &Arc<UOp>,
        rn: i64,
        tile: i64,
        k_steps: i64,
        bn: i64,
    ) {
        let ks = self.open_range(c32(k_steps));
        for j in 0..rn {
            let col = self.open_range(c32(tile));
            let row0 = mul(&ks, &c32(2 * bn));
            let c_abs = add(&c32(j * tile), &col);
            let off0 = add(src_off, &add(&row0, &c_abs));
            let off1 = add(src_off, &add(&add(&row0, &c32(bn)), &c_abs));
            let p0 = self.access(src_buf, &off0, 1);
            let p1 = self.access(src_buf, &off1, 1);
            let pack_off = add(&mul(&ks, &c32(rn * tile)), &add(&c32(j * tile), &col));
            let dst_ptr = self.access(pack_buf, &pack_off, 1);
            let t = self.next_tag();
            let code = format!(
                "%a{t} = load i16, ptr {{0}}, align 2\n\
                 %b{t} = load i16, ptr {{1}}, align 2\n\
                 %az{t} = zext i16 %a{t} to i32\n\
                 %bz{t} = zext i16 %b{t} to i32\n\
                 %bs{t} = shl i32 %bz{t}, 16\n\
                 %w{t} = or i32 %az{t}, %bs{t}\n\
                 store i32 %w{t}, ptr {{2}}, align 4"
            );
            self.push(UOp::custom(smallvec![p0, p1, dst_ptr], code, DType::Void).rtag(Some(smallvec![t as usize])));
            self.close_range(col);
        }
        self.close_range(ks);
    }

    #[allow(clippy::too_many_arguments)]
    fn sme_load_acc_chunk(
        &mut self,
        acc_buf: &Arc<UOp>,
        rn_total: u32,
        i0: u32,
        rm_cur: u32,
        j0: u32,
        rn_cur: u32,
        tile: i64,
        header: &str,
    ) {
        let tiles = rm_cur * rn_cur;
        let r = self.open_range(c32(tile));
        let mut deps = smallvec::SmallVec::with_capacity(tiles as usize + 1);
        for ii in 0..rm_cur {
            for jj in 0..rn_cur {
                let global_tile = ((i0 + ii) * rn_total + (j0 + jj)) as i64;
                let off = add(&c32(global_tile * tile * tile), &mul(&r, &c32(tile)));
                deps.push(self.access(acc_buf, &off, 1));
            }
        }
        let r_arg = tiles as usize;
        deps.push(r.clone());
        let t = self.next_tag();
        let mut code = format!(
            "{header}{DECL_PTRUE_NXV4}{DECL_SME_LD1W_H}\
             %pg{t} = call <vscale x 4 x i1> @llvm.aarch64.sve.ptrue.nxv4i1(i32 31)\n"
        );
        for cblock in 0..tiles {
            let _ = writeln!(
                code,
                "call void @llvm.aarch64.sme.ld1w.horiz(<vscale x 4 x i1> %pg{t}, ptr {{{cblock}}}, i32 {cblock}, i32 {{{r_arg}}})"
            );
        }
        self.push(UOp::custom(deps, code, DType::Void).rtag(Some(smallvec![t as usize])));
        self.close_range(r);
    }

    #[allow(clippy::too_many_arguments)]
    fn sme_store_acc_chunk(
        &mut self,
        dst_buf: &Arc<UOp>,
        rn_total: u32,
        i0: u32,
        rm_cur: u32,
        j0: u32,
        rn_cur: u32,
        tile: i64,
    ) {
        let tiles = rm_cur * rn_cur;
        let r = self.open_range(c32(tile));
        let mut deps = smallvec::SmallVec::with_capacity(tiles as usize + 1);
        for ii in 0..rm_cur {
            for jj in 0..rn_cur {
                let global_tile = ((i0 + ii) * rn_total + (j0 + jj)) as i64;
                let off = add(&c32(global_tile * tile * tile), &mul(&r, &c32(tile)));
                deps.push(self.access(dst_buf, &off, 1));
            }
        }
        let r_arg = tiles as usize;
        deps.push(r.clone());
        let t = self.next_tag();
        let mut code = format!(
            "{DECL_PTRUE_NXV4}{DECL_SME_ST1W_H}\
             %pg{t} = call <vscale x 4 x i1> @llvm.aarch64.sve.ptrue.nxv4i1(i32 31)\n"
        );
        for cblock in 0..tiles {
            let _ = writeln!(
                code,
                "call void @llvm.aarch64.sme.st1w.horiz(<vscale x 4 x i1> %pg{t}, ptr {{{cblock}}}, i32 {cblock}, i32 {{{r_arg}}})"
            );
        }
        self.push(UOp::custom(deps, code, DType::Void).rtag(Some(smallvec![t as usize])));
        self.close_range(r);
    }
}
