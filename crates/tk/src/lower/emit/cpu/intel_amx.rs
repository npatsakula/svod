//! Intel AMX (`x86_amx` `.internal` tile intrinsics) lowering for
//! [`AtomEmit::CpuIntelAmx`].
//!
//! Self-contained: emits its own LLVM `declare ...` and `; target_feature:`
//! directives so `svod-codegen` stays completely ISA-agnostic.

use std::fmt::Write;
use std::sync::Arc;

use smallvec::smallvec;
use svod_dtype::{DType, ScalarDType};
use svod_ir::UOp;

use crate::atoms::MmaAtom;
use crate::ir::{Place, ValId};
use crate::layouts::Issue;
use crate::lower::{Result, UnsupportedSnafu};

use super::super::*;

const DECL_MEMSET: &str = "declare void @llvm.memset.p0.i64(ptr nocapture writeonly, i8, i64, i1 immarg)\n";
const DECL_LDTILECFG: &str = "declare void @llvm.x86.ldtilecfg(ptr)\n";
const DECL_TILERELEASE: &str = "declare void @llvm.x86.tilerelease()\n";
const DECL_TILELOAD: &str = "declare x86_amx @llvm.x86.tileloadd64.internal(i16, i16, ptr, i64)\n";
const DECL_TILESTORE: &str = "declare void @llvm.x86.tilestored64.internal(i16, i16, ptr, i64, x86_amx)\n";

impl Emit<'_> {
    /// Emit an Intel AMX (`x86_amx` `.internal` tile intrinsics) contraction
    /// over arbitrary `rm × rn` `16×16` f32/i32 tiles (`tdpbf16ps` / `tdpfp16ps` /
    /// `tdpbssd`), packing `B` into Intel AMX's VNNI-interleaved layout.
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
        let vnni = 4 / elem_bytes; // 2 for bf16/f16, 4 for i8
        let k_tile = 64 / elem_bytes; // 32 for bf16/f16, 64 for i8
        let bk = self.value(a).shape.cols as i64;
        let bn = self.value(dst).shape.cols as i64;
        let k_blocks = bk / k_tile;
        snafu::ensure!(
            bk % k_tile == 0,
            UnsupportedSnafu { what: format!("Intel AMX bk={bk} not a multiple of {k_tile}") }
        );
        let (amx_features, tdp_fn, tdp_decl) = match va_dtype {
            ScalarDType::BFloat16 => (
                "; target_feature: +amx-tile,+amx-bf16\n",
                "@llvm.x86.tdpbf16ps.internal",
                "declare x86_amx @llvm.x86.tdpbf16ps.internal(i16, i16, i16, x86_amx, x86_amx, x86_amx)\n",
            ),
            ScalarDType::Float16 => (
                "; target_feature: +amx-tile,+amx-fp16\n",
                "@llvm.x86.tdpfp16ps.internal",
                "declare x86_amx @llvm.x86.tdpfp16ps.internal(i16, i16, i16, x86_amx, x86_amx, x86_amx)\n",
            ),
            ScalarDType::Int8 => (
                "; target_feature: +amx-tile,+amx-int8\n",
                "@llvm.x86.tdpbssd.internal",
                "declare x86_amx @llvm.x86.tdpbssd.internal(i16, i16, i16, x86_amx, x86_amx, x86_amx)\n",
            ),
            other => return UnsupportedSnafu { what: format!("Intel AMX input dtype {other:?}") }.fail(),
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

        // Configure 64-byte TILECFG palette 1: 8 tiles of 16 rows × 64 bytes.
        let cfg_buf = self.matrix_pack_buf(2, 16);
        let cfg_ptr = self.access(&cfg_buf, &c32(0), 1);
        let t = self.next_tag();
        let cfg_code = format!(
            "{amx_features}{DECL_MEMSET}{DECL_LDTILECFG}\
             call void @llvm.memset.p0.i64(ptr align 64 {{0}}, i8 0, i64 64, i1 false)\n\
             store i8 1, ptr {{0}}, align 64\n\
             %c16_{t} = getelementptr inbounds i8, ptr {{0}}, i64 16\n\
             store <8 x i16> <i16 64, i16 64, i16 64, i16 64, i16 64, i16 64, i16 64, i16 64>, ptr %c16_{t}, align 16\n\
             %r48_{t} = getelementptr inbounds i8, ptr {{0}}, i64 48\n\
             store <8 x i8> <i8 16, i8 16, i8 16, i8 16, i8 16, i8 16, i8 16, i8 16>, ptr %r48_{t}, align 16\n\
             call void @llvm.x86.ldtilecfg(ptr {{0}})"
        );
        self.push(UOp::custom(smallvec![cfg_ptr], cfg_code, DType::Void).rtag(Some(smallvec![t as usize])));

        let acc_buf = self.reg_buf(acc);
        let dst_buf = self.reg_buf(dst);
        let a_stride_bytes = if a_is_reg { atom.k as i64 * elem_bytes } else { bk * elem_bytes };

        for i in 0..rm as i64 {
            for j in 0..rn as i64 {
                let cblock = (i * rn as i64 + j) as usize;
                let c_off = c32(cblock as i64 * tile * tile);
                let acc_ptr = self.access(&acc_buf, &c_off, 1);
                let dst_ptr = self.access(&dst_buf, &c_off, 1);
                let t = self.next_tag();
                let mut deps = smallvec![acc_ptr, dst_ptr];
                let mut code = format!(
                    "{DECL_TILELOAD}{DECL_TILESTORE}{tdp_decl}\
                     %tc{t}_0 = call x86_amx @llvm.x86.tileloadd64.internal(i16 16, i16 64, ptr {{0}}, i64 64)\n"
                );
                for kb in 0..k_blocks {
                    let a_elem_off = if a_is_reg {
                        c32((i * k_blocks + kb) * tile * k_tile)
                    } else {
                        add(&a_off, &c32(i * tile * bk + kb * k_tile))
                    };
                    let a_ptr = self.access(&a_buf, &a_elem_off, 1);
                    let b_word_off = c32((kb * rn as i64 + j) * tile * tile);
                    let b_ptr = self.access(&b_pack, &b_word_off, 1);
                    let ai = deps.len();
                    deps.push(a_ptr);
                    let bi = deps.len();
                    deps.push(b_ptr);
                    let next = kb + 1;
                    let _ = writeln!(
                        code,
                        "%ta{t}_{kb} = call x86_amx @llvm.x86.tileloadd64.internal(i16 16, i16 64, ptr {{{ai}}}, i64 {a_stride_bytes})\n\
                         %tb{t}_{kb} = call x86_amx @llvm.x86.tileloadd64.internal(i16 16, i16 64, ptr {{{bi}}}, i64 64)\n\
                         %tc{t}_{next} = call x86_amx {tdp_fn}(i16 16, i16 64, i16 64, x86_amx %tc{t}_{kb}, x86_amx %ta{t}_{kb}, x86_amx %tb{t}_{kb})"
                    );
                }
                let _ = writeln!(
                    code,
                    "call void @llvm.x86.tilestored64.internal(i16 16, i16 64, ptr {{1}}, i64 64, x86_amx %tc{t}_{k_blocks})"
                );
                self.push(UOp::custom(deps, code, DType::Void).rtag(Some(smallvec![t as usize])));
            }
        }

        let t = self.next_tag();
        self.push(
            UOp::custom(smallvec![], format!("{DECL_TILERELEASE}call void @llvm.x86.tilerelease()"), DType::Void)
                .rtag(Some(smallvec![t as usize])),
        );
        self.slots.retain(|&(id, _), _| id != dst_buf.id);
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
                let s0 = add(b_off, &add(&mul(&k_base, &c32(bn)), &c_abs));
                let s1 = add(b_off, &add(&mul(&add(&k_base, &c32(1)), &c32(bn)), &c_abs));
                let p0 = self.access(b_buf, &s0, 1);
                let p1 = self.access(b_buf, &s1, 1);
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
            } else {
                let mut deps = smallvec::SmallVec::with_capacity(5);
                for v in 0..4i64 {
                    let sv = add(b_off, &add(&mul(&add(&k_base, &c32(v)), &c32(bn)), &c_abs));
                    deps.push(self.access(b_buf, &sv, 1));
                }
                deps.push(dst_ptr);
                let code = format!(
                    "%b0_{t} = load i8, ptr {{0}}, align 1\n\
                     %b1_{t} = load i8, ptr {{1}}, align 1\n\
                     %b2_{t} = load i8, ptr {{2}}, align 1\n\
                     %b3_{t} = load i8, ptr {{3}}, align 1\n\
                     %z0_{t} = zext i8 %b0_{t} to i32\n\
                     %z1_{t} = zext i8 %b1_{t} to i32\n\
                     %z2_{t} = zext i8 %b2_{t} to i32\n\
                     %z3_{t} = zext i8 %b3_{t} to i32\n\
                     %s1_{t} = shl i32 %z1_{t}, 8\n\
                     %s2_{t} = shl i32 %z2_{t}, 16\n\
                     %s3_{t} = shl i32 %z3_{t}, 24\n\
                     %o0_{t} = or i32 %z0_{t}, %s1_{t}\n\
                     %o1_{t} = or i32 %s2_{t}, %s3_{t}\n\
                     %w{t} = or i32 %o0_{t}, %o1_{t}\n\
                     store i32 %w{t}, ptr {{4}}, align 4"
                );
                self.push(UOp::custom(deps, code, DType::Void).rtag(Some(smallvec![t as usize])));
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
        dtype: ScalarDType,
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
            let src_elem =
                add(b_off, &add(&mul(&add(&c32(j * tile), &col), &c32(bk)), &add(&kb_k, &mul(&kr, &c32(vnni)))));
            let dst_word = add(&mul(&add(&kb_rn, &c32(j)), &c32(tile * tile)), &add(&mul(&kr, &c32(tile)), &col));
            let src_ptr = self.access(b_buf, &src_elem, 1);
            let dst_ptr = self.access(b_pack, &dst_word, 1);
            let t = self.next_tag();
            let align = dtype.bytes();
            let code = format!(
                "%w{t} = load i32, ptr {{0}}, align {align}\n\
                 store i32 %w{t}, ptr {{1}}, align 4"
            );
            self.push(UOp::custom(smallvec![src_ptr, dst_ptr], code, DType::Void).rtag(Some(smallvec![t as usize])));
            self.close_range(col);
            self.close_range(kr);
        }
        self.close_range(kb);
    }

    /// Pack a tile-blocked `Place::Reg` `B` operand (`row_major_regs(16, k_tile)`
    /// with `reps = [rn, k_blocks]` when `b_t`, or `col_major_regs(k_tile, 16)`
    /// with `reps = [k_blocks, rn]` when `!b_t`) into Intel AMX VNNI layout.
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
        let tile_elems = tile * k_tile;
        let kb = self.open_range(c32(k_blocks));
        let kb_rn = self.hoist(mul(&kb, &c32(rn)));
        for j in 0..rn {
            let rep_idx = if b_t { add(&c32(j * k_blocks), &kb) } else { add(&kb_rn, &c32(j)) };
            let rep_base = self.hoist(mul(&rep_idx, &c32(tile_elems)));
            let kr = self.open_range(c32(tile));
            let col = self.open_range(c32(tile));
            let src_elem = add(&rep_base, &add(&mul(&col, &c32(k_tile)), &mul(&kr, &c32(vnni))));
            let dst_word = add(&mul(&add(&kb_rn, &c32(j)), &c32(tile * tile)), &add(&mul(&kr, &c32(tile)), &col));
            let src_ptr = self.access(b_buf, &src_elem, 1);
            let dst_ptr = self.access(b_pack, &dst_word, 1);
            let t = self.next_tag();
            let align = dtype.bytes();
            let code = format!(
                "%w{t} = load i32, ptr {{0}}, align {align}\n\
                 store i32 %w{t}, ptr {{1}}, align 4"
            );
            self.push(UOp::custom(smallvec![src_ptr, dst_ptr], code, DType::Void).rtag(Some(smallvec![t as usize])));
            self.close_range(col);
            self.close_range(kr);
        }
        self.close_range(kb);
    }
}
