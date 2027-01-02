//! ARM SME / SME2 (`fmopa` / `bfmopa` / `smopa`) typed UOp builders.
//!
//! Shared between `svod-tk`'s SME MMA lowering and SME panel pre-packer.

use std::fmt::Write;
use std::sync::Arc;

use smallvec::{SmallVec, smallvec};
use svod_dtype::{DType, ScalarDType};
use svod_ir::UOp;

pub const DECL_PTRUE_NXV4: &str = "declare <vscale x 4 x i1> @llvm.aarch64.sve.ptrue.nxv4i1(i32)\n";
pub const DECL_SME_ZERO: &str = "declare void @llvm.aarch64.sme.zero(i32)\n";
pub const DECL_SME_LD1W_H: &str = "declare void @llvm.aarch64.sme.ld1w.horiz(<vscale x 4 x i1>, ptr, i32, i32)\n";
pub const DECL_SME_ST1W_H: &str = "declare void @llvm.aarch64.sme.st1w.horiz(<vscale x 4 x i1>, ptr, i32, i32)\n";
pub const DECL_SME_ST1W_V: &str = "declare void @llvm.aarch64.sme.st1w.vert(<vscale x 4 x i1>, ptr, i32, i32)\n";

/// Emit ARM SME function-level LLVM directives (`no-builtins`, streaming SVE
/// body, fresh ZA state, and fixed `vscale_range`).
pub fn fn_header(svl_bytes: usize) -> String {
    let vscale = (svl_bytes / 16).max(1);
    format!(
        "; fn_attr: \"no-builtins\"\n\
         ; fn_attr: \"aarch64_pstate_sm_body\"\n\
         ; fn_attr: \"aarch64_new_za\"\n\
         ; fn_attr: vscale_range({vscale},{vscale})\n"
    )
}

/// Per-dtype scalable SVE/SME intrinsic metadata.
#[derive(Clone, Copy, Debug)]
pub struct SmeOps {
    pub pg_ty: &'static str,
    pub ptrue: &'static str,
    pub ptrue_decl: &'static str,
    pub vec_ty: &'static str,
    pub mopa_fn: &'static str,
    pub mopa_decl: &'static str,
    pub zip_sfx: &'static str,
    pub zip_decls: &'static str,
}

/// Resolve ARM SME intrinsic signatures for input `dtype`, or `None` if unsupported.
pub const fn ops_for(dtype: ScalarDType) -> Option<SmeOps> {
    match dtype {
        ScalarDType::Float32 => Some(SmeOps {
            pg_ty: "<vscale x 4 x i1>",
            ptrue: "@llvm.aarch64.sve.ptrue.nxv4i1(i32 31)",
            ptrue_decl: "declare <vscale x 4 x i1> @llvm.aarch64.sve.ptrue.nxv4i1(i32)\n",
            vec_ty: "<vscale x 4 x float>",
            mopa_fn: "@llvm.aarch64.sme.mopa.nxv4f32",
            mopa_decl: "declare void @llvm.aarch64.sme.mopa.nxv4f32(i32, <vscale x 4 x i1>, <vscale x 4 x i1>, <vscale x 4 x float>, <vscale x 4 x float>)\n",
            zip_sfx: "",
            zip_decls: "",
        }),
        ScalarDType::Float16 => Some(SmeOps {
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
        ScalarDType::BFloat16 => Some(SmeOps {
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
        ScalarDType::Int8 => Some(SmeOps {
            pg_ty: "<vscale x 16 x i1>",
            ptrue: "@llvm.aarch64.sve.ptrue.nxv16i1(i32 31)",
            ptrue_decl: "declare <vscale x 16 x i1> @llvm.aarch64.sve.ptrue.nxv16i1(i32)\n",
            vec_ty: "<vscale x 16 x i8>",
            mopa_fn: "@llvm.aarch64.sme.smopa.wide.nxv16i8",
            mopa_decl: "declare void @llvm.aarch64.sme.smopa.wide.nxv16i8(i32, <vscale x 16 x i1>, <vscale x 16 x i1>, <vscale x 16 x i8>, <vscale x 16 x i8>)\n",
            zip_sfx: "",
            zip_decls: "",
        }),
        _ => None,
    }
}

/// Zero all ZA accumulator tiles (`sme.zero(255)`).
pub fn zero_za(header: &str, tag: u64) -> Arc<UOp> {
    let code = format!("{header}{DECL_SME_ZERO}call void @llvm.aarch64.sme.zero(i32 255)");
    UOp::custom(smallvec![], code, DType::Void).rtag(Some(smallvec![tag as usize]))
}

/// Load one horizontal row `slice` into ZA tile 0 (`sme.ld1w.horiz`).
pub fn ld1w_horiz_single(header: &str, ptr: Arc<UOp>, slice: Arc<UOp>, tag: u64) -> Arc<UOp> {
    let code = format!(
        "{header}{DECL_PTRUE_NXV4}{DECL_SME_LD1W_H}\
         %pg{tag} = call <vscale x 4 x i1> @llvm.aarch64.sve.ptrue.nxv4i1(i32 31)\n\
         call void @llvm.aarch64.sme.ld1w.horiz(<vscale x 4 x i1> %pg{tag}, ptr {{0}}, i32 0, i32 {{1}})"
    );
    UOp::custom(smallvec![ptr, slice], code, DType::Void).rtag(Some(smallvec![tag as usize]))
}

/// Store one vertical column `slice` from ZA tile 0 (`sme.st1w.vert`).
pub fn st1w_vert_single(ptr: Arc<UOp>, slice: Arc<UOp>, tag: u64) -> Arc<UOp> {
    let code = format!(
        "{DECL_PTRUE_NXV4}{DECL_SME_ST1W_V}\
         %pg{tag} = call <vscale x 4 x i1> @llvm.aarch64.sve.ptrue.nxv4i1(i32 31)\n\
         call void @llvm.aarch64.sme.st1w.vert(<vscale x 4 x i1> %pg{tag}, ptr {{0}}, i32 0, i32 {{1}})"
    );
    UOp::custom(smallvec![ptr, slice], code, DType::Void).rtag(Some(smallvec![tag as usize]))
}

/// Load horizontal row `slice` into `tiles` ZA tiles (`0..tiles`).
pub fn ld1w_horiz_multi(header: &str, ptrs: &[Arc<UOp>], slice: Arc<UOp>, tag: u64) -> Arc<UOp> {
    let tiles = ptrs.len();
    let mut deps: SmallVec<[Arc<UOp>; 4]> = SmallVec::with_capacity(tiles + 1);
    deps.extend(ptrs.iter().cloned());
    deps.push(slice);
    let mut code = format!(
        "{header}{DECL_PTRUE_NXV4}{DECL_SME_LD1W_H}\
         %pg{tag} = call <vscale x 4 x i1> @llvm.aarch64.sve.ptrue.nxv4i1(i32 31)\n"
    );
    for cblock in 0..tiles {
        let _ = writeln!(
            code,
            "call void @llvm.aarch64.sme.ld1w.horiz(<vscale x 4 x i1> %pg{tag}, ptr {{{cblock}}}, i32 {cblock}, i32 {{{tiles}}})"
        );
    }
    UOp::custom(deps, code, DType::Void).rtag(Some(smallvec![tag as usize]))
}

/// Store horizontal row `slice` from `tiles` ZA tiles (`0..tiles`).
pub fn st1w_horiz_multi(ptrs: &[Arc<UOp>], slice: Arc<UOp>, tag: u64) -> Arc<UOp> {
    let tiles = ptrs.len();
    let mut deps: SmallVec<[Arc<UOp>; 4]> = SmallVec::with_capacity(tiles + 1);
    deps.extend(ptrs.iter().cloned());
    deps.push(slice);
    let mut code = format!(
        "{DECL_PTRUE_NXV4}{DECL_SME_ST1W_H}\
         %pg{tag} = call <vscale x 4 x i1> @llvm.aarch64.sve.ptrue.nxv4i1(i32 31)\n"
    );
    for cblock in 0..tiles {
        let _ = writeln!(
            code,
            "call void @llvm.aarch64.sme.st1w.horiz(<vscale x 4 x i1> %pg{tag}, ptr {{{cblock}}}, i32 {cblock}, i32 {{{tiles}}})"
        );
    }
    UOp::custom(deps, code, DType::Void).rtag(Some(smallvec![tag as usize]))
}

/// B-operand load mode for an unpacked SME `mopa` step.
pub enum SmeBLoad<'a> {
    /// Pre-packed/scratch B vectors (`rn_cur` pointers, aligned to `align`).
    Packed(&'a [Arc<UOp>]),
    /// Direct row-major f32 B vectors (`rn_cur` pointers, 16-byte aligned).
    DirectF32(&'a [Arc<UOp>]),
    /// Direct untransposed 16-bit B pairs (`rn_cur / 2` pairs of `(row0_ptr, row1_ptr)`),
    /// interleaved on the fly via `sve.zip1` / `sve.zip2`.
    DirectZip16(&'a [(Arc<UOp>, Arc<UOp>)]),
}

/// Emit one K-step of `rm_cur × rn_cur` SME `mopa` outer products over ZA tiles `0..rm_cur*rn_cur`.
pub fn mopa_step(
    header: &str,
    ops: SmeOps,
    align: u32,
    a_ptrs: &[Arc<UOp>],
    b_load: SmeBLoad<'_>,
    tag: u64,
) -> Arc<UOp> {
    let rm_cur = a_ptrs.len();
    let rn_cur = match b_load {
        SmeBLoad::Packed(p) | SmeBLoad::DirectF32(p) => p.len(),
        SmeBLoad::DirectZip16(pairs) => pairs.len() * 2,
    };
    let mut deps: SmallVec<[Arc<UOp>; 4]> = SmallVec::with_capacity(rm_cur + rn_cur * 2);
    for p in a_ptrs {
        deps.push(p.clone());
    }
    let zip_decls = if matches!(b_load, SmeBLoad::DirectZip16(_)) { ops.zip_decls } else { "" };
    let mut code =
        format!("{header}{}{}{zip_decls}%pg{tag} = call {} {}\n", ops.ptrue_decl, ops.mopa_decl, ops.pg_ty, ops.ptrue);
    for ii in 0..rm_cur {
        let _ = writeln!(code, "%za{tag}_{ii} = load {}, ptr {{{ii}}}, align {align}", ops.vec_ty);
    }
    match b_load {
        SmeBLoad::Packed(ptrs) => {
            for (jj, p) in ptrs.iter().enumerate() {
                let arg = deps.len();
                deps.push(p.clone());
                let _ = writeln!(code, "%zb{tag}_{jj} = load {}, ptr {{{arg}}}, align {align}", ops.vec_ty);
            }
        }
        SmeBLoad::DirectF32(ptrs) => {
            for (jj, p) in ptrs.iter().enumerate() {
                let arg = deps.len();
                deps.push(p.clone());
                let _ = writeln!(code, "%zb{tag}_{jj} = load {}, ptr {{{arg}}}, align 16", ops.vec_ty);
            }
        }
        SmeBLoad::DirectZip16(pairs) => {
            for (pair, (p0, p1)) in pairs.iter().enumerate() {
                let jj = pair * 2;
                let arg0 = deps.len();
                deps.push(p0.clone());
                let arg1 = deps.len();
                deps.push(p1.clone());
                let _ = writeln!(
                    code,
                    "%r0_{tag}_{pair} = load {v}, ptr {{{arg0}}}, align 16\n\
                     %r1_{tag}_{pair} = load {v}, ptr {{{arg1}}}, align 16\n\
                     %zb{tag}_{jj} = call {v} @llvm.aarch64.sve.zip1.{z}({v} %r0_{tag}_{pair}, {v} %r1_{tag}_{pair})\n\
                     %zb{tag}_{jj1} = call {v} @llvm.aarch64.sve.zip2.{z}({v} %r0_{tag}_{pair}, {v} %r1_{tag}_{pair})",
                    v = ops.vec_ty,
                    z = ops.zip_sfx,
                    jj1 = jj + 1,
                );
            }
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
    UOp::custom(deps, code, DType::Void).rtag(Some(smallvec![tag as usize]))
}

/// Emit `unroll` consecutive pre-packed K-steps of `rm × rn` SME `mopa`
/// outer products from contiguous packed panel pointers `(a_ptr, b_ptr)`.
#[allow(clippy::too_many_arguments)]
pub fn mopa_packed_step(
    ops: SmeOps,
    align: u32,
    rm: u32,
    rn: u32,
    unroll: i64,
    a_ptr: Arc<UOp>,
    b_ptr: Arc<UOp>,
    tag: u64,
) -> Arc<UOp> {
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
    UOp::custom(smallvec![a_ptr, b_ptr], code, DType::Void).rtag(Some(smallvec![tag as usize]))
}

/// B-operand source layout for an outlined streaming SME contraction helper.
#[derive(Clone, Copy, Debug)]
pub enum SmeOutlinedB {
    /// Row-major transposed Smem B `[rn * tile, bk]`.
    SmemTransposed,
    /// Tiled transposed Reg B `[rn, bk / fk, tile, fk]`.
    RegTransposed { fk: i64 },
    /// Direct row-major untransposed f32 Smem B `[bk, bn]`.
    DirectF32 { bn: i64 },
    /// Direct untransposed 16-bit Smem B `[bk, bn]` zipped on the fly (`rn` even).
    DirectZip16 { bn: i64 },
    /// Narrow untransposed 16-bit Smem B `[bk, bn]` packed into pairs in `%bp`.
    PackUntransposed16 { bn: i64 },
}

/// Static parameters defining an outlined `noinline` streaming SME contraction
/// helper invoked from a non-streaming NEON outer kernel (e.g. FlashAttention).
#[derive(Clone, Copy, Debug)]
pub struct SmeOutlinedSpec {
    pub dtype: ScalarDType,
    pub svl_bytes: u32,
    pub rm: u32,
    pub rn: u32,
    pub bk: i64,
    pub a_reg_fk: Option<i64>,
    pub b_mode: SmeOutlinedB,
    pub has_acc: bool,
}

fn emit_pack_operand_ir(
    ir: &mut String,
    pfx: &str,
    src_reg: &str,
    dst_reg: &str,
    n_tiles: i64,
    spec: &SmeOutlinedSpec,
    reg_fk: Option<i64>,
) {
    let tile = (spec.svl_bytes / 4) as i64;
    let elem_bytes = spec.dtype.bytes() as i64;
    let k_per_step = 4 / elem_bytes;
    let bk = spec.bk;
    let k_blocks = (bk / k_per_step) / tile;
    if let Some(fk) = reg_fk {
        let rk = bk / fk;
        let sub_kblocks = fk / (tile * k_per_step);
        let tile_elems = tile * fk;
        let _ = writeln!(
            ir,
            "  br label %{pfx}_kr_hdr\n{pfx}_kr_hdr:\n\
               %kr_{pfx} = phi i64 [ 0, %{pfx}_entry ], [ %kr_{pfx}_n, %{pfx}_kr_latch ]"
        );
        for ti in 0..n_tiles {
            for skb in 0..sub_kblocks {
                let sfx = format!("{pfx}_{ti}_{skb}");
                let base_const = ti * rk;
                let skb_col_bytes = skb * tile * k_per_step * elem_bytes;
                let tile_elem_bytes = tile_elems * elem_bytes;
                let fk_bytes = fk * elem_bytes;
                let _ = writeln!(
                    ir,
                    "  %rb_{sfx}_0 = add nuw nsw i64 %kr_{pfx}, {base_const}\n\
                       %rb_{sfx} = mul nuw nsw i64 %rb_{sfx}_0, {tile_elem_bytes}\n\
                       %kb_{sfx}_0 = mul nuw nsw i64 %kr_{pfx}, {sub_kblocks}\n\
                       %kb_{sfx} = add nuw nsw i64 %kb_{sfx}_0, {skb}\n\
                       br label %{sfx}_r_loop\n{sfx}_r_loop:\n\
                       %r_{sfx} = phi i64 [ 0, %{pred_r} ], [ %r_{sfx}_n, %{sfx}_r_loop ]\n\
                       %r_{sfx}_i32 = trunc i64 %r_{sfx} to i32\n\
                       %rf_{sfx} = mul nuw nsw i64 %r_{sfx}, {fk_bytes}\n\
                       %so0_{sfx} = add nuw nsw i64 %rb_{sfx}, %rf_{sfx}\n\
                       %so_{sfx} = add nuw nsw i64 %so0_{sfx}, {skb_col_bytes}\n\
                       %sp_{sfx} = getelementptr inbounds i8, ptr {src_reg}, i64 %so_{sfx}\n\
                       call void @llvm.aarch64.sme.ld1w.horiz(<vscale x 4 x i1> %pg4, ptr %sp_{sfx}, i32 0, i32 %r_{sfx}_i32)\n\
                       %r_{sfx}_n = add nuw nsw i64 %r_{sfx}, 1\n\
                       %r_{sfx}_c = icmp slt i64 %r_{sfx}_n, {tile}\n\
                       br i1 %r_{sfx}_c, label %{sfx}_r_loop, label %{sfx}_s_hdr\n{sfx}_s_hdr:\n\
                       %kbt_{sfx} = mul nuw nsw i64 %kb_{sfx}, {tile}\n\
                       br label %{sfx}_s_loop\n{sfx}_s_loop:\n\
                       %s_{sfx} = phi i64 [ 0, %{sfx}_s_hdr ], [ %s_{sfx}_n, %{sfx}_s_loop ]\n\
                       %s_{sfx}_i32 = trunc i64 %s_{sfx} to i32\n\
                       %ks_{sfx} = add nuw nsw i64 %kbt_{sfx}, %s_{sfx}\n\
                       %do0_{sfx} = mul nuw nsw i64 %ks_{sfx}, {row_stride}\n\
                       %do_{sfx} = add nuw nsw i64 %do0_{sfx}, {ti_byte}\n\
                       %dp_{sfx} = getelementptr inbounds i8, ptr {dst_reg}, i64 %do_{sfx}\n\
                       call void @llvm.aarch64.sme.st1w.vert(<vscale x 4 x i1> %pg4, ptr %dp_{sfx}, i32 0, i32 %s_{sfx}_i32)\n\
                       %s_{sfx}_n = add nuw nsw i64 %s_{sfx}, 1\n\
                       %s_{sfx}_c = icmp slt i64 %s_{sfx}_n, {tile}\n\
                       br i1 %s_{sfx}_c, label %{sfx}_s_loop, label %{sfx}_done\n{sfx}_done:",
                    pred_r = if ti == 0 && skb == 0 {
                        format!("{pfx}_kr_hdr")
                    } else if skb > 0 {
                        format!("{pfx}_{ti}_{}_done", skb - 1)
                    } else {
                        format!("{pfx}_{}_{}_done", ti - 1, sub_kblocks - 1)
                    },
                    row_stride = n_tiles * tile * 4,
                    ti_byte = ti * tile * 4,
                );
            }
        }
        let _ = writeln!(
            ir,
            "  br label %{pfx}_kr_latch\n{pfx}_kr_latch:\n\
               %kr_{pfx}_n = add nuw nsw i64 %kr_{pfx}, 1\n\
               %kr_{pfx}_c = icmp slt i64 %kr_{pfx}_n, {rk}\n\
               br i1 %kr_{pfx}_c, label %{pfx}_kr_hdr, label %{pfx}_end\n{pfx}_end:"
        );
    } else {
        let bk_bytes = bk * elem_bytes;
        let kb_col_bytes = tile * k_per_step * elem_bytes;
        let _ = writeln!(
            ir,
            "  br label %{pfx}_kb_hdr\n{pfx}_kb_hdr:\n\
               %kb_{pfx} = phi i64 [ 0, %{pfx}_entry ], [ %kb_{pfx}_n, %{pfx}_kb_latch ]\n\
               %col_{pfx} = mul nuw nsw i64 %kb_{pfx}, {kb_col_bytes}\n\
               %kbt_{pfx} = mul nuw nsw i64 %kb_{pfx}, {tile}"
        );
        for ti in 0..n_tiles {
            let sfx = format!("{pfx}_{ti}");
            let pred_r = if ti == 0 { format!("{pfx}_kb_hdr") } else { format!("{pfx}_{}_done", ti - 1) };
            let ti_row_bytes = ti * tile * bk_bytes;
            let _ = writeln!(
                ir,
                "  br label %{sfx}_r_loop\n{sfx}_r_loop:\n\
                   %r_{sfx} = phi i64 [ 0, %{pred_r} ], [ %r_{sfx}_n, %{sfx}_r_loop ]\n\
                   %r_{sfx}_i32 = trunc i64 %r_{sfx} to i32\n\
                   %rb_{sfx} = mul nuw nsw i64 %r_{sfx}, {bk_bytes}\n\
                   %so0_{sfx} = add nuw nsw i64 %rb_{sfx}, {ti_row_bytes}\n\
                   %so_{sfx} = add nuw nsw i64 %so0_{sfx}, %col_{pfx}\n\
                   %sp_{sfx} = getelementptr inbounds i8, ptr {src_reg}, i64 %so_{sfx}\n\
                   call void @llvm.aarch64.sme.ld1w.horiz(<vscale x 4 x i1> %pg4, ptr %sp_{sfx}, i32 0, i32 %r_{sfx}_i32)\n\
                   %r_{sfx}_n = add nuw nsw i64 %r_{sfx}, 1\n\
                   %r_{sfx}_c = icmp slt i64 %r_{sfx}_n, {tile}\n\
                   br i1 %r_{sfx}_c, label %{sfx}_r_loop, label %{sfx}_s_hdr\n{sfx}_s_hdr:\n\
                   br label %{sfx}_s_loop\n{sfx}_s_loop:\n\
                   %s_{sfx} = phi i64 [ 0, %{sfx}_s_hdr ], [ %s_{sfx}_n, %{sfx}_s_loop ]\n\
                   %s_{sfx}_i32 = trunc i64 %s_{sfx} to i32\n\
                   %ks_{sfx} = add nuw nsw i64 %kbt_{pfx}, %s_{sfx}\n\
                   %do0_{sfx} = mul nuw nsw i64 %ks_{sfx}, {row_stride}\n\
                   %do_{sfx} = add nuw nsw i64 %do0_{sfx}, {ti_byte}\n\
                   %dp_{sfx} = getelementptr inbounds i8, ptr {dst_reg}, i64 %do_{sfx}\n\
                   call void @llvm.aarch64.sme.st1w.vert(<vscale x 4 x i1> %pg4, ptr %dp_{sfx}, i32 0, i32 %s_{sfx}_i32)\n\
                   %s_{sfx}_n = add nuw nsw i64 %s_{sfx}, 1\n\
                   %s_{sfx}_c = icmp slt i64 %s_{sfx}_n, {tile}\n\
                   br i1 %s_{sfx}_c, label %{sfx}_s_loop, label %{sfx}_done\n{sfx}_done:",
                row_stride = n_tiles * tile * 4,
                ti_byte = ti * tile * 4,
            );
        }
        let _ = writeln!(
            ir,
            "  br label %{pfx}_kb_latch\n{pfx}_kb_latch:\n\
               %kb_{pfx}_n = add nuw nsw i64 %kb_{pfx}, 1\n\
               %kb_{pfx}_c = icmp slt i64 %kb_{pfx}_n, {k_blocks}\n\
               br i1 %kb_{pfx}_c, label %{pfx}_kb_hdr, label %{pfx}_end\n{pfx}_end:"
        );
    }
}

/// Emit a call to an outlined `noinline` streaming SME contraction helper
/// (`aarch64_pstate_sm_body` + `aarch64_new_za`) hoisted into module scope, so
/// hybrid vector+matrix kernels (e.g. FlashAttention) keep softmax/masking/casts
/// in non-streaming 128-bit NEON across all P-cores.
#[allow(clippy::too_many_arguments)]
pub fn outlined_mma(
    spec: &SmeOutlinedSpec,
    a_ptr: Arc<UOp>,
    b_ptr: Arc<UOp>,
    acc_ptr: Arc<UOp>,
    dst_ptr: Arc<UOp>,
    a_pack_ptr: Arc<UOp>,
    b_pack_ptr: Arc<UOp>,
    tag: u64,
) -> Arc<UOp> {
    let ops = ops_for(spec.dtype).expect("valid SME dtype");
    let tile = (spec.svl_bytes / 4) as i64;
    let align = spec.svl_bytes.min(64);
    let elem_bytes = spec.dtype.bytes() as i64;
    let k_per_step = 4 / elem_bytes;
    let k_steps = spec.bk / k_per_step;
    let vscale = (spec.svl_bytes as usize / 16).max(1);
    let dt_tag = match spec.dtype {
        ScalarDType::Float32 => "f32",
        ScalarDType::Float16 => "f16",
        ScalarDType::BFloat16 => "bf16",
        ScalarDType::Int8 => "i8",
        _ => unreachable!(),
    };
    let a_tag = match spec.a_reg_fk {
        Some(fk) => format!("ar{fk}"),
        None => "as".to_string(),
    };
    let b_tag = match spec.b_mode {
        SmeOutlinedB::SmemTransposed => "bs".to_string(),
        SmeOutlinedB::RegTransposed { fk } => format!("br{fk}"),
        SmeOutlinedB::DirectF32 { bn } => format!("bdf{bn}"),
        SmeOutlinedB::DirectZip16 { bn } => format!("bdz{bn}"),
        SmeOutlinedB::PackUntransposed16 { bn } => format!("bpu{bn}"),
    };
    let fn_name = format!(
        "__svod_sme_mma_{dt_tag}_s{}_{}x{}_k{}_{a_tag}_{b_tag}_a{}",
        spec.svl_bytes,
        spec.rm,
        spec.rn,
        spec.bk,
        u8::from(spec.has_acc)
    );

    let mut code = format!(
        "{DECL_PTRUE_NXV4}{DECL_SME_ZERO}{DECL_SME_LD1W_H}{DECL_SME_ST1W_H}{DECL_SME_ST1W_V}{}{}{}",
        ops.ptrue_decl,
        ops.mopa_decl,
        if matches!(spec.b_mode, SmeOutlinedB::DirectZip16 { .. }) { ops.zip_decls } else { "" }
    );
    let _ = writeln!(code, "; module_begin");
    let _ = writeln!(
        code,
        "define internal void @{fn_name}(ptr %a, ptr %b, ptr %acc, ptr %dst, ptr noalias %ap, ptr %bp) \
         noinline nounwind \"no-builtins\" \"aarch64_pstate_sm_body\" \"aarch64_new_za\" vscale_range({vscale},{vscale}) {{{{\n\
         entry:\n\
           %pg4 = call <vscale x 4 x i1> @llvm.aarch64.sve.ptrue.nxv4i1(i32 31)\n\
           %pgm = call {} {}\n\
           br label %pa_entry\n\
         pa_entry:",
        ops.pg_ty, ops.ptrue
    );
    emit_pack_operand_ir(&mut code, "pa", "%a", "%ap", spec.rm as i64, spec, spec.a_reg_fk);

    match spec.b_mode {
        SmeOutlinedB::SmemTransposed => {
            let _ = writeln!(code, "  br label %pb_entry\npb_entry:");
            emit_pack_operand_ir(&mut code, "pb", "%b", "%bp", spec.rn as i64, spec, None);
        }
        SmeOutlinedB::RegTransposed { fk } => {
            let _ = writeln!(code, "  br label %pb_entry\npb_entry:");
            emit_pack_operand_ir(&mut code, "pb", "%b", "%bp", spec.rn as i64, spec, Some(fk));
        }
        SmeOutlinedB::PackUntransposed16 { bn } => {
            let rn = spec.rn as i64;
            let _ = writeln!(
                code,
                "  br label %pbu_ks\npbu_ks:\n\
                   %pbu_k = phi i64 [ 0, %pa_end ], [ %pbu_kn, %pbu_ks_latch ]\n\
                   %pbu_r0 = mul nuw nsw i64 %pbu_k, {two_bn}\n\
                   %pbu_r1 = add nuw nsw i64 %pbu_r0, {bn_bytes}\n\
                   %pbu_dk = mul nuw nsw i64 %pbu_k, {rn_tile_bytes}",
                two_bn = 2 * bn * 2,
                bn_bytes = bn * 2,
                rn_tile_bytes = rn * tile * 4,
            );
            for j in 0..rn {
                let pred = if j == 0 { "pbu_ks".to_string() } else { format!("pbu_j{}_end", j - 1) };
                let _ = writeln!(
                    code,
                    "  br label %pbu_j{j}\npbu_j{j}:\n\
                       %pbu_c{j} = phi i64 [ 0, %{pred} ], [ %pbu_cn{j}, %pbu_j{j} ]\n\
                       %pbu_cb{j} = shl nuw nsw i64 %pbu_c{j}, 1\n\
                       %pbu_o0_{j} = add nuw nsw i64 %pbu_r0, %pbu_cb{j}\n\
                       %pbu_s0_{j} = add nuw nsw i64 %pbu_o0_{j}, {j_col_b}\n\
                       %pbu_p0_{j} = getelementptr inbounds i8, ptr %b, i64 %pbu_s0_{j}\n\
                       %pbu_o1_{j} = add nuw nsw i64 %pbu_r1, %pbu_cb{j}\n\
                       %pbu_s1_{j} = add nuw nsw i64 %pbu_o1_{j}, {j_col_b}\n\
                       %pbu_p1_{j} = getelementptr inbounds i8, ptr %b, i64 %pbu_s1_{j}\n\
                       %pbu_v0_{j} = load i16, ptr %pbu_p0_{j}, align 2\n\
                       %pbu_v1_{j} = load i16, ptr %pbu_p1_{j}, align 2\n\
                       %pbu_z0_{j} = zext i16 %pbu_v0_{j} to i32\n\
                       %pbu_z1_{j} = zext i16 %pbu_v1_{j} to i32\n\
                       %pbu_hi_{j} = shl i32 %pbu_z1_{j}, 16\n\
                       %pbu_pk_{j} = or i32 %pbu_z0_{j}, %pbu_hi_{j}\n\
                       %pbu_dc{j} = shl nuw nsw i64 %pbu_c{j}, 2\n\
                       %pbu_do0_{j} = add nuw nsw i64 %pbu_dk, %pbu_dc{j}\n\
                       %pbu_do_{j} = add nuw nsw i64 %pbu_do0_{j}, {j_dst_b}\n\
                       %pbu_dp_{j} = getelementptr inbounds i8, ptr %bp, i64 %pbu_do_{j}\n\
                       store i32 %pbu_pk_{j}, ptr %pbu_dp_{j}, align 4\n\
                       %pbu_cn{j} = add nuw nsw i64 %pbu_c{j}, 1\n\
                       %pbu_cc{j} = icmp slt i64 %pbu_cn{j}, {tile}\n\
                       br i1 %pbu_cc{j}, label %pbu_j{j}, label %pbu_j{j}_end\npbu_j{j}_end:",
                    j_col_b = j * tile * 2,
                    j_dst_b = j * tile * 4,
                );
            }
            let _ = writeln!(
                code,
                "  br label %pbu_ks_latch\npbu_ks_latch:\n\
                   %pbu_kn = add nuw nsw i64 %pbu_k, 1\n\
                   %pbu_kc = icmp slt i64 %pbu_kn, {k_steps}\n\
                   br i1 %pbu_kc, label %pbu_ks, label %pb_end\npb_end:"
            );
        }
        SmeOutlinedB::DirectF32 { .. } | SmeOutlinedB::DirectZip16 { .. } => {
            let _ = writeln!(code, "  br label %pb_end\npb_end:");
        }
    }

    let b_direct_zip = matches!(spec.b_mode, SmeOutlinedB::DirectZip16 { .. });
    let rm_c = if b_direct_zip && spec.rn >= 2 && spec.rm >= 2 { 2 } else { spec.rm.min(2) };
    let mut rn_c = (4 / rm_c).min(spec.rn);
    if b_direct_zip && rn_c > 1 && !rn_c.is_multiple_of(2) {
        rn_c -= 1;
    }

    let mut chunk_idx = 0usize;
    let mut i0 = 0u32;
    while i0 < spec.rm {
        let rm_cur = (spec.rm - i0).min(rm_c);
        let mut j0 = 0u32;
        while j0 < spec.rn {
            let rn_cur = (spec.rn - j0).min(rn_c);
            let ch = format!("c{chunk_idx}");
            let _ = writeln!(code, "  br label %{ch}_init\n{ch}_init:");
            if spec.has_acc {
                let _ = writeln!(
                    code,
                    "  br label %{ch}_ld\n{ch}_ld:\n\
                       %r_{ch}_l = phi i64 [ 0, %{ch}_init ], [ %r_{ch}_ln, %{ch}_ld ]\n\
                       %r_{ch}_li = trunc i64 %r_{ch}_l to i32\n\
                       %ro_{ch}_l = mul nuw nsw i64 %r_{ch}_l, {tile_b}",
                    tile_b = tile * 4
                );
                for ii in 0..rm_cur {
                    for jj in 0..rn_cur {
                        let cb = ii * rn_cur + jj;
                        let gtile = ((i0 + ii) * spec.rn + (j0 + jj)) as i64;
                        let g_b = gtile * tile * tile * 4;
                        let _ = writeln!(
                            code,
                            "  %ao_{ch}_{cb} = add nuw nsw i64 %ro_{ch}_l, {g_b}\n\
                               %ap_{ch}_{cb} = getelementptr inbounds i8, ptr %acc, i64 %ao_{ch}_{cb}\n\
                               call void @llvm.aarch64.sme.ld1w.horiz(<vscale x 4 x i1> %pg4, ptr %ap_{ch}_{cb}, i32 {cb}, i32 %r_{ch}_li)"
                        );
                    }
                }
                let _ = writeln!(
                    code,
                    "  %r_{ch}_ln = add nuw nsw i64 %r_{ch}_l, 1\n\
                       %r_{ch}_lc = icmp slt i64 %r_{ch}_ln, {tile}\n\
                       br i1 %r_{ch}_lc, label %{ch}_ld, label %{ch}_ks_hdr"
                );
            } else {
                let _ = writeln!(code, "  call void @llvm.aarch64.sme.zero(i32 255)\n  br label %{ch}_ks_hdr");
            }

            let _ = writeln!(
                code,
                "{ch}_ks_hdr:\n  br label %{ch}_ks\n{ch}_ks:\n\
                   %ks_{ch} = phi i64 [ 0, %{ch}_ks_hdr ], [ %ks_{ch}_n, %{ch}_ks ]\n\
                   %ak_{ch} = mul nuw nsw i64 %ks_{ch}, {a_row_b}",
                a_row_b = spec.rm as i64 * tile * 4
            );
            for ii in 0..rm_cur {
                let off_b = (i0 + ii) as i64 * tile * 4;
                let _ = writeln!(
                    code,
                    "  %ao_{ch}_a{ii} = add nuw nsw i64 %ak_{ch}, {off_b}\n\
                       %ap_{ch}_a{ii} = getelementptr inbounds i8, ptr %ap, i64 %ao_{ch}_a{ii}\n\
                       %za_{ch}_{ii} = load {v}, ptr %ap_{ch}_a{ii}, align {align}",
                    v = ops.vec_ty
                );
            }
            match spec.b_mode {
                SmeOutlinedB::SmemTransposed
                | SmeOutlinedB::RegTransposed { .. }
                | SmeOutlinedB::PackUntransposed16 { .. } => {
                    let _ = writeln!(code, "  %bk_{ch} = mul nuw nsw i64 %ks_{ch}, {}", spec.rn as i64 * tile * 4);
                    for jj in 0..rn_cur {
                        let off_b = (j0 + jj) as i64 * tile * 4;
                        let _ = writeln!(
                            code,
                            "  %bo_{ch}_b{jj} = add nuw nsw i64 %bk_{ch}, {off_b}\n\
                               %bp_{ch}_b{jj} = getelementptr inbounds i8, ptr %bp, i64 %bo_{ch}_b{jj}\n\
                               %zb_{ch}_{jj} = load {v}, ptr %bp_{ch}_b{jj}, align {align}",
                            v = ops.vec_ty
                        );
                    }
                }
                SmeOutlinedB::DirectF32 { bn } => {
                    let _ = writeln!(code, "  %bk_{ch} = mul nuw nsw i64 %ks_{ch}, {}", bn * 4);
                    for jj in 0..rn_cur {
                        let off_b = (j0 + jj) as i64 * tile * 4;
                        let _ = writeln!(
                            code,
                            "  %bo_{ch}_b{jj} = add nuw nsw i64 %bk_{ch}, {off_b}\n\
                               %bp_{ch}_b{jj} = getelementptr inbounds i8, ptr %b, i64 %bo_{ch}_b{jj}\n\
                               %zb_{ch}_{jj} = load {v}, ptr %bp_{ch}_b{jj}, align 16",
                            v = ops.vec_ty
                        );
                    }
                }
                SmeOutlinedB::DirectZip16 { bn } => {
                    let _ = writeln!(
                        code,
                        "  %br0_{ch} = mul nuw nsw i64 %ks_{ch}, {two_bn}\n\
                           %br1_{ch} = add nuw nsw i64 %br0_{ch}, {bn_b}",
                        two_bn = 2 * bn * 2,
                        bn_b = bn * 2
                    );
                    for pair in 0..(rn_cur / 2) {
                        let jj = pair * 2;
                        let col_b = (j0 + jj) as i64 * tile * 2;
                        let _ = writeln!(
                            code,
                            "  %bo0_{ch}_{pair} = add nuw nsw i64 %br0_{ch}, {col_b}\n\
                               %bp0_{ch}_{pair} = getelementptr inbounds i8, ptr %b, i64 %bo0_{ch}_{pair}\n\
                               %bo1_{ch}_{pair} = add nuw nsw i64 %br1_{ch}, {col_b}\n\
                               %bp1_{ch}_{pair} = getelementptr inbounds i8, ptr %b, i64 %bo1_{ch}_{pair}\n\
                               %r0_{ch}_{pair} = load {v}, ptr %bp0_{ch}_{pair}, align 16\n\
                               %r1_{ch}_{pair} = load {v}, ptr %bp1_{ch}_{pair}, align 16\n\
                               %zb_{ch}_{jj} = call {v} @llvm.aarch64.sve.zip1.{z}({v} %r0_{ch}_{pair}, {v} %r1_{ch}_{pair})\n\
                               %zb_{ch}_{jj1} = call {v} @llvm.aarch64.sve.zip2.{z}({v} %r0_{ch}_{pair}, {v} %r1_{ch}_{pair})",
                            v = ops.vec_ty,
                            z = ops.zip_sfx,
                            jj1 = jj + 1,
                        );
                    }
                }
            }
            for ii in 0..rm_cur {
                for jj in 0..rn_cur {
                    let cb = ii * rn_cur + jj;
                    let _ = writeln!(
                        code,
                        "  call void {}(i32 {cb}, {} %pgm, {} %pgm, {} %za_{ch}_{ii}, {} %zb_{ch}_{jj})",
                        ops.mopa_fn, ops.pg_ty, ops.pg_ty, ops.vec_ty, ops.vec_ty
                    );
                }
            }
            let _ = writeln!(
                code,
                "  %ks_{ch}_n = add nuw nsw i64 %ks_{ch}, 1\n\
                   %ks_{ch}_c = icmp slt i64 %ks_{ch}_n, {k_steps}\n\
                   br i1 %ks_{ch}_c, label %{ch}_ks, label %{ch}_st_hdr\n\
                 {ch}_st_hdr:\n  br label %{ch}_st\n{ch}_st:\n\
                   %r_{ch}_s = phi i64 [ 0, %{ch}_st_hdr ], [ %r_{ch}_sn, %{ch}_st ]\n\
                   %r_{ch}_si = trunc i64 %r_{ch}_s to i32\n\
                   %ro_{ch}_s = mul nuw nsw i64 %r_{ch}_s, {tile_b}",
                tile_b = tile * 4
            );
            for ii in 0..rm_cur {
                for jj in 0..rn_cur {
                    let cb = ii * rn_cur + jj;
                    let gtile = ((i0 + ii) * spec.rn + (j0 + jj)) as i64;
                    let g_b = gtile * tile * tile * 4;
                    let _ = writeln!(
                        code,
                        "  %do_{ch}_{cb} = add nuw nsw i64 %ro_{ch}_s, {g_b}\n\
                           %dp_{ch}_{cb} = getelementptr inbounds i8, ptr %dst, i64 %do_{ch}_{cb}\n\
                           call void @llvm.aarch64.sme.st1w.horiz(<vscale x 4 x i1> %pg4, ptr %dp_{ch}_{cb}, i32 {cb}, i32 %r_{ch}_si)"
                    );
                }
            }
            let _ = writeln!(
                code,
                "  %r_{ch}_sn = add nuw nsw i64 %r_{ch}_s, 1\n\
                   %r_{ch}_sc = icmp slt i64 %r_{ch}_sn, {tile}\n\
                   br i1 %r_{ch}_sc, label %{ch}_st, label %{ch}_done\n{ch}_done:"
            );

            chunk_idx += 1;
            j0 += rn_cur;
        }
        i0 += rm_cur;
    }
    let _ = writeln!(code, "  ret void\n}}}}\n; module_end");
    let _ = write!(code, "call void @{fn_name}(ptr {{0}}, ptr {{1}}, ptr {{2}}, ptr {{3}}, ptr {{4}}, ptr {{5}})");
    UOp::custom(smallvec![a_ptr, b_ptr, acc_ptr, dst_ptr, a_pack_ptr, b_pack_ptr], code, DType::Void)
        .rtag(Some(smallvec![tag as usize]))
}
