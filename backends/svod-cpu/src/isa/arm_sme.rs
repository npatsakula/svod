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
/// body, fresh ZA state, fixed `vscale_range`, and minimal ISA
/// `; target_feature:` list).
pub fn fn_header(svl_bytes: usize, need_bf16: bool, need_fp16: bool) -> String {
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
