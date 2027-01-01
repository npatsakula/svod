//! Intel AMX (`x86_amx` `.internal` tile intrinsics) typed UOp builders.

use std::fmt::Write;
use std::sync::Arc;

use smallvec::{SmallVec, smallvec};
use svod_dtype::{DType, ScalarDType};
use svod_ir::UOp;

const DECL_MEMSET: &str = "declare void @llvm.memset.p0.i64(ptr nocapture writeonly, i8, i64, i1 immarg)\n";
const DECL_LDTILECFG: &str = "declare void @llvm.x86.ldtilecfg(ptr)\n";
const DECL_TILERELEASE: &str = "declare void @llvm.x86.tilerelease()\n";
const DECL_TILELOAD: &str = "declare x86_amx @llvm.x86.tileloadd64.internal(i16, i16, ptr, i64)\n";
const DECL_TILESTORE: &str = "declare void @llvm.x86.tilestored64.internal(i16, i16, ptr, i64, x86_amx)\n";

/// Per-dtype Intel AMX `tdp*` intrinsic descriptor.
#[derive(Clone, Copy, Debug)]
pub struct IntelAmxOps {
    pub features: &'static str,
    pub tdp_fn: &'static str,
    pub tdp_decl: &'static str,
}

/// Resolve Intel AMX `tdp*` intrinsic metadata for `dtype`, or `None` if unsupported.
pub const fn ops_for(dtype: ScalarDType) -> Option<IntelAmxOps> {
    match dtype {
        ScalarDType::BFloat16 => Some(IntelAmxOps {
            features: "; target_feature: +amx-tile,+amx-bf16\n",
            tdp_fn: "@llvm.x86.tdpbf16ps.internal",
            tdp_decl: "declare x86_amx @llvm.x86.tdpbf16ps.internal(i16, i16, i16, x86_amx, x86_amx, x86_amx)\n",
        }),
        ScalarDType::Float16 => Some(IntelAmxOps {
            features: "; target_feature: +amx-tile,+amx-fp16\n",
            tdp_fn: "@llvm.x86.tdpfp16ps.internal",
            tdp_decl: "declare x86_amx @llvm.x86.tdpfp16ps.internal(i16, i16, i16, x86_amx, x86_amx, x86_amx)\n",
        }),
        ScalarDType::Int8 => Some(IntelAmxOps {
            features: "; target_feature: +amx-tile,+amx-int8\n",
            tdp_fn: "@llvm.x86.tdpbssd.internal",
            tdp_decl: "declare x86_amx @llvm.x86.tdpbssd.internal(i16, i16, i16, x86_amx, x86_amx, x86_amx)\n",
        }),
        _ => None,
    }
}

/// Configure palette-1 (all 8 tiles `tmm0..tmm7` = 16 rows × 64 bytes) via `ldtilecfg`.
pub fn prologue_ldtilecfg(cfg_ptr: Arc<UOp>, tag: u64) -> Arc<UOp> {
    let code = format!(
        "; target_feature: +amx-tile\n{DECL_MEMSET}{DECL_LDTILECFG}\
         call void @llvm.memset.p0.i64(ptr align 64 {{0}}, i8 0, i64 64, i1 false)\n\
         store i8 1, ptr {{0}}, align 64\n\
         %c16_{tag} = getelementptr inbounds i8, ptr {{0}}, i64 16\n\
         store <8 x i16> <i16 64, i16 64, i16 64, i16 64, i16 64, i16 64, i16 64, i16 64>, ptr %c16_{tag}, align 16\n\
         %r48_{tag} = getelementptr inbounds i8, ptr {{0}}, i64 48\n\
         store <8 x i8> <i8 16, i8 16, i8 16, i8 16, i8 16, i8 16, i8 16, i8 16>, ptr %r48_{tag}, align 16\n\
         call void @llvm.x86.ldtilecfg(ptr {{0}})"
    );
    UOp::custom(smallvec![cfg_ptr], code, DType::Void).rtag(Some(smallvec![tag as usize]))
}

/// Release Intel AMX tile state at kernel exit (`tilerelease`).
pub fn epilogue_tilerelease(tag: u64) -> Arc<UOp> {
    UOp::custom(
        smallvec![],
        format!("; target_feature: +amx-tile\n{DECL_TILERELEASE}call void @llvm.x86.tilerelease()"),
        DType::Void,
    )
    .rtag(Some(smallvec![tag as usize]))
}

/// Emit a register-resident `rm_cur × rn_cur` (`≤ 2×2`) Intel AMX tile MMA block
/// (`tileloadd` C → `k_blocks` × (`tileloadd` A/B + `tdp*`) → `tilestored` C).
#[allow(clippy::too_many_arguments)]
pub fn tile_mma_block(
    ops: IntelAmxOps,
    rm_cur: u32,
    rn_cur: u32,
    k_blocks: i64,
    a_stride_bytes: i64,
    acc_ptrs: &[Arc<UOp>],
    dst_ptrs: &[Arc<UOp>],
    b_ptrs: &[Arc<UOp>], // length = k_blocks * rn_cur
    a_ptrs: &[Arc<UOp>], // length = k_blocks * rm_cur
    tag: u64,
) -> Arc<UOp> {
    let tiles = (rm_cur * rn_cur) as usize;
    let mut deps: SmallVec<[Arc<UOp>; 4]> = SmallVec::with_capacity(tiles * 2 + b_ptrs.len() + a_ptrs.len());
    let mut acc_deps = Vec::with_capacity(tiles);
    let mut dst_deps = Vec::with_capacity(tiles);
    for idx in 0..tiles {
        acc_deps.push(deps.len());
        deps.push(acc_ptrs[idx].clone());
        dst_deps.push(deps.len());
        deps.push(dst_ptrs[idx].clone());
    }
    let mut code = format!("{}{DECL_TILELOAD}{DECL_TILESTORE}{}", ops.features, ops.tdp_decl);
    for (c_idx, &acc_dep) in acc_deps.iter().enumerate() {
        let _ = writeln!(
            code,
            "%tc{tag}_{c_idx}_0 = call x86_amx @llvm.x86.tileloadd64.internal(i16 16, i16 64, ptr {{{acc_dep}}}, i64 64)"
        );
    }
    let rn = rn_cur as usize;
    let rm = rm_cur as usize;
    for kb in 0..k_blocks as usize {
        let next = kb + 1;
        for jj in 0..rn {
            let bi = deps.len();
            deps.push(b_ptrs[kb * rn + jj].clone());
            let _ = writeln!(
                code,
                "%tb{tag}_{kb}_{jj} = call x86_amx @llvm.x86.tileloadd64.internal(i16 16, i16 64, ptr {{{bi}}}, i64 64)"
            );
        }
        for ii in 0..rm {
            let ai = deps.len();
            deps.push(a_ptrs[kb * rm + ii].clone());
            let _ = writeln!(
                code,
                "%ta{tag}_{kb}_{ii} = call x86_amx @llvm.x86.tileloadd64.internal(i16 16, i16 64, ptr {{{ai}}}, i64 {a_stride_bytes})"
            );
            for jj in 0..rn {
                let c_idx = ii * rn + jj;
                let _ = writeln!(
                    code,
                    "%tc{tag}_{c_idx}_{next} = call x86_amx {}(i16 16, i16 64, i16 64, x86_amx %tc{tag}_{c_idx}_{kb}, x86_amx %ta{tag}_{kb}_{ii}, x86_amx %tb{tag}_{kb}_{jj})",
                    ops.tdp_fn
                );
            }
        }
    }
    for (c_idx, &dst_dep) in dst_deps.iter().enumerate() {
        let _ = writeln!(
            code,
            "call void @llvm.x86.tilestored64.internal(i16 16, i16 64, ptr {{{dst_dep}}}, i64 64, x86_amx %tc{tag}_{c_idx}_{k_blocks})"
        );
    }
    UOp::custom(deps, code, DType::Void).rtag(Some(smallvec![tag as usize]))
}

/// Pack 4 signed bytes (`i8`) at `p0..p3` into one 32-bit VNNI word at `dst_ptr`.
pub fn pack_i8_quad_to_u32(
    p0: Arc<UOp>,
    p1: Arc<UOp>,
    p2: Arc<UOp>,
    p3: Arc<UOp>,
    dst_ptr: Arc<UOp>,
    tag: u64,
) -> Arc<UOp> {
    let code = format!(
        "%b0_{tag} = load i8, ptr {{0}}, align 1\n\
         %b1_{tag} = load i8, ptr {{1}}, align 1\n\
         %b2_{tag} = load i8, ptr {{2}}, align 1\n\
         %b3_{tag} = load i8, ptr {{3}}, align 1\n\
         %z0_{tag} = zext i8 %b0_{tag} to i32\n\
         %z1_{tag} = zext i8 %b1_{tag} to i32\n\
         %z2_{tag} = zext i8 %b2_{tag} to i32\n\
         %z3_{tag} = zext i8 %b3_{tag} to i32\n\
         %s1_{tag} = shl i32 %z1_{tag}, 8\n\
         %s2_{tag} = shl i32 %z2_{tag}, 16\n\
         %s3_{tag} = shl i32 %z3_{tag}, 24\n\
         %o0_{tag} = or i32 %z0_{tag}, %s1_{tag}\n\
         %o1_{tag} = or i32 %s2_{tag}, %s3_{tag}\n\
         %w_{tag} = or i32 %o0_{tag}, %o1_{tag}\n\
         store i32 %w_{tag}, ptr {{4}}, align 4"
    );
    UOp::custom(smallvec![p0, p1, p2, p3, dst_ptr], code, DType::Void).rtag(Some(smallvec![tag as usize]))
}
