//! Typed CPU ISA UOp builders (mirroring `svod-cuda::nvptx`).
//!
//! Keeps ISA-specific LLVM intrinsic names, inline assembly encodings, and
//! `; target_feature:` / `; fn_attr:` directives inside `svod-cpu` rather than
//! scattering raw LLVM IR strings across `svod-tk`.

pub mod apple_amx;
pub mod arm_sme;
pub mod intel_amx;
pub mod simd_dot;

use std::sync::Arc;

use smallvec::smallvec;
use svod_dtype::DType;
use svod_ir::UOp;

/// Pack two 16-bit elements at pointers `p0` (low half) and `p1` (high half)
/// into one 32-bit VNNI/SME word at `dst_ptr`. Shared by ARM SME untransposed
/// 16-bit B packing and Intel AMX VNNI 16-bit B packing.
pub fn pack_16b_pair_to_u32(p0: Arc<UOp>, p1: Arc<UOp>, dst_ptr: Arc<UOp>, tag: u64) -> Arc<UOp> {
    let code = format!(
        "%a{tag} = load i16, ptr {{0}}, align 2\n\
         %b{tag} = load i16, ptr {{1}}, align 2\n\
         %az{tag} = zext i16 %a{tag} to i32\n\
         %bz{tag} = zext i16 %b{tag} to i32\n\
         %bs{tag} = shl i32 %bz{tag}, 16\n\
         %w{tag} = or i32 %az{tag}, %bs{tag}\n\
         store i32 %w{tag}, ptr {{2}}, align 4"
    );
    UOp::custom(smallvec![p0, p1, dst_ptr], code, DType::Void).rtag(Some(smallvec![tag as usize]))
}
