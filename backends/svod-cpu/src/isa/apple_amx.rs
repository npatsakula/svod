//! Apple Silicon M1–M3 legacy AMX coprocessor typed UOp builders.
//!
//! Instruction encoding: `0x00201000 | (op << 5) | reg_idx`, where `reg_idx = 0`
//! (`x0`, pinned via LLVM's `{x0}` constraint) and `op`:
//! `0`=ldx, `1`=ldy, `3`=sty, `4`=ldz, `5`=stz, `6`=ldzi, `7`=stzi, `9`=extrv,
//! `12`=fma32, `17`=set/clr, `20`=matint, `21`=matfp.

use std::sync::Arc;

use smallvec::smallvec;
use svod_dtype::DType;
use svod_ir::UOp;

const MEMCPY_DECL: &str =
    "declare void @llvm.memcpy.p0.p0.i64(ptr noalias writeonly, ptr noalias readonly, i64, i1 immarg)\n";

/// Emit `AMX_SET` (`0x00201220`) once at kernel entry.
pub fn prologue_set(tag: u64) -> Arc<UOp> {
    UOp::custom(
        smallvec![],
        "call void asm sideeffect \"nop\\0Anop\\0Anop\\0A.word 0x00201220\", \"~{{memory}}\"()".to_string(),
        DType::Void,
    )
    .rtag(Some(smallvec![tag as usize]))
}

/// Emit `AMX_CLR` (`0x00201221`) once at kernel exit.
pub fn epilogue_clr(tag: u64) -> Arc<UOp> {
    UOp::custom(
        smallvec![],
        "call void asm sideeffect \"nop\\0Anop\\0Anop\\0A.word 0x00201221\", \"~{{memory}}\"()".to_string(),
        DType::Void,
    )
    .rtag(Some(smallvec![tag as usize]))
}

/// Emit an AMX instruction taking a 64-bit constant operand in `x0`.
fn imm_op(opcode: &str, operand: u64, tag: u64) -> Arc<UOp> {
    let code = format!("call void asm sideeffect \".word {opcode}\", \"{{{{x0}}}}\"(i64 {operand})");
    UOp::custom(smallvec![], code, DType::Void).rtag(Some(smallvec![tag as usize]))
}

/// Emit an AMX memory instruction combining `ptr` (`{0}`) with a shifted runtime
/// `row_field` (`{1}`) and constant `extra_bits`.
fn ptr_row_op(opcode: &str, ptr: Arc<UOp>, row_field: Arc<UOp>, shift: u32, extra_bits: u64, tag: u64) -> Arc<UOp> {
    let extra = if extra_bits != 0 {
        format!("%op{tag} = or i64 %op0_{tag}, {extra_bits}\n")
    } else {
        format!("%op{tag} = add i64 %op0_{tag}, 0\n")
    };
    let code = format!(
        "%p{tag} = ptrtoint ptr {{0}} to i64\n\
         %zr{tag} = zext i32 {{1}} to i64\n\
         %zs{tag} = shl i64 %zr{tag}, {shift}\n\
         %op0_{tag} = or i64 %p{tag}, %zs{tag}\n\
         {extra}\
         call void asm sideeffect \".word {opcode}\", \"{{{{x0}}}},~{{{{memory}}}}\"(i64 %op{tag})"
    );
    UOp::custom(smallvec![ptr, row_field], code, DType::Void).rtag(Some(smallvec![tag as usize]))
}

/// Emit an AMX memory instruction combining `ptr` (`{0}`) with a constant register index (`reg << 56`).
fn ptr_reg_op(opcode: &str, ptr: Arc<UOp>, reg: u64, tag: u64) -> Arc<UOp> {
    let reg_bits = reg << 56;
    let code = format!(
        "%p{tag} = ptrtoint ptr {{0}} to i64\n\
         %op{tag} = or i64 %p{tag}, {reg_bits}\n\
         call void asm sideeffect \".word {opcode}\", \"{{{{x0}}}},~{{{{memory}}}}\"(i64 %op{tag})"
    );
    UOp::custom(smallvec![ptr], code, DType::Void).rtag(Some(smallvec![tag as usize]))
}

/// Load 64-byte row from `ptr` into AMX Z register row `z_row` (`ldz`, `0x00201080`).
pub fn ldz(ptr: Arc<UOp>, z_row: Arc<UOp>, tag: u64) -> Arc<UOp> {
    ptr_row_op("0x00201080", ptr, z_row, 56, 0, tag)
}

/// Store 64-byte AMX Z register row `z_row` to `ptr` (`stz`, `0x002010a0`).
pub fn stz(ptr: Arc<UOp>, z_row: Arc<UOp>, tag: u64) -> Arc<UOp> {
    ptr_row_op("0x002010a0", ptr, z_row, 56, 0, tag)
}

/// Load 64-byte interleaved half-row (`half` = `0` for left cols `0..16`, `1` for
/// right cols `16..32`) into Z register pair `(2*row, 2*row + 1)` (`ldzi`, `0x002010c0`).
pub fn ldzi(ptr: Arc<UOp>, row: Arc<UOp>, half: u64, tag: u64) -> Arc<UOp> {
    ptr_row_op("0x002010c0", ptr, row, 57, (half & 1) << 56, tag)
}

/// Store 64-byte interleaved half-row from Z register pair `(2*row, 2*row + 1)`
/// to `ptr` (`stzi`, `0x002010e0`).
pub fn stzi(ptr: Arc<UOp>, row: Arc<UOp>, half: u64, tag: u64) -> Arc<UOp> {
    ptr_row_op("0x002010e0", ptr, row, 57, (half & 1) << 56, tag)
}

/// Load 64-byte vector into AMX `Y` register `reg` (`ldy`, `0x00201020`, rows operand).
pub fn ldy(ptr: Arc<UOp>, reg: u64, tag: u64) -> Arc<UOp> {
    ptr_reg_op("0x00201020", ptr, reg, tag)
}

/// Load 64-byte vector into AMX `X` register `reg` (`ldx`, `0x00201000`, cols operand).
pub fn ldx(ptr: Arc<UOp>, reg: u64, tag: u64) -> Arc<UOp> {
    ptr_reg_op("0x00201000", ptr, reg, tag)
}

/// Store 64-byte AMX `Y` register `reg` to `ptr` (`sty`, `0x00201060`).
pub fn sty(ptr: Arc<UOp>, reg: u64, tag: u64) -> Arc<UOp> {
    ptr_reg_op("0x00201060", ptr, reg, tag)
}

/// Extract column `col` (`i32` element index) from AMX `Z` into `Y[y_reg]` via
/// hardware `extrv` (`0x00201120`) for `elem_bytes` in `{1, 2, 4}`:
/// - `4` (32-bit): `26=0, 28=1`, `z_col = col * 4`, extracts 16 × 32-bit from `Z[4*j]`.
/// - `2` (16-bit): `26=0, 28=2`, `z_col = col * 2`, extracts 32 × 16-bit from `Z[2*j]`.
/// - `1` (8-bit):  `26=1, 10=1, 63=0, 11=0`, `z_col = col`, extracts 64 × 8-bit from `Z[j]`.
pub fn extrv_col_to_y(elem_bytes: i64, col: Arc<UOp>, y_reg: u64, tag: u64) -> Arc<UOp> {
    let (base_bits, col_shift): (u64, u32) = match elem_bytes {
        4 => ((1u64 << 28) | (y_reg * 64), 22), // (col * 4) << 20 == col << 22
        2 => ((2u64 << 28) | (y_reg * 64), 21), // (col * 2) << 20 == col << 21
        1 => ((1u64 << 26) | (1u64 << 10) | (y_reg * 64), 20),
        other => unreachable!("unsupported Apple AMX extrv elem_bytes={other}"),
    };
    let code = format!(
        "%ec{tag} = zext i32 {{0}} to i64\n\
         %es{tag} = shl i64 %ec{tag}, {col_shift}\n\
         %op{tag} = or i64 %es{tag}, {base_bits}\n\
         call void asm sideeffect \".word 0x00201120\", \"{{{{x0}}}}\"(i64 %op{tag})"
    );
    UOp::custom(smallvec![col], code, DType::Void).rtag(Some(smallvec![tag as usize]))
}

/// Emit `fma32` (`0x00201180`): `Z[4*j + cblock][i] += Y[y_reg][j] * X[x_reg][i]`.
pub fn fma32(y_reg: u32, x_reg: u32, cblock: u32, tag: u64) -> Arc<UOp> {
    let operand: u64 = ((y_reg as u64) * 64) | (((x_reg as u64) * 64) << 10) | ((cblock as u64) << 20);
    imm_op("0x00201180", operand, tag)
}

/// Zero one `16×16` `f32` Z-tile (`cblock`) in a single `fma32` instruction
/// (`skip_x | skip_y | skip_z` = bits `29|28|27`).
pub fn fma32_zero(cblock: u32, tag: u64) -> Arc<UOp> {
    let operand: u64 = (1u64 << 29) | (1u64 << 28) | (1u64 << 27) | ((cblock as u64) << 20);
    imm_op("0x00201180", operand, tag)
}

/// Emit native 16-bit → `f32` `matfp` (`0x002012a0`) computing a `32×32` `f32`
/// interleaved-Z outer product (`lane_mode = 1` for `bf16` on M2+, `3` for `f16` on M1+).
/// Setting `zero_z = true` uses X-enable mode 0, value 3 (`3 << 32`) to zero all
/// 64 Z-rows in a single instruction.
pub fn matfp_16_f32(bf16: bool, zero_z: bool, tag: u64) -> Arc<UOp> {
    matfp_16_f32_regs(bf16, 0, 0, zero_z, tag)
}

/// [`matfp_16_f32`] targeting explicit `Y[y_reg]` and `X[x_reg]` registers
/// (each `0..8`) for unrolled K-loops.
pub fn matfp_16_f32_regs(bf16: bool, y_reg: u64, x_reg: u64, zero_z: bool, tag: u64) -> Arc<UOp> {
    let lane_mode = if bf16 { 1u64 } else { 3u64 };
    let z_zero = if zero_z { 3u64 << 32 } else { 0 };
    let regs = ((y_reg & 7) * 64) | (((x_reg & 7) * 64) << 10);
    imm_op("0x002012a0", (lane_mode << 42) | z_zero | regs, tag)
}

/// Zero all 64 AMX Z-rows in a single instruction (valid on M1+ via `matfp`
/// `f16` X-enable mode 0, value 3).
pub fn zero_z_all(tag: u64) -> Arc<UOp> {
    matfp_16_f32(false, true, tag)
}

/// Emit native signed `i8 × i8 → i32` `matint` (`0x00201280`, ALU mode `8`,
/// lane mode `10`, signed X & Y, X & Y shuffle `S2`) computing a `16×64` `i32`
/// outer product (`Z[4*r + s][q] += Y[y_off_bytes + r] * X[x_reg*64 + s*16 + q]`).
/// Setting `zero_z = true` zeroes all 64 Z-rows in a single instruction.
pub fn matint_i8_i32(y_off_bytes: u64, zero_z: bool, tag: u64) -> Arc<UOp> {
    matint_i8_i32_regs(y_off_bytes, 0, zero_z, tag)
}

/// [`matint_i8_i32`] targeting explicit `X[x_reg]` (`0..8`) and byte offset `y_off_bytes` (`0..512`).
pub fn matint_i8_i32_regs(y_off_bytes: u64, x_reg: u64, zero_z: bool, tag: u64) -> Arc<UOp> {
    let base: u64 = (1u64 << 63) // X signed
        | (8u64 << 47)           // ALU mode 8 (8-bit widening MAC)
        | (10u64 << 42)          // lane mode 10 (i8 x i8 -> i32, all 64 Z rows)
        | (2u64 << 29)           // X shuffle S2: 4x16 contiguous cols -> Z[4*r + 0..4]
        | (2u64 << 27)           // Y shuffle S2: 16 contiguous rows -> every 4th Y lane
        | (1u64 << 26); // Y signed
    let z_zero = if zero_z { 3u64 << 32 } else { 0 };
    let x_off = ((x_reg & 7) * 64) << 10;
    imm_op("0x00201280", base | z_zero | x_off | (y_off_bytes & 0x1ff), tag)
}

/// Copy `bytes` from `src_ptr` into 64-byte-aligned `dst_ptr` (used when
/// padding narrow untransposed Smem B rows to a full 64-byte AMX vector).
pub fn memcpy_row(dst_ptr: Arc<UOp>, src_ptr: Arc<UOp>, bytes: usize, tag: u64) -> Arc<UOp> {
    let code = format!(
        "{MEMCPY_DECL}call void @llvm.memcpy.p0.p0.i64(ptr align 64 {{0}}, ptr align 1 {{1}}, i64 {bytes}, i1 false)"
    );
    UOp::custom(smallvec![dst_ptr, src_ptr], code, DType::Void).rtag(Some(smallvec![tag as usize]))
}
