//! Apple Silicon M1–M3 legacy AMX coprocessor typed UOp builders.
//!
//! Instruction encoding: `0x00201000 | (op << 5) | reg_idx`, where
//! `op`: 0=`ldx`, 1=`ldy`, 4=`ldz`, 5=`stz`, 12=`fma32`, 17=`set`/`clr`.

use std::sync::Arc;

use smallvec::smallvec;
use svod_dtype::DType;
use svod_ir::UOp;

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

/// Emit `ldz` (`0x00201080`) or `stz` (`0x002010a0`) for one Z-row (`z_row`).
fn z_row_op(opcode: &str, ptr: Arc<UOp>, z_row: Arc<UOp>, tag: u64) -> Arc<UOp> {
    let code = format!(
        "%p{tag} = ptrtoint ptr {{0}} to i64\n\
         %zr{tag} = zext i32 {{1}} to i64\n\
         %zs{tag} = shl i64 %zr{tag}, 56\n\
         %op{tag} = or i64 %p{tag}, %zs{tag}\n\
         call void asm sideeffect \"mov x0, $0\\0A.word {opcode}\", \"r,~{{{{x0}}}},~{{{{memory}}}}\"(i64 %op{tag})"
    );
    UOp::custom(smallvec![ptr, z_row], code, DType::Void).rtag(Some(smallvec![tag as usize]))
}

/// Load 64-byte row from `ptr` into AMX Z register row `z_row` (`ldz`).
pub fn ldz(ptr: Arc<UOp>, z_row: Arc<UOp>, tag: u64) -> Arc<UOp> {
    z_row_op("0x00201080", ptr, z_row, tag)
}

/// Store 64-byte AMX Z register row `z_row` to `ptr` (`stz`).
pub fn stz(ptr: Arc<UOp>, z_row: Arc<UOp>, tag: u64) -> Arc<UOp> {
    z_row_op("0x002010a0", ptr, z_row, tag)
}

/// Load 64-byte vector from `ptr` into AMX `Y` (`0x00201020`) or `X` (`0x00201000`) register `reg`.
fn load_xy(opcode: &str, ptr: Arc<UOp>, reg: u64, tag: u64) -> Arc<UOp> {
    let reg_bits = reg << 56;
    let code = format!(
        "%p{tag} = ptrtoint ptr {{0}} to i64\n\
         %op{tag} = or i64 %p{tag}, {reg_bits}\n\
         call void asm sideeffect \"mov x0, $0\\0A.word {opcode}\", \"r,~{{{{x0}}}},~{{{{memory}}}}\"(i64 %op{tag})"
    );
    UOp::custom(smallvec![ptr], code, DType::Void).rtag(Some(smallvec![tag as usize]))
}

/// Load 64-byte vector into AMX `Y` register `reg` (`ldy`, rows operand).
pub fn ldy(ptr: Arc<UOp>, reg: u64, tag: u64) -> Arc<UOp> {
    load_xy("0x00201020", ptr, reg, tag)
}

/// Load 64-byte vector into AMX `X` register `reg` (`ldx`, cols operand).
pub fn ldx(ptr: Arc<UOp>, reg: u64, tag: u64) -> Arc<UOp> {
    load_xy("0x00201000", ptr, reg, tag)
}

/// Emit `fma32` (`0x00201180`): `Z[4*j + cblock][i] += Y[y_reg][j] * X[x_reg][i]`.
pub fn fma32(y_reg: u32, x_reg: u32, cblock: u32, tag: u64) -> Arc<UOp> {
    let operand: u64 = ((y_reg as u64) * 64) | (((x_reg as u64) * 64) << 10) | ((cblock as u64) << 20);
    let code = format!("call void asm sideeffect \"mov x0, $0\\0A.word 0x00201180\", \"r,~{{{{x0}}}}\"(i64 {operand})");
    UOp::custom(smallvec![], code, DType::Void).rtag(Some(smallvec![tag as usize]))
}
