//! Linux AArch64 ISA probing via `AT_HWCAP` / `AT_HWCAP2` and `prctl`.

use super::{CpuArchKind, CpuIsa, CpuMatrixIsa};

pub(super) fn probe_linux_aarch64_isa_current_cpu() -> CpuIsa {
    // Linux aarch64 AT_HWCAP / AT_HWCAP2 bit positions (arch/arm64/include/uapi/asm/hwcap.h).
    const HWCAP_FPHP: libc::c_ulong = 1 << 9;
    const HWCAP_ASIMDHP: libc::c_ulong = 1 << 10;
    const HWCAP_ASIMDDP: libc::c_ulong = 1 << 20;
    const HWCAP_SVE: libc::c_ulong = 1 << 22;
    const HWCAP2_SVEI8MM: libc::c_ulong = 1 << 9;
    const HWCAP2_SVEBF16: libc::c_ulong = 1 << 12;
    const HWCAP2_I8MM: libc::c_ulong = 1 << 13;
    const HWCAP2_BF16: libc::c_ulong = 1 << 14;
    const HWCAP2_SME: libc::c_ulong = 1 << 23;
    const HWCAP2_SME_F64F64: libc::c_ulong = 1 << 25;
    const HWCAP2_SME2: libc::c_ulong = 1 << 37;
    const HWCAP2_SME_B16B16: libc::c_ulong = 1 << 41;
    const HWCAP2_SME_F16F16: libc::c_ulong = 1 << 42;
    const PR_SME_GET_VL: libc::c_int = 64;
    const PR_SVE_GET_VL: libc::c_int = 51;
    const PR_VL_LEN_MASK: libc::c_int = 0xffff;

    let hwcap = unsafe { libc::getauxval(libc::AT_HWCAP) };
    let hwcap2 = unsafe { libc::getauxval(libc::AT_HWCAP2) };

    let native_f16 = (hwcap & (HWCAP_FPHP | HWCAP_ASIMDHP)) != 0;
    let dotprod_i8 = (hwcap & HWCAP_ASIMDDP) != 0;
    let has_sve = (hwcap & HWCAP_SVE) != 0;
    let i8mm = (hwcap2 & (HWCAP2_I8MM | HWCAP2_SVEI8MM)) != 0;
    let native_bf16 = (hwcap2 & (HWCAP2_BF16 | HWCAP2_SVEBF16)) != 0;
    let has_sme = (hwcap2 & HWCAP2_SME) != 0;

    let simd_bytes = if has_sve {
        let vl = unsafe { libc::prctl(PR_SVE_GET_VL, 0, 0, 0, 0) };
        if vl > 0 { ((vl & PR_VL_LEN_MASK) as usize).max(16) } else { 16 }
    } else {
        16
    };

    // Require a valid OS-reported SME streaming vector length; disable SME if
    // `PR_SME_GET_VL` fails rather than guessing a default SVL.
    let matrix = if has_sme {
        let svl = unsafe { libc::prctl(PR_SME_GET_VL, 0, 0, 0, 0) };
        let svl_bytes = if svl > 0 { (svl & PR_VL_LEN_MASK) as usize } else { 0 };
        if svl_bytes >= 16 {
            CpuMatrixIsa::ArmSme {
                sme2: (hwcap2 & HWCAP2_SME2) != 0,
                svl_bytes,
                f32f32: true,
                f16f32: true,
                b16f32: true,
                f16f16: (hwcap2 & HWCAP2_SME_F16F16) != 0,
                b16b16: (hwcap2 & HWCAP2_SME_B16B16) != 0,
                i8i32: true,
                f64f64: (hwcap2 & HWCAP2_SME_F64F64) != 0,
            }
        } else {
            CpuMatrixIsa::None
        }
    } else {
        CpuMatrixIsa::None
    };

    CpuIsa { arch: CpuArchKind::AArch64, simd_bytes, simd_regs: 32, native_f16, native_bf16, dotprod_i8, i8mm, matrix }
}
