//! x86_64 CPUID + XCR0 + Linux Intel AMX permission probing.

use super::{CpuArchKind, CpuIsa, CpuMatrixIsa};

#[allow(unused_unsafe)]
pub(super) fn probe_x86_64_isa_current_cpu() -> CpuIsa {
    use core::arch::x86_64::{__cpuid, __cpuid_count, _xgetbv};

    // SAFETY: CPUID is always available on x86_64.
    let max_leaf = unsafe { __cpuid(0) }.eax;
    let leaf1 = unsafe { __cpuid(1) };
    let osxsave = (leaf1.ecx & (1 << 27)) != 0;
    let avx_hw = (leaf1.ecx & (1 << 28)) != 0;

    let xcr0 = if osxsave { unsafe { _xgetbv(0) } } else { 0 };
    let os_avx = (xcr0 & 0x6) == 0x6;
    let os_avx512 = os_avx && ((xcr0 & 0xE0) == 0xE0);
    let os_amx = (xcr0 & 0x60000) == 0x60000;

    let zero_cpuid = core::arch::x86_64::CpuidResult { eax: 0, ebx: 0, ecx: 0, edx: 0 };
    let (leaf7_0, leaf7_1) = if max_leaf >= 7 {
        let l7_0 = unsafe { __cpuid_count(7, 0) };
        let l7_1 = if l7_0.eax >= 1 { unsafe { __cpuid_count(7, 1) } } else { zero_cpuid };
        (l7_0, l7_1)
    } else {
        (zero_cpuid, zero_cpuid)
    };

    let avx2 = os_avx && avx_hw && (leaf7_0.ebx & (1 << 5)) != 0;
    let avx512f = os_avx512 && (leaf7_0.ebx & (1 << 16)) != 0;
    let avx512vnni = avx512f && (leaf7_0.ecx & (1 << 11)) != 0;
    let avx512fp16 = avx512f && (leaf7_0.edx & (1 << 23)) != 0;
    let avx512bf16 = avx512f && (leaf7_1.eax & (1 << 5)) != 0;
    let avxvnni = avx2 && (leaf7_1.eax & (1 << 4)) != 0;
    let avxvnniint8 = avx2 && (leaf7_1.edx & (1 << 4)) != 0;

    let amx_tile_hw = (leaf7_0.edx & (1 << 24)) != 0;
    let amx_bf16_hw = amx_tile_hw && (leaf7_0.edx & (1 << 22)) != 0;
    let amx_int8_hw = amx_tile_hw && (leaf7_0.edx & (1 << 25)) != 0;
    let amx_fp16_hw = amx_tile_hw && (leaf7_1.eax & (1 << 21)) != 0;

    // Linux sets XCR0[17:18] globally at boot while arming per-task XFD until
    // `arch_prctl(ARCH_REQ_XCOMP_PERM, XFEATURE_XTILEDATA)` succeeds. Both
    // OS XCR0 support and per-process kernel opt-in are required to avoid SIGILL.
    let amx_any_compute = amx_bf16_hw || amx_fp16_hw || amx_int8_hw;
    let matrix = if amx_tile_hw && amx_any_compute && os_amx && request_linux_amx_permission() {
        CpuMatrixIsa::IntelAmx { bf16: amx_bf16_hw, fp16: amx_fp16_hw, int8: amx_int8_hw }
    } else {
        CpuMatrixIsa::None
    };

    let (simd_bytes, simd_regs) = if avx512f {
        (64, 32)
    } else if avx2 {
        (32, 16)
    } else {
        (16, 16)
    };

    CpuIsa {
        arch: CpuArchKind::X86_64,
        simd_bytes,
        simd_regs,
        native_f16: avx512fp16,
        native_bf16: avx512bf16,
        dotprod_i8: avx512vnni || avxvnni || avxvnniint8,
        i8mm: false,
        matrix,
    }
}

/// Request Linux kernel XSAVE tile permission for Intel AMX (`ARCH_REQ_XCOMP_PERM`).
#[cfg(target_os = "linux")]
fn request_linux_amx_permission() -> bool {
    const ARCH_REQ_XCOMP_PERM: libc::c_long = 0x1023;
    const XFEATURE_XTILEDATA: libc::c_ulong = 18;
    // SAFETY: Linux kernel arch_prctl syscall requesting per-process AMX tile permission.
    let rc = unsafe { libc::syscall(libc::SYS_arch_prctl, ARCH_REQ_XCOMP_PERM, XFEATURE_XTILEDATA) };
    rc == 0
}

#[cfg(not(target_os = "linux"))]
fn request_linux_amx_permission() -> bool {
    false
}
