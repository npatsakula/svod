//! Linux RISC-V 64 ISA probing via `AT_HWCAP` and `vlenb` CSR.

use super::{CpuArchKind, CpuIsa, CpuMatrixIsa};

pub(super) fn probe_linux_riscv64_isa_current_cpu() -> CpuIsa {
    const COMPAT_HWCAP_ISA_V: libc::c_ulong = 1 << (b'v' - b'a');
    let hwcap = unsafe { libc::getauxval(libc::AT_HWCAP) };
    let has_v = (hwcap & COMPAT_HWCAP_ISA_V) != 0;
    let simd_bytes = if has_v {
        let vlenb: usize;
        // SAFETY: `vlenb` CSR (0xc22) is readable in user mode whenever ISA V is present.
        unsafe { core::arch::asm!("csrr {}, vlenb", out(reg) vlenb, options(nomem, nostack)) };
        vlenb.max(16)
    } else {
        16
    };
    CpuIsa {
        arch: CpuArchKind::RiscV64,
        simd_bytes,
        simd_regs: 32,
        native_f16: false,
        native_bf16: false,
        dotprod_i8: false,
        i8mm: false,
        matrix: CpuMatrixIsa::None,
        llvm_cpu: String::new(),
        llvm_features: if has_v { "+v".into() } else { String::new() },
    }
}
