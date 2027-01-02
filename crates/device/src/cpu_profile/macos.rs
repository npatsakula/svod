//! macOS CPU topology, cache, and ISA probing via `libc::sysctlbyname`.

use crate::error::{DeviceUnavailableSnafu, Result};

#[cfg(target_arch = "aarch64")]
use super::{CpuArchKind, CpuMatrixIsa};
use super::{CpuIsa, CpuNodeProfile};

fn sysctl_u64(name: &str) -> Option<u64> {
    let c_name = std::ffi::CString::new(name).ok()?;
    let mut val64: u64 = 0;
    let mut size = std::mem::size_of::<u64>();
    let rc = unsafe {
        libc::sysctlbyname(
            c_name.as_ptr(),
            (&raw mut val64).cast::<libc::c_void>(),
            &raw mut size,
            std::ptr::null_mut(),
            0,
        )
    };
    if rc == 0 {
        if size == std::mem::size_of::<u32>() {
            let mut val32: u32 = 0;
            let mut size32 = std::mem::size_of::<u32>();
            let rc32 = unsafe {
                libc::sysctlbyname(
                    c_name.as_ptr(),
                    (&raw mut val32).cast::<libc::c_void>(),
                    &raw mut size32,
                    std::ptr::null_mut(),
                    0,
                )
            };
            return (rc32 == 0).then_some(val32 as u64);
        }
        return Some(val64);
    }
    // Retry as u32 when kernel rejects an 8-byte buffer for a 4-byte sysctl.
    let mut val32: u32 = 0;
    let mut size32 = std::mem::size_of::<u32>();
    let rc32 = unsafe {
        libc::sysctlbyname(
            c_name.as_ptr(),
            (&raw mut val32).cast::<libc::c_void>(),
            &raw mut size32,
            std::ptr::null_mut(),
            0,
        )
    };
    (rc32 == 0).then_some(val32 as u64)
}

#[cfg(target_arch = "aarch64")]
fn sysctl_bool(name: &str) -> bool {
    sysctl_u64(name).unwrap_or(0) != 0
}

pub(super) fn probe_macos(numa_node: usize) -> Result<CpuNodeProfile> {
    if numa_node != 0 {
        return DeviceUnavailableSnafu {
            reason: format!("CPU:{numa_node} does not exist on macOS (only CPU:0 is available)"),
        }
        .fail();
    }

    // Query `hw.perflevel0.*` (P-cores) first; top-level `hw.l1dcachesize` /
    // `hw.l2cachesize` return E-core sizes on Apple Silicon.
    let p_count = sysctl_u64("hw.perflevel0.physicalcpu")
        .or_else(|| sysctl_u64("hw.physicalcpu"))
        .map(|v| v as usize)
        .filter(|&v| v > 0)
        .unwrap_or_else(|| std::thread::available_parallelism().map(usize::from).unwrap_or(1));
    let e_count = sysctl_u64("hw.perflevel1.physicalcpu").unwrap_or(0) as usize;
    let l1d_bytes = sysctl_u64("hw.perflevel0.l1dcachesize")
        .or_else(|| sysctl_u64("hw.l1dcachesize"))
        .map(|v| v as usize)
        .filter(|&v| v > 0)
        .unwrap_or(64 * 1024);
    let l2_bytes = sysctl_u64("hw.perflevel0.l2cachesize")
        .or_else(|| sysctl_u64("hw.l2cachesize"))
        .map(|v| v as usize)
        .filter(|&v| v > 0)
        .unwrap_or(4 * 1024 * 1024);
    let l2_shared_by =
        sysctl_u64("hw.perflevel0.cpusperl2").map(|v| v as usize).filter(|&v| v > 0).unwrap_or(1).min(p_count).max(1);
    let l3_bytes = sysctl_u64("hw.l3cachesize").unwrap_or(0) as usize;
    let cache_line_bytes = sysctl_u64("hw.cachelinesize").map(|v| v as usize).filter(|&v| v >= 32).unwrap_or(64);

    let p_cores: Vec<u32> = (0..p_count as u32).collect();
    let e_cores: Vec<u32> = (p_count as u32..(p_count + e_count) as u32).collect();
    let clusters: Vec<Vec<u32>> = p_cores.chunks(l2_shared_by).map(|c| c.to_vec()).collect();

    let isa = probe_macos_isa();

    Ok(CpuNodeProfile {
        numa_node: 0,
        socket_id: 0,
        total_numa_nodes: 1,
        p_cores,
        e_cores,
        clusters,
        cache_line_bytes,
        l1d_bytes,
        l2_bytes,
        l2_shared_by,
        l3_bytes,
        isa,
    })
}

fn probe_macos_isa() -> CpuIsa {
    #[cfg(target_arch = "aarch64")]
    {
        let native_f16 = sysctl_bool("hw.optional.arm.FEAT_FP16");
        let native_bf16 = sysctl_bool("hw.optional.arm.FEAT_BF16");
        let dotprod_i8 = sysctl_bool("hw.optional.arm.FEAT_DotProd");
        let i8mm = sysctl_bool("hw.optional.arm.FEAT_I8MM");
        let has_sme = sysctl_bool("hw.optional.arm.FEAT_SME");

        let matrix = if has_sme {
            // Require a valid OS-reported streaming vector length; never guess a
            // default SVL if the sysctl query fails.
            if let Some(svl_bytes) =
                sysctl_u64("hw.optional.arm.sme_max_svl_b").map(|v| v as usize).filter(|&v| v >= 16)
            {
                CpuMatrixIsa::ArmSme {
                    sme2: sysctl_bool("hw.optional.arm.FEAT_SME2"),
                    svl_bytes,
                    f32f32: sysctl_bool("hw.optional.arm.SME_F32F32"),
                    f16f32: sysctl_bool("hw.optional.arm.SME_F16F32"),
                    b16f32: sysctl_bool("hw.optional.arm.SME_B16F32"),
                    f16f16: sysctl_bool("hw.optional.arm.FEAT_SME_F16F16"),
                    b16b16: sysctl_bool("hw.optional.arm.FEAT_SME_B16B16"),
                    i8i32: sysctl_bool("hw.optional.arm.SME_I8I32"),
                    f64f64: sysctl_bool("hw.optional.arm.FEAT_SME_F64F64"),
                }
            } else {
                CpuMatrixIsa::None
            }
        } else if !sysctl_bool("kern.hv_vmm_present") {
            // Bare-metal M1–M3 Apple Silicon: FEAT_SME == 0, legacy AMX coprocessor present.
            // Virtualized macOS guests and unrecognized families stay on `CpuMatrixIsa::None`.
            let family = sysctl_u64("hw.cpufamily").unwrap_or(0) as u32;
            match family {
                0x573b_5eec => CpuMatrixIsa::AppleAmx { version: 1 }, // Apple M1 (Firestorm/Icestorm)
                0xda33_d83d => CpuMatrixIsa::AppleAmx { version: 2 }, // Apple M2 (Avalanche/Blizzard)
                0xfa33_415e | 0x5f4d_ea93 | 0x7201_5832 => CpuMatrixIsa::AppleAmx { version: 3 }, // Apple M3 family
                _ => CpuMatrixIsa::None,
            }
        } else {
            CpuMatrixIsa::None
        };

        let mut feats = Vec::new();
        if native_f16 {
            feats.push("+fullfp16");
        }
        if native_bf16 {
            feats.push("+bf16");
        }
        if dotprod_i8 {
            feats.push("+dotprod");
        }
        if i8mm {
            feats.push("+i8mm");
        }
        if let CpuMatrixIsa::ArmSme { sme2, f16f16, b16b16, f64f64, .. } = &matrix {
            feats.push("+sme");
            if *sme2 {
                feats.push("+sme2");
            }
            if *f64f64 {
                feats.push("+sme-f64f64");
            }
            if sysctl_bool("hw.optional.arm.FEAT_SME_I16I64") {
                feats.push("+sme-i16i64");
            }
            if *f16f16 {
                feats.push("+sme-f16f16");
            }
            if *b16b16 {
                feats.push("+sme-b16b16");
            }
        }

        CpuIsa {
            arch: CpuArchKind::AArch64,
            simd_bytes: 16,
            simd_regs: 32,
            native_f16,
            native_bf16,
            dotprod_i8,
            i8mm,
            matrix,
            llvm_cpu: String::new(),
            llvm_features: feats.join(","),
        }
    }

    #[cfg(target_arch = "x86_64")]
    {
        super::isa_x86::probe_x86_64_isa_current_cpu()
    }

    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        CpuNodeProfile::synthetic_default().isa
    }
}
