//! Per-device host CPU topology, cache hierarchy, and ISA capability profile.
//!
//! Each `CPU:k` [`crate::device::Device`] probes and owns an immutable
//! `Arc<CpuNodeProfile>` with **no process-global capability storage**. On
//! multi-socket or multi-NUMA servers (`CPU:0..N-1`), each node records its
//! own physical P-cores, cache sizes, and representative P-core ISA profile so
//! heterogeneous sockets never contaminate one another.

#[cfg(all(target_os = "linux", target_arch = "aarch64"))]
mod isa_aarch64;
#[cfg(all(target_os = "linux", target_arch = "riscv64"))]
mod isa_riscv;
#[cfg(target_arch = "x86_64")]
mod isa_x86;
#[cfg(any(target_os = "linux", test))]
mod linux_sysfs;
#[cfg(target_os = "macos")]
mod macos;

#[cfg(not(any(target_os = "macos", target_os = "linux")))]
use crate::error::DeviceUnavailableSnafu;
use crate::error::Result;

#[cfg(test)]
pub(crate) use linux_sysfs::{
    online_numa_nodes_from_sysfs, parse_cache_size, parse_cpulist, parse_linux_sysfs_topology,
    parse_linux_sysfs_topology_with_affinity,
};

/// Host CPU instruction-set architecture family.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CpuArchKind {
    X86_64,
    AArch64,
    RiscV64,
    Other,
}

impl CpuArchKind {
    /// Detect the compile-time target architecture family.
    pub const fn host() -> Self {
        if cfg!(target_arch = "x86_64") {
            Self::X86_64
        } else if cfg!(target_arch = "aarch64") {
            Self::AArch64
        } else if cfg!(target_arch = "riscv64") {
            Self::RiscV64
        } else {
            Self::Other
        }
    }

    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::X86_64 => "x86_64",
            Self::AArch64 => "aarch64",
            Self::RiscV64 => "riscv64",
            Self::Other => "other",
        }
    }
}

/// Optional 2D hardware matrix coprocessor / tile ISA available on a CPU node.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum CpuMatrixIsa {
    #[default]
    None,
    /// Apple Silicon legacy AMX coprocessor (M1–M3 bare metal, where `FEAT_SME == 0`).
    AppleAmx { version: u8 },
    /// ARM Scalable Matrix Extension (Apple M4+ / ARMv9.2+).
    ArmSme {
        sme2: bool,
        svl_bytes: usize,
        f32f32: bool,
        f16f32: bool,
        b16f32: bool,
        f16f16: bool,
        b16b16: bool,
        i8i32: bool,
        f64f64: bool,
    },
    /// Intel Advanced Matrix Extensions (Sapphire Rapids+, Linux kernel opt-in verified).
    IntelAmx { bf16: bool, fp16: bool, int8: bool },
}

impl CpuMatrixIsa {
    /// Whether this matrix unit is shared across a core cluster (Apple AMX / SME)
    /// rather than private to each core (Intel AMX).
    pub const fn is_cluster_shared(&self) -> bool {
        matches!(self, Self::AppleAmx { .. } | Self::ArmSme { .. })
    }

    /// Stable string tag for cache keys and diagnostics.
    pub fn cache_tag(&self) -> String {
        match self {
            Self::None => "none".to_string(),
            Self::AppleAmx { version } => format!("apple-amx-v{version}"),
            Self::ArmSme { sme2, svl_bytes, f32f32, f16f32, b16f32, f16f16, b16b16, i8i32, f64f64 } => format!(
                "arm-sme{}:svl={svl_bytes}:f32={},f16f32={},b16f32={},f16={},b16={},i8={},f64={}",
                if *sme2 { "2" } else { "1" },
                u8::from(*f32f32),
                u8::from(*f16f32),
                u8::from(*b16f32),
                u8::from(*f16f16),
                u8::from(*b16b16),
                u8::from(*i8i32),
                u8::from(*f64f64),
            ),
            Self::IntelAmx { bf16, fp16, int8 } => {
                format!("intel-amx:bf16={},fp16={},i8={}", u8::from(*bf16), u8::from(*fp16), u8::from(*int8))
            }
        }
    }
}

/// ISA capabilities probed on a representative P-core of one CPU NUMA node.
///
/// On Linux, a short-lived probe thread is pinned via `sched_setaffinity` to the
/// node's first physical P-core so CPUID / `AT_HWCAP` reflects that socket's
/// silicon (assuming homogeneous P-cores within a NUMA node). On macOS, ISA
/// capabilities are queried through `sysctlbyname` (`hw.optional.arm.*` on
/// Apple Silicon or CPUID on x86_64).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct CpuIsa {
    pub arch: CpuArchKind,
    /// Native SIMD vector width in bytes: 16 (NEON/SSE), 32 (AVX2), 64 (AVX-512/SVE-512), or RVV `vlenb`.
    pub simd_bytes: usize,
    /// Architectural SIMD vector register count (32 on AArch64/AVX-512, 16 on AVX2/SSE).
    pub simd_regs: usize,
    pub native_f16: bool,
    pub native_bf16: bool,
    pub dotprod_i8: bool,
    pub i8mm: bool,
    pub matrix: CpuMatrixIsa,
    /// Explicit LLVM target CPU name for this node, or empty to let LLVM resolve host native.
    pub llvm_cpu: String,
    /// Explicit comma-separated LLVM target-features probed for this node's representative P-core.
    pub llvm_features: String,
}

/// Hardware topology, cache sizes, and ISA profile owned by a single `CPU:k` device.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct CpuNodeProfile {
    /// OS NUMA node index (`0` on single-node hosts and macOS).
    pub numa_node: u32,
    /// Physical package / socket ID.
    pub socket_id: u32,
    /// Number of online NUMA nodes discovered on this host (`>= 1`).
    pub total_numa_nodes: u32,
    /// OS logical CPU IDs for physical P-cores on this node (excludes SMT siblings and E-cores).
    pub p_cores: Vec<u32>,
    /// OS logical CPU IDs for physical E-cores on this node (empty on homogeneous CPUs).
    pub e_cores: Vec<u32>,
    /// L2 / matrix-unit sharing clusters among `p_cores`.
    pub clusters: Vec<Vec<u32>>,
    pub cache_line_bytes: usize,
    pub l1d_bytes: usize,
    pub l2_bytes: usize,
    pub l2_shared_by: usize,
    pub l3_bytes: usize,
    pub isa: CpuIsa,
}

impl CpuNodeProfile {
    /// Probe the host OS for NUMA node `numa_node`.
    ///
    /// Fails with [`crate::Error::DeviceUnavailable`] when `numa_node` does not exist
    /// on this host. Never reads or mutates process-global capability storage.
    pub fn probe(numa_node: usize) -> Result<Self> {
        #[cfg(target_os = "macos")]
        {
            macos::probe_macos(numa_node)
        }
        #[cfg(target_os = "linux")]
        {
            linux_sysfs::probe_linux(numa_node)
        }
        #[cfg(not(any(target_os = "macos", target_os = "linux")))]
        {
            probe_fallback(numa_node)
        }
    }

    /// Enumerate online OS NUMA node indices (`[0]` on single-node hosts / macOS).
    pub fn online_numa_nodes() -> Vec<u32> {
        #[cfg(target_os = "linux")]
        {
            linux_sysfs::online_numa_nodes_from_sysfs(std::path::Path::new("/sys"))
        }
        #[cfg(not(target_os = "linux"))]
        {
            vec![0]
        }
    }

    /// Synthetic host-neutral default profile for unit tests or renderer constructors
    /// that do not open a live CPU device.
    pub fn synthetic_default() -> Self {
        let threads = std::thread::available_parallelism().map(usize::from).unwrap_or(1);
        let p_cores: Vec<u32> = (0..threads as u32).collect();
        let arch = CpuArchKind::host();
        let (simd_bytes, simd_regs) = match arch {
            CpuArchKind::AArch64 => (16, 32),
            CpuArchKind::X86_64 => (16, 16),
            CpuArchKind::RiscV64 => (16, 32),
            CpuArchKind::Other => (16, 16),
        };
        Self {
            numa_node: 0,
            socket_id: 0,
            total_numa_nodes: 1,
            clusters: vec![p_cores.clone()],
            p_cores,
            e_cores: Vec::new(),
            cache_line_bytes: 64,
            l1d_bytes: 64 * 1024,
            l2_bytes: 1024 * 1024,
            l2_shared_by: 1,
            l3_bytes: 0,
            isa: CpuIsa {
                arch,
                simd_bytes,
                simd_regs,
                native_f16: false,
                native_bf16: false,
                dotprod_i8: false,
                i8mm: false,
                matrix: CpuMatrixIsa::None,
                llvm_cpu: String::new(),
                llvm_features: String::new(),
            },
        }
    }

    /// Number of physical performance cores on this node (`>= 1`).
    pub fn p_core_count(&self) -> usize {
        self.p_cores.len().max(1)
    }

    /// Number of L2 / matrix-unit sharing clusters among P-cores (`>= 1`).
    pub fn cluster_count(&self) -> usize {
        self.clusters.len().max(1)
    }

    /// Active thread budget for this node, honoring `SVOD_CPU_THREADS` then `SVOD_THREADS`
    /// and defaulting to `self.p_core_count()`.
    pub fn effective_threads(&self) -> usize {
        let env_cap = std::env::var("SVOD_CPU_THREADS")
            .ok()
            .or_else(|| std::env::var("SVOD_THREADS").ok())
            .and_then(|v| v.trim().parse::<usize>().ok())
            .filter(|&n| n > 0);
        match env_cap {
            Some(n) => n,
            None => self.p_core_count(),
        }
    }

    /// Effective concurrency for matrix-tile kernels (cluster count for cluster-shared
    /// units like Apple AMX/SME, capped by `effective_threads()`; P-core thread count
    /// for core-private units like Intel AMX).
    pub fn matrix_concurrency(&self) -> usize {
        let threads = self.effective_threads();
        if self.isa.matrix.is_cluster_shared() { self.cluster_count().min(threads).max(1) } else { threads }
    }

    /// Upcast vectorization limit derived from this node's SIMD width and register file.
    pub fn upcast_max(&self) -> usize {
        // f16 lanes per vector × 2 (covers AVX-512 32×f16 / 16×f32, AVX2 16×f16 / 8×f32, NEON 8×f16 / 4×f32).
        (self.isa.simd_bytes / 2).max(16)
    }

    /// Stable cache fingerprint encoding every hardware/ISA/override parameter that
    /// affects scheduling or codegen on this node.
    pub fn cache_fingerprint(&self) -> String {
        format!(
            "arch={};simd={}x{};f16={};bf16={};dp={};i8mm={};mat={};p={};c={};cl={};l1={};l2={}/{};l3={};cpu={};feat={}",
            self.isa.arch.as_str(),
            self.isa.simd_bytes,
            self.isa.simd_regs,
            u8::from(self.isa.native_f16),
            u8::from(self.isa.native_bf16),
            u8::from(self.isa.dotprod_i8),
            u8::from(self.isa.i8mm),
            self.isa.matrix.cache_tag(),
            self.effective_threads(),
            self.cluster_count(),
            self.cache_line_bytes,
            self.l1d_bytes,
            self.l2_bytes,
            self.l2_shared_by,
            self.l3_bytes,
            self.isa.llvm_cpu,
            self.isa.llvm_features,
        )
    }
}

#[cfg(not(any(target_os = "macos", target_os = "linux")))]
fn probe_fallback(numa_node: usize) -> Result<CpuNodeProfile> {
    if numa_node != 0 {
        return DeviceUnavailableSnafu { reason: format!("CPU:{numa_node} is unavailable on this platform") }.fail();
    }
    let mut profile = CpuNodeProfile::synthetic_default();
    #[cfg(target_arch = "x86_64")]
    {
        profile.isa = isa_x86::probe_x86_64_isa_current_cpu();
    }
    Ok(profile)
}

#[cfg(test)]
#[path = "../test/unit/cpu_profile.rs"]
mod tests;
