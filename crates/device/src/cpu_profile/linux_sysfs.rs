//! Linux sysfs CPU topology/cache parsing and per-node pinned ISA probing.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use crate::error::{DeviceUnavailableSnafu, Result};

#[cfg(target_os = "linux")]
use super::{CpuIsa, CpuNodeProfile};

/// Parse a Linux kernel CPU/node list string such as `"0-7,16-23"` or `"0,2,4-5"`.
pub(crate) fn parse_cpulist(text: &str) -> Vec<u32> {
    let mut out = BTreeSet::new();
    for part in text.trim().split(',') {
        let part = part.trim();
        if part.is_empty() {
            continue;
        }
        if let Some((start, end)) = part.split_once('-') {
            if let (Ok(s), Ok(e)) = (start.trim().parse::<u32>(), end.trim().parse::<u32>())
                && s <= e
            {
                for id in s..=e {
                    out.insert(id);
                }
            }
        } else if let Ok(id) = part.parse::<u32>() {
            out.insert(id);
        }
    }
    out.into_iter().collect()
}

/// Parse a Linux sysfs cache size string such as `"32K"`, `"1024K"`, `"16M"`, `"1G"`, or raw bytes.
pub(crate) fn parse_cache_size(text: &str) -> Option<usize> {
    let s = text.trim();
    if s.is_empty() {
        return None;
    }
    let (num, mult) = match s.as_bytes().last().copied() {
        Some(b'K' | b'k') => (&s[..s.len() - 1], 1024usize),
        Some(b'M' | b'm') => (&s[..s.len() - 1], 1024 * 1024),
        Some(b'G' | b'g') => (&s[..s.len() - 1], 1024 * 1024 * 1024),
        _ => (s, 1usize),
    };
    num.trim().parse::<usize>().ok()?.checked_mul(mult)
}

/// Enumerate online NUMA node indices from a Linux sysfs root (`/sys`).
pub(crate) fn online_numa_nodes_from_sysfs(sysfs_root: &Path) -> Vec<u32> {
    let online_path = sysfs_root.join("devices/system/node/online");
    if let Ok(text) = std::fs::read_to_string(&online_path) {
        let nodes = parse_cpulist(&text);
        if !nodes.is_empty() {
            return nodes;
        }
    }
    vec![0]
}

/// Topology and cache snapshot parsed purely from a Linux sysfs root (independent of ISA probing).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct LinuxSysfsTopology {
    pub numa_node: u32,
    pub socket_id: u32,
    pub total_numa_nodes: u32,
    pub p_cores: Vec<u32>,
    pub e_cores: Vec<u32>,
    pub clusters: Vec<Vec<u32>>,
    pub cache_line_bytes: usize,
    pub l1d_bytes: usize,
    pub l2_bytes: usize,
    pub l2_shared_by: usize,
    pub l3_bytes: usize,
}

/// Parse Linux NUMA, physical core, hybrid P/E, cluster, and cache topology from `sysfs_root`
/// without process affinity filtering (for deterministic fixture tests).
#[cfg(test)]
pub(crate) fn parse_linux_sysfs_topology(sysfs_root: &Path, numa_node: usize) -> Result<LinuxSysfsTopology> {
    parse_linux_sysfs_topology_with_affinity(sysfs_root, numa_node, None)
}

/// Parse Linux NUMA, physical core, hybrid P/E, cluster, and cache topology from `sysfs_root`,
/// optionally intersecting the node's logical CPUs with `affinity_mask` (when the intersection
/// is non-empty within the node) so container / `taskset` CPU masks are honored.
pub(crate) fn parse_linux_sysfs_topology_with_affinity(
    sysfs_root: &Path,
    numa_node: usize,
    affinity_mask: Option<&BTreeSet<u32>>,
) -> Result<LinuxSysfsTopology> {
    let online_nodes = online_numa_nodes_from_sysfs(sysfs_root);
    let node_u32 = u32::try_from(numa_node).unwrap_or(u32::MAX);
    if !online_nodes.contains(&node_u32) {
        return DeviceUnavailableSnafu {
            reason: format!("CPU:{numa_node} does not exist on this host (online NUMA nodes: {:?})", online_nodes),
        }
        .fail();
    }

    let node_cpulist_path = sysfs_root.join(format!("devices/system/node/node{numa_node}/cpulist"));
    let cpu_online_path = sysfs_root.join("devices/system/cpu/online");
    let logical_cpus = match std::fs::read_to_string(&node_cpulist_path) {
        Ok(text) => {
            let parsed = parse_cpulist(&text);
            if parsed.is_empty() {
                return DeviceUnavailableSnafu {
                    reason: format!("CPU:{numa_node} has no online CPUs (memory-only NUMA node)"),
                }
                .fail();
            }
            parsed
        }
        Err(_) => std::fs::read_to_string(&cpu_online_path)
            .ok()
            .map(|s| parse_cpulist(&s))
            .filter(|v| !v.is_empty())
            .unwrap_or_else(|| {
                let n = std::thread::available_parallelism().map(usize::from).unwrap_or(1);
                (0..n as u32).collect()
            }),
    };

    let logical_cpus = if let Some(allowed) = affinity_mask {
        let filtered: Vec<u32> = logical_cpus.iter().copied().filter(|c| allowed.contains(c)).collect();
        if !filtered.is_empty() { filtered } else { logical_cpus }
    } else {
        logical_cpus
    };

    let cpu_root = sysfs_root.join("devices/system/cpu");
    let logical_set: BTreeSet<u32> = logical_cpus.iter().copied().collect();

    // Deduplicate SMT siblings: keep the lowest logical CPU ID per physical core.
    let mut seen_cores = BTreeSet::new();
    let mut physical_cores = Vec::new();
    for &cpu in &logical_cpus {
        let siblings = std::fs::read_to_string(cpu_root.join(format!("cpu{cpu}/topology/core_cpus_list")))
            .or_else(|_| std::fs::read_to_string(cpu_root.join(format!("cpu{cpu}/topology/thread_siblings_list"))))
            .ok()
            .map(|s| parse_cpulist(&s))
            .unwrap_or_else(|| vec![cpu]);
        let primary = siblings.into_iter().filter(|id| logical_set.contains(id)).min().unwrap_or(cpu);
        if seen_cores.insert(primary) {
            physical_cores.push(primary);
        }
    }
    if physical_cores.is_empty() {
        physical_cores.push(logical_cpus.first().copied().unwrap_or(0));
    }

    // Separate P-cores and E-cores on hybrid architectures.
    let (p_cores, e_cores) = split_hybrid_cores(sysfs_root, &cpu_root, &physical_cores);
    let first_p = p_cores[0];

    let socket_id = std::fs::read_to_string(cpu_root.join(format!("cpu{first_p}/topology/physical_package_id")))
        .ok()
        .and_then(|s| s.trim().parse::<u32>().ok())
        .unwrap_or(node_u32);

    // Probe L1d, L2, L3 caches on `first_p`.
    let mut cache_line_bytes = 64usize;
    let mut l1d_bytes = 0usize;
    let mut l2_bytes = 0usize;
    let mut l3_bytes = 0usize;
    let mut l2_shared_by = 1usize;

    let p_set: BTreeSet<u32> = p_cores.iter().copied().collect();
    if let Ok(entries) = std::fs::read_dir(cpu_root.join(format!("cpu{first_p}/cache"))) {
        for entry in entries.flatten() {
            let dir = entry.path();
            let Some(name) = entry.file_name().to_str().map(str::to_string) else { continue };
            if !name.starts_with("index") {
                continue;
            }
            let level =
                std::fs::read_to_string(dir.join("level")).ok().and_then(|s| s.trim().parse::<u32>().ok()).unwrap_or(0);
            let kind = std::fs::read_to_string(dir.join("type")).unwrap_or_default();
            let kind = kind.trim();
            if kind.eq_ignore_ascii_case("Instruction") {
                continue;
            }
            let size = std::fs::read_to_string(dir.join("size")).ok().and_then(|s| parse_cache_size(&s)).unwrap_or(0);
            if let Some(line) = std::fs::read_to_string(dir.join("coherency_line_size"))
                .ok()
                .and_then(|s| s.trim().parse::<usize>().ok())
                .filter(|&v| v >= 32)
            {
                cache_line_bytes = cache_line_bytes.max(line);
            }
            match level {
                1 if kind.eq_ignore_ascii_case("Data") || l1d_bytes == 0 => l1d_bytes = size,
                2 => {
                    l2_bytes = size;
                    if let Ok(shared_str) = std::fs::read_to_string(dir.join("shared_cpu_list")) {
                        let shared_p = parse_cpulist(&shared_str).into_iter().filter(|c| p_set.contains(c)).count();
                        l2_shared_by = shared_p.max(1);
                    }
                }
                3 => l3_bytes = size,
                _ => {}
            }
        }
    }

    if l1d_bytes == 0 {
        l1d_bytes = 32 * 1024;
    }
    if l2_bytes == 0 {
        l2_bytes = 512 * 1024;
    }

    // Group P-cores into L2-sharing clusters.
    let clusters = group_p_core_clusters(&cpu_root, &p_cores, &p_set);

    Ok(LinuxSysfsTopology {
        numa_node: node_u32,
        socket_id,
        total_numa_nodes: online_nodes.len().max(1) as u32,
        p_cores,
        e_cores,
        clusters,
        cache_line_bytes,
        l1d_bytes,
        l2_bytes,
        l2_shared_by,
        l3_bytes,
    })
}

fn split_hybrid_cores(sysfs_root: &Path, cpu_root: &Path, physical_cores: &[u32]) -> (Vec<u32>, Vec<u32>) {
    // 1. Intel hybrid sysfs: `/sys/devices/cpu_core/cpus` lists P-cores.
    if let Ok(text) = std::fs::read_to_string(sysfs_root.join("devices/cpu_core/cpus")) {
        let p_mask: BTreeSet<u32> = parse_cpulist(&text).into_iter().collect();
        let p: Vec<u32> = physical_cores.iter().copied().filter(|c| p_mask.contains(c)).collect();
        let e: Vec<u32> = physical_cores.iter().copied().filter(|c| !p_mask.contains(c)).collect();
        if !p.is_empty() {
            return (p, e);
        }
    }

    // 2. ARM / RISC-V big.LITTLE: `cpu{c}/cpu_capacity`.
    let caps: Vec<(u32, u32)> = physical_cores
        .iter()
        .filter_map(|&c| {
            let cap = std::fs::read_to_string(cpu_root.join(format!("cpu{c}/cpu_capacity")))
                .ok()?
                .trim()
                .parse::<u32>()
                .ok()?;
            Some((c, cap))
        })
        .collect();
    if caps.len() == physical_cores.len() {
        let max_cap = caps.iter().map(|&(_, cap)| cap).max().unwrap_or(0);
        let min_cap = caps.iter().map(|&(_, cap)| cap).min().unwrap_or(0);
        if max_cap > min_cap {
            let p: Vec<u32> = caps.iter().filter(|&&(_, cap)| cap == max_cap).map(|&(c, _)| c).collect();
            let e: Vec<u32> = caps.iter().filter(|&&(_, cap)| cap < max_cap).map(|&(c, _)| c).collect();
            if !p.is_empty() {
                return (p, e);
            }
        }
    }

    (physical_cores.to_vec(), Vec::new())
}

fn group_p_core_clusters(cpu_root: &Path, p_cores: &[u32], p_set: &BTreeSet<u32>) -> Vec<Vec<u32>> {
    let mut groups: BTreeMap<Vec<u32>, Vec<u32>> = BTreeMap::new();
    for &cpu in p_cores {
        let mut l2_key: Option<Vec<u32>> = None;
        if let Ok(entries) = std::fs::read_dir(cpu_root.join(format!("cpu{cpu}/cache"))) {
            for entry in entries.flatten() {
                let dir = entry.path();
                let level = std::fs::read_to_string(dir.join("level"))
                    .ok()
                    .and_then(|s| s.trim().parse::<u32>().ok())
                    .unwrap_or(0);
                if level == 2
                    && let Ok(shared) = std::fs::read_to_string(dir.join("shared_cpu_list"))
                {
                    let key: Vec<u32> = parse_cpulist(&shared).into_iter().filter(|c| p_set.contains(c)).collect();
                    if !key.is_empty() {
                        l2_key = Some(key);
                        break;
                    }
                }
            }
        }
        let key = l2_key.unwrap_or_else(|| vec![cpu]);
        groups.entry(key).or_default().push(cpu);
    }
    let mut clusters: Vec<Vec<u32>> = groups.into_values().collect();
    clusters.sort_by_key(|c| c.first().copied().unwrap_or(0));
    if clusters.is_empty() {
        clusters.push(p_cores.to_vec());
    }
    clusters
}

#[cfg(target_os = "linux")]
fn current_process_affinity_cpus() -> Option<BTreeSet<u32>> {
    let mut set: libc::cpu_set_t = unsafe { std::mem::zeroed() };
    let rc = unsafe { libc::sched_getaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &mut set) };
    if rc != 0 {
        return None;
    }
    let mut allowed = BTreeSet::new();
    for cpu in 0..(libc::CPU_SETSIZE as usize) {
        if unsafe { libc::CPU_ISSET(cpu, &set) } {
            allowed.insert(cpu as u32);
        }
    }
    (!allowed.is_empty()).then_some(allowed)
}

#[cfg(target_os = "linux")]
pub(super) fn probe_linux(numa_node: usize) -> Result<CpuNodeProfile> {
    let affinity = current_process_affinity_cpus();
    let topo = parse_linux_sysfs_topology_with_affinity(Path::new("/sys"), numa_node, affinity.as_ref())?;
    let isa = probe_linux_node_isa(&topo.p_cores);
    Ok(CpuNodeProfile {
        numa_node: topo.numa_node,
        socket_id: topo.socket_id,
        total_numa_nodes: topo.total_numa_nodes,
        p_cores: topo.p_cores,
        e_cores: topo.e_cores,
        clusters: topo.clusters,
        cache_line_bytes: topo.cache_line_bytes,
        l1d_bytes: topo.l1d_bytes,
        l2_bytes: topo.l2_bytes,
        l2_shared_by: topo.l2_shared_by,
        l3_bytes: topo.l3_bytes,
        isa,
    })
}

/// Pin a probe thread to `cpu_id` so CPUID / auxval reflects that exact NUMA node's core.
#[cfg(target_os = "linux")]
fn probe_on_cpu<T: Send + 'static>(cpu_id: u32, f: impl FnOnce() -> T + Send + 'static) -> T {
    std::thread::spawn(move || {
        unsafe {
            let mut set: libc::cpu_set_t = std::mem::zeroed();
            libc::CPU_ZERO(&mut set);
            if (cpu_id as usize) < (libc::CPU_SETSIZE as usize) {
                libc::CPU_SET(cpu_id as usize, &mut set);
                let _ = libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &set);
            }
        }
        f()
    })
    .join()
    .unwrap_or_else(|_| panic!("CPU ISA probe thread panicked on cpu {cpu_id}"))
}

#[cfg(target_os = "linux")]
fn probe_linux_node_isa(p_cores: &[u32]) -> CpuIsa {
    let cpu0 = p_cores.first().copied().unwrap_or(0);
    probe_on_cpu(cpu0, || {
        #[cfg(target_arch = "x86_64")]
        {
            super::isa_x86::probe_x86_64_isa_current_cpu()
        }
        #[cfg(target_arch = "aarch64")]
        {
            super::isa_aarch64::probe_linux_aarch64_isa_current_cpu()
        }
        #[cfg(target_arch = "riscv64")]
        {
            super::isa_riscv::probe_linux_riscv64_isa_current_cpu()
        }
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64", target_arch = "riscv64")))]
        {
            CpuNodeProfile::synthetic_default().isa
        }
    })
}
