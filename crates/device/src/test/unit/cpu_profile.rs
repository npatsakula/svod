use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

use test_case::test_case;

use crate::cpu_profile::{
    CpuNodeProfile, online_numa_nodes_from_sysfs, parse_cache_size, parse_cpulist, parse_linux_sysfs_topology,
    parse_linux_sysfs_topology_with_affinity,
};
use crate::registry::DeviceRegistry;

struct TempDirGuard(PathBuf);

impl TempDirGuard {
    fn new(prefix: &str) -> Self {
        static COUNTER: AtomicUsize = AtomicUsize::new(0);
        let id = COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("svod_cpu_profile_{prefix}_{}_{id}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp sysfs dir");
        Self(dir)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn write_file(root: &Path, rel: &str, content: &str) {
    let path = root.join(rel);
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).expect("create parent dirs");
    }
    fs::write(path, content).expect("write sysfs fixture");
}

#[test_case("0" => vec![0u32]; "single cpu")]
#[test_case("0-3\n" => vec![0u32, 1, 2, 3]; "simple range with newline")]
#[test_case("0-2,8,10-12" => vec![0u32, 1, 2, 8, 10, 11, 12]; "mixed list and ranges")]
#[test_case("4-4, 1-2, 2-3" => vec![1u32, 2, 3, 4]; "overlapping and unsorted")]
#[test_case("" => Vec::<u32>::new(); "empty string")]
#[test_case(" \n " => Vec::<u32>::new(); "whitespace only")]
#[test_case("5-2" => Vec::<u32>::new(); "inverted range ignored")]
#[test_case("abc,1-xyz,4294967296,7" => vec![7u32]; "malformed and overflowing entries skipped")]
fn parse_cpulist_edge_cases(input: &str) -> Vec<u32> {
    parse_cpulist(input)
}

#[test_case("32K\n" => Some(32 * 1024); "kilobytes uppercase")]
#[test_case("128k" => Some(128 * 1024); "kilobytes lowercase")]
#[test_case("16M" => Some(16 * 1024 * 1024); "megabytes")]
#[test_case("1G" => Some(1024 * 1024 * 1024); "gigabytes")]
#[test_case("4096" => Some(4096); "raw bytes")]
#[test_case("" => None; "empty")]
#[test_case("K" => None; "unit without digits")]
#[test_case("12X" => None; "unknown unit")]
#[test_case("999999999999999999999999G" => None; "parse overflow")]
#[test_case("18446744073709551615K" => None; "multiply overflow")]
fn parse_cache_size_edge_cases(input: &str) -> Option<usize> {
    parse_cache_size(input)
}

#[test]
fn probe_live_host_node_zero_succeeds_and_missing_node_fails() {
    let profile = CpuNodeProfile::probe(0).expect("CPU:0 must probe on every host");
    assert_eq!(profile.numa_node, 0);
    assert!(!profile.p_cores.is_empty());
    assert!(!profile.clusters.is_empty());
    assert!(profile.l1d_bytes >= 16 * 1024, "L1d must be >= 16 KiB, got {}", profile.l1d_bytes);
    assert!(profile.l2_bytes >= 128 * 1024, "L2 must be >= 128 KiB, got {}", profile.l2_bytes);
    assert!(profile.cache_line_bytes >= 32);
    assert!(profile.isa.simd_bytes >= 16);
    assert!(profile.isa.simd_regs >= 16);
    assert!(!profile.cache_fingerprint().is_empty());

    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    {
        use crate::cpu_profile::{CpuArchKind, CpuMatrixIsa};
        assert_eq!(profile.isa.arch, CpuArchKind::AArch64);
        assert_eq!(profile.cache_line_bytes, 128, "Apple Silicon cache line is 128B");
        assert!(profile.l1d_bytes >= 128 * 1024, "perflevel0 P-core L1d must be >= 128 KiB, not E-core 64 KiB");
        assert!(
            !matches!(profile.isa.matrix, CpuMatrixIsa::None),
            "Apple Silicon must report either ArmSme (M4+) or AppleAmx (M1-M3)"
        );
    }

    let err = CpuNodeProfile::probe(999).expect_err("non-existent NUMA node must fail");
    assert!(matches!(err, crate::Error::DeviceUnavailable { .. }), "{err:?}");
}

#[test]
fn linux_sysfs_two_socket_smt_and_hybrid_topology() {
    let tmp = TempDirGuard::new("dual_socket");
    let root = tmp.path();

    // Two NUMA nodes:
    // Node 0 (socket 0): CPUs 0,1 (core 0 SMT), 2,3 (core 1 SMT), 4 (E-core)
    // Node 1 (socket 1): CPUs 8,9 (core 0 SMT), 10,11 (core 1 SMT)
    write_file(root, "devices/system/node/online", "0-1\n");
    write_file(root, "devices/system/node/node0/cpulist", "0-4\n");
    write_file(root, "devices/system/node/node1/cpulist", "8-11\n");
    write_file(root, "devices/cpu_core/cpus", "0-3,8-11\n");

    for (cpu, pkg, siblings, l2_shared) in [
        (0, 0, "0,1", "0-3"),
        (1, 0, "0,1", "0-3"),
        (2, 0, "2,3", "0-3"),
        (3, 0, "2,3", "0-3"),
        (4, 0, "4", "4"),
        (8, 1, "8,9", "8-9"),
        (9, 1, "8,9", "8-9"),
        (10, 1, "10,11", "10-11"),
        (11, 1, "10,11", "10-11"),
    ] {
        write_file(root, &format!("devices/system/cpu/cpu{cpu}/topology/physical_package_id"), &format!("{pkg}\n"));
        write_file(root, &format!("devices/system/cpu/cpu{cpu}/topology/core_cpus_list"), &format!("{siblings}\n"));
        write_file(root, &format!("devices/system/cpu/cpu{cpu}/cache/index0/level"), "1\n");
        write_file(root, &format!("devices/system/cpu/cpu{cpu}/cache/index0/type"), "Data\n");
        write_file(
            root,
            &format!("devices/system/cpu/cpu{cpu}/cache/index0/size"),
            if pkg == 0 { "48K\n" } else { "64K\n" },
        );
        write_file(root, &format!("devices/system/cpu/cpu{cpu}/cache/index0/coherency_line_size"), "64\n");
        write_file(root, &format!("devices/system/cpu/cpu{cpu}/cache/index2/level"), "2\n");
        write_file(root, &format!("devices/system/cpu/cpu{cpu}/cache/index2/type"), "Unified\n");
        write_file(
            root,
            &format!("devices/system/cpu/cpu{cpu}/cache/index2/size"),
            if pkg == 0 { "2048K\n" } else { "4096K\n" },
        );
        write_file(
            root,
            &format!("devices/system/cpu/cpu{cpu}/cache/index2/shared_cpu_list"),
            &format!("{l2_shared}\n"),
        );
        write_file(root, &format!("devices/system/cpu/cpu{cpu}/cache/index3/level"), "3\n");
        write_file(root, &format!("devices/system/cpu/cpu{cpu}/cache/index3/type"), "Unified\n");
        write_file(root, &format!("devices/system/cpu/cpu{cpu}/cache/index3/size"), "32M\n");
    }

    assert_eq!(online_numa_nodes_from_sysfs(root), vec![0, 1]);

    let n0 = parse_linux_sysfs_topology(root, 0).expect("node 0");
    assert_eq!(n0.numa_node, 0);
    assert_eq!(n0.socket_id, 0);
    assert_eq!(n0.total_numa_nodes, 2);
    assert_eq!(n0.p_cores, vec![0, 2]);
    assert_eq!(n0.e_cores, vec![4]);
    assert_eq!(n0.l1d_bytes, 48 * 1024);
    assert_eq!(n0.l2_bytes, 2 * 1024 * 1024);
    assert_eq!(n0.l2_shared_by, 2);
    assert_eq!(n0.l3_bytes, 32 * 1024 * 1024);
    assert_eq!(n0.clusters, vec![vec![0, 2]]);

    let n1 = parse_linux_sysfs_topology(root, 1).expect("node 1");
    assert_eq!(n1.numa_node, 1);
    assert_eq!(n1.socket_id, 1);
    assert_eq!(n1.p_cores, vec![8, 10]);
    assert!(n1.e_cores.is_empty());
    assert_eq!(n1.l1d_bytes, 64 * 1024);
    assert_eq!(n1.l2_bytes, 4 * 1024 * 1024);
    assert_eq!(n1.l2_shared_by, 1);
    assert_eq!(n1.clusters, vec![vec![8], vec![10]]);

    assert!(parse_linux_sysfs_topology(root, 2).is_err());
}

#[test]
fn linux_sysfs_arm_capacity_noncontiguous_numa_cpuless_and_affinity() {
    let tmp = TempDirGuard::new("arm_noncontiguous");
    let root = tmp.path();

    // Non-contiguous NUMA nodes "0,2": node 0 has big.LITTLE CPUs (using
    // `thread_siblings_list` fallback and `cpu_capacity`), node 2 is a
    // CPU-less memory-only node with an empty `cpulist`.
    write_file(root, "devices/system/node/online", "0,2\n");
    write_file(root, "devices/system/node/node0/cpulist", "0-5\n");
    write_file(root, "devices/system/node/node2/cpulist", "\n");
    write_file(root, "devices/system/cpu/online", "0-5\n");

    for (cpu, siblings, cap) in
        [(0, "0,1", 1024), (1, "0,1", 1024), (2, "2", 1024), (3, "3", 1024), (4, "4", 512), (5, "5", 512)]
    {
        write_file(root, &format!("devices/system/cpu/cpu{cpu}/topology/physical_package_id"), "0\n");
        write_file(
            root,
            &format!("devices/system/cpu/cpu{cpu}/topology/thread_siblings_list"),
            &format!("{siblings}\n"),
        );
        write_file(root, &format!("devices/system/cpu/cpu{cpu}/cpu_capacity"), &format!("{cap}\n"));
        // index0 is Instruction cache (must be ignored), index1 is Data cache (64K).
        write_file(root, &format!("devices/system/cpu/cpu{cpu}/cache/index0/level"), "1\n");
        write_file(root, &format!("devices/system/cpu/cpu{cpu}/cache/index0/type"), "Instruction\n");
        write_file(root, &format!("devices/system/cpu/cpu{cpu}/cache/index0/size"), "192K\n");
        write_file(root, &format!("devices/system/cpu/cpu{cpu}/cache/index1/level"), "1\n");
        write_file(root, &format!("devices/system/cpu/cpu{cpu}/cache/index1/type"), "Data\n");
        write_file(root, &format!("devices/system/cpu/cpu{cpu}/cache/index1/size"), "64K\n");
        write_file(root, &format!("devices/system/cpu/cpu{cpu}/cache/index2/level"), "2\n");
        write_file(root, &format!("devices/system/cpu/cpu{cpu}/cache/index2/type"), "Unified\n");
        write_file(root, &format!("devices/system/cpu/cpu{cpu}/cache/index2/size"), "1M\n");
        write_file(root, &format!("devices/system/cpu/cpu{cpu}/cache/index2/shared_cpu_list"), "0-3\n");
    }

    assert_eq!(online_numa_nodes_from_sysfs(root), vec![0, 2]);

    let n0 = parse_linux_sysfs_topology(root, 0).expect("node 0");
    assert_eq!(n0.total_numa_nodes, 2);
    assert_eq!(n0.p_cores, vec![0, 2, 3]);
    assert_eq!(n0.e_cores, vec![4, 5]);
    assert_eq!(n0.l1d_bytes, 64 * 1024, "Instruction cache must be ignored");
    assert_eq!(n0.l2_bytes, 1024 * 1024);
    assert_eq!(n0.l2_shared_by, 3);
    assert_eq!(n0.clusters, vec![vec![0, 2, 3]]);

    // CPU-less memory node must fail cleanly rather than falling back to host CPUs.
    let err = parse_linux_sysfs_topology(root, 2).expect_err("empty cpulist node must fail");
    assert!(matches!(err, crate::Error::DeviceUnavailable { .. }), "{err:?}");

    // Non-existent intermediate node 1 must fail.
    let err1 = parse_linux_sysfs_topology(root, 1).expect_err("absent node 1 must fail");
    assert!(matches!(err1, crate::Error::DeviceUnavailable { .. }), "{err1:?}");

    // Container / taskset affinity mask restricts node 0 to CPUs {2, 4}.
    let allowed: BTreeSet<u32> = [2, 4].into_iter().collect();
    let constrained = parse_linux_sysfs_topology_with_affinity(root, 0, Some(&allowed)).expect("affinity-filtered");
    assert_eq!(constrained.p_cores, vec![2]);
    assert_eq!(constrained.e_cores, vec![4]);

    // Disjoint affinity mask (e.g. process pinned to another node) keeps node's CPUs.
    let disjoint: BTreeSet<u32> = [99].into_iter().collect();
    let unfiltered = parse_linux_sysfs_topology_with_affinity(root, 0, Some(&disjoint)).expect("disjoint affinity");
    assert_eq!(unfiltered.p_cores, vec![0, 2, 3]);
}

#[test]
fn registry_rejects_invalid_and_overflowing_cpu_nodes() {
    let reg = DeviceRegistry::new();

    let err_999 = reg.get(&svod_dtype::DeviceSpec::cpu_node(999)).expect_err("CPU:999 must fail");
    assert!(matches!(err_999, crate::Error::DeviceUnavailable { .. }), "{err_999:?}");

    // On 64-bit targets, 4294967296 == 1 << 32 must NOT truncate via `as u32` to 0!
    #[cfg(target_pointer_width = "64")]
    {
        let huge = svod_dtype::DeviceSpec::cpu_node(4_294_967_296);
        let err_huge = reg.get(&huge).expect_err("CPU:4294967296 must not truncate to CPU:0");
        assert!(matches!(err_huge, crate::Error::DeviceUnavailable { .. }), "{err_huge:?}");
    }

    let bad_named = svod_dtype::DeviceSpec::named("CPU", "not_a_number");
    let err_bad = reg.get(&bad_named).expect_err("CPU:not_a_number must fail");
    assert!(matches!(err_bad, crate::Error::InvalidDevice { .. }), "{err_bad:?}");
}
