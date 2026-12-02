use std::collections::BTreeSet;

use super::*;
use crate::llvm::nvptx::ops::tests::{SM75, SM86, SM89, SM90, assert_ptx_compiles};

const SM100: CudaArch = CudaArch::from_compute_capability(10, 0);

/// The `@llvm.nvvm.` intrinsics `ir` calls, by name.
fn names(ir: &str) -> BTreeSet<String> {
    ir.match_indices("@llvm.nvvm.")
        .map(|(at, _)| {
            ir[at + 1..].split(|c: char| c.is_whitespace() || c == '(').next().unwrap_or_default().to_string()
        })
        .collect()
}

/// Every arch's: the special registers, the warp and block barriers, the
/// shuffles and the vote, the approximate float instructions, the timers,
/// Turing's `mma.sync` and the six `ldmatrix`.
const TURING: &[&str] = &[
    "barrier0",
    "bar.warp.sync",
    "read.ptx.sreg.ctaid.x",
    "read.ptx.sreg.ctaid.y",
    "read.ptx.sreg.ctaid.z",
    "read.ptx.sreg.tid.x",
    "read.ptx.sreg.tid.y",
    "read.ptx.sreg.tid.z",
    "shfl.sync.idx.i32",
    "shfl.sync.up.i32",
    "shfl.sync.down.i32",
    "shfl.sync.bfly.i32",
    "vote.any.sync",
    "lg2.approx.f",
    "ex2.approx.ftz.f",
    "div.approx.f",
    "read.ptx.sreg.globaltimer",
    "read.ptx.sreg.clock64",
    "mma.m16n8k8.row.col.f32.f32",
    "mma.m16n8k8.row.col.f16.f16",
    "ldmatrix.sync.aligned.m8n8.x1.b16",
    "ldmatrix.sync.aligned.m8n8.x1.trans.b16",
    "ldmatrix.sync.aligned.m8n8.x2.b16",
    "ldmatrix.sync.aligned.m8n8.x2.trans.b16",
    "ldmatrix.sync.aligned.m8n8.x4.b16",
    "ldmatrix.sync.aligned.m8n8.x4.trans.b16",
];

/// Ampere's: the `cp.async` family and the wider `mma.sync`.
const AMPERE: &[&str] = &[
    "cp.async.ca.shared.global.4",
    "cp.async.ca.shared.global.8",
    "cp.async.ca.shared.global.16",
    "cp.async.cg.shared.global.16",
    "cp.async.ca.shared.global.16.s",
    "cp.async.cg.shared.global.16.s",
    "cp.async.commit.group",
    "cp.async.wait.group",
    "cp.async.wait.all",
    "mma.m16n8k16.row.col.f32.f32",
    "mma.m16n8k16.row.col.f16.f16",
    "mma.m16n8k16.row.col.bf16",
    "mma.m16n8k8.row.col.tf32",
    "mma.m16n8k32.row.col.satfinite.s8",
];

/// Ada's: the fp8 `mma.sync`.
const ADA: &[&str] = &["mma.m16n8k32.row.col.f32.e4m3.e4m3.f32", "mma.m16n8k32.row.col.f32.e5m2.e5m2.f32"];

/// Hopper's: the warpgroup fence, commit and wait; its TMA copies and
/// mbarriers are inline asm, which rides along for `ptxas` to assemble.
const HOPPER: &[&str] =
    &["wgmma.fence.sync.aligned", "wgmma.commit_group.sync.aligned", "wgmma.wait_group.sync.aligned"];

fn tiered(added: &[&[&str]]) -> BTreeSet<String> {
    TURING.iter().chain(added.iter().copied().flatten()).map(|name| format!("llvm.nvvm.{name}")).collect()
}

/// The probe of a tier calls exactly its intrinsics, and nothing else: an
/// intrinsic is probed by being written, so a builder that drops or adds
/// one is read here.
#[test_case::test_case(SM75, &[]; "turing")]
#[test_case::test_case(SM86, &[AMPERE]; "ampere")]
#[test_case::test_case(SM89, &[AMPERE, ADA]; "ada")]
#[test_case::test_case(SM90, &[AMPERE, ADA, HOPPER]; "hopper")]
#[test_case::test_case(SM100, &[AMPERE, ADA]; "blackwell")]
fn the_probe_calls_every_intrinsic_of_its_tier(arch: CudaArch, added: &[&[&str]]) {
    let ir = intrinsic_probe(arch);
    assert!(ir.contains(&format!("define ptx_kernel void @{PROBE_KERNEL}(")), "{ir}");
    assert_eq!(names(&ir), tiered(added), "{arch}:\n{ir}");
}

/// Every `@llvm.nvvm.<name>(` the builders and the renderer call or declare
/// is in some tier's probe: a new intrinsic cannot be added unprobed. A
/// name spelled through a format (`…sreg.{sreg}…`) is left to the tier sets
/// above, which list its forms.
#[test]
fn every_literal_nvvm_intrinsic_is_probed() {
    let probed: BTreeSet<String> =
        [SM75, SM86, SM89, SM90, SM100].into_iter().flat_map(|arch| names(&intrinsic_probe(arch))).collect();
    for source in [
        include_str!("../../llvm/nvptx/ops.rs"),
        include_str!("../../llvm/nvptx/smem.rs"),
        include_str!("../../llvm/nvptx/wgmma.rs"),
        include_str!("../../llvm/nvptx/wmma.rs"),
    ] {
        for (at, _) in source.match_indices("llvm.nvvm.") {
            let rest = &source[at + "llvm.nvvm.".len()..];
            let name: String = rest.chars().take_while(|c| c.is_ascii_alphanumeric() || *c == '.').collect();
            if !name.is_empty() && rest[name.len()..].starts_with('(') {
                assert!(
                    probed.contains(&format!("llvm.nvvm.{name}")),
                    "llvm.nvvm.{name} is written but probed by no arch"
                );
            }
        }
    }
}

/// Where an NVPTX clang is installed, the probe compiles for Ampere and
/// Hopper: every intrinsic recognized and selected, the inline asm assembled
/// by `ptxas` when the toolkit is there.
#[test_case::test_case(SM86; "ampere")]
#[test_case::test_case(SM90; "hopper")]
fn the_probe_compiles(arch: CudaArch) {
    if let Some(ptx) = assert_ptx_compiles(&intrinsic_probe(arch), arch) {
        assert!(ptx.contains(&format!(".visible .entry {PROBE_KERNEL}(")), "{ptx}");
    }
}
