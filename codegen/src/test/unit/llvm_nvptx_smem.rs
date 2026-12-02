use smallvec::smallvec;
use svod_dtype::{AddrSpace, DType};
use svod_ir::{BinaryOp, UOp};

use super::*;
use crate::llvm::common::ldt;
use crate::llvm::nvptx::ops::tests::{SM86, SM90, assert_ptx_compiles, render_nvptx_linearized};
use crate::llvm::nvptx::shfl_idx;

fn lane() -> Arc<UOp> {
    UOp::special(UOp::native_const(32i32), "lidx0".to_string())
}

fn global_at(slot: usize, dtype: DType, index: Arc<UOp>) -> Arc<UOp> {
    UOp::index().buffer(UOp::param(slot, 256, dtype, None)).indices(vec![index]).call().unwrap()
}

fn shared_at(tile: &Arc<UOp>, index: Arc<UOp>) -> Arc<UOp> {
    UOp::index().buffer(tile.clone()).indices(vec![index]).call().unwrap()
}

fn imul(lhs: &Arc<UOp>, rhs: i32) -> Arc<UOp> {
    lhs.try_mul(&UOp::native_const(rhs)).unwrap()
}

/// Each lane copies one 16-byte chunk of a 16x16 bf16 tile, commits, waits,
/// and re-reads its chunk after the barrier.
fn copy_kernel(bytes: usize, cache: CpAsyncCache) -> Arc<UOp> {
    let l = lane();
    let tile = UOp::buffer(0, 256, DType::BFloat16, AddrSpace::Local, None);
    let chunk = imul(&l, 8);
    let copy = cp_async(&shared_at(&tile, chunk.clone()), &global_at(0, DType::BFloat16, chunk.clone()), bytes, cache);
    let wait = cp_async_wait(1, smallvec![cp_async_commit(smallvec![copy])]);
    let drained = cp_async_wait_all(smallvec![wait]);
    let barrier = drained.barrier(smallvec![]);
    let value = UOp::load().index(shared_at(&tile.after(smallvec![barrier]), chunk.clone())).call();
    UOp::sink(vec![global_at(1, DType::BFloat16, chunk).store(value)])
}

#[test]
fn cp_async_16_casts_pointers_to_their_address_spaces() {
    let rendered = render_nvptx_linearized(&copy_kernel(16, CpAsyncCache::Cg), SM86, "nvptx_cp_async");
    for needle in [
        "= addrspacecast ptr %",
        " to ptr addrspace(3)",
        " to ptr addrspace(1)",
        "call void @llvm.nvvm.cp.async.cg.shared.global.16(ptr addrspace(3) %",
        ", ptr addrspace(1) %",
        "call void @llvm.nvvm.cp.async.commit.group()",
        "call void @llvm.nvvm.cp.async.wait.group(i32 1)",
        "call void @llvm.nvvm.cp.async.wait.all()",
    ] {
        assert!(rendered.code.contains(needle), "missing {needle}:\n{}", rendered.code);
    }
    for decl in [
        "declare void @llvm.nvvm.cp.async.cg.shared.global.16(ptr addrspace(3), ptr addrspace(1))",
        "declare void @llvm.nvvm.cp.async.commit.group()",
        "declare void @llvm.nvvm.cp.async.wait.group(i32)",
        "declare void @llvm.nvvm.cp.async.wait.all()",
    ] {
        assert_eq!(rendered.code.matches(decl).count(), 1, "{decl} hoisted once:\n{}", rendered.code);
    }
    let calls: Vec<&str> = rendered.code.lines().map(str::trim).filter(|line| line.contains("call ")).collect();
    let at = |needle: &str| calls.iter().position(|line| line.contains(needle)).unwrap();
    let (copy, commit, wait, drain, sync) = (
        at("cp.async.cg.shared.global.16("),
        at("cp.async.commit.group()"),
        at("cp.async.wait.group(i32 1)"),
        at("cp.async.wait.all()"),
        at("@llvm.nvvm.barrier0()"),
    );
    assert!(copy < commit && commit < wait && wait < drain && drain < sync, "{}", rendered.code);
    if let Some(ptx) = assert_ptx_compiles(&rendered.code, SM86) {
        for needle in [
            "cp.async.cg.shared.global",
            "cp.async.commit_group",
            "cp.async.wait_group 	1",
            "cp.async.wait_all",
            "bar.sync",
            "ld.shared",
        ] {
            assert!(ptx.contains(needle), "missing {needle}:\n{ptx}");
        }
        assert!(!ptx.contains("cvta.to.shared"), "the shared cast must fold onto the global:\n{ptx}");
    }
}

#[test_case::test_case(4; "ca 4")]
#[test_case::test_case(8; "ca 8")]
#[test_case::test_case(16; "ca 16")]
fn cp_async_ca_selects_the_sized_form(bytes: usize) {
    let rendered = render_nvptx_linearized(&copy_kernel(bytes, CpAsyncCache::Ca), SM86, "nvptx_cp_async_ca");
    let call = format!("call void @llvm.nvvm.cp.async.ca.shared.global.{bytes}(ptr addrspace(3) %");
    assert!(rendered.code.contains(&call), "missing {call}:\n{}", rendered.code);
    if let Some(ptx) = assert_ptx_compiles(&rendered.code, SM86) {
        assert!(ptx.contains("cp.async.ca.shared.global [%rd") && ptx.contains(&format!("], {bytes};")), "{ptx}");
    }
}

/// Lanes past the first half copy zero source bytes: the predicated form
/// takes the size as its third operand and lands in PTX as `src_size`.
#[test]
fn cp_async_16_zfill_passes_the_source_size() {
    let l = lane();
    let tile = UOp::buffer(0, 256, DType::BFloat16, AddrSpace::Local, None);
    let chunk = imul(&l, 8);
    let live = l.try_cmplt(&UOp::native_const(16i32)).unwrap();
    let bytes = UOp::try_where(live, UOp::native_const(16i32), UOp::native_const(0i32)).unwrap();
    let copy =
        cp_async_16_zfill(&shared_at(&tile, chunk.clone()), &global_at(0, DType::BFloat16, chunk.clone()), &bytes);
    let barrier = cp_async_wait_all(smallvec![cp_async_commit(smallvec![copy])]).barrier(smallvec![]);
    let value = UOp::load().index(shared_at(&tile.after(smallvec![barrier]), chunk.clone())).call();
    let kernel = UOp::sink(vec![global_at(1, DType::BFloat16, chunk).store(value)]);
    let rendered = render_nvptx_linearized(&kernel, SM86, "nvptx_cp_async_zfill");
    let call = "call void @llvm.nvvm.cp.async.cg.shared.global.16.s(ptr addrspace(3) %";
    assert!(rendered.code.contains(call) && rendered.code.contains(", i32 %"), "missing {call}:\n{}", rendered.code);
    if let Some(ptx) = assert_ptx_compiles(&rendered.code, SM86) {
        assert!(
            ptx.contains("cp.async.cg.shared.global [%r") || ptx.contains("cp.async.cg.shared.global [%rd"),
            "{ptx}"
        );
        assert!(ptx.contains("], 16, %r"), "the source size is a register operand:\n{ptx}");
    }
}

#[test]
#[should_panic(expected = "src_size must be i32")]
fn cp_async_zfill_takes_an_i32_size() {
    let l = lane();
    let tile = UOp::buffer(0, 256, DType::BFloat16, AddrSpace::Local, None);
    let bytes = UOp::native_const(16i64);
    cp_async_16_zfill(&shared_at(&tile, l.clone()), &global_at(0, DType::BFloat16, l), &bytes);
}

#[test]
#[should_panic(expected = "no 8-byte form")]
fn cp_async_cg_is_16_bytes_only() {
    copy_kernel(8, CpAsyncCache::Cg);
}

#[test]
#[should_panic(expected = "must resolve to a Local buffer")]
fn cp_async_rejects_a_global_destination() {
    let src = global_at(0, DType::BFloat16, lane());
    cp_async_16(&src, &src);
}

#[test]
#[should_panic(expected = "must resolve to a Global buffer")]
fn cp_async_rejects_a_shared_source() {
    let tile = UOp::buffer(0, 256, DType::BFloat16, AddrSpace::Local, None);
    let dst = shared_at(&tile, lane());
    cp_async_16(&dst, &dst);
}

/// Lane `l` addresses row `l % 16` at column block `l / 16` of a row-major
/// 16x16 b16 tile: lanes 0-7 / 8-15 rows 0-15 of columns 0-7 (matrices 0/1),
/// 16-23 / 24-31 the same rows of columns 8-15 (matrices 2/3).
fn row_address(tile: &Arc<UOp>, l: &Arc<UOp>) -> Arc<UOp> {
    let row = UOp::alu(BinaryOp::CMod, l.clone(), UOp::native_const(16i32));
    let block = UOp::alu(BinaryOp::CDiv, l.clone(), UOp::native_const(16i32));
    shared_at(tile, imul(&row, 16).try_add(&imul(&block, 8)).unwrap())
}

fn ldmatrix_kernel(count: usize, trans: bool, fragment: DType) -> Arc<UOp> {
    let l = lane();
    let tile = UOp::buffer(0, 256, DType::BFloat16, AddrSpace::Local, None);
    let fill = shared_at(&tile, l.clone()).store(UOp::load().index(global_at(0, DType::BFloat16, l.clone())).call());
    let ready = tile.after(smallvec![fill.barrier(smallvec![])]);
    let frags = ldmatrix(&row_address(&ready, &l), count, trans, fragment.clone());
    assert_eq!(frags.len(), count);
    let stores = frags
        .iter()
        .enumerate()
        .map(|(i, frag)| {
            let out =
                global_at(1, fragment.clone(), imul(&l, count as i32).try_add(&UOp::native_const(i as i32)).unwrap());
            out.store(frag.clone())
        })
        .collect();
    UOp::sink(stores)
}

#[test_case::test_case(1, false, DType::Int32, "i32"; "x1 i32")]
#[test_case::test_case(2, false, DType::UInt32, "{ i32, i32 }"; "x2 u32")]
#[test_case::test_case(4, false, DType::Float16.vec(2).unwrap(), "{ i32, i32, i32, i32 }"; "x4 half pairs")]
#[test_case::test_case(4, true, DType::BFloat16.vec(2).unwrap(), "{ i32, i32, i32, i32 }"; "x4 trans bf16 pairs")]
fn ldmatrix_forms(count: usize, trans: bool, fragment: DType, ret_ty: &str) {
    let rendered = render_nvptx_linearized(&ldmatrix_kernel(count, trans, fragment.clone()), SM86, "nvptx_ldmatrix");
    let intrinsic = format!("llvm.nvvm.ldmatrix.sync.aligned.m8n8.x{count}{}.b16", if trans { ".trans" } else { "" });
    let call = format!("call {ret_ty} @{intrinsic}(ptr addrspace(3) %");
    assert!(rendered.code.contains(&call), "missing {call}:\n{}", rendered.code);
    let decl = format!("declare {ret_ty} @{intrinsic}(ptr addrspace(3))");
    assert_eq!(rendered.code.matches(&decl).count(), 1, "{decl} hoisted once:\n{}", rendered.code);
    // One `extractvalue` per aggregate member, none for the scalar `x1` form.
    let extracted: Vec<&str> = rendered
        .code
        .lines()
        .filter(|line| line.contains(&format!("= extractvalue {ret_ty} %")))
        .map(|line| line.rsplit(", ").next().unwrap())
        .collect();
    let expected: Vec<String> = if count > 1 { (0..count).map(|i| i.to_string()).collect() } else { Vec::new() };
    assert_eq!(extracted, expected, "{}", rendered.code);
    if fragment.is_vector() {
        assert_eq!(rendered.code.matches("bitcast i32 %").count(), count, "{}", rendered.code);
        assert!(rendered.code.contains(&format!("to {}", ldt(&fragment))), "{}", rendered.code);
    } else {
        assert!(!rendered.code.contains("bitcast i32"), "{}", rendered.code);
    }
    if let Some(ptx) = assert_ptx_compiles(&rendered.code, SM86) {
        let needle = format!("ldmatrix.sync.aligned.m8n8.x{count}{}.shared.b16", if trans { ".trans" } else { "" });
        assert!(ptx.contains(&needle), "missing {needle}:\n{ptx}");
    }
}

#[test]
#[should_panic(expected = "1, 2 or 4 matrices")]
fn ldmatrix_rejects_other_counts() {
    let tile = UOp::buffer(0, 256, DType::BFloat16, AddrSpace::Local, None);
    ldmatrix(&shared_at(&tile, lane()), 3, false, DType::Int32);
}

#[test]
#[should_panic(expected = "one 32-bit register")]
fn ldmatrix_rejects_narrow_fragments() {
    let tile = UOp::buffer(0, 256, DType::BFloat16, AddrSpace::Local, None);
    ldmatrix(&shared_at(&tile, lane()), 4, false, DType::BFloat16);
}

/// The flash-attention tile prologue end to end: every lane `cp.async`s its
/// 16-byte chunk of a 16x16 bf16 tile global→shared, commits and waits, the
/// warp `ldmatrix.x4`s the tile into mma fragments, and the first fragment is
/// exchanged with the neighbouring lane. ptxas must accept the result and the
/// PTX must carry each primitive.
#[test]
fn tile_prologue_compiles_to_ptx() {
    let l = lane();
    let tile = UOp::buffer(0, 256, DType::BFloat16, AddrSpace::Local, None);
    let chunk = imul(&l, 8);
    let copy = cp_async_16(&shared_at(&tile, chunk.clone()), &global_at(0, DType::BFloat16, chunk));
    let wait = cp_async_wait(0, smallvec![cp_async_commit(smallvec![copy])]);
    let ready = tile.after(smallvec![wait.barrier(smallvec![])]);
    let frags = ldmatrix(&row_address(&ready, &l), 4, false, DType::Int32);
    let neighbour = UOp::alu(BinaryOp::Xor, l.clone(), UOp::native_const(1i32));
    let swapped = shfl_idx(&frags[0], &neighbour);
    let sum = frags[1..].iter().fold(swapped, |acc, frag| acc.try_add(frag).unwrap());
    let sink = UOp::sink(vec![global_at(1, DType::Int32, l).store(sum)]);

    let rendered = render_nvptx_linearized(&sink, SM86, "nvptx_tile_prologue");
    let Some(ptx) = assert_ptx_compiles(&rendered.code, SM86) else { return };
    for needle in [
        "cp.async.cg.shared.global",
        "cp.async.commit_group",
        "cp.async.wait_group",
        "bar.sync",
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16",
        "shfl.sync.idx.b32",
    ] {
        assert!(ptx.contains(needle), "missing {needle}:\n{ptx}");
    }
    assert!(!ptx.contains("cvta.to.shared"), "the shared casts must fold onto the tile global:\n{ptx}");
}

/// Each lane loads one 16-byte chunk through `ld.global.cg` and stores its
/// words back: four outputs of one aggregate, cached at L2 only.
#[test]
fn ld_global_cg_16_loads_four_words_at_l2() {
    let chunk = imul(&lane(), 4);
    let words = ld_global_cg_16(&global_at(0, DType::Int32, chunk.clone()));
    let stores = (0..4)
        .map(|i| {
            global_at(1, DType::Int32, chunk.try_add(&UOp::native_const(i as i32)).unwrap()).store(words[i].clone())
        })
        .collect();
    let rendered = render_nvptx_linearized(&UOp::sink(stores), SM86, "nvptx_ld_global_cg");
    let call = "call { i32, i32, i32, i32 } asm sideeffect \"ld.global.cg.v4.u32 {$0, $1, $2, $3}, [$4];\", \"=r,=r,=r,=r,l\"(ptr addrspace(1) %";
    assert_eq!(rendered.code.matches(call).count(), 1, "one load:\n{}", rendered.code);
    let extracted = rendered.code.lines().filter(|l| l.contains("= extractvalue { i32, i32, i32, i32 } %")).count();
    assert_eq!(extracted, 4, "{}", rendered.code);
    if let Some(ptx) = assert_ptx_compiles(&rendered.code, SM86) {
        assert!(ptx.contains("ld.global.cg.v4.u32"), "{ptx}");
    }
}

/// A slot barrier end to end on Hopper: initialized, arrived at with the
/// bytes its fill moves, and waited for by parity in one retry loop, each on
/// the barrier object's shared address, each an instruction written by hand.
#[test]
fn a_slot_barrier_compiles_to_ptx() {
    let l = lane();
    let bars = UOp::buffer(0, 4, DType::UInt64, AddrSpace::Local, None);
    let slot = UOp::native_const(1i32);
    let init = mbarrier_init(&shared_at(&bars, slot.clone()), 1);
    let bars = bars.after(smallvec![init]);
    let arrive = mbarrier_arrive_expect(&shared_at(&bars, slot.clone()), 4096);
    let bars = bars.after(smallvec![arrive]);
    let parity = UOp::alu(BinaryOp::And, l.clone(), UOp::native_const(1i32)).cast(DType::Int32);
    let wait = mbarrier_wait(&shared_at(&bars, slot), &parity);
    let sink = UOp::sink(vec![global_at(1, DType::Int32, l.clone()).store(l).after(smallvec![wait])]);

    let rendered = render_nvptx_linearized(&sink, SM90, "nvptx_slot_barrier");
    for needle in [
        "call void asm sideeffect \"mbarrier.init.shared::cta.b64 [$0], 1;\", \"r,~{memory}\"(i32 %",
        "call void asm sideeffect \"mbarrier.arrive.expect_tx.shared::cta.b64 _, [$0], 4096;\", \"r,~{memory}\"(i32 %",
        "WAIT: mbarrier.try_wait.parity.shared::cta.b64 p, [$0], $1;\\0A@!p bra WAIT;",
        "\"r,r,~{memory}\"(i32 %",
    ] {
        assert!(rendered.code.contains(needle), "missing {needle}:\n{}", rendered.code);
    }
    assert!(!rendered.code.contains("@llvm.nvvm.mbarrier."), "an mbarrier is inline asm:\n{}", rendered.code);
    let Some(ptx) = assert_ptx_compiles(&rendered.code, SM90) else { return };
    for needle in [
        "mbarrier.init.shared::cta.b64",
        "mbarrier.arrive.expect_tx.shared::cta.b64",
        "mbarrier.try_wait.parity.shared::cta.b64",
        "bra WAIT",
    ] {
        assert!(ptx.contains(needle), "missing {needle}:\n{ptx}");
    }
}

/// One lane fills a shared tile in bulk through a tensor map: the slot
/// barrier initialized, arrived at with the bytes the copy moves, the copy
/// on its own shared address and the map's parameter address, and every
/// lane waiting on the barrier before reading the tile.
#[test]
fn a_bulk_fill_compiles_to_ptx() {
    let l = lane();
    let tile = UOp::buffer(0, 256, DType::BFloat16, AddrSpace::Local, None);
    let bars = UOp::buffer(1, 4, DType::UInt64, AddrSpace::Local, None);
    let map = svod_ir::TensorMap::new(
        0,
        svod_dtype::ScalarDType::BFloat16,
        [16, 16],
        [16, 16],
        svod_ir::TensorMapSwizzle::None,
    );
    let map = UOp::tensor_map_param(1, map.unwrap());
    let buffer = UOp::param(0, 256, DType::BFloat16, None);
    let (zero, slot) = (UOp::native_const(0i32), UOp::native_const(1i32));
    let init = mbarrier_init(&shared_at(&bars, slot.clone()), 1);
    let arrive = mbarrier_arrive_expect(&shared_at(&bars.after(smallvec![init]), slot.clone()), 512);
    let bars = bars.after(smallvec![arrive]);
    let copy = bulk_tensor_load(
        &shared_at(&tile, zero.clone()),
        &shared_at(&bars, slot.clone()),
        &map,
        [&zero, &zero],
        &buffer,
    );
    let wait = mbarrier_wait(&shared_at(&bars.after(smallvec![copy]), slot), &zero);
    let value = UOp::load().index(shared_at(&tile.after(smallvec![wait]), zero)).call();
    let sink = UOp::sink(vec![global_at(2, DType::BFloat16, l).store(value)]);

    let rendered = render_nvptx_linearized(&sink, SM90, "nvptx_bulk_fill");
    let copy = "cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes \
                [$0], [$1, {$2, $3}], [$4];\", \"r,l,r,r,r,~{memory}\"(i32 %";
    assert!(rendered.code.contains(copy), "missing {copy}:\n{}", rendered.code);
    assert!(
        !rendered.code.contains("addrspace(7)"),
        "the destination is the block's own shared address:\n{}",
        rendered.code
    );
    assert!(!rendered.code.contains("@llvm.nvvm.cp.async.bulk"), "a bulk copy is inline asm:\n{}", rendered.code);
    let Some(ptx) = assert_ptx_compiles(&rendered.code, SM90) else { return };
    for needle in ["cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes", "cvta.param.u64"]
    {
        assert!(ptx.contains(needle), "missing {needle}:\n{ptx}");
    }
    assert!(!ptx.contains("__local_depot"), "the map stays in the parameter space:\n{ptx}");
}

/// Every thread fences what it stored in shared memory for the async proxy,
/// then one lane stores the tile through a tensor map in bulk and waits for
/// its copies to have read it.
#[test]
fn a_bulk_store_compiles_to_ptx() {
    let l = lane();
    let tile = UOp::buffer(0, 256, DType::BFloat16, AddrSpace::Local, None);
    let map = svod_ir::TensorMap::new(
        1,
        svod_dtype::ScalarDType::BFloat16,
        [16, 16],
        [16, 16],
        svod_ir::TensorMapSwizzle::None,
    );
    let map = UOp::tensor_map_param(2, map.unwrap());
    let zero = UOp::native_const(0i32);
    let from = shared_at(&tile, zero.clone());
    let fence = proxy_fence(&from);
    let from = shared_at(&tile.after(smallvec![fence]), zero.clone());
    let store = bulk_tensor_store(&from, &map, [&zero, &zero], &global_at(1, DType::BFloat16, l));
    let sink = UOp::sink(vec![bulk_store_wait(&store)]);

    let rendered = render_nvptx_linearized(&sink, SM90, "nvptx_bulk_store");
    for needle in [
        "call void asm sideeffect \"fence.proxy.async.shared::cta;\", \"~{memory}\"()",
        "call void asm sideeffect \"cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [$0, {$1, $2}], [$3];\", \
         \"l,r,r,r,~{memory}\"(i64 %",
        "cp.async.bulk.commit_group;\\0Acp.async.bulk.wait_group.read 0;",
    ] {
        assert!(rendered.code.contains(needle), "missing {needle}:\n{}", rendered.code);
    }
    let Some(ptx) = assert_ptx_compiles(&rendered.code, SM90) else { return };
    for needle in [
        "fence.proxy.async.shared::cta;",
        "cp.async.bulk.tensor.2d.global.shared::cta.bulk_group",
        "cp.async.bulk.wait_group.read 0",
    ] {
        assert!(ptx.contains(needle), "missing {needle}:\n{ptx}");
    }
    assert!(!ptx.contains("__local_depot"), "the map stays in the parameter space:\n{ptx}");
}
