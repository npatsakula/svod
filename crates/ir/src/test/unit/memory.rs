//! Tests for memory and buffer operations constructors.

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use svod_dtype::DType;
use svod_dtype::DeviceSpec;

use crate::ops;
use crate::types::{AddrSpace, AxisId, AxisType, BufferizeOpts};
use crate::uop::hash_consing::next_unique_id;
use crate::{Op, UOp};

/// GETADDR reads a buffer's device address: a plain scalar u64 with no address space of
/// its own, carrying its device as typed metadata rather than as a source.
#[test]
fn getaddr_is_a_scalar_device_address() {
    let buffer = UOp::new_buffer(DeviceSpec::cpu(), 100, DType::Float32);
    let address = buffer.getaddr(None);

    assert_eq!(address.dtype(), DType::UInt64);
    assert_eq!(address.shape().unwrap().unwrap().as_slice(), &[]);
    assert_eq!(address.addrspace(), None);
    assert!(address.tree().contains("GETADDR(CPU:0)"));
    match address.op() {
        Op::GetAddr(ops::GetAddr { src, device }) => {
            assert!(std::sync::Arc::ptr_eq(src, &buffer));
            assert_eq!(device, &DeviceSpec::cpu());
            assert_eq!(src.addrspace(), Some(AddrSpace::Global));
        }
        op => panic!("expected GETADDR, got {op:?}"),
    }

    let graph = crate::CanonicalGraph::from_root("hcq", &address).unwrap();
    let node = graph.nodes.last().unwrap();
    assert_eq!(node.op, "GETADDR");
    assert_eq!(node.src.len(), 1);
    assert_eq!(node.arg, crate::CanonicalArg::Device { name: "CPU:0".to_string() });

    assert_ne!(address.id, buffer.getaddr(Some(DeviceSpec::cuda(0))).id, "device is part of identity");
    assert!(std::sync::Arc::ptr_eq(&address.with_sources(vec![buffer]), &address));

    // Already-scalar sources have no address to take.
    let scalar = UOp::native_const(1u64);
    assert!(std::sync::Arc::ptr_eq(&scalar.getaddr(Some(DeviceSpec::cpu())), &scalar));
}

#[test]
fn test_stage_records_ranges_and_address_space() {
    let compute = UOp::native_const(1.0f32);
    let r1 = UOp::range_axis(UOp::native_const(10i32), AxisId::Renumbered(0), AxisType::Loop);
    let r2 = UOp::range_axis(UOp::native_const(20i32), AxisId::Renumbered(1), AxisType::Loop);

    let stage = UOp::stage(compute.clone(), vec![r1, r2], BufferizeOpts::new(DeviceSpec::cpu()));
    assert_eq!(stage.dtype(), DType::Float32, "STAGE keeps the computed dtype");
    let Op::Stage(ops::Stage { compute: staged, ranges, opts }) = stage.op() else {
        panic!("expected STAGE, got {:?}", stage.op())
    };
    assert!(std::sync::Arc::ptr_eq(staged, &compute));
    assert_eq!(ranges.len(), 2);
    assert_eq!(opts.device, Some(DeviceSpec::cpu()));
    assert_eq!(opts.addrspace, AddrSpace::Global);

    let local = UOp::stage(compute, vec![], BufferizeOpts::local());
    let Op::Stage(ops::Stage { opts, .. }) = local.op() else { panic!("expected STAGE, got {:?}", local.op()) };
    assert_eq!(opts.addrspace, AddrSpace::Local);
}

#[test]
fn test_load() {
    let buffer = UOp::new_buffer(DeviceSpec::cpu(), 100, DType::Float32);
    let offset = UOp::index_const(0);
    let index = UOp::index().buffer(buffer.clone()).indices(vec![offset]).call().unwrap();

    let load = UOp::load().index(index.clone()).call();
    let gated = UOp::load().index(index.clone()).alt(UOp::native_const(0.0f32)).gate(UOp::native_const(true)).call();

    assert_eq!(load.dtype(), DType::Float32, "LOAD has the buffer's dtype");
    match load.op() {
        Op::Load(ops::Load { index: i, alt: None, gate: None }) => assert!(std::sync::Arc::ptr_eq(i, &index)),
        op => panic!("expected an ungated Load, got {op:?}"),
    }
    assert!(matches!(gated.op(), Op::Load(ops::Load { alt: Some(_), gate: Some(_), .. })));
}

#[test]
fn test_store() {
    let buffer = UOp::new_buffer(DeviceSpec::cpu(), 100, DType::Float32);
    let index_offset = UOp::index_const(0);
    let value = UOp::native_const(42.0f32);

    // Create INDEX op first (STORE's index field is an INDEX op)
    let index = UOp::index().buffer(buffer.clone()).indices(vec![index_offset]).call().unwrap();

    // Use store_value() on INDEX (preferred API)
    let store = index.store_value(value.clone());

    // Store should have Void dtype
    assert_eq!(store.dtype(), DType::Void);

    // Should be Store op with index pointing to buffer
    if let Op::Store(ops::Store { index: i, value: v, .. }) = store.op() {
        assert!(std::sync::Arc::ptr_eq(i, &index));
        assert!(std::sync::Arc::ptr_eq(v, &value));
        // Verify buffer can be accessed via store_buffer()
        assert!(std::sync::Arc::ptr_eq(store.store_buffer().unwrap(), &buffer));
    } else {
        panic!("Expected Store op");
    }
}

#[test]
fn test_codegen_param() {
    // Per-kernel codegen PARAM: scalar storage dtype and global address metadata.
    let p = UOp::param(0, 1024, DType::Float32, None);

    assert_eq!(p.dtype(), DType::Float32);
    assert_eq!(p.shape().unwrap().unwrap()[0].as_const(), Some(1024));

    if let Op::Param(ops::Param { arg, .. }) = p.op() {
        assert_eq!(arg.slot, 0);
        assert_eq!(arg.dtype, DType::Float32);
        assert_eq!(arg.addrspace, Some(svod_dtype::AddrSpace::Global));
        assert!(arg.device.is_none());
    } else {
        panic!("Expected Param op");
    }
}

/// INDEX and LOAD take the buffer's scalar element dtype; a shaped index contributes a
/// shape, never lanes in the dtype.
#[test]
fn test_index_and_load_keep_scalar_element_dtype() {
    let buffer = UOp::new_buffer(DeviceSpec::cpu(), 16, DType::Float32);
    let scalar = UOp::index().buffer(buffer.clone()).indices(vec![UOp::index_const(0)]).call().unwrap();
    assert_eq!(scalar.dtype(), DType::Float32);

    let offsets = UOp::stack(smallvec::smallvec![UOp::index_const(0), UOp::index_const(1)]);
    let index = UOp::index().buffer(buffer).indices(vec![offsets]).call().unwrap();
    let load = UOp::load().index(index.clone()).call();

    assert_eq!(index.dtype(), DType::Float32);
    assert_eq!(load.dtype(), DType::Float32);
    assert_eq!(index.shape().unwrap().unwrap().as_slice(), &[crate::SInt::Const(2)]);
    assert_eq!(load.shape().unwrap().unwrap().as_slice(), &[crate::SInt::Const(2)]);
}

#[test]
fn test_local_buffer() {
    let dl = UOp::buffer(1, 4, DType::Int32, AddrSpace::Local, None);

    assert_eq!(dl.dtype(), DType::Int32);

    if let Op::Buffer(ops::Buffer { arg, .. }) = dl.op() {
        assert_eq!(arg.slot, 1);
        assert_eq!(arg.addrspace, Some(AddrSpace::Local));
        assert_eq!(dl.shape().unwrap().unwrap().as_slice(), &[crate::SInt::Const(4)]);
    } else {
        panic!("Expected local Buffer op");
    }
}

/// A stand-in storage that counts its own drops, so a test sees the release.
#[derive(Debug)]
struct StorageProbe(Arc<AtomicUsize>);

impl Drop for StorageProbe {
    fn drop(&mut self) {
        self.0.fetch_add(1, Ordering::SeqCst);
    }
}

fn probe() -> (Arc<StorageProbe>, Arc<AtomicUsize>) {
    let drops = Arc::new(AtomicUsize::new(0));
    (Arc::new(StorageProbe(drops.clone())), drops)
}

fn runtime_buffer(slot: usize) -> Arc<UOp> {
    UOp::buffer(slot, 4, DType::Float32, AddrSpace::Global, Some(DeviceSpec::cpu()))
}

#[test]
fn storage_binds_once_and_the_loser_keeps_its_value() {
    let node = UOp::new_buffer(DeviceSpec::cpu(), 4, DType::Float32);
    let (first, first_drops) = probe();
    let (second, second_drops) = probe();
    assert!(node.bind_storage(first.clone()).is_ok());

    let lost = node.bind_storage(second.clone()).expect_err("a second bind must lose");
    assert!(Arc::ptr_eq(&lost, &second), "the loser gets its own value back, not the bound one");
    assert!(Arc::ptr_eq(&node.storage::<StorageProbe>().unwrap(), &first));
    assert!(node.storage::<AtomicUsize>().is_none(), "a downcast to another type finds nothing");

    drop((lost, second));
    assert_eq!(second_drops.load(Ordering::SeqCst), 1, "the loser releases what it bound");
    assert_eq!(first_drops.load(Ordering::SeqCst), 0, "the bound value stays");
}

/// Hash consing compares `dtype`, `tag`, `origin` and `op`; the storage slot is
/// outside all four, so binding never changes a node's identity or hash.
#[test]
fn hash_consing_is_blind_to_storage() {
    let slot = next_unique_id();
    let bound = runtime_buffer(slot);
    let twin = runtime_buffer(slot);
    assert!(Arc::ptr_eq(&bound, &twin), "one slot is one node");

    let (storage, drops) = probe();
    bound.bind_storage(storage.clone()).unwrap();
    drop(storage);
    assert!(twin.has_storage(), "a structural twin is the same node");
    assert_eq!(runtime_buffer(slot).content_hash, bound.content_hash, "a rebuild hashes as before the bind");
    let rebuilt = UOp::new(bound.op().clone(), bound.dtype());
    assert!(Arc::ptr_eq(&rebuilt, &bound), "a node rebuilt from its op interns back to itself");
    assert!(rebuilt.has_storage());

    // Committing the weak shape constant changes the structure: a new node
    // under the same slot, which owns nothing — as its fresh id had no entry.
    let committed = bound.committed_shape();
    assert!(!Arc::ptr_eq(&committed, &bound));
    assert!(!committed.has_storage(), "a structure-changing rebuild inherits no storage");

    let copy = bound.with_metadata_raw(Arc::new(()));
    assert!(!Arc::ptr_eq(&copy, &bound));
    assert!(!copy.has_storage(), "a metadata copy is another node and owns nothing");
    assert!(!UOp::new_buffer(DeviceSpec::cpu(), 4, DType::Float32).has_storage(), "a fresh allocation shares nothing");

    drop((bound, twin, rebuilt, committed, copy));
    assert_eq!(drops.load(Ordering::SeqCst), 1);
}

#[cfg(debug_assertions)]
mod only_runtime_buffers_bind {
    use super::*;

    /// A runtime buffer under a slot no other test's `new_buffer` can reach:
    /// the counter is process-wide, so an explicit small slot would hash-cons
    /// into another test's node.
    fn fresh_runtime_buffer() -> Arc<UOp> {
        runtime_buffer(next_unique_id())
    }

    #[test]
    #[should_panic(expected = "runtime BUFFER")]
    fn not_a_buffer() {
        fresh_runtime_buffer().neg().bind_storage(probe().0).unwrap();
    }

    #[test]
    #[should_panic(expected = "runtime BUFFER")]
    fn kernel_local() {
        UOp::buffer(3, 4, DType::Float32, AddrSpace::Local, None).bind_storage(probe().0).unwrap();
    }

    #[test]
    #[should_panic(expected = "runtime BUFFER")]
    fn schedule_local_slot() {
        runtime_buffer(1usize << (usize::BITS - 1)).bind_storage(probe().0).unwrap();
    }
}

#[test]
fn storage_is_released_with_the_last_node_reference() {
    let node = UOp::new_buffer(DeviceSpec::cpu(), 4, DType::Float32);
    let (storage, drops) = probe();
    node.bind_storage(storage.clone()).unwrap();
    let weak = Arc::downgrade(&storage);
    drop(storage);
    assert!(weak.upgrade().is_some(), "the node keeps the storage alive");

    drop(node);
    assert!(weak.upgrade().is_none());
    assert_eq!(drops.load(Ordering::SeqCst), 1, "released synchronously, with no reclamation pass");
}

/// A BUFFER dying deep inside a chain is reached by the iterative `TEARDOWN`
/// drain; its storage must be released there too, on the dropping thread.
#[test]
fn storage_is_released_when_the_node_dies_inside_a_deep_chain() {
    let leaf = UOp::new_buffer(DeviceSpec::cpu(), 4, DType::Float32);
    let (storage, drops) = probe();
    leaf.bind_storage(storage.clone()).unwrap();
    drop(storage);

    let mut root = leaf.clone();
    for _ in 0..10_000 {
        root = root.neg();
    }
    drop(leaf);
    assert_eq!(drops.load(Ordering::SeqCst), 0, "the chain still holds the leaf");

    drop(root);
    assert_eq!(drops.load(Ordering::SeqCst), 1, "the drain released it");
}

/// A storage release may panic — a backend free runs under the slot — and the
/// drain must not stay flagged: every later graph on the thread would only
/// enqueue and never drain, an unbounded and silent leak. The buffer must die
/// inside the drain, so the chains are real parents over it (an identity
/// `try_reshape` is the same node).
#[test]
fn a_panic_releasing_a_storage_does_not_strand_later_graphs() {
    #[derive(Debug)]
    struct PanicOnDrop;
    impl Drop for PanicOnDrop {
        fn drop(&mut self) {
            panic!("a backend free failed");
        }
    }
    let doomed = UOp::new_buffer(DeviceSpec::cpu(), 4, DType::Float32);
    doomed.bind_storage(Arc::new(PanicOnDrop)).unwrap();
    let root = doomed.neg().neg();
    drop(doomed);
    let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| drop(root)));
    assert!(caught.is_err(), "the storage's release panicked inside the drain");

    // The thread still drains what it tears down.
    let node = UOp::new_buffer(DeviceSpec::cpu(), 4, DType::Float32);
    let (storage, drops) = probe();
    node.bind_storage(storage.clone()).unwrap();
    let root = node.neg().neg();
    drop((node, storage));
    assert_eq!(drops.load(Ordering::SeqCst), 0, "the chain holds the buffer");
    drop(root);
    assert_eq!(drops.load(Ordering::SeqCst), 1, "the later graph was drained, not stranded in the queue");
}
