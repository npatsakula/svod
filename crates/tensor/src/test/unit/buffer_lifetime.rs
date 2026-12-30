//! A BUFFER's storage is owned by its node: it dies with the last graph that
//! references it, synchronously — and never before.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Barrier};
use std::sync::{OnceLock, Weak};

use proptest::prelude::*;
use svod_device::StorageWeak;
use svod_dtype::DType;
use svod_ir::UOp;

use crate::Tensor;
use crate::data::TensorView;
use crate::error::ErrorKind;
use crate::tensor_registry::{first_bind, rebind_storage, register_tensor, storage_of};
use crate::weight_cache::WeightKey;

/// A weak handle on `t`'s storage: alive while any handle — the tensor's node,
/// a sibling graph, a plan — still holds the device memory.
fn storage_handle(t: &Tensor) -> StorageWeak {
    t.buffer().expect("the tensor's BUFFER owns a storage").storage_weak()
}

fn cpu_buffer(numel: usize) -> Arc<svod_device::Buffer> {
    Arc::new(svod_device::Buffer::new(
        svod_device::registry::cpu().expect("cpu allocator"),
        DType::Float32,
        vec![numel],
        Default::default(),
    ))
}

fn assert_alive(storage: &StorageWeak, what: &str) {
    assert!(storage.is_alive(), "{what}: a graph still references the node");
}

fn assert_released(storage: &StorageWeak, what: &str) {
    assert!(!storage.is_alive(), "{what}: the storage must be released with its last graph, synchronously");
}

#[test]
fn an_input_tensor_owns_its_storage_until_dropped() {
    let t = Tensor::from_slice([1.0f32, 2.0, 3.0]);
    let storage = storage_handle(&t);
    assert_alive(&storage, "input");
    drop(t);
    assert_released(&storage, "input");
}

/// PR #200's reproducer: a model cast to f16 kept every f32 checkpoint weight
/// on the device past the last tensor referencing it.
#[test]
fn a_weight_tensor_releases_its_storage_when_dropped() {
    let key = WeightKey {
        path: "/fake/checkpoint.safetensors".into(),
        name: "w_drop".into(),
        dtype: DType::Float32,
        shape: vec![4],
        device: svod_dtype::DeviceSpec::cpu(),
    };
    let t = Tensor::from_shared_weight(key, &[3u8; 16]).unwrap();
    let storage = storage_handle(&t);
    drop(t);
    assert_released(&storage, "weight");
}

/// Inputs and the realized output each die with their own last tensor — and
/// nothing else: no cache may pin a dropped tensor's node.
#[test]
fn realized_tensors_release_their_storage_with_their_last_tensor() {
    let a = Tensor::from_slice([1.0f32, 2.0, 3.0]);
    let b = Tensor::from_slice([4.0f32, 5.0, 6.0]);
    let c = (&a + &b).unwrap();
    c.realize().unwrap();
    let storages = [storage_handle(&a), storage_handle(&b), storage_handle(&c)];

    drop((a, b));
    assert_alive(&storages[2], "output");
    drop(c);
    for storage in &storages {
        assert_released(storage, "tensor");
    }
}

/// The semantic the ownership rule exists for: a placeholder's storage must
/// outlive the tensor that declared it, or a sibling reading it would bind a
/// fresh, zeroed storage instead of what was stored.
#[test]
fn a_placeholders_storage_outlives_its_tensor_while_a_sibling_reads_it() {
    let x = Tensor::empty(&[3], DType::Float32);
    x.assign(&Tensor::from_slice([7.0f32, 8.0, 9.0]));
    x.realize().unwrap();
    let sibling = (&x + &x).unwrap();
    let storage = storage_handle(&x);
    drop(x);
    assert_alive(&storage, "placeholder");

    sibling.realize().unwrap();
    let values = sibling.as_vec::<f32>().unwrap();
    crate::test::helpers::assert_close_f32(&values, &[14.0, 16.0, 18.0], 1e-6);
    assert_released(&storage, "placeholder");
}

// N prepares of graphs sharing one unbound placeholder: the first bind wins,
// every loser frees the allocation it made, and all resolve one storage.
proptest! {
    #[test]
    fn concurrent_prepares_of_one_placeholder_bind_one_storage(threads in 1usize..8) {
        let x = Tensor::empty(&[4], DType::Float32);
        let barrier = Arc::new(Barrier::new(threads));
        let storages: Vec<_> = std::thread::scope(|scope| {
            let handles: Vec<_> = (0..threads)
                .map(|_| {
                    let (x, barrier) = (x.clone(), Arc::clone(&barrier));
                    scope.spawn(move || {
                        let y = (&x + &x).unwrap();
                        barrier.wait();
                        y.realize().unwrap();
                        let id = x.buffer().expect("the placeholder is bound by the first prepare").storage_id();
                        let values = y.as_vec::<f32>().unwrap();
                        (id, values)
                    })
                })
                .collect();
            handles.into_iter().map(|handle| handle.join().unwrap()).collect()
        });
        prop_assert!(storages.iter().all(|(id, _)| *id == storages[0].0), "one placeholder, one storage");
        // `empty` is uninitialized and may recycle pooled bytes; what matters is
        // that every racer read the same storage, hence the same data.
        prop_assert!(storages.iter().all(|(_, values)| *values == storages[0].1), "racers read one storage");
    }
}

/// In-place assign re-registers a target's own storage under its live node;
/// a concurrent reader of that node must never see it missing.
#[test]
fn rebinding_a_bound_node_never_hides_its_storage() {
    let node = UOp::new_buffer(svod_dtype::DeviceSpec::cpu(), 4, DType::Float32);
    let buffer = cpu_buffer(4);
    first_bind(&node, buffer.clone());
    let done = AtomicBool::new(false);
    std::thread::scope(|scope| {
        let readers: Vec<_> = (0..3)
            .map(|_| {
                let (node, done) = (&node, &done);
                scope.spawn(move || {
                    let mut misses = 0;
                    while !done.load(Ordering::Relaxed) {
                        misses += usize::from(storage_of(node).is_none());
                    }
                    misses
                })
            })
            .collect();
        for _ in 0..100_000 {
            rebind_storage(&node, buffer.clone()).unwrap();
        }
        done.store(true, Ordering::Relaxed);
        let misses: usize = readers.into_iter().map(|reader| reader.join().unwrap()).sum();
        assert_eq!(misses, 0, "lookups of a bound node found no storage");
    });
}

/// In-place assign re-registers a target's own storage under its live node:
/// binding the storage a node already owns is a no-op, however often.
#[test_case::test_case(1; "a fresh node takes its first bind")]
#[test_case::test_case(2; "the same storage again is the in-place re-registration")]
fn binding_the_same_storage_again_is_a_no_op(times: usize) {
    let node = UOp::new_buffer(svod_dtype::DeviceSpec::cpu(), 4, DType::Float32);
    let storage = cpu_buffer(4);
    for _ in 0..times {
        rebind_storage(&node, storage.clone()).unwrap();
    }
    assert!(Arc::ptr_eq(&storage_of(&node).unwrap(), &storage));
}

/// The loser of a racy first bind keeps nothing: the winner's storage stays
/// bound, and the loser's allocation is released.
#[test]
fn a_racy_first_bind_loser_releases_its_allocation() {
    let node = UOp::new_buffer(svod_dtype::DeviceSpec::cpu(), 4, DType::Float32);
    let (winner, loser) = (cpu_buffer(4), cpu_buffer(4));
    first_bind(&node, winner.clone());
    first_bind(&node, loser.clone());
    assert!(Arc::ptr_eq(&storage_of(&node).unwrap(), &winner));

    let loser_storage = loser.storage_weak();
    drop(loser);
    assert!(!loser_storage.is_alive(), "the loser's allocation must be released");
}

#[test]
fn binding_a_different_storage_is_an_identity_bug() {
    let node = UOp::new_buffer(svod_dtype::DeviceSpec::cpu(), 4, DType::Float32);
    let (first, second) = (cpu_buffer(4), cpu_buffer(4));
    rebind_storage(&node, first.clone()).unwrap();

    let error = rebind_storage(&node, second.clone()).unwrap_err();
    assert!(
        matches!(error.kind(), ErrorKind::StorageRebind { node: id, bound, incoming }
            if *id == node.id && *bound == first.storage_id().0 && *incoming == second.storage_id().0),
        "{error}"
    );
    assert!(Arc::ptr_eq(&storage_of(&node).unwrap(), &first), "the first storage stays");
}

/// Drops with the node that carries it — in the same field-drop sequence as
/// the node's storage — and records whether the entry's write lock was held
/// at that moment. A `Weak` to the entry: a strong one would be a cycle.
#[derive(Debug)]
struct ReleaseProbe {
    entry: OnceLock<std::sync::Weak<crate::tensor_registry::TensorEntry>>,
}

impl Drop for ReleaseProbe {
    fn drop(&mut self) {
        // After the entry itself is gone (test teardown) there is no lock to check.
        if let Some(entry) = self.entry.get().and_then(std::sync::Weak::upgrade) {
            assert!(entry.uop.try_write().is_some(), "a graph died under the entry's write lock");
        }
    }
}

/// Replacing a tensor's graph may release the old graph's BUFFER storage: that
/// release must run after the entry's write lock, since a backend free can
/// wait on the device.
#[test]
fn replacing_a_graph_releases_its_storage_outside_the_write_lock() {
    let node = UOp::new_buffer(svod_dtype::DeviceSpec::cpu(), 4, DType::Float32);
    let storage = cpu_buffer(4);
    first_bind(&node, storage.clone());
    let released = storage.storage_weak();
    drop(storage);

    // A real parent over the buffer, carrying the probe: the buffer dies when
    // the graph does (an identity `try_reshape` would be the same node).
    let probe = Arc::new(ReleaseProbe { entry: OnceLock::new() });
    let graph = node.neg().with_metadata_raw(probe.clone());
    drop(node);
    let entry = register_tensor(graph);
    probe.entry.set(Arc::downgrade(&entry)).expect("wired once");
    // The graph must hold the probe alone, or its drop — the observation — never runs.
    drop(probe);
    let tensor = Tensor::with_entry(entry);

    tensor.set_uop(UOp::const_(svod_dtype::DType::Float32, svod_ir::ConstValue::Float(1.0)));
    assert!(!released.is_alive(), "the old graph's last reference, and so its storage, is gone");
}

/// A view holds its own handle: the tensor may go, the data stays readable and
/// the storage stays allocated until the view itself is dropped.
#[test]
fn a_view_outlives_its_tensor() {
    let t = Tensor::from_slice([1.0f32, 2.0, 3.0]);
    let view = t.array_view::<f32>().unwrap();
    let released = view.buffer().storage_weak();
    drop(t);

    assert_eq!(view.view().unwrap().as_slice().unwrap(), &[1.0, 2.0, 3.0]);
    assert!(released.is_alive(), "the view keeps the storage alive");
    drop(view);
    assert!(!released.is_alive(), "and is the last handle to let it go");
}

/// The tensor is a graph reference and holds no storage of its own: rewriting
/// its graph away from a BUFFER node releases the node's reference, and a view
/// taken before is unaffected.
#[test]
fn a_view_survives_a_graph_rewrite() {
    let t = Tensor::from_slice([4.0f32, 5.0, 6.0]);
    let view = t.array_view::<f32>().unwrap();
    let released = view.buffer().storage_weak();
    t.set_uop(UOp::const_(svod_dtype::DType::Float32, svod_ir::ConstValue::Float(1.0)));

    assert_eq!(view.shape(), &[3]);
    assert_eq!(view.view().unwrap().as_slice().unwrap(), &[4.0, 5.0, 6.0]);
    assert!(released.is_alive());
    drop(view);
    assert!(!released.is_alive(), "the node's reference went with the old graph");
}

#[test]
fn a_view_is_send_and_sync() {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<TensorView<f32>>();
    assert_send_sync::<crate::Tensor>();
}

/// `array_view` validates with the primitive every read goes through: a
/// device-local storage is refused up front, not accepted and then panicked
/// on at the first index.
#[test]
fn a_device_local_storage_is_not_viewable() {
    let spec = svod_device::BufferSpec { cpu_access: false, ..Default::default() };
    let t = Tensor::empty_dynamic_spec(&[svod_ir::SInt::Const(4)], DType::Float32, spec).unwrap();
    let error = t.array_view::<f32>().unwrap_err();
    assert!(matches!(error.kind(), ErrorKind::Device { source: svod_device::Error::NotCpuAccessible }), "{error}");
}

/// A graph a rewrite replaces dies outside every entry's write lock. (Today
/// the rewrite's own snapshot holds the old graphs through its loop as well,
/// so this pins the property rather than discriminating the fix.)
#[test]
fn a_replaced_graph_dies_outside_the_write_lock() {
    struct ReleaseProbe(OnceLock<Vec<Weak<crate::tensor_registry::TensorEntry>>>);
    impl Drop for ReleaseProbe {
        fn drop(&mut self) {
            for entry in self.0.get().into_iter().flatten().filter_map(Weak::upgrade) {
                assert!(entry.uop.try_write().is_some(), "a replaced graph died under an entry's write lock");
            }
        }
    }

    let probe = Arc::new(ReleaseProbe(OnceLock::new()));
    let shape = svod_ir::shape::Shape::from_iter([svod_ir::SInt::Const(4)]);
    let shared = UOp::new_buffer(svod_dtype::DeviceSpec::cpu(), 4, DType::Float32).with_metadata_raw(probe.clone());
    let graph = shared.try_reshape(&shape).unwrap();
    drop(shared);
    let entries = [register_tensor(graph.clone()), register_tensor(graph.clone())];
    probe.0.set(entries.iter().map(Arc::downgrade).collect()).unwrap();
    drop(probe);

    // The rewrite replaces both entries' graphs; its map holds the last
    // reference to the old one, so the probe fires when it goes — with both
    // entries alive and unlocked.
    let replacement = UOp::const_(DType::Float32, svod_ir::ConstValue::Float(1.0));
    let becomes = std::collections::HashMap::from([(svod_ir::UOpKey(graph.clone()), replacement.clone())]);
    drop(graph);
    crate::tensor_registry::apply_map_to_tensors(&becomes);
    drop(becomes);
    assert!(entries.iter().all(|entry| Arc::ptr_eq(&entry.uop.read(), &replacement)), "both entries were rewritten");
}
