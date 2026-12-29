use super::*;
use svod_dtype::DType;
use svod_ir::ConstValue;

#[test]
fn test_register_and_get() {
    crate::test::helpers::test_setup();

    let uop = UOp::const_(DType::Float32, ConstValue::Float(1.0));
    let entry = register_tensor(uop.clone());

    let retrieved = get_tensor(entry.id).expect("Should find tensor");
    assert_eq!(retrieved.id, entry.id);
    assert!(Arc::ptr_eq(&*retrieved.uop.read(), &uop));
}

#[test]
fn test_apply_map_updates_tensors() {
    crate::test::helpers::test_setup();

    // Create two tensors sharing a common UOp
    let shared = UOp::const_(DType::Float32, ConstValue::Float(1.0));
    let t1_uop = shared.neg();
    let t2_uop = shared.neg(); // Same as t1_uop due to hash consing

    let t1 = register_tensor(t1_uop.clone());
    let t2 = register_tensor(t2_uop.clone());

    // Create a replacement for the shared const
    let replacement = UOp::const_(DType::Float32, ConstValue::Float(2.0));

    let mut becomes_map = HashMap::new();
    becomes_map.insert(UOpKey(shared.clone()), replacement.clone());

    // Apply the map
    apply_map_to_tensors(&becomes_map);

    // Both tensors should now reference the replacement
    let t1_new = t1.uop.read();
    let t2_new = t2.uop.read();

    // The root NEG should now have the replacement as its source
    assert!(!Arc::ptr_eq(&*t1_new, &t1_uop), "t1 should be updated");
    assert!(!Arc::ptr_eq(&*t2_new, &t2_uop), "t2 should be updated");
}

/// Regression: two threads realizing hash-cons-identical `zeros` graphs must
/// end up with COHERENT identities — the buffer a tensor's `buffer()` returns
/// must be the buffer its `uop()` graph resolves to through the registry.
/// Before the Phase-4 CAS in `apply_map_to_tensors_inner`, one realize's
/// broadcast could clobber the other tensor's just-finalized entry, leaving
/// `buffer()` and `uop()` pointing at DIFFERENT buffers (the model-JIT
/// parallel-test flake). Convergence of both tensors onto ONE shared buffer
/// is legitimate (value-identical pure graphs dedup); incoherence is not.
#[test]
fn concurrent_zeros_realizes_keep_coherent_identities() {
    crate::test::helpers::test_setup();
    let cfg = crate::PrepareConfig::default();
    // Warm the schedule cache so both threads race through apply_map together.
    {
        let warm = crate::Tensor::zeros(&[3], DType::Float32);
        warm.realize_with(&cfg).unwrap();
    }
    for _ in 0..100 {
        let barrier = Arc::new(std::sync::Barrier::new(2));
        let handles = [(); 2].map(|()| {
            let barrier = Arc::clone(&barrier);
            std::thread::spawn(move || {
                let cfg = crate::PrepareConfig::default();
                let t = crate::Tensor::zeros(&[3], DType::Float32);
                barrier.wait();
                t.realize_with(&cfg).unwrap();
                let local = t.buffer().expect("realized tensor has a buffer").id();
                let via_uop = crate::tensor_registry::buffer_of(&t.uop().base())
                    .expect("realized graph resolves its node's storage")
                    .id();
                assert_eq!(local, via_uop, "buffer()/uop() identity channels must agree");
                let mut bytes = [1u8; 12];
                t.buffer().unwrap().copyout(&mut bytes).unwrap();
                assert_eq!(bytes, [0u8; 12], "zeros must read back as zeros");
            })
        });
        for handle in handles {
            handle.join().unwrap();
        }
    }
}

/// A node's storage is released with the node itself — no hook, no sweep.
#[test]
fn storage_is_released_with_its_node() {
    crate::test::helpers::test_setup();
    let uop = UOp::new_buffer(svod_dtype::DeviceSpec::cpu(), 4, DType::Float32);
    let buffer = svod_device::Buffer::new(
        svod_device::registry::cpu().expect("cpu allocator"),
        DType::Float32,
        vec![4],
        Default::default(),
    );
    first_bind(&uop, Arc::new(buffer));
    let storage = Arc::downgrade(&storage_of(&uop).expect("bound"));
    assert!(storage.upgrade().is_some());

    drop(uop);
    assert!(storage.upgrade().is_none(), "storage must be released with its node");
}

/// The realize-final broadcast is device-scoped: a device-less (pure)
/// receiver sharing the realized graph must NOT be folded onto the realized
/// device buffer — an `amd` variant realizing a shared constant must never
/// turn a concurrent CPU variant's plan into an AMD plan. The pure receiver
/// keeps its graph and realizes independently.
#[test]
fn realized_broadcast_skips_deviceless_receivers() {
    crate::test::helpers::test_setup();
    let a = crate::Tensor::zeros(&[3], DType::Float32).contiguous();
    let b = crate::Tensor::zeros(&[3], DType::Float32).contiguous();
    let shared = b.uop();

    a.realize().unwrap();
    assert!(a.uop().device_spec().is_some(), "realized tensor is device-anchored");
    assert!(
        Arc::ptr_eq(&b.uop(), &shared),
        "pure receiver must keep its graph instead of adopting the realized device buffer"
    );

    // ...and still realizes correctly on its own.
    let b = b;
    b.realize().unwrap();
    let local = b.buffer().expect("own buffer").id();
    let via_uop = crate::tensor_registry::buffer_of(&b.uop().base()).expect("bound storage").id();
    assert_eq!(local, via_uop);
}

/// Every realize walks the whole registry to find the tensors a rewrite
/// touches, so a dead tensor must not stay in it: once the map outgrows its
/// live tensors, the dead entries are swept.
#[test]
fn the_registry_sweeps_its_dead_tensors() {
    crate::test::helpers::test_setup();
    let live = crate::Tensor::zeros(&[3], DType::Float32);
    for _ in 0..10_000 {
        drop(crate::Tensor::zeros(&[1], DType::Float32));
    }
    let map = tensors();
    SWEEP_AT.store(0, Ordering::Relaxed);
    (&live + &live).unwrap().realize().unwrap();

    let guard = map.guard();
    let (len, alive) = (map.len(), map.iter(&guard).filter(|(_, weak)| weak.strong_count() != 0).count());
    assert!(len < 10_000, "ten thousand dead tensors survived the sweep: {len} entries, {alive} alive");
    assert!(alive > 0, "the live tensors stay");
}

#[test]
fn realize_broadcast_never_mutates_inside_semantic_function_body() {
    use crate::Tensor;
    use svod_ir::{Op, ops};

    let q = Tensor::from_slice([0.1f32; 16]).try_reshape([1, 1, 4, 4]).unwrap();
    let k = Tensor::from_slice([0.2f32; 16]).try_reshape([1, 1, 4, 4]).unwrap();
    let v = Tensor::from_slice([0.3f32; 16]).try_reshape([1, 1, 4, 4]).unwrap();
    let sdpa = q.scaled_dot_product_attention().key(&k).value(&v).is_causal(true).call().unwrap();

    // Realize an unrelated `arange(0, 4)` that shares hash-consed subexpressions
    // with the causal mask inside `sdpa`'s `Op::Function.body`.
    let unrelated = Tensor::arange(0, Some(4), None).unwrap();
    unrelated.realize().unwrap();

    let uop = sdpa.uop();
    let Op::GetTuple(ops::GetTuple { src, .. }) = uop.op() else {
        panic!("expected GetTuple for sdpa, got {:?}", uop.op());
    };
    let Op::Function(ops::Function { body, .. }) = src.op() else {
        panic!("expected Function for sdpa, got {:?}", src.op());
    };
    let has_buffer = body.toposort().iter().any(|n| matches!(n.op(), Op::Buffer(..)));
    assert!(!has_buffer, "realize broadcast must not inject Op::Buffer into Op::Function.body");
}
