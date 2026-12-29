use crate::testing::{MockHandleAllocator, MockHandleStorage};
use crate::{Buffer, BufferSpec, CpuAllocator, Error};
use smallvec::smallvec;
use std::sync::Arc;
use svod_dtype::DType;

#[test]
fn test_lazy_allocation() {
    let allocator = Arc::new(CpuAllocator);
    let buffer = Buffer::new(allocator, DType::Float32, vec![10], BufferSpec::default());

    assert!(!buffer.is_allocated());
    buffer.ensure_allocated().unwrap();
    assert!(buffer.is_allocated());
}

#[test]
fn test_buffer_alias() {
    let allocator = Arc::new(CpuAllocator);
    let buffer = Buffer::allocate(allocator, DType::Float32, vec![10], BufferSpec::default()).unwrap();

    let view = buffer.view(4, 16).unwrap();
    assert_eq!(view.offset(), 4);
    assert_eq!(view.size(), 16);
}

#[test]
fn test_view_has_distinct_handle_id() {
    // Each Buffer value (including views) carries its own handle id.
    // Disjoint views of one allocation must compare as different handles
    // so the parallel-hazard model can treat them as independent.
    let allocator = Arc::new(CpuAllocator);
    let buffer = Buffer::allocate(allocator, DType::Float32, vec![16], BufferSpec::default()).unwrap();
    let view_a = buffer.view(0, 16).unwrap();
    let view_b = buffer.view(16, 16).unwrap();

    assert_ne!(buffer.id(), view_a.id(), "view must have a fresh handle id distinct from its base");
    assert_ne!(view_a.id(), view_b.id(), "two distinct views must have distinct handle ids");
}

#[test]
fn test_view_shares_storage_id() {
    // Storage identity must be shared between a base and its views; this is
    // what alias detection in the memory planner relies on.
    let allocator = Arc::new(CpuAllocator);
    let buffer = Buffer::allocate(allocator, DType::Float32, vec![16], BufferSpec::default()).unwrap();
    let view = buffer.view(8, 16).unwrap();

    assert_eq!(buffer.storage_id(), view.storage_id(), "view must share its base's storage id");
}

#[test]
fn test_independent_buffers_have_distinct_storage_ids() {
    let allocator = Arc::new(CpuAllocator);
    let a = Buffer::allocate(allocator.clone(), DType::Float32, vec![8], BufferSpec::default()).unwrap();
    let b = Buffer::allocate(allocator, DType::Float32, vec![8], BufferSpec::default()).unwrap();

    assert_ne!(a.storage_id(), b.storage_id(), "independent allocations must have distinct storage ids");
    assert_ne!(a.id(), b.id());
}

#[test]
fn test_invalid_view() {
    let allocator = Arc::new(CpuAllocator);
    let buffer = Buffer::allocate(allocator, DType::Float32, vec![10], BufferSpec::default()).unwrap();

    // Try to create a view that exceeds buffer size
    let result = buffer.view(36, 16);
    assert!(result.is_err());
}

fn byte_buffer(allocator: Arc<CpuAllocator>, len: usize) -> Buffer {
    Buffer::allocate(allocator, DType::UInt8, vec![len], BufferSpec::default()).unwrap()
}

#[test]
fn test_copyin_at_writes_region_and_checks_bounds() {
    let mut buffer = byte_buffer(Arc::new(CpuAllocator), 8);
    buffer.copyin(&[0; 8]).unwrap();

    buffer.copyin_at(3, &[1, 2, 3]).unwrap();
    let mut actual = [0; 8];
    buffer.copyout(&mut actual).unwrap();
    assert_eq!(actual, [0, 0, 0, 1, 2, 3, 0, 0]);

    assert!(buffer.copyin_at(7, &[1, 2]).is_err());
    assert!(buffer.copyin_at(usize::MAX, &[1]).is_err());
}

#[test]
fn test_copy_region_from_copies_partial_regions_and_checks_both_bounds() {
    let allocator = Arc::new(CpuAllocator);
    let mut src = byte_buffer(allocator.clone(), 8);
    let mut dst = byte_buffer(allocator, 8);
    src.copyin(&[0, 1, 2, 3, 4, 5, 6, 7]).unwrap();
    dst.copyin(&[9; 8]).unwrap();

    dst.copy_region_from(2, &src, 3, 3).unwrap();
    let mut actual = [0; 8];
    dst.copyout(&mut actual).unwrap();
    assert_eq!(actual, [9, 9, 3, 4, 5, 9, 9, 9]);

    assert!(dst.copy_region_from(6, &src, 0, 3).is_err());
    assert!(dst.copy_region_from(0, &src, 7, 2).is_err());
    assert!(dst.copy_region_from(usize::MAX, &src, 0, 1).is_err());
}

#[test]
fn test_copy_within_allows_non_overlapping_regions_and_rejects_overlap() {
    let mut buffer = byte_buffer(Arc::new(CpuAllocator), 8);
    buffer.copyin(&[0, 1, 2, 3, 4, 5, 6, 7]).unwrap();

    buffer.copy_within(4, 0, 4).unwrap();
    let mut actual = [0; 8];
    buffer.copyout(&mut actual).unwrap();
    assert_eq!(actual, [0, 1, 2, 3, 0, 1, 2, 3]);

    assert!(buffer.copy_within(2, 0, 4).is_err());
    assert!(buffer.copy_within(7, 0, 2).is_err());
    assert!(buffer.copy_within(0, usize::MAX, 1).is_err());
}

#[test]
fn test_fork_views_preserves_geometry_and_contents() {
    let allocator = Arc::new(CpuAllocator);
    let base = Buffer::allocate(allocator, DType::Float32, vec![8], BufferSpec::default()).unwrap();
    let mut head = base.view(0, 16).unwrap();
    let mut tail = base.view(16, 16).unwrap();
    head.copyin(&[1u8; 16]).unwrap();
    tail.copyin(&[2u8; 16]).unwrap();

    // Snapshot fork: ONE fresh storage, every view re-minted at its offset
    // with the original bytes.
    let forked = Buffer::fork_views(&[&head, &tail], true).unwrap();
    assert_eq!(forked.len(), 2);
    assert_eq!(forked[0].storage_id(), forked[1].storage_id(), "views must land on one storage");
    assert_ne!(forked[0].storage_id(), base.storage_id());
    assert_eq!((forked[0].offset(), forked[1].offset()), (0, 16));
    let mut bytes = [0u8; 16];
    forked[1].copyout(&mut bytes).unwrap();
    assert_eq!(bytes, [2u8; 16]);

    // A bare fork shares nothing: writes to it never reach the original.
    let mut bare = Buffer::fork_views(&[&head], false).unwrap();
    bare[0].copyin(&[7u8; 16]).unwrap();
    head.copyout(&mut bytes).unwrap();
    assert_eq!(bytes, [1u8; 16]);
}

#[test]
fn test_fork_views_rejects_mixed_storages() {
    let allocator = Arc::new(CpuAllocator);
    let left = Buffer::allocate(allocator.clone(), DType::Float32, vec![4], BufferSpec::default()).unwrap();
    let right = Buffer::allocate(allocator, DType::Float32, vec![4], BufferSpec::default()).unwrap();
    assert!(Buffer::fork_views(&[&left, &right], false).is_err());
}

#[test]
fn test_mark_immutable_blocks_host_writes_but_not_forks() {
    let allocator = Arc::new(CpuAllocator);
    let mut buffer = Buffer::allocate(allocator, DType::Float32, vec![4], BufferSpec::default()).unwrap();
    buffer.copyin(&[7u8; 16]).unwrap();
    buffer.mark_immutable();

    assert!(buffer.copyin(&[0u8; 16]).is_err());
    assert!(buffer.copy_within(0, 8, 8).is_err());
    let mut out = [0u8; 16];
    buffer.copyout(&mut out).unwrap();
    assert_eq!(out, [7u8; 16], "reads must stay legal after sealing");

    // Forking mints fresh, MUTABLE storage — the way to get a private copy.
    let mut fork = Buffer::fork_views(&[&buffer], true).unwrap().remove(0);
    assert!(!fork.is_immutable());
    fork.copyin(&[1u8; 16]).unwrap();
}

#[test]
fn test_view_as_validates_bounds_and_shape_and_preserves_dtype() {
    let allocator = Arc::new(CpuAllocator);
    let arena = Buffer::allocate(allocator, DType::UInt8, vec![64], BufferSpec::default()).unwrap();

    let view = arena.view_as(16, 24, DType::Float32, smallvec![2, 3]).unwrap();
    assert_eq!(view.offset(), 16);
    assert_eq!(view.size(), 24);
    assert_eq!(view.dtype(), DType::Float32);
    assert_eq!(view.shape(), &[2, 3]);
    assert_eq!(view.storage_id(), arena.storage_id());
    assert_ne!(view.id(), arena.id());

    // Shape * dtype.bytes() != size fails with SizeMismatch.
    assert!(matches!(
        arena.view_as(0, 24, DType::Float32, smallvec![2, 4]),
        Err(Error::SizeMismatch { expected: 24, actual: 32 })
    ));
    // Out-of-bounds fails with InvalidView.
    assert!(matches!(arena.view_as(48, 24, DType::Float32, smallvec![2, 3]), Err(Error::InvalidView { .. })));
    // Handle-only storage rejects view_as.
    let handle = Buffer::allocate(
        Arc::new(MockHandleAllocator::new(svod_dtype::DeviceSpec::indexed("SURFACE", 0))),
        DType::UInt8,
        vec![64],
        BufferSpec::default(),
    )
    .unwrap();
    assert!(matches!(handle.view_as(0, 16, DType::Float32, smallvec![4]), Err(Error::Unsupported { op: "view" })));
}

#[test]
fn test_as_slice_and_as_array_reject_misaligned_and_allow_zero_length() {
    let allocator = Arc::new(CpuAllocator);
    let base = Buffer::allocate(allocator.clone(), DType::Int32, vec![4], BufferSpec::default()).unwrap();
    let misaligned = base.view(1, 4).unwrap();
    assert!(matches!(misaligned.as_slice::<i32>(), Err(Error::MisalignedHostWrite { offset: 1, align: 4 })));
    assert!(matches!(misaligned.as_array::<i32>(), Err(Error::MisalignedHostWrite { offset: 1, align: 4 })));

    let mut empty = Buffer::allocate(allocator, DType::Float32, vec![0], BufferSpec::default()).unwrap();
    assert!(empty.as_host_bytes().unwrap().is_empty());
    assert!(empty.as_slice::<f32>().unwrap().is_empty());
    assert_eq!(empty.as_array::<f32>().unwrap().shape(), &[0]);
    assert!(empty.host_write::<f32>().unwrap().is_empty());
}

#[test]
fn handle_only_storage_contract_views_replication_and_foreign_copy() {
    use std::sync::atomic::Ordering;

    let alloc =
        Arc::new(MockHandleAllocator::new(svod_dtype::DeviceSpec::indexed("SURFACE", 0)).with_foreign_copy(true));
    let mut buf = Buffer::new(alloc.clone(), DType::Float32, vec![2, 3], BufferSpec::default());

    // Views are rejected both before and after allocation.
    assert!(!buf.supports_views());
    assert!(matches!(buf.view(0, 12), Err(crate::Error::Unsupported { op: "view" })));

    // Allocation receives the tensor's shape and dtype hints.
    buf.ensure_allocated().unwrap();
    assert_eq!(*alloc.recorded_allocs.lock(), vec![(vec![2, 3], DType::Float32)]);
    assert!(matches!(buf.view(0, 12), Err(crate::Error::Unsupported { op: "view" })));

    // Handle-only storage has no device address and no host mapping.
    assert!(matches!(buf.device_address(), Err(crate::Error::Unsupported { op: "device_address" })));
    assert!(matches!(buf.as_host_bytes(), Err(crate::Error::NotCpuAccessible)));
    assert!(matches!(buf.as_slice::<f32>(), Err(crate::Error::NotCpuAccessible)));
    assert!(matches!(buf.as_array::<f32>(), Err(crate::Error::NotCpuAccessible)));
    assert!(matches!(buf.host_write::<f32>(), Err(crate::Error::NotCpuAccessible)));

    // Copy-in / copy-out work without host mapping.
    let payload: Vec<u8> = (0..24u8).collect();
    buf.copyin(&payload).unwrap();
    let mut out = vec![0u8; 24];
    buf.copyout(&mut out).unwrap();
    assert_eq!(out, payload);

    // Whole-buffer fork_views routes through `replicate_storage` (preserving
    // backend layout metadata) without requiring `supports_views() == true`.
    let src_tag = buf.with_storage(|s| s.as_any().downcast_ref::<MockHandleStorage>().unwrap().layout_tag).unwrap();
    let cloned = Buffer::fork_views(&[&buf], true).unwrap().remove(0);
    let cloned_tag =
        cloned.with_storage(|s| s.as_any().downcast_ref::<MockHandleStorage>().unwrap().layout_tag).unwrap();
    assert_eq!(cloned_tag, src_tag, "replicate_storage preserves backend layout metadata");
    let mut cloned_out = vec![0u8; 24];
    cloned.copyout(&mut cloned_out).unwrap();
    assert_eq!(cloned_out, payload);

    let bare = Buffer::fork_views(&[&buf], false).unwrap().remove(0);
    let mut bare_out = vec![0xFFu8; 24];
    bare.copyout(&mut bare_out).unwrap();
    assert_eq!(bare_out, vec![0u8; 24]);
    assert_eq!(alloc.replicate_calls.load(Ordering::SeqCst), 2);

    // Cross-allocator copy uses `try_copy_from_foreign` fast path when supported.
    let mut cpu_src =
        Buffer::allocate(Arc::new(CpuAllocator), DType::Float32, vec![2, 3], BufferSpec::default()).unwrap();
    let expected: Vec<u8> = (100..124u8).collect();
    cpu_src.copyin(&expected).unwrap();
    let copyin_before = alloc.copyin_calls.load(Ordering::SeqCst);
    buf.copy_from(&cpu_src).unwrap();
    assert_eq!(alloc.foreign_fast_copies.load(Ordering::SeqCst), 1);
    assert_eq!(alloc.copyin_calls.load(Ordering::SeqCst), copyin_before, "fast path skips staging copyin");
    buf.copyout(&mut out).unwrap();
    assert_eq!(out, expected);

    // When `try_copy_from_foreign` returns Ok(false), `copy_from` falls back to
    // host staging (`_copyout` -> `_copyin`).
    alloc.allow_foreign_copy.store(false, Ordering::SeqCst);
    let fallback_bytes: Vec<u8> = (200..224u8).collect();
    cpu_src.copyin(&fallback_bytes).unwrap();
    buf.copy_from(&cpu_src).unwrap();
    assert_eq!(alloc.foreign_fast_copies.load(Ordering::SeqCst), 1);
    assert_eq!(alloc.copyin_calls.load(Ordering::SeqCst), copyin_before + 1, "fallback uses staging copyin");
    buf.copyout(&mut out).unwrap();
    assert_eq!(out, fallback_bytes);

    // Dropping buffers triggers `Storage::drop` teardown cleanly.
    drop(bare);
    drop(cloned);
    drop(buf);
    assert_eq!(alloc.drops.load(Ordering::SeqCst), 3);
}

#[test]
fn as_slice_and_as_array_reject_non_binary_bool_bytes() {
    let allocator = Arc::new(CpuAllocator);
    let mut buf = Buffer::allocate(allocator, DType::Bool, vec![4], BufferSpec::default()).unwrap();

    buf.copyin(&[0, 1, 1, 0]).unwrap();
    assert_eq!(buf.as_slice::<bool>().unwrap(), &[false, true, true, false]);
    assert_eq!(buf.as_array::<bool>().unwrap().as_slice().unwrap(), &[false, true, true, false]);

    buf.copyin(&[0, 1, 0xff, 0]).unwrap();
    assert!(matches!(buf.as_slice::<bool>(), Err(Error::InvalidBoolBuffer { offset: 2, value: 0xff })));
    assert!(matches!(buf.as_array::<bool>(), Err(Error::InvalidBoolBuffer { offset: 2, value: 0xff })));
}

#[test]
fn view_and_view_as_reject_zero_sized_dtype_and_overflow() {
    let allocator = Arc::new(CpuAllocator);
    let void_buf = Buffer::allocate(allocator.clone(), DType::Void, vec![4], BufferSpec::default()).unwrap();
    assert!(matches!(void_buf.view(0, 0), Err(Error::Unsupported { op: "view with zero-sized dtype" })));

    let arena = Buffer::allocate(allocator, DType::UInt8, vec![64], BufferSpec::default()).unwrap();
    assert!(matches!(
        arena.view_as(0, 0, DType::Void, smallvec![4]),
        Err(Error::Unsupported { op: "view_as with zero-sized dtype" })
    ));
    assert!(matches!(
        arena.view_as(0, 16, DType::Float32, smallvec![usize::MAX, 2]),
        Err(Error::SizeMismatch { expected: 16, actual: usize::MAX })
    ));
}

#[test]
fn copy_from_zero_size_buffers_short_circuits() {
    let src_alloc = Arc::new(MockHandleAllocator::new(svod_dtype::DeviceSpec::indexed("SRC", 0)));
    let dst_alloc = Arc::new(MockHandleAllocator::new(svod_dtype::DeviceSpec::indexed("DST", 0)));
    let src = Buffer::allocate(src_alloc.clone(), DType::Float32, vec![0], BufferSpec::default()).unwrap();
    let mut dst = Buffer::allocate(dst_alloc.clone(), DType::Float32, vec![0], BufferSpec::default()).unwrap();
    dst.copy_from(&src).unwrap();
    assert_eq!(src_alloc.copyout_calls.load(std::sync::atomic::Ordering::SeqCst), 0);
    assert_eq!(dst_alloc.copyin_calls.load(std::sync::atomic::Ordering::SeqCst), 0);
}

#[test]
fn buffer_pool_keys_non_viewable_handles_by_exact_size_shape_and_dtype() {
    use crate::allocator::{AllocSpec, Allocator, BufferPool};

    let inner = Arc::new(MockHandleAllocator::new(svod_dtype::DeviceSpec::indexed("HANDLE_NPU", 0)));
    let pool = BufferPool::with_budget(inner.clone(), 1024 * 1024);
    let spec = BufferSpec::default();

    let shape_2x4 = [2usize, 4];
    let shape_8 = [8usize];
    let shape_16 = [16usize];
    let req_2x4_f32 = AllocSpec::new(32, spec, &shape_2x4, &DType::Float32);
    let req_8_f32 = AllocSpec::new(32, spec, &shape_8, &DType::Float32);
    let req_16_f16 = AllocSpec::new(32, spec, &shape_16, &DType::Float16);
    let req_smaller = AllocSpec::new(16, spec, &[4], &DType::Float32);

    // Allocate and free a [2, 4] f32 handle (32 bytes).
    let s1 = pool.alloc(&req_2x4_f32, false).unwrap();
    let tag1 = s1.as_any().downcast_ref::<MockHandleStorage>().unwrap().layout_tag;
    pool.free(s1, 32, &spec);
    assert_eq!(pool.stats().pool_entries, 1);

    // Same byte size (32B) with different shape ([8] f32) must NOT recycle.
    let s_diff_shape = pool.alloc(&req_8_f32, false).unwrap();
    assert_ne!(s_diff_shape.as_any().downcast_ref::<MockHandleStorage>().unwrap().layout_tag, tag1);
    assert_eq!(pool.stats().pool_entries, 1);

    // Same byte size (32B) with different dtype ([16] f16) must NOT recycle.
    let s_diff_dtype = pool.alloc(&req_16_f16, false).unwrap();
    assert_ne!(s_diff_dtype.as_any().downcast_ref::<MockHandleStorage>().unwrap().layout_tag, tag1);
    assert_eq!(pool.stats().pool_entries, 1);

    // Smaller byte size (16B <= 32B <= 2*16B) must NOT recycle.
    let s_smaller = pool.alloc(&req_smaller, false).unwrap();
    assert_eq!(s_smaller.size(), 16);
    assert_eq!(pool.stats().pool_entries, 1);

    // Exact (spec, size, shape, dtype) match DOES recycle the original handle.
    let allocs_before = inner.recorded_allocs.lock().len();
    let s_reused = pool.alloc(&req_2x4_f32, false).unwrap();
    assert_eq!(s_reused.as_any().downcast_ref::<MockHandleStorage>().unwrap().layout_tag, tag1);
    assert_eq!(inner.recorded_allocs.lock().len(), allocs_before);
    assert_eq!(pool.stats().pool_entries, 0);

    pool.free(s_reused, 32, &spec);
    pool.free(s_diff_shape, 32, &spec);
    pool.free(s_diff_dtype, 32, &spec);
    pool.free(s_smaller, 16, &spec);
}

#[test]
fn from_storage_wraps_external_memory_zero_copy_and_validates_size() {
    use crate::allocator::{Allocator, BufferPool, CpuStorage};
    use std::sync::atomic::{AtomicUsize, Ordering};

    // Wrap pre-populated CpuStorage through a BufferPool-wrapped CpuAllocator
    // so we also verify Drop does not corrupt pool accounting or recycle it.
    let pool: Arc<dyn Allocator> = Arc::new(BufferPool::with_budget(Arc::new(CpuAllocator), 1024 * 1024));
    let storage = CpuStorage::new_zeroed(16, true);
    let expected: [f32; 4] = [1.5, -2.25, 3.75, 42.0];
    unsafe {
        let bytes = std::slice::from_raw_parts(expected.as_ptr().cast::<u8>(), 16);
        storage.as_mut_slice().copy_from_slice(bytes);
    }

    let buf =
        Buffer::from_storage(Arc::clone(&pool), Box::new(storage), DType::Float32, vec![4], BufferSpec::default())
            .expect("from_storage with exact size");
    assert!(buf.is_allocated());
    assert_eq!(buf.size(), 16);
    assert_eq!(buf.as_slice::<f32>().unwrap(), &expected);
    assert_eq!(pool.stats().allocated_bytes, 0, "external storage does not charge pool allocated_bytes");

    drop(buf);
    assert_eq!(pool.stats().pooled_bytes, 0, "external storage must drop directly, never entering BufferPool");
    assert_eq!(pool.stats().pool_entries, 0);

    // Reject undersized external storage.
    let small = Box::new(CpuStorage::new_zeroed(8, true));
    let err = Buffer::from_storage(Arc::clone(&pool), small, DType::Float32, vec![4], BufferSpec::default())
        .expect_err("undersized storage must fail");
    assert!(matches!(err, crate::Error::SizeMismatch { expected: 16, actual: 8 }));

    // External MockHandleStorage drops cleanly via its own Drop impl, and
    // over-provisioned external storage forks cleanly via `Buffer::fork_views`
    // without falsely failing with `Unsupported { op: "view" }`.
    let drops = Arc::new(AtomicUsize::new(0));
    let ext_handle = Box::new(crate::testing::MockHandleStorage::new(
        vec![7u8; 32],
        vec![8],
        DType::Float32,
        99,
        Arc::clone(&drops),
    ));
    let handle_alloc: Arc<dyn Allocator> =
        Arc::new(crate::testing::MockHandleAllocator::new(svod_dtype::DeviceSpec::indexed("HANDLE_NPU", 0)));
    let ext_buf = Buffer::from_storage(handle_alloc, ext_handle, DType::Float32, vec![4], BufferSpec::default())
        .expect("larger-than-needed external storage is valid");
    assert_eq!(ext_buf.size(), 16);
    assert_eq!(ext_buf.total_size(), 32);
    let mut out = vec![0u8; 16];
    ext_buf.copyout(&mut out).unwrap();
    assert_eq!(out, vec![7u8; 16]);
    let forked = Buffer::fork_views(&[&ext_buf], true).expect("fork_views on whole external buffer must succeed");
    assert_eq!(forked[0].size(), 16);
    let mut forked_out = vec![0u8; 16];
    forked[0].copyout(&mut forked_out).unwrap();
    assert_eq!(forked_out, vec![7u8; 16]);
    drop(ext_buf);
    assert_eq!(drops.load(Ordering::SeqCst), 1);
}

#[test]
fn copy_from_uses_try_copy_to_foreign_and_direct_host_mapped_copyout() {
    use crate::allocator::{AllocSpec, Allocator, Storage};
    use crate::testing::{HostHookCounts, TrackingHostAllocator};
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    #[derive(Debug)]
    struct PushForeignAllocator {
        inner: crate::testing::MockHandleAllocator,
        allow_push: AtomicBool,
        push_calls: AtomicUsize,
    }

    impl Allocator for PushForeignAllocator {
        fn _alloc(&self, req: &AllocSpec<'_>, zero: bool) -> crate::Result<Box<dyn Storage>> {
            self.inner._alloc(req, zero)
        }
        fn _copyin(&self, dest: &dyn Storage, dest_off: usize, src: &[u8]) -> crate::Result<()> {
            self.inner._copyin(dest, dest_off, src)
        }
        fn _copyout(&self, dest: &mut [u8], src: &dyn Storage, src_off: usize) -> crate::Result<()> {
            self.inner._copyout(dest, src, src_off)
        }
        fn supports_foreign_copy_to(&self, _dst_device: &svod_dtype::DeviceSpec) -> bool {
            self.allow_push.load(Ordering::SeqCst)
        }
        fn try_copy_to_foreign(
            &self,
            dst: &dyn Storage,
            dst_off: usize,
            src: &dyn Storage,
            src_off: usize,
            size: usize,
        ) -> crate::Result<bool> {
            if !self.allow_push.load(Ordering::SeqCst) {
                return Ok(false);
            }
            let Some(mapped) = dst.host_mapped() else { return Ok(false) };
            let ptr = mapped.host_write_ptr(dst_off)?;
            let src_surf = src.as_any().downcast_ref::<crate::testing::MockHandleStorage>().unwrap();
            let guard = src_surf.data().lock();
            unsafe {
                std::slice::from_raw_parts_mut(ptr, size).copy_from_slice(&guard[src_off..src_off + size]);
            }
            mapped.finish_host_write();
            self.push_calls.fetch_add(1, Ordering::SeqCst);
            Ok(true)
        }
        fn supports_views(&self) -> bool {
            false
        }
        fn name(&self) -> &str {
            "PUSH_NPU"
        }
        fn device_spec(&self) -> svod_dtype::DeviceSpec {
            svod_dtype::DeviceSpec::indexed("PUSH_NPU", 0)
        }
    }

    let src_alloc = Arc::new(PushForeignAllocator {
        inner: crate::testing::MockHandleAllocator::new(svod_dtype::DeviceSpec::indexed("PUSH_NPU", 0)),
        allow_push: AtomicBool::new(true),
        push_calls: AtomicUsize::new(0),
    });
    let counts = HostHookCounts::new();
    let dst_alloc = Arc::new(
        TrackingHostAllocator::new(Arc::clone(&counts)).with_spec(svod_dtype::DeviceSpec::indexed("TRACK_HOST", 0)),
    );

    let mut src = Buffer::allocate(src_alloc.clone(), DType::Float32, vec![4], BufferSpec::default()).unwrap();
    let payload_a: Vec<u8> = (10..26u8).collect();
    src.copyin(&payload_a).unwrap();

    let mut dst = Buffer::allocate(dst_alloc.clone(), DType::Float32, vec![4], BufferSpec::default()).unwrap();

    // 1. Source allocator's `try_copy_to_foreign` fast path fires when supported.
    dst.copy_from(&src).unwrap();
    assert_eq!(src_alloc.push_calls.load(Ordering::SeqCst), 1);
    assert_eq!(src_alloc.inner.copyout_calls.load(Ordering::SeqCst), 0, "push path skips _copyout");
    assert_eq!(dst_alloc.copyin_calls.load(Ordering::SeqCst), 0, "push path skips _copyin");
    assert_eq!(dst.as_host_bytes().unwrap(), payload_a.as_slice());

    // 2. When both foreign hooks decline, direct host-mapped copyout writes straight
    //    into `dst`'s mapped slice and calls `finish_host_write`, skipping staging `_copyin`.
    src_alloc.allow_push.store(false, Ordering::SeqCst);
    let payload_b: Vec<u8> = (50..66u8).collect();
    src.copyin(&payload_b).unwrap();
    let finish_before = counts.finishes.load(Ordering::SeqCst);
    dst.copy_from(&src).unwrap();
    assert_eq!(src_alloc.inner.copyout_calls.load(Ordering::SeqCst), 1);
    assert_eq!(dst_alloc.copyin_calls.load(Ordering::SeqCst), 0, "direct host_mapped copyout skips staging _copyin");
    assert_eq!(
        counts.finishes.load(Ordering::SeqCst),
        finish_before + 1,
        "direct host_mapped copyout must publish via finish_host_write"
    );
    assert_eq!(dst.as_host_bytes().unwrap(), payload_b.as_slice());
}
