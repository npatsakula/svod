//! Shared mock allocators and storages for unit and integration tests across
//! `svod-device`, `svod-runtime`, and `svod-tensor`.

use std::any::Any;
use std::cell::UnsafeCell;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};

use parking_lot::Mutex;
use svod_dtype::{DType, DeviceSpec};

use crate::allocator::{AllocSpec, Allocator, HostMapped, Storage};
use crate::error::{Result, UnsupportedSnafu};

/// Configurable handle-only (IOSurface-like) mock [`Storage`]: non-linearly
/// addressable (`device_address` unsupported), copy-only (`host_mapped == None`),
/// carrying shape/dtype layout hints and counting `Drop` teardowns.
#[derive(Debug)]
pub struct MockHandleStorage {
    data: Mutex<Vec<u8>>,
    pub shape: Vec<usize>,
    pub dtype: DType,
    pub layout_tag: u64,
    supports_views: bool,
    drops: Arc<AtomicUsize>,
}

impl MockHandleStorage {
    pub fn new(data: Vec<u8>, shape: Vec<usize>, dtype: DType, layout_tag: u64, drops: Arc<AtomicUsize>) -> Self {
        Self { data: Mutex::new(data), shape, dtype, layout_tag, supports_views: false, drops }
    }

    pub fn data(&self) -> &Mutex<Vec<u8>> {
        &self.data
    }
}

impl Drop for MockHandleStorage {
    fn drop(&mut self) {
        self.drops.fetch_add(1, Ordering::SeqCst);
    }
}

impl Storage for MockHandleStorage {
    fn size(&self) -> usize {
        self.data.lock().len()
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn supports_views(&self) -> bool {
        self.supports_views
    }
}

/// Configurable handle-only [`Allocator`] for testing non-linear devices,
/// view restrictions, storage replication, and foreign-copy fast paths.
#[derive(Debug)]
pub struct MockHandleAllocator {
    spec: DeviceSpec,
    name: String,
    supports_views: bool,
    pub allow_foreign_copy: AtomicBool,
    pub foreign_fast_copies: AtomicUsize,
    pub copyin_calls: AtomicUsize,
    pub copyout_calls: AtomicUsize,
    pub replicate_calls: AtomicUsize,
    pub drops: Arc<AtomicUsize>,
    next_tag: AtomicU64,
    pub recorded_allocs: Mutex<Vec<(Vec<usize>, DType)>>,
}

impl MockHandleAllocator {
    pub fn new(spec: DeviceSpec) -> Self {
        Self {
            name: spec.base_type().to_string(),
            spec,
            supports_views: false,
            allow_foreign_copy: AtomicBool::new(false),
            foreign_fast_copies: AtomicUsize::new(0),
            copyin_calls: AtomicUsize::new(0),
            copyout_calls: AtomicUsize::new(0),
            replicate_calls: AtomicUsize::new(0),
            drops: Arc::new(AtomicUsize::new(0)),
            next_tag: AtomicU64::new(100),
            recorded_allocs: Mutex::new(Vec::new()),
        }
    }

    pub fn with_name(mut self, name: impl Into<String>) -> Self {
        self.name = name.into();
        self
    }

    pub fn with_supports_views(mut self, supports_views: bool) -> Self {
        self.supports_views = supports_views;
        self
    }

    pub fn with_foreign_copy(self, allow: bool) -> Self {
        self.allow_foreign_copy.store(allow, Ordering::SeqCst);
        self
    }
}

impl Allocator for MockHandleAllocator {
    fn _alloc(&self, req: &AllocSpec<'_>, zero: bool) -> Result<Box<dyn Storage>> {
        self.recorded_allocs.lock().push((req.shape.to_vec(), req.dtype.clone()));
        let fill = if zero { 0u8 } else { 0xCD };
        Ok(Box::new(MockHandleStorage {
            data: Mutex::new(vec![fill; req.size]),
            shape: req.shape.to_vec(),
            dtype: req.dtype.clone(),
            layout_tag: self.next_tag.fetch_add(1, Ordering::SeqCst),
            supports_views: self.supports_views,
            drops: Arc::clone(&self.drops),
        }))
    }

    fn _copyin(&self, dest: &dyn Storage, dest_off: usize, src: &[u8]) -> Result<()> {
        self.copyin_calls.fetch_add(1, Ordering::SeqCst);
        let Some(surface) = dest.as_any().downcast_ref::<MockHandleStorage>() else {
            return UnsupportedSnafu { op: "copyin" }.fail();
        };
        surface.data.lock()[dest_off..dest_off + src.len()].copy_from_slice(src);
        Ok(())
    }

    fn _copyout(&self, dest: &mut [u8], src: &dyn Storage, src_off: usize) -> Result<()> {
        self.copyout_calls.fetch_add(1, Ordering::SeqCst);
        let Some(surface) = src.as_any().downcast_ref::<MockHandleStorage>() else {
            return UnsupportedSnafu { op: "copyout" }.fail();
        };
        dest.copy_from_slice(&surface.data.lock()[src_off..src_off + dest.len()]);
        Ok(())
    }

    fn replicate_storage(
        &self,
        src: &dyn Storage,
        req: &AllocSpec<'_>,
        copy_contents: bool,
    ) -> Result<Box<dyn Storage>> {
        self.replicate_calls.fetch_add(1, Ordering::SeqCst);
        let Some(src_surface) = src.as_any().downcast_ref::<MockHandleStorage>() else {
            return UnsupportedSnafu { op: "replicate_storage" }.fail();
        };
        let bytes = if copy_contents {
            let guard = src_surface.data.lock();
            guard[..req.size.min(guard.len())].to_vec()
        } else {
            vec![0u8; req.size]
        };
        Ok(Box::new(MockHandleStorage {
            data: Mutex::new(bytes),
            shape: src_surface.shape.clone(),
            dtype: src_surface.dtype.clone(),
            layout_tag: src_surface.layout_tag,
            supports_views: self.supports_views,
            drops: Arc::clone(&self.drops),
        }))
    }

    fn supports_foreign_copy_from(&self, src_device: &DeviceSpec) -> bool {
        self.allow_foreign_copy.load(Ordering::SeqCst) && src_device.is_cpu()
    }

    fn try_copy_from_foreign(
        &self,
        dst: &dyn Storage,
        dst_off: usize,
        src: &dyn Storage,
        src_off: usize,
        size: usize,
    ) -> Result<bool> {
        if !self.allow_foreign_copy.load(Ordering::SeqCst) {
            return Ok(false);
        }
        let Some(mapped) = src.host_mapped() else { return Ok(false) };
        let Some(dst_surface) = dst.as_any().downcast_ref::<MockHandleStorage>() else { return Ok(false) };
        let ptr = mapped.host_read_ptr(src_off)?;
        // SAFETY: `size` is bounded by the caller (`Buffer::copy_from`).
        let bytes = unsafe { std::slice::from_raw_parts(ptr, size) };
        dst_surface.data.lock()[dst_off..dst_off + size].copy_from_slice(bytes);
        self.foreign_fast_copies.fetch_add(1, Ordering::SeqCst);
        Ok(true)
    }

    fn supports_views(&self) -> bool {
        self.supports_views
    }

    fn name(&self) -> &str {
        &self.name
    }

    fn device_spec(&self) -> DeviceSpec {
        self.spec
    }
}

/// Call counters and optional `finish_host_write` probe for [`TrackingHostAllocator`].
pub struct HostHookCounts {
    pub reads: AtomicUsize,
    pub writes: AtomicUsize,
    pub finishes: AtomicUsize,
    on_finish: Mutex<Option<Box<dyn Fn() + Send>>>,
}

impl std::fmt::Debug for HostHookCounts {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HostHookCounts")
            .field("reads", &self.reads.load(Ordering::Relaxed))
            .field("writes", &self.writes.load(Ordering::Relaxed))
            .field("finishes", &self.finishes.load(Ordering::Relaxed))
            .finish_non_exhaustive()
    }
}

impl HostHookCounts {
    pub fn new() -> Arc<Self> {
        Arc::new(Self {
            reads: AtomicUsize::new(0),
            writes: AtomicUsize::new(0),
            finishes: AtomicUsize::new(0),
            on_finish: Mutex::new(None),
        })
    }

    /// Install a callback invoked inside `HostMapped::finish_host_write`.
    pub fn set_on_finish(&self, f: impl Fn() + Send + 'static) {
        *self.on_finish.lock() = Some(Box::new(f));
    }
}

/// Host-mapped mock [`Storage`] recording every `HostMapped` hook invocation.
pub struct TrackingHostStorage {
    data: UnsafeCell<Vec<u8>>,
    counts: Arc<HostHookCounts>,
    size: usize,
}

// SAFETY: tests serialize host accesses through `Buffer`'s host-write guard.
unsafe impl Send for TrackingHostStorage {}
unsafe impl Sync for TrackingHostStorage {}

impl std::fmt::Debug for TrackingHostStorage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TrackingHostStorage").field("size", &self.size).finish_non_exhaustive()
    }
}

impl HostMapped for TrackingHostStorage {
    fn host_read_ptr(&self, offset: usize) -> Result<*const u8> {
        self.counts.reads.fetch_add(1, Ordering::SeqCst);
        Ok(unsafe { (*self.data.get()).as_ptr().add(offset) })
    }

    fn host_write_ptr(&self, offset: usize) -> Result<*mut u8> {
        self.counts.writes.fetch_add(1, Ordering::SeqCst);
        Ok(unsafe { (*self.data.get()).as_mut_ptr().add(offset) })
    }

    fn finish_host_write(&self) {
        self.counts.finishes.fetch_add(1, Ordering::SeqCst);
        if let Some(cb) = self.counts.on_finish.lock().as_ref() {
            cb();
        }
    }
}

impl Storage for TrackingHostStorage {
    fn size(&self) -> usize {
        self.size
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn host_mapped(&self) -> Option<&dyn HostMapped> {
        Some(self)
    }
}

/// [`Allocator`] backed by [`TrackingHostStorage`].
#[derive(Debug)]
pub struct TrackingHostAllocator {
    counts: Arc<HostHookCounts>,
    spec: DeviceSpec,
    pub copyin_calls: AtomicUsize,
}

impl TrackingHostAllocator {
    pub fn new(counts: Arc<HostHookCounts>) -> Self {
        Self { counts, spec: DeviceSpec::cpu(), copyin_calls: AtomicUsize::new(0) }
    }

    pub fn with_spec(mut self, spec: DeviceSpec) -> Self {
        self.spec = spec;
        self
    }
}

impl Allocator for TrackingHostAllocator {
    fn _alloc(&self, req: &AllocSpec<'_>, _zero: bool) -> Result<Box<dyn Storage>> {
        Ok(Box::new(TrackingHostStorage {
            data: UnsafeCell::new(vec![0u8; req.size]),
            counts: Arc::clone(&self.counts),
            size: req.size,
        }))
    }

    fn _copyin(&self, dest: &dyn Storage, dest_off: usize, src: &[u8]) -> Result<()> {
        self.copyin_calls.fetch_add(1, Ordering::SeqCst);
        let Some(host) = dest.as_any().downcast_ref::<TrackingHostStorage>() else {
            return UnsupportedSnafu { op: "copyin" }.fail();
        };
        // SAFETY: tests serialize host accesses on `TrackingHostStorage`.
        let buf = unsafe { &mut *host.data.get() };
        buf[dest_off..dest_off + src.len()].copy_from_slice(src);
        Ok(())
    }

    fn _copyout(&self, dest: &mut [u8], src: &dyn Storage, src_off: usize) -> Result<()> {
        let Some(host) = src.as_any().downcast_ref::<TrackingHostStorage>() else {
            return UnsupportedSnafu { op: "copyout" }.fail();
        };
        // SAFETY: tests serialize host accesses on `TrackingHostStorage`.
        let buf = unsafe { &*host.data.get() };
        dest.copy_from_slice(&buf[src_off..src_off + dest.len()]);
        Ok(())
    }

    fn name(&self) -> &str {
        "tracking-host"
    }

    fn device_spec(&self) -> DeviceSpec {
        self.spec
    }
}
