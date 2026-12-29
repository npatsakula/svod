//! `MTLResourceStorageModeShared` allocations: one unified-memory buffer per
//! allocation, host-visible through `contents`.

use std::any::Any;
use std::mem::ManuallyDrop;
use std::ptr::NonNull;
use std::sync::Arc;

use svod_device::allocator::{AllocSpec, Allocator, HostMapped, Storage};
use svod_device::error::UnsupportedSnafu;
use svod_device::{Error, Result};
use svod_dtype::DeviceSpec;

use crate::device::MetalDevice;
use crate::objc::{AutoreleasePool, Id, MTL_RESOURCE_STORAGE_MODE_SHARED, NSUInteger, ObjcId};

/// Metal shared-memory storage backed by an `MTLBuffer`.
///
/// `contents` is the host mapping of the unified-memory allocation: what the
/// CPU memcpys through and, plus the view offset, what `device_address` hands
/// to `MetalProgram::execute` / `MetalGraph`, which resolve it back to
/// `(MTLBuffer, offset)` through the device's pointer registry.
pub struct MetalStorage {
    buffer: ManuallyDrop<ObjcId>,
    contents: NonNull<u8>,
    size: usize,
    device: Arc<MetalDevice>,
}

// SAFETY: Metal buffer contents access is synchronized by the scheduler and
// host fences (`device.synchronize()`).
unsafe impl Send for MetalStorage {}
unsafe impl Sync for MetalStorage {}

impl std::fmt::Debug for MetalStorage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MetalStorage")
            .field("contents", &self.contents)
            .field("size", &self.size)
            .finish_non_exhaustive()
    }
}

impl MetalStorage {
    pub fn contents(&self) -> NonNull<u8> {
        self.contents
    }

    pub fn device(&self) -> &Arc<MetalDevice> {
        &self.device
    }
}

impl Drop for MetalStorage {
    fn drop(&mut self) {
        if std::thread::panicking() {
            tracing::warn!(size = self.size, "MetalStorage drop during panic unwind; allocation quarantined");
            return;
        }
        // Committed kernels may still read this buffer; a failed drain cannot
        // propagate from Drop, so quarantine the allocation instead.
        if let Err(error) = self.device.synchronize() {
            tracing::warn!(?error, size = self.size, "MetalStorage::drop: drain failed; allocation quarantined");
            return;
        }
        self.device.unregister_buffer(self.contents.as_ptr() as usize);
        // SAFETY: synchronized above and dropped at most once.
        unsafe { ManuallyDrop::drop(&mut self.buffer) };
    }
}

impl HostMapped for MetalStorage {
    fn host_read_ptr(&self, offset: usize) -> Result<*const u8> {
        self.device.synchronize()?;
        // SAFETY: the caller bounds `offset` by the allocation.
        Ok(unsafe { self.contents.as_ptr().add(offset) })
    }

    fn host_write_ptr(&self, offset: usize) -> Result<*mut u8> {
        self.device.synchronize()?;
        // SAFETY: the caller bounds `offset` by the allocation.
        Ok(unsafe { self.contents.as_ptr().add(offset) })
    }
}

impl Storage for MetalStorage {
    fn size(&self) -> usize {
        self.size
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn device_address(&self, offset: usize) -> Result<u64> {
        // Host pointer into the shared MTLBuffer; `MetalProgram::execute`
        // resolves it back to (MTLBuffer, offset) through the device's
        // pointer registry. Not drained here: this is the dispatch path and
        // GPU-side ordering is the queue's job.
        Ok(unsafe { self.contents.as_ptr().add(offset) } as usize as u64)
    }

    fn host_mapped(&self) -> Option<&dyn HostMapped> {
        Some(self)
    }

    fn try_zero_in_place(&self) -> Result<bool> {
        // A recycled buffer may still be read by in-flight kernels; the host
        // memset is not ordered on the GPU timeline.
        self.device.synchronize()?;
        // SAFETY: freshly popped from pool, synchronized above.
        unsafe { std::ptr::write_bytes(self.contents.as_ptr(), 0, self.size) };
        Ok(true)
    }
}

#[derive(Clone)]
pub struct MetalAllocator {
    pub dev: Arc<MetalDevice>,
    pub device_id: usize,
}

impl MetalAllocator {
    pub fn new(device_id: usize) -> Result<Self> {
        Ok(Self { dev: MetalDevice::open(device_id)?, device_id })
    }

    /// Host pointer at `offset` into a Metal storage, after draining the device:
    /// shared-storage host access is not ordered against committed work.
    fn host_ptr(&self, storage: &dyn Storage, offset: usize) -> Result<*mut u8> {
        let Some(metal) = storage.as_any().downcast_ref::<MetalStorage>() else {
            unreachable!("MetalAllocator used with a non-Metal storage: {storage:?}");
        };
        self.dev.synchronize()?;
        // SAFETY: the caller bounds `offset` by the allocation.
        Ok(unsafe { metal.contents.as_ptr().add(offset) })
    }
}

impl std::fmt::Debug for MetalAllocator {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MetalAllocator").field("device_id", &self.device_id).field("device", &self.dev).finish()
    }
}

impl Allocator for MetalAllocator {
    /// `BufferSpec` flags are ignored: on Apple silicon every buffer is
    /// unified memory, so shared storage is both device-local and host-visible.
    fn _alloc(&self, req: &AllocSpec<'_>, zero: bool) -> Result<Box<dyn Storage>> {
        let size = req.size;
        let objc = self.dev.objc();
        let _pool = AutoreleasePool::push(objc);
        let alloc_len = size.max(1);
        // SAFETY: `newBufferWithLength:options:` takes two NSUIntegers; +1 or nil.
        let buffer = unsafe {
            ObjcId::adopt(objc.send2::<NSUInteger, NSUInteger, Id>(
                self.dev.mtl(),
                objc.sels.new_buffer_with_length_options,
                alloc_len as NSUInteger,
                MTL_RESOURCE_STORAGE_MODE_SHARED,
            ))
        }
        .ok_or_else(|| Error::OutOfMemory { size, reason: "Metal newBufferWithLength returned nil".into() })?;
        // SAFETY: `contents` returns the host mapping of a shared buffer.
        let contents = NonNull::new(unsafe { objc.send0::<*mut u8>(buffer.as_raw(), objc.sels.contents) })
            .ok_or_else(|| Error::Runtime { message: "MTLBuffer has no host mapping".into() })?;
        if zero {
            // SAFETY: fresh allocation of `alloc_len` bytes, no GPU work references it yet.
            unsafe { std::ptr::write_bytes(contents.as_ptr(), 0, alloc_len) };
        }
        self.dev.register_buffer(contents.as_ptr() as usize, alloc_len, buffer.clone());
        Ok(Box::new(MetalStorage { buffer: ManuallyDrop::new(buffer), contents, size, device: self.dev.clone() }))
    }

    fn _copyin(&self, dest: &dyn Storage, dest_off: usize, src: &[u8]) -> Result<()> {
        let dst = self.host_ptr(dest, dest_off)?;
        // SAFETY: the caller bounds `dest_off + src.len()`; host access is
        // exclusive after the drain.
        unsafe { std::ptr::copy_nonoverlapping(src.as_ptr(), dst, src.len()) };
        Ok(())
    }

    fn _copyout(&self, dest: &mut [u8], src: &dyn Storage, src_off: usize) -> Result<()> {
        let source = self.host_ptr(src, src_off)?;
        // SAFETY: as `_copyin`.
        unsafe { std::ptr::copy_nonoverlapping(source, dest.as_mut_ptr(), dest.len()) };
        Ok(())
    }

    fn _transfer(
        &self,
        dest: &dyn Storage,
        dest_off: usize,
        src: &dyn Storage,
        src_off: usize,
        sz: usize,
    ) -> Result<()> {
        if dest.as_any().downcast_ref::<MetalStorage>().is_none()
            || src.as_any().downcast_ref::<MetalStorage>().is_none()
        {
            return UnsupportedSnafu { op: "transfer" }.fail();
        }
        let dst = self.host_ptr(dest, dest_off)?;
        let source = self.host_ptr(src, src_off)?;
        // SAFETY: bounded by the caller; `copy` tolerates the overlapping
        // views memory planning can produce.
        unsafe { std::ptr::copy(source, dst, sz) };
        Ok(())
    }

    /// Without this override `Buffer::synchronize()` would be a silent no-op.
    fn synchronize(&self) -> Result<()> {
        self.dev.synchronize()
    }

    fn name(&self) -> &str {
        "METAL"
    }

    fn device_spec(&self) -> DeviceSpec {
        DeviceSpec::metal(self.device_id)
    }
}
