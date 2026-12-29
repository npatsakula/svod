//! Device-local allocations by default; host-visible buffers are managed
//! memory (device-resident, migrated on host touch) where host access to it
//! is coherent, else pinned host memory mapped into the device, which is
//! also what `host` buffers get. Host ↔ device copies wait the storage's
//! in-flight producers and readers on the host; up to the bounce size a
//! copy-in is one `cuMemcpyHtoDAsync` on the copy lane published as the
//! storage's producer (the driver returns once a pageable source is staged,
//! the DMA retires in stream order), a copy-out one synchronous
//! `cuMemcpyDtoH`; above it both stage through the device's pinned bounce
//! buffer on the copy stream. Device-to-device copies and memsets are
//! asynchronous on the copy lane, ordered after the producers by event and
//! published as the new producer.

use std::any::Any;
use std::ptr::NonNull;
use std::sync::Arc;

use svod_dtype::DeviceSpec;

use super::device::{CudaDevice, STAGING_BYTES};
use super::sys::{
    CU_MEM_ATTACH_GLOBAL, CU_MEMHOSTALLOC_DEVICEMAP, CU_MEMHOSTALLOC_PORTABLE, CU_POINTER_ATTRIBUTE_MEMORY_TYPE,
    CUdeviceptr, CUresult,
};
use svod_device::allocator::{AllocSpec, Allocator, BufferSpec, HostMapped, Storage};
use svod_device::error::UnsupportedSnafu;
use svod_device::sync::CompletionToken;
use svod_device::{Error, Result};

/// What backs a [`CudaStorage`] allocation, which decides its free call and its
/// host access path.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CudaMemory {
    /// `cuMemAlloc`: device memory, no host mapping.
    Device,
    /// `cuMemAllocManaged`: one address valid on both sides, resident where
    /// last touched.
    Managed,
    /// `cuMemHostAlloc(DEVICEMAP)`: pinned host memory read by kernels over
    /// the bus.
    Pinned,
}

/// CUDA allocation. `device_ptr` is what kernels receive in their kernarg slot;
/// `host_ptr` is `Some` for managed and pinned memory (`memory` says which),
/// the CPU side of the same allocation.
pub struct CudaStorage {
    device_ptr: u64,
    host_ptr: Option<NonNull<u8>>,
    size: usize,
    memory: CudaMemory,
    device: Arc<CudaDevice>,
}

// SAFETY: CUDA buffer contents access is synchronized by the scheduler and
// stream/storage fences.
unsafe impl Send for CudaStorage {}
unsafe impl Sync for CudaStorage {}

impl std::fmt::Debug for CudaStorage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CudaStorage")
            .field("device_ptr", &format_args!("{:#x}", self.device_ptr))
            .field("size", &self.size)
            .field("memory", &self.memory)
            .finish_non_exhaustive()
    }
}

impl CudaStorage {
    pub fn device_ptr(&self) -> u64 {
        self.device_ptr
    }

    pub fn host_ptr(&self) -> Option<NonNull<u8>> {
        self.host_ptr
    }

    pub fn memory(&self) -> CudaMemory {
        self.memory
    }

    pub fn device(&self) -> &Arc<CudaDevice> {
        &self.device
    }
}

impl Drop for CudaStorage {
    fn drop(&mut self) {
        if std::thread::panicking() {
            tracing::warn!(size = self.size, "CudaStorage drop during panic unwind; allocation quarantined");
            return;
        }
        // In-flight submissions may still reference the allocation; a failed
        // wait (or a poisoned context) cannot propagate from Drop, so the
        // allocation is quarantined instead.
        if let Err(error) = self.device.wait_storage(self.device_ptr) {
            tracing::warn!(?error, size = self.size, "CudaStorage::drop: wait failed; allocation quarantined");
            return;
        }
        self.device.unregister_storage(self.device_ptr);
        let api = self.device.api();
        // SAFETY: the allocation this storage owns, freed by the call that made it.
        let result = unsafe {
            match self.memory {
                CudaMemory::Device | CudaMemory::Managed => (api.mem_free)(self.device_ptr),
                CudaMemory::Pinned => {
                    (api.mem_free_host)(self.host_ptr.map_or(std::ptr::null_mut(), |p| p.as_ptr().cast()))
                }
            }
        };
        if let Err(error) = result.check("cuMemFree") {
            tracing::warn!(?error, size = self.size, "CudaStorage::drop failed");
        }
    }
}

impl HostMapped for CudaStorage {
    fn host_read_ptr(&self, offset: usize) -> Result<*const u8> {
        let host_ptr = self.host_ptr.ok_or(Error::NotCpuAccessible)?;
        self.device.wait_storage(self.device_ptr)?;
        // SAFETY: the view offset is bounded by the allocation (`Buffer::view`).
        Ok(unsafe { host_ptr.as_ptr().add(offset) })
    }

    fn host_write_ptr(&self, offset: usize) -> Result<*mut u8> {
        let host_ptr = self.host_ptr.ok_or(Error::NotCpuAccessible)?;
        self.device.wait_storage(self.device_ptr)?;
        // SAFETY: the view offset is bounded by the allocation (`Buffer::view`).
        Ok(unsafe { host_ptr.as_ptr().add(offset) })
    }
}

impl Storage for CudaStorage {
    fn size(&self) -> usize {
        self.size
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn device_address(&self, offset: usize) -> Result<u64> {
        Ok(self.device_ptr + offset as u64)
    }

    fn host_mapped(&self) -> Option<&dyn HostMapped> {
        self.host_ptr.is_some().then_some(self)
    }

    fn fence_reuse(&self) -> Result<()> {
        self.device.wait_storage(self.device_ptr)
    }

    fn try_zero_in_place(&self) -> Result<bool> {
        // A device-side memset on the copy lane, ordered after the storage's
        // in-flight producers; works for every CUDA memory kind.
        self.device.zero(self.device_ptr, self.size.max(1))?;
        Ok(true)
    }

    fn record_completion(&self, token: Arc<dyn CompletionToken>, writes: bool) {
        self.device.record_producer(self.device_ptr, &token, writes);
    }
}

#[derive(Clone)]
pub struct CudaAllocator {
    pub dev: Arc<CudaDevice>,
    pub device_id: usize,
}

impl CudaAllocator {
    pub fn new(device_id: usize) -> Result<Self> {
        Ok(Self { dev: CudaDevice::open(device_id)?, device_id })
    }

    fn cuda_storage(&self, storage: &dyn Storage) -> (CUdeviceptr, Option<NonNull<u8>>, usize, CudaMemory) {
        let Some(cuda) = storage.as_any().downcast_ref::<CudaStorage>() else {
            unreachable!("CudaAllocator used with a non-CUDA storage: {storage:?}");
        };
        (cuda.device_ptr, cuda.host_ptr, cuda.size, cuda.memory)
    }

    /// `host` → pinned; `cpu_access` → managed when host access to it is
    /// coherent with running kernels, else pinned (WDDM, pre-Pascal);
    /// otherwise device memory.
    pub(crate) fn memory_kind(options: &BufferSpec, managed: bool) -> CudaMemory {
        match (options.host, options.cpu_access, managed) {
            (true, ..) | (false, true, false) => CudaMemory::Pinned,
            (false, true, true) => CudaMemory::Managed,
            (false, false, _) => CudaMemory::Device,
        }
    }

    fn alloc_failed(&self, size: usize, error: Error) -> Error {
        let usage =
            self.dev.memory_info().map(|(free, total)| format!(" (free {free} / total {total})")).unwrap_or_default();
        Error::OutOfMemory { size, reason: format!("{error}{usage}") }
    }

    /// Copy `len` bytes in bounce-buffer-sized chunks through the device's
    /// pinned staging memory; `step(staging, done, chunk)` moves one chunk and
    /// must leave the staging memory reusable (stream synchronized).
    fn staged(&self, len: usize, mut step: impl FnMut(NonNull<u8>, usize, usize) -> Result<()>) -> Result<()> {
        self.dev.with_staging(|staging, capacity| {
            let mut done = 0;
            while done < len {
                let chunk = capacity.min(len - done);
                step(staging, done, chunk)?;
                done += chunk;
            }
            Ok(())
        })
    }
}

impl std::fmt::Debug for CudaAllocator {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CudaAllocator").field("device_id", &self.device_id).field("device", &self.dev).finish()
    }
}

impl Allocator for CudaAllocator {
    /// See `memory_kind`.
    fn _alloc(&self, req: &AllocSpec<'_>, zero: bool) -> Result<Box<dyn Storage>> {
        let size = req.size;
        let api = self.dev.enter()?;
        let alloc_len = size.max(1);
        let memory = Self::memory_kind(&req.spec, self.dev.limits().managed_memory);
        let mut device_ptr: CUdeviceptr = 0;
        let mut host_ptr = None;
        // SAFETY: out-pointers to live slots; flags per `cuda.h`.
        let result = unsafe {
            match memory {
                CudaMemory::Device => (api.mem_alloc)(&mut device_ptr, alloc_len).check("cuMemAlloc"),
                CudaMemory::Managed => {
                    (api.mem_alloc_managed)(&mut device_ptr, alloc_len, CU_MEM_ATTACH_GLOBAL).check("cuMemAllocManaged")
                }
                CudaMemory::Pinned => {
                    let mut raw = std::ptr::null_mut();
                    (api.mem_host_alloc)(&mut raw, alloc_len, CU_MEMHOSTALLOC_PORTABLE | CU_MEMHOSTALLOC_DEVICEMAP)
                        .check("cuMemHostAlloc")
                        .and_then(|()| {
                            (api.mem_host_get_device_pointer)(&mut device_ptr, raw, 0)
                                .check("cuMemHostGetDevicePointer")
                                .inspect_err(|_| {
                                    (api.mem_free_host)(raw);
                                })
                        })
                        .map(|()| host_ptr = NonNull::new(raw.cast::<u8>()))
                }
            }
        };
        result.map_err(|error| self.alloc_failed(size, error))?;
        if memory == CudaMemory::Managed {
            host_ptr = NonNull::new(device_ptr as usize as *mut u8);
        }
        self.dev.register_storage(device_ptr);
        let storage = CudaStorage { device_ptr, host_ptr, size, memory, device: Arc::clone(&self.dev) };
        if zero {
            self.dev.zero(device_ptr, alloc_len)?;
        }
        Ok(Box::new(storage))
    }

    /// Host access is not ordered against the lanes, so the storage's
    /// in-flight producers and readers are waited first (a host overwrite is
    /// a WAR hazard against readers). Pinned memory is then a plain `memcpy`;
    /// device and managed memory take one copy-lane `cuMemcpyHtoDAsync` up
    /// to the bounce size, published as the storage's producer so later
    /// launches on any lane wait its DMA, and chunked pinned staging above it.
    fn _copyin(&self, dest: &dyn Storage, dest_off: usize, src: &[u8]) -> Result<()> {
        let (device_ptr, host_ptr, _, memory) = self.cuda_storage(dest);
        self.dev.wait_storage(device_ptr)?;
        if src.is_empty() {
            return Ok(());
        }
        if let (CudaMemory::Pinned, Some(host)) = (memory, host_ptr) {
            // SAFETY: the caller bounds `dest_off + src.len()` by the allocation.
            unsafe { std::ptr::copy_nonoverlapping(src.as_ptr(), host.as_ptr().add(dest_off), src.len()) };
            return Ok(());
        }
        let api = self.dev.api();
        let dst = device_ptr + dest_off as u64;
        let stream = self.dev.copy_stream();
        if src.len() <= STAGING_BYTES {
            // The driver stages an unregistered pageable source before it
            // returns, so `src` is free afterwards while the DMA retires in
            // stream order. A source it tracks (pinned, registered or managed:
            // another buffer's host mapping) is read by the DMA itself, so the
            // copy must retire before `src` escapes the caller. Tracked is what
            // the attribute query answers; `INVALID_VALUE` is pageable.
            let mut memory_type: u32 = 0;
            // SAFETY: out-pointer to a live `u32`; the query never touches `src`.
            let tracked = unsafe {
                (api.pointer_get_attribute)(
                    (&raw mut memory_type).cast(),
                    CU_POINTER_ATTRIBUTE_MEMORY_TYPE,
                    src.as_ptr() as CUdeviceptr,
                )
            } == CUresult::SUCCESS;
            return self.dev.with_copy_lane(|dev| {
                // SAFETY: the destination range is bounded by the caller and
                // `src` outlives the copy per the classification above.
                dev.check(
                    unsafe { (api.memcpy_htod_async)(dst, src.as_ptr().cast(), src.len(), stream) },
                    "cuMemcpyHtoDAsync",
                )?;
                dev.record_copy(&[device_ptr])?;
                if tracked { dev.stream_synchronize(stream) } else { Ok(()) }
            });
        }
        self.staged(src.len(), |staging, done, chunk| {
            // SAFETY: `chunk` fits the bounce buffer; the destination range is
            // bounded by the caller; the copy is waited for before reuse.
            unsafe {
                std::ptr::copy_nonoverlapping(src.as_ptr().add(done), staging.as_ptr(), chunk);
                self.dev.check(
                    (api.memcpy_htod_async)(dst + done as u64, staging.as_ptr().cast(), chunk, stream),
                    "cuMemcpyHtoDAsync",
                )?;
            }
            self.dev.stream_synchronize(stream)
        })
    }

    /// Mirror of [`Self::_copyin`].
    fn _copyout(&self, dest: &mut [u8], src: &dyn Storage, src_off: usize) -> Result<()> {
        let (device_ptr, host_ptr, _, memory) = self.cuda_storage(src);
        self.dev.wait_storage(device_ptr)?;
        if dest.is_empty() {
            return Ok(());
        }
        if let (CudaMemory::Pinned, Some(host)) = (memory, host_ptr) {
            // SAFETY: as `_copyin`.
            unsafe { std::ptr::copy_nonoverlapping(host.as_ptr().add(src_off), dest.as_mut_ptr(), dest.len()) };
            return Ok(());
        }
        let api = self.dev.api();
        let source = device_ptr + src_off as u64;
        let len = dest.len();
        let out = dest.as_mut_ptr();
        if len <= STAGING_BYTES {
            // SAFETY: the source range is bounded by the caller; `dest` is
            // written before the call returns.
            return self.dev.check(unsafe { (api.memcpy_dtoh)(out.cast(), source, len) }, "cuMemcpyDtoH");
        }
        let stream = self.dev.copy_stream();
        self.staged(len, |staging, done, chunk| {
            // SAFETY: as `_copyin`; the host read happens after the copy retired.
            unsafe {
                self.dev.check(
                    (api.memcpy_dtoh_async)(staging.as_ptr().cast(), source + done as u64, chunk, stream),
                    "cuMemcpyDtoHAsync",
                )?;
                self.dev.stream_synchronize(stream)?;
                std::ptr::copy_nonoverlapping(staging.as_ptr(), out.add(done), chunk);
            }
            Ok(())
        })
    }

    /// Device-to-device: asynchronous on the copy lane, ordered on the GPU
    /// after everything still touching `src` or `dest`, and published as the
    /// new producer of both (the copy reads `src`, so a later host write to
    /// it must wait). Every later launch waits the copy. An overlapping
    /// range within one allocation (memory planning) bounces through a
    /// temporary so it keeps memmove semantics.
    fn _transfer(
        &self,
        dest: &dyn Storage,
        dest_off: usize,
        src: &dyn Storage,
        src_off: usize,
        sz: usize,
    ) -> Result<()> {
        if dest.as_any().downcast_ref::<CudaStorage>().is_none() || src.as_any().downcast_ref::<CudaStorage>().is_none()
        {
            return UnsupportedSnafu { op: "transfer" }.fail();
        }
        let (dst_base, ..) = self.cuda_storage(dest);
        let (src_base, ..) = self.cuda_storage(src);
        let dst = dst_base + dest_off as u64;
        let source = src_base + src_off as u64;
        if sz == 0 || dst == source {
            return Ok(());
        }
        let api = self.dev.api();
        let stream = self.dev.copy_stream();
        let overlaps = dst < source + sz as u64 && source < dst + sz as u64;
        let bounce = overlaps
            .then(|| {
                self._alloc(&AllocSpec::bytes(sz, BufferSpec { cpu_access: false, ..BufferSpec::default() }), false)
            })
            .transpose()?;
        let mut bases: smallvec::SmallVec<[u64; 3]> = smallvec::smallvec![dst_base];
        if src_base != dst_base {
            bases.push(src_base);
        }
        let result = self.dev.with_copy_lane(|dev| {
            dev.order_copies_after(&bases)?;
            match &bounce {
                Some(bounce) => {
                    let (tmp, ..) = self.cuda_storage(bounce.as_ref());
                    bases.push(tmp);
                    // SAFETY: three device ranges of `sz` bytes each, bounded by the caller.
                    unsafe {
                        dev.check((api.memcpy_dtod_async)(tmp, source, sz, stream), "cuMemcpyDtoDAsync")?;
                        dev.check((api.memcpy_dtod_async)(dst, tmp, sz, stream), "cuMemcpyDtoDAsync")?;
                    }
                }
                // SAFETY: two device ranges bounded by the caller.
                None => unsafe {
                    dev.check((api.memcpy_dtod_async)(dst, source, sz, stream), "cuMemcpyDtoDAsync")?;
                },
            }
            dev.record_copy(&bases)
        });
        // Dropping `bounce` waits its recorded copies before releasing it.
        drop(bounce);
        result
    }

    fn synchronize(&self) -> Result<()> {
        self.dev.synchronize()
    }

    fn name(&self) -> &str {
        "CUDA"
    }

    fn device_spec(&self) -> DeviceSpec {
        DeviceSpec::cuda(self.device_id)
    }

    fn supports_device_local(&self) -> bool {
        true
    }
}
