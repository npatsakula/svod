//! `AmdAllocator`: KFD-direct VRAM/GTT allocator.
//!
//! Each `alloc` reserves a host VA
//! via PROT_NONE mmap, hands the VA to `AMDKFD_IOC_ALLOC_MEMORY_OF_GPU`,
//! optionally maps it host-visible via `mmap(drm_fd, ...)`, and binds it
//! into the GPU page table with `AMDKFD_IOC_MAP_MEMORY_TO_GPU`.
//!
//! Always-compiled-on-Linux: construction returns `Err(NoAmdGpu)` cleanly on
//! hosts without `/dev/kfd`, so the existence of `AmdAllocator` doesn't gate
//! anything; the runtime AMD path simply isn't reachable.

#![cfg(unix)]

use std::any::Any;
use std::ptr::NonNull;
use std::sync::Arc;

use svod_dtype::DeviceSpec;

use crate::device::AmdDevice;
use crate::iface::{AllocKind, HUGE_PAGE};
use crate::va_registry::AllocTag;
use svod_device::allocator::{AllocSpec, Allocator, HostMapped, Storage};
use svod_device::error::{Error, Result, UnsupportedSnafu};
use svod_device::sync::CompletionToken;

/// Private AMD device allocation for internal driver infrastructure (queue
/// rings, GART, EOP, CWSR context, kernarg arenas, signal pool chunks, code
/// objects, PM4/AQL command buffers, PMC/SQTT readback, SDMA staging).
///
/// Not wrapped in `dyn Storage` and never registered in the user-buffer
/// storage table. Owns teardown in `Drop` with panic/poison/explicit
/// quarantine so construction guards (`AmdBufferGuard`) and manual
/// `free_amd_device_in_place` calls are unnecessary.
#[doc(hidden)]
pub struct AmdAllocation {
    gpu_addr: u64,
    host_ptr: Option<NonNull<u8>>,
    size: usize,
    handle: u64,
    device: Arc<AmdDevice>,
    quarantined: bool,
}

// SAFETY: GPU/host mappings are valid for the allocation's lifetime; access is
// synchronized by the owning driver subsystem.
unsafe impl Send for AmdAllocation {}
unsafe impl Sync for AmdAllocation {}

impl std::fmt::Debug for AmdAllocation {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AmdAllocation")
            .field("gpu_addr", &format_args!("{:#x}", self.gpu_addr))
            .field("size", &self.size)
            .field("cpu_accessible", &self.host_ptr.is_some())
            .finish_non_exhaustive()
    }
}

impl AmdAllocation {
    pub(crate) fn gpu_addr(&self) -> u64 {
        self.gpu_addr
    }

    #[doc(hidden)]
    pub fn require_host_ptr(&self, what: &'static str) -> Result<(u64, NonNull<u8>)> {
        let host =
            self.host_ptr.ok_or_else(|| crate::amd_error(format!("{what} requires a host-visible AMD buffer")))?;
        Ok((self.gpu_addr, host))
    }

    pub(crate) fn device(&self) -> &Arc<AmdDevice> {
        &self.device
    }

    /// Prevent `Drop` from freeing this allocation (used when a drain or queue
    /// teardown failed and the GPU may still reference the mapping).
    pub(crate) fn quarantine(&mut self) {
        self.quarantined = true;
    }
}

impl Drop for AmdAllocation {
    fn drop(&mut self) {
        if self.quarantined {
            return;
        }
        if std::thread::panicking() {
            tracing::warn!(
                gpu_addr = self.gpu_addr,
                size = self.size,
                "quarantining AMD allocation during panic unwind"
            );
            return;
        }
        if self.device.core().poison_error().is_some() {
            tracing::warn!(
                gpu_addr = self.gpu_addr,
                size = self.size,
                "quarantining AMD allocation referenced by a poisoned device"
            );
            return;
        }
        self.device.core().iface().free_raw(self.gpu_addr, self.size, self.handle);
    }
}

/// AMD GPU VRAM/GTT user-buffer storage allocated via KFD ioctls.
///
/// `gpu_addr` is the GPU virtual address that kernels see in their kernarg
/// slot. `host_ptr` is `Some(_)` only when `cpu_accessible`; the pointer is a
/// host-side mmap of the same buffer, suitable for memcpy. `handle` is KFD's
/// opaque allocation handle, used for the matching free/unmap ioctls. `device`
/// keeps the underlying KFD/DRM fds alive for the lifetime of the storage.
pub struct AmdStorage {
    gpu_addr: u64,
    host_ptr: Option<NonNull<u8>>,
    size: usize,
    handle: u64,
    device: Arc<AmdDevice>,
    /// Device VRAM, whose host stores pass HDP; else uncached GTT.
    vram: bool,
}

// SAFETY: AMD buffer contents access is synchronized by the scheduler and
// `wait_storage` / `HostWrite` fences.
unsafe impl Send for AmdStorage {}
unsafe impl Sync for AmdStorage {}

impl std::fmt::Debug for AmdStorage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AmdStorage")
            .field("gpu_addr", &format_args!("{:#x}", self.gpu_addr))
            .field("size", &self.size)
            .field("cpu_accessible", &self.host_ptr.is_some())
            .finish_non_exhaustive()
    }
}

impl AmdStorage {
    pub fn gpu_addr(&self) -> u64 {
        self.gpu_addr
    }

    pub fn host_ptr(&self) -> Option<NonNull<u8>> {
        self.host_ptr
    }

    pub fn device(&self) -> &Arc<AmdDevice> {
        &self.device
    }

    pub fn is_vram(&self) -> bool {
        self.vram
    }
}

impl Drop for AmdStorage {
    fn drop(&mut self) {
        if std::thread::panicking() {
            tracing::warn!(gpu_addr = self.gpu_addr, size = self.size, "quarantining AMD storage during panic unwind");
            return;
        }
        if self.device.core().poison_error().is_some() {
            tracing::warn!(
                gpu_addr = self.gpu_addr,
                size = self.size,
                "quarantining AMD storage referenced by a poisoned device"
            );
            return;
        }
        // Drain the device's submitted work before tearing down the mapping.
        // `device.synchronize()` → `core.synchronize_all()` drains EVERY
        // connector registered on this core — this is the per-VM fence: all
        // queues share one page table, so unmapping `gpu_addr` while ANY
        // queue's CP still references it faults the whole VM. Drop cannot
        // propagate a failed drain; quarantine the mapping instead.
        if let Err(error) = self.device.synchronize() {
            tracing::warn!(
                ?error,
                gpu_addr = self.gpu_addr,
                size = self.size,
                "AmdStorage::drop: drain failed; allocation quarantined"
            );
            return;
        }
        self.device.core().unregister_storage(self.gpu_addr);
        self.device.core().iface().free_raw(self.gpu_addr, self.size, self.handle);
    }
}

impl HostMapped for AmdStorage {
    fn host_read_ptr(&self, offset: usize) -> Result<*const u8> {
        let ptr = self.host_ptr.ok_or(Error::NotCpuAccessible)?;
        // Async dispatch: drain before raw host access — host-pointer reads
        // aren't ordered on the GPU timeline.
        self.device.core().wait_storage(self.gpu_addr)?;
        // SAFETY: BAR-backed VRAM mapping is valid for the lifetime of AmdStorage.
        Ok(unsafe { ptr.as_ptr().add(offset) })
    }

    fn host_write_ptr(&self, offset: usize) -> Result<*mut u8> {
        let ptr = self.host_ptr.ok_or(Error::NotCpuAccessible)?;
        // Host stores aren't ordered on the GPU timeline: wait the storage's
        // in-flight readers and writers first.
        self.device.core().wait_storage(self.gpu_addr)?;
        // SAFETY: BAR-backed VRAM mapping is valid for the lifetime of AmdStorage.
        Ok(unsafe { ptr.as_ptr().add(offset) })
    }

    fn finish_host_write(&self) {
        if self.vram {
            self.device.core().hdp().defer();
        }
    }
}

impl Storage for AmdStorage {
    fn size(&self) -> usize {
        self.size
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn device_address(&self, offset: usize) -> Result<u64> {
        Ok(self.gpu_addr + offset as u64)
    }

    fn host_mapped(&self) -> Option<&dyn HostMapped> {
        self.host_ptr.is_some().then_some(self)
    }

    fn fence_reuse(&self) -> Result<()> {
        self.device.core().wait_storage(self.gpu_addr)
    }

    fn try_zero_in_place(&self) -> Result<bool> {
        let Some(ptr) = self.host_ptr else {
            return Ok(false);
        };
        // This VA was just recycled from the pool: wait its recorded producers
        // before the host memset, which isn't ordered on the GPU timeline.
        self.device.core().wait_storage(self.gpu_addr)?;
        // SAFETY: freshly popped from the pool, no live aliases.
        unsafe { std::ptr::write_bytes(ptr.as_ptr(), 0, self.size) };
        if self.vram {
            self.device.core().hdp().flush();
        }
        Ok(true)
    }

    fn record_completion(&self, token: Arc<dyn CompletionToken>, _writes: bool) {
        self.device.core().record_producer(self.gpu_addr, &token);
    }
}

/// VRAM-/GTT-backed buffer allocator routed through KFD ioctls.
#[derive(Clone)]
pub struct AmdAllocator {
    pub dev: Arc<AmdDevice>,
    pub device_id: usize,
}

impl AmdAllocator {
    /// Open the `device_id`-th KFD GPU node and bind a VM.
    ///
    /// Returns `Err(NoAmdGpu)` cleanly when the host has no AMD GPU, no
    /// `/dev/kfd`, or the index is out of range. Never panics.
    pub fn new(device_id: usize) -> Result<Self> {
        let dev = AmdDevice::open(device_id)?;
        Ok(Self { dev, device_id })
    }

    /// The SDMA copy queue, required by the device-only copy arms. Present
    /// whenever a device-local buffer exists (`_alloc` only drops `cpu_access`
    /// once `has_sdma_queue` is true, which the factory sets after installing
    /// the queue), so this `Err` is effectively unreachable in practice.
    fn copy_queue(&self) -> Result<&Arc<crate::queue::AmdCopyQueue>> {
        self.dev
            .core()
            .copy_queue()
            .ok_or(svod_device::error::Error::Unsupported { op: "device-only VRAM copy requires the SDMA copy queue" })
    }

    /// Allocate uncached GTT user-buffer storage (registered for scoped sync).
    pub fn alloc_uncached_storage(&self, size: usize) -> Result<Box<dyn Storage>> {
        let storage = do_alloc_storage(
            &self.dev,
            size,
            AllocKind::UncachedGtt,
            AllocTag::Gtt,
            /*cpu_accessible=*/ true,
            /*zero_init=*/ true,
        )?;
        Ok(Box::new(storage))
    }

    /// Allocate GTT-pinned system memory with `COHERENT | UNCACHED | PUBLIC`
    /// flags — host-visible, uncached, for internal driver infrastructure
    /// outside [`Self::alloc_submission_tagged`]: queue rings, GART pages and
    /// signal slots.
    #[doc(hidden)]
    pub fn alloc_uncached(&self, size: usize) -> Result<AmdAllocation> {
        do_alloc_internal(
            &self.dev,
            size,
            AllocKind::UncachedGtt,
            AllocTag::Gtt,
            /*cpu_accessible=*/ true,
            /*zero_init=*/ true,
        )
    }

    pub(crate) fn alloc_uncached_tagged(&self, size: usize, tag: AllocTag) -> Result<AmdAllocation> {
        do_alloc_internal(
            &self.dev,
            size,
            AllocKind::UncachedGtt,
            tag,
            /*cpu_accessible=*/ true,
            /*zero_init=*/ true,
        )
    }

    /// Kernargs and command buffers: VRAM or uncached GTT, as
    /// [`crate::iface::Hdp`] places them.
    pub(crate) fn alloc_submission_tagged(&self, size: usize, tag: AllocTag) -> Result<AmdAllocation> {
        if self.dev.hdp().submissions_in_vram() {
            self.alloc_host_visible_tagged(size, tag)
        } else {
            self.alloc_uncached_tagged(size, tag)
        }
    }

    /// Host-visible VRAM. Host stores into it go through HDP, so the writer
    /// flushes them ([`crate::iface::Hdp::flush`]) before a GPU reads them.
    pub(crate) fn alloc_host_visible_tagged(&self, size: usize, tag: AllocTag) -> Result<AmdAllocation> {
        do_alloc_internal(
            &self.dev,
            size,
            AllocKind::DeviceVram { executable: true },
            tag,
            /*cpu_accessible=*/ true,
            /*zero_init=*/ true,
        )
    }

    /// Direct executable VRAM allocation for internal infrastructure (code
    /// objects, EOP rings, SQTT trace buffers) with explicit `zero_init`.
    pub(crate) fn alloc_vram_internal(
        &self,
        size: usize,
        tag: AllocTag,
        cpu_accessible: bool,
        zero_init: bool,
    ) -> Result<AmdAllocation> {
        do_alloc_internal(
            &self.dev,
            whole_huge_pages(size),
            AllocKind::DeviceVram { executable: true },
            tag,
            cpu_accessible,
            zero_init,
        )
    }
}

impl std::fmt::Debug for AmdAllocator {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AmdAllocator")
            .field("device_id", &self.device_id)
            .field("arch", &self.dev.arch.mcpu())
            .field("gpu_id", &self.dev.node.gpu_id)
            .finish()
    }
}

impl Allocator for AmdAllocator {
    fn _alloc(&self, req: &AllocSpec<'_>, zero: bool) -> Result<Box<dyn Storage>> {
        // Force cpu_access when there is no SDMA copy queue: without SDMA the
        // only way to move data is the host `memmove` path, which needs a host
        // mapping: `cpu_access = options.cpu_access || !has_sdma_queue`.
        let cpu_access = req.spec.cpu_access || !self.dev.has_sdma_queue();
        // The seam only zero-fills host-mapped buffers and now *rejects*
        // `zero && !cpu_access`. So ask it to zero only when host-mapped; for a
        // device-only buffer pass `zero=false` and SDMA-zero it ourselves below,
        // keeping `zero=true` honored regardless of host visibility.
        let seam_zero = zero && cpu_access;
        let storage = do_alloc_storage(
            &self.dev,
            whole_huge_pages(req.size),
            AllocKind::DeviceVram { executable: true },
            AllocTag::Vram,
            cpu_access,
            seam_zero,
        )?;
        if zero && storage.host_ptr.is_none() {
            self.copy_queue()?.device_zero(storage.gpu_addr, storage.size)?;
        }
        Ok(Box::new(storage))
    }

    fn _copyin(&self, dest: &dyn Storage, dest_off: usize, src: &[u8]) -> Result<()> {
        let Some(amd) = dest.as_any().downcast_ref::<AmdStorage>() else {
            unreachable!("AmdAllocator::_copyin on non-AMD storage: {dest:?}");
        };
        if let Some(ptr) = amd.host_ptr {
            // Wait this storage's recorded producers AND readers (a host
            // overwrite is a WAR hazard against in-flight readers). Direct
            // host writes aren't ordered on the GPU timeline.
            self.dev.core().wait_storage(amd.gpu_addr)?;
            // SAFETY: host mapping valid for the buffer's lifetime;
            // scheduler exclusivity. `dest_off + src.len()` is bounded by the caller.
            let dst = unsafe { std::slice::from_raw_parts_mut(ptr.as_ptr().add(dest_off), src.len()) };
            dst.copy_from_slice(src);
            // VRAM stores leave HDP here; the next compute dispatch reading
            // this VA does a full `acquire_mem` (L2 invalidate) in its prologue.
            if amd.vram {
                self.dev.core().hdp().flush();
            }
            Ok(())
        } else {
            // Device-local VRAM: wait this storage's recorded producers
            // and readers, then stage host→device through the SDMA copy
            // queue (which self-fences its own transfer).
            self.dev.core().wait_storage(amd.gpu_addr)?;
            self.copy_queue()?.host_to_device(amd.gpu_addr + dest_off as u64, src)
        }
    }

    fn _copyout(&self, dest: &mut [u8], src: &dyn Storage, src_off: usize) -> Result<()> {
        let Some(amd) = src.as_any().downcast_ref::<AmdStorage>() else {
            unreachable!("AmdAllocator::_copyout on non-AMD storage: {src:?}");
        };
        if let Some(ptr) = amd.host_ptr {
            // Dispatch is async: wait this storage's recorded producers
            // before reading GPU-written results (scoped — other plans'
            // lanes keep running).
            self.dev.core().wait_storage(amd.gpu_addr)?;
            let src_slice = unsafe { std::slice::from_raw_parts(ptr.as_ptr().add(src_off), dest.len()) };
            dest.copy_from_slice(src_slice);
            Ok(())
        } else {
            // Wait the producing kernels, then stage device→host through
            // the SDMA copy queue (which host-waits each chunk before the
            // memcpy out).
            self.dev.core().wait_storage(amd.gpu_addr)?;
            self.copy_queue()?.device_to_host(dest, amd.gpu_addr + src_off as u64)
        }
    }

    fn _transfer(
        &self,
        dest: &dyn Storage,
        dest_off: usize,
        src: &dyn Storage,
        src_off: usize,
        sz: usize,
    ) -> Result<()> {
        let (Some(dst_amd), Some(src_amd)) =
            (dest.as_any().downcast_ref::<AmdStorage>(), src.as_any().downcast_ref::<AmdStorage>())
        else {
            return UnsupportedSnafu { op: "transfer" }.fail();
        };
        if let (Some(dst_ptr), Some(src_ptr)) = (dst_amd.host_ptr, src_amd.host_ptr) {
            // Wait both storages' recorded work before the host memmove:
            // `src` may still be written and `dst` may be an in-flight
            // read/write target. Host pointer access isn't ordered on any
            // GPU timeline — same contract as `_copyin`/`_copyout`.
            self.dev.core().wait_storage(src_amd.gpu_addr)?;
            self.dev.core().wait_storage(dst_amd.gpu_addr)?;
            // Memory-planned views may overlap. Tinygrad's no-SDMA path uses
            // memmove, so retain those semantics instead of creating aliased
            // slices and lowering to memcpy.
            unsafe {
                std::ptr::copy(src_ptr.as_ptr().add(src_off), dst_ptr.as_ptr().add(dest_off), sz);
            }
            // HDP flushed here, L2 by the consumer dispatch (cf. `_copyin`).
            if dst_amd.vram {
                self.dev.core().hdp().flush();
            }
            Ok(())
        } else {
            // At least one side is device-only VRAM (no host mapping):
            // direct device→device SDMA copy (both VAs always exist).
            self.dev.core().wait_storage(src_amd.gpu_addr)?;
            self.dev.core().wait_storage(dst_amd.gpu_addr)?;
            self.copy_queue()?.device_to_device(
                dst_amd.gpu_addr + dest_off as u64,
                src_amd.gpu_addr + src_off as u64,
                sz,
            )
        }
    }

    /// Drain all in-flight GPU work on this device. Without this override the
    /// trait default is a no-op, so `Buffer::synchronize()` (which delegates
    /// to `allocator.synchronize()`) would silently NOT fence the AMD timeline
    /// — e.g. `Buffer::copy_from`'s cross-device staging read relies on it.
    fn synchronize(&self) -> Result<()> {
        self.dev.synchronize()
    }

    fn name(&self) -> &str {
        "AMD"
    }

    fn device_spec(&self) -> DeviceSpec {
        DeviceSpec::amd(self.device_id)
    }

    /// AMD keeps intermediates device-local: the SDMA copy queue provides the
    /// host↔device and device→device copies the scheduler needs for buffers
    /// allocated with `cpu_access: false`. Only meaningful once an SDMA queue is
    /// installed (otherwise `_alloc` forces `cpu_access`), but the placement
    /// decision is safe regardless — a host-mapped fallback still works.
    fn supports_device_local(&self) -> bool {
        true
    }
}

/// A data buffer's bytes: a huge page or more takes whole huge pages. A partial
/// last one costs the whole buffer's translation, and more the larger the tail;
/// aligning the VA alone does not avoid it.
fn whole_huge_pages(size: usize) -> usize {
    if size >= HUGE_PAGE { size.next_multiple_of(HUGE_PAGE) } else { size }
}

fn do_alloc_storage(
    dev: &Arc<AmdDevice>,
    size: usize,
    kind: AllocKind,
    tag: AllocTag,
    cpu_accessible: bool,
    zero_init: bool,
) -> Result<AmdStorage> {
    let r = dev.core().iface().alloc_raw(size, kind, tag, cpu_accessible, zero_init)?;
    let vram = matches!(kind, AllocKind::DeviceVram { .. });
    dev.core().register_storage(r.gpu_va);
    if vram && zero_init && r.host_ptr.is_some() {
        // The host zero-filled VRAM through the BAR.
        dev.core().hdp().flush();
    }
    Ok(AmdStorage {
        gpu_addr: r.gpu_va,
        host_ptr: r.host_ptr,
        size: r.size,
        handle: r.handle,
        device: Arc::clone(dev),
        vram,
    })
}

fn do_alloc_internal(
    dev: &Arc<AmdDevice>,
    size: usize,
    kind: AllocKind,
    tag: AllocTag,
    cpu_accessible: bool,
    zero_init: bool,
) -> Result<AmdAllocation> {
    let r = dev.core().iface().alloc_raw(size, kind, tag, cpu_accessible, zero_init)?;
    if matches!(kind, AllocKind::DeviceVram { .. }) && zero_init && r.host_ptr.is_some() {
        // The host zero-filled VRAM through the BAR.
        dev.core().hdp().flush();
    }
    Ok(AmdAllocation {
        gpu_addr: r.gpu_va,
        host_ptr: r.host_ptr,
        size: r.size,
        handle: r.handle,
        device: Arc::clone(dev),
        quarantined: false,
    })
}
