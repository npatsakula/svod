use std::alloc::Layout;
use std::any::Any;
use std::cell::UnsafeCell;
use std::collections::{BTreeMap, HashMap, VecDeque};
use std::ops::{Deref, DerefMut};
use std::ptr::NonNull;
use std::sync::Arc;

use parking_lot::Mutex;
use smallvec::SmallVec;

use svod_dtype::DType;

use crate::error::*;
use crate::sync::CompletionToken;

/// 64-byte aligned buffer for SIMD operations (covers SSE/AVX/AVX-512),
/// optionally backed by NUMA-bound anonymous pages on multi-socket Linux hosts.
///
/// The C/LLVM codegen emits vector types with up to 64-byte alignment. Heap
/// allocations use 64-byte alignment; NUMA-bound allocations use page-aligned
/// `mmap` (>= 4096 bytes) bound to the target NUMA node via `mbind`.
pub struct AlignedBuffer {
    ptr: NonNull<u8>,
    len: usize,
    #[cfg(target_os = "linux")]
    mapped_len: usize,
}

const BUFFER_ALIGN: usize = 64;

impl AlignedBuffer {
    pub fn new_zeroed(size: usize) -> Self {
        if size == 0 {
            return Self {
                ptr: NonNull::dangling(),
                len: 0,
                #[cfg(target_os = "linux")]
                mapped_len: 0,
            };
        }
        let layout = Layout::from_size_align(size, BUFFER_ALIGN).expect("invalid buffer layout");
        let ptr = unsafe { std::alloc::alloc_zeroed(layout) };
        let ptr = NonNull::new(ptr).unwrap_or_else(|| std::alloc::handle_alloc_error(layout));
        Self {
            ptr,
            len: size,
            #[cfg(target_os = "linux")]
            mapped_len: 0,
        }
    }

    /// Allocate a zeroed 64-byte-aligned buffer bound to `numa_node` on Linux
    /// (falling back to heap allocation if `mmap` fails or on non-Linux hosts).
    #[cfg(target_os = "linux")]
    pub fn new_zeroed_on_numa(size: usize, numa_node: u32) -> Self {
        if size == 0 {
            return Self::new_zeroed(0);
        }
        let page_size = unsafe { libc::sysconf(libc::_SC_PAGESIZE) }.max(4096) as usize;
        let mapped_len = size.checked_add(page_size - 1).map_or(size, |v| (v / page_size) * page_size).max(page_size);
        // SAFETY: anonymous private zero-initialized mapping.
        let raw = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                mapped_len,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        if raw == libc::MAP_FAILED || raw.is_null() {
            return Self::new_zeroed(size);
        }
        bind_memory_to_numa_node(raw, mapped_len, numa_node);
        Self { ptr: NonNull::new(raw.cast::<u8>()).expect("mmap returned non-null"), len: size, mapped_len }
    }

    /// Allocate a zeroed 64-byte-aligned buffer (non-Linux hosts have no NUMA `mbind`).
    #[cfg(not(target_os = "linux"))]
    pub fn new_zeroed_on_numa(size: usize, _numa_node: u32) -> Self {
        Self::new_zeroed(size)
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

#[cfg(target_os = "linux")]
fn bind_memory_to_numa_node(addr: *mut libc::c_void, len: usize, numa_node: u32) {
    const MPOL_PREFERRED: libc::c_int = 1;
    const MPOL_BIND: libc::c_int = 2;
    let bits_per_word = usize::BITS as usize;
    let word_idx = (numa_node as usize) / bits_per_word;
    let bit_idx = (numa_node as usize) % bits_per_word;
    let mut mask = vec![0usize; word_idx + 1];
    mask[word_idx] = 1usize << bit_idx;
    let maxnode = ((numa_node as usize) + 2) as libc::c_ulong;
    // SAFETY: `addr..addr+len` is a valid anonymous mapping we own, and `mask`
    // holds at least `maxnode - 1` bits.
    let rc = unsafe { libc::syscall(libc::SYS_mbind, addr, len, MPOL_BIND, mask.as_ptr(), maxnode, 0usize) };
    if rc != 0 {
        let _ = unsafe { libc::syscall(libc::SYS_mbind, addr, len, MPOL_PREFERRED, mask.as_ptr(), maxnode, 0usize) };
    }
}

impl Deref for AlignedBuffer {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        if self.len == 0 { &[] } else { unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.len) } }
    }
}

impl DerefMut for AlignedBuffer {
    fn deref_mut(&mut self) -> &mut [u8] {
        if self.len == 0 { &mut [] } else { unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len) } }
    }
}

impl Drop for AlignedBuffer {
    fn drop(&mut self) {
        if self.len > 0 {
            #[cfg(target_os = "linux")]
            if self.mapped_len > 0 {
                // SAFETY: `self.ptr` was returned by `libc::mmap` with length `self.mapped_len`.
                unsafe { libc::munmap(self.ptr.as_ptr().cast::<libc::c_void>(), self.mapped_len) };
                return;
            }
            let layout = Layout::from_size_align(self.len, BUFFER_ALIGN).unwrap();
            unsafe { std::alloc::dealloc(self.ptr.as_ptr(), layout) };
        }
    }
}

/// Buffer allocation spec. It is the *whole* pool key `(size, spec)`, hence
/// `Hash + Eq + Copy + Ord`.
///
/// `zero_init` is intentionally NOT a field — the backend allocator never
/// zeroes (`_alloc` returns raw memory); Svod threads it as a separate `alloc`
/// argument so it does not split the pool. A zeroed and a non-zeroed buffer of
/// the same spec are interchangeable, because a recycled one is re-zeroed on
/// demand. Ordering groups storage of one class together in the pool.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct BufferSpec {
    /// GTT-coherent uncached memory. Distinct cache type
    /// from VRAM — can't be reused as cached.
    pub uncached: bool,
    /// CPU-accessible mapping.
    ///
    /// CPU allocator: always honored (host memory is always accessible).
    /// AMD allocator: adds a host BAR mmap (`host_ptr: Some`).
    /// Metal allocator: always honored (shared storage mode).
    pub cpu_access: bool,
    /// Host (GTT/userptr) memory rather than device VRAM.
    pub host: bool,
}

impl Default for BufferSpec {
    fn default() -> Self {
        Self { uncached: false, cpu_access: true, host: false }
    }
}

#[cfg(feature = "proptest")]
impl proptest::arbitrary::Arbitrary for BufferSpec {
    type Parameters = ();
    type Strategy = proptest::strategy::Map<
        <(bool, bool, bool) as proptest::arbitrary::Arbitrary>::Strategy,
        fn((bool, bool, bool)) -> Self,
    >;

    fn arbitrary_with((): Self::Parameters) -> Self::Strategy {
        use proptest::strategy::Strategy;
        proptest::arbitrary::any::<(bool, bool, bool)>().prop_map(|(uncached, cpu_access, host)| Self {
            uncached,
            cpu_access,
            host,
        })
    }
}

/// Allocation request passed to [`Allocator::alloc`] and [`Allocator::_alloc`].
///
/// Carries the byte size, memory-class flags ([`BufferSpec`]), and the tensor's
/// shape/dtype hint so non-linear allocators (e.g. Apple ANE `IOSurface`, RKNN
/// native tensors) can size layout-specific backing handles. Linear allocators
/// allocate `size` bytes and ignore `shape` / `dtype`.
#[derive(Debug, Clone, Copy)]
pub struct AllocSpec<'a> {
    pub size: usize,
    pub spec: BufferSpec,
    pub shape: &'a [usize],
    pub dtype: &'a DType,
}

impl<'a> AllocSpec<'a> {
    pub fn new(size: usize, spec: BufferSpec, shape: &'a [usize], dtype: &'a DType) -> Self {
        Self { size, spec, shape, dtype }
    }

    /// Untyped linear byte-buffer allocation request (`shape = &[]`, `dtype = UInt8`).
    pub fn bytes(size: usize, spec: BufferSpec) -> AllocSpec<'static> {
        AllocSpec { size, spec, shape: &[], dtype: &DType::UInt8 }
    }
}

/// Host-mapped linear view capability for [`Storage`].
///
/// Implemented by CPU, Mmap, Metal shared, CUDA managed/pinned, AMD/Ascend
/// BAR-mapped, and DMA-BUF mmap storages. Copy-only storages (device-local
/// VRAM, ANE `IOSurface`) return `None` from [`Storage::host_mapped`] and move
/// data through [`Allocator::_copyin`] / [`Allocator::_copyout`].
pub trait HostMapped: Send + Sync {
    /// Host read pointer at `offset` after backend read-fence (e.g. AMD/CUDA
    /// `wait_storage`, Metal `synchronize`, ARM `DMA_BUF_IOCTL_SYNC` start-read).
    fn host_read_ptr(&self, offset: usize) -> Result<*const u8>;

    /// Host write pointer at `offset` after backend write-fence.
    /// Read-only mappings (e.g. DISK mmap) return `Err(Error::NotCpuAccessible)`.
    fn host_write_ptr(&self, offset: usize) -> Result<*mut u8>;

    /// Post-host-write publish hook called by [`crate::HostWrite::drop`]
    /// (e.g. AMD VRAM `hdp().defer()`, ARM `DMA_BUF_IOCTL_SYNC` end-write).
    fn finish_host_write(&self) {}
}

/// Capability-based handle to device or host memory.
///
/// Concrete backends own teardown in `Drop` (quarantining mappings on panic
/// unwind, poisoned device, or failed drain), so `Allocator::_free` is no
/// longer needed.
///
/// # Safety / Thread-safety contract
///
/// Thread safety of buffer contents is guaranteed by the scheduler and
/// [`crate::HostWrite`] guard at a higher level: no two kernels write the same
/// buffer concurrently, and host accesses fence before reading/writing.
pub trait Storage: Send + Sync + std::fmt::Debug {
    /// Allocated capacity in bytes.
    fn size(&self) -> usize;

    /// Downcast hook for backend allocators, `PlanContext::owns_storage`,
    /// `Graph::owns_storage`, and stream ordering (e.g. `CudaStorage`).
    fn as_any(&self) -> &dyn Any;

    /// Flat device/host virtual address at `offset`, if the storage is linearly
    /// addressable. Handle-only storage (e.g. ANE `IOSurface`) returns
    /// `Err(Error::Unsupported { op: "device_address" })`.
    fn device_address(&self, offset: usize) -> Result<u64> {
        let _ = offset;
        UnsupportedSnafu { op: "device_address" }.fail()
    }

    /// Whether `Buffer::view(offset, size)` sub-aliasing (and TLSF arena
    /// packing) is legal on this storage. `false` for `IOSurface` and other
    /// non-offsettable NPU handles.
    fn supports_views(&self) -> bool {
        true
    }

    /// Host-mapped linear view capability (CPU, Mmap, Metal shared, CUDA
    /// managed/pinned, AMD/Ascend BAR-mapped, DMA-BUF mmap). Copy-only storage
    /// (device-local VRAM, ANE `IOSurface`) returns `None`.
    fn host_mapped(&self) -> Option<&dyn HostMapped> {
        None
    }

    /// Fence required before [`BufferPool`] hands this recycled storage to a
    /// new [`crate::Buffer`].
    fn fence_reuse(&self) -> Result<()> {
        Ok(())
    }

    /// Zero recycled storage in place if cheap/supported (e.g. CUDA async
    /// copy-lane zero, host memset + HDP flush). Returning `Ok(false)`
    /// instructs [`BufferPool`] to drop and reallocate fresh storage.
    fn try_zero_in_place(&self) -> Result<bool> {
        Ok(false)
    }

    /// Record a scoped producer/consumer completion token (AMD/CUDA/Ascend
    /// timelines).
    fn record_completion(&self, _token: Arc<dyn CompletionToken>, _writes: bool) {}
}

/// System-memory storage backed by a 64-byte aligned heap allocation.
pub struct CpuStorage {
    data: UnsafeCell<AlignedBuffer>,
    cpu_accessible: bool,
}

// SAFETY: content access is synchronized by the scheduler and `HostWrite` guard.
unsafe impl Send for CpuStorage {}
unsafe impl Sync for CpuStorage {}

impl std::fmt::Debug for CpuStorage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CpuStorage")
            .field("size", &self.size())
            .field("cpu_accessible", &self.cpu_accessible)
            .finish_non_exhaustive()
    }
}

impl CpuStorage {
    pub fn new_zeroed(size: usize, cpu_accessible: bool) -> Self {
        Self { data: UnsafeCell::new(AlignedBuffer::new_zeroed(size)), cpu_accessible }
    }

    /// Allocate zeroed storage bound to `numa_node` on multi-NUMA Linux hosts.
    pub fn new_zeroed_on_numa(size: usize, cpu_accessible: bool, numa_node: u32) -> Self {
        Self { data: UnsafeCell::new(AlignedBuffer::new_zeroed_on_numa(size, numa_node)), cpu_accessible }
    }

    /// Raw pointer to the start of the underlying aligned buffer.
    pub fn as_ptr(&self) -> *const u8 {
        // SAFETY: reading `.as_ptr()` does not alias with content mutation.
        unsafe { (*self.data.get()).as_ptr() }
    }

    /// Raw mutable pointer to the start of the underlying aligned buffer.
    ///
    /// # Safety
    /// Caller must ensure exclusive access to the buffer contents.
    pub unsafe fn as_mut_ptr(&self) -> *mut u8 {
        unsafe { (*self.data.get()).as_mut_ptr() }
    }

    /// Byte slice view of the underlying buffer.
    ///
    /// # Safety
    /// Caller must ensure no concurrent mutable access.
    pub unsafe fn as_slice(&self) -> &[u8] {
        unsafe { &*self.data.get() }
    }

    /// Mutable byte slice view of the underlying buffer.
    ///
    /// # Safety
    /// Caller must ensure exclusive access.
    #[allow(clippy::mut_from_ref)]
    pub unsafe fn as_mut_slice(&self) -> &mut [u8] {
        unsafe { &mut *self.data.get() }
    }
}

impl HostMapped for CpuStorage {
    fn host_read_ptr(&self, offset: usize) -> Result<*const u8> {
        if !self.cpu_accessible {
            return NotCpuAccessibleSnafu.fail();
        }
        // SAFETY: caller bounds `offset` by allocation size.
        Ok(unsafe { self.as_ptr().add(offset) })
    }

    fn host_write_ptr(&self, offset: usize) -> Result<*mut u8> {
        if !self.cpu_accessible {
            return NotCpuAccessibleSnafu.fail();
        }
        // SAFETY: caller holds `HostWrite` exclusivity and bounds `offset`.
        Ok(unsafe { self.as_mut_ptr().add(offset) })
    }
}

impl Storage for CpuStorage {
    fn size(&self) -> usize {
        // SAFETY: `.len()` is immutable after allocation.
        unsafe { (&*self.data.get()).len() }
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn device_address(&self, offset: usize) -> Result<u64> {
        // SAFETY: pointer arithmetic stays within the allocation.
        Ok(unsafe { self.as_ptr().add(offset) } as usize as u64)
    }

    fn host_mapped(&self) -> Option<&dyn HostMapped> {
        self.cpu_accessible.then_some(self)
    }

    fn try_zero_in_place(&self) -> Result<bool> {
        // SAFETY: called only on freshly popped pool storage with no live aliases.
        unsafe { (*self.data.get()).fill(0) };
        Ok(true)
    }
}

/// Read-only memory-mapped file storage used by the `DISK` device.
pub struct MmapStorage {
    data: memmap2::Mmap,
    size: usize,
}

impl std::fmt::Debug for MmapStorage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MmapStorage").field("size", &self.size).finish_non_exhaustive()
    }
}

impl MmapStorage {
    pub fn new(data: memmap2::Mmap, size: usize) -> Self {
        Self { data, size }
    }

    pub fn as_bytes(&self) -> &[u8] {
        &self.data[..self.size]
    }
}

impl HostMapped for MmapStorage {
    fn host_read_ptr(&self, offset: usize) -> Result<*const u8> {
        // SAFETY: caller bounds `offset` by allocation size.
        Ok(unsafe { self.data.as_ptr().add(offset) })
    }

    fn host_write_ptr(&self, _offset: usize) -> Result<*mut u8> {
        // DISK mmap is read-only.
        NotCpuAccessibleSnafu.fail()
    }
}

impl Storage for MmapStorage {
    fn size(&self) -> usize {
        self.size
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn device_address(&self, offset: usize) -> Result<u64> {
        // SAFETY: pointer arithmetic stays within the mapping.
        Ok(unsafe { self.data.as_ptr().add(offset) } as usize as u64)
    }

    fn host_mapped(&self) -> Option<&dyn HostMapped> {
        Some(self)
    }

    fn try_zero_in_place(&self) -> Result<bool> {
        UnsupportedSnafu { op: "zero-init read-only DISK mmap" }.fail()
    }
}

/// Device memory allocator: the public `alloc`/`free` wrap the runtime's
/// `_alloc` (and `Drop` on [`Storage`]); copy/transfer/replication/foreign-copy
/// hooks are overridable with safe defaults.
///
/// Object-safe (used as `Arc<dyn Allocator>`): storages are trait objects
/// (`Box<dyn Storage>` / `&dyn Storage`), and view offsets live on
/// [`crate::Buffer`].
pub trait Allocator: Send + Sync + std::fmt::Debug {
    /// Allocate storage matching `req`. `zero` requests zero-initialized memory
    /// (applied on top of `_alloc`, not part of the pool cache key).
    fn alloc(&self, req: &AllocSpec<'_>, zero: bool) -> Result<Box<dyn Storage>> {
        self._alloc(req, zero)
    }

    /// Return storage to the allocator. `size` is the requested byte size it
    /// was handed out at; a pool keys by it, while base allocators simply drop
    /// `storage` (triggering backend teardown in `Drop`).
    fn free(&self, storage: Box<dyn Storage>, _size: usize, _options: &BufferSpec) {
        drop(storage);
    }

    /// Allocate storage straight from the backend, never recycled through a
    /// pool and outside [`Allocator::stats`]. Drop the returned storage to free
    /// it directly.
    fn alloc_direct(&self, req: &AllocSpec<'_>, zero: bool) -> Result<Box<dyn Storage>> {
        self._alloc(req, zero)
    }

    /// Storage handed out through [`Allocator::alloc`] and not yet freed, and
    /// storage held for reuse.
    fn stats(&self) -> AllocatorStats {
        AllocatorStats::default()
    }

    /// Release every buffer held for reuse through the backend.
    fn empty_cache(&self) {}

    /// Backend allocation.
    fn _alloc(&self, req: &AllocSpec<'_>, zero: bool) -> Result<Box<dyn Storage>>;

    /// Copy host bytes into `dest[dest_off..dest_off+src.len()]`.
    fn _copyin(&self, _dest: &dyn Storage, _dest_off: usize, _src: &[u8]) -> Result<()> {
        UnsupportedSnafu { op: "copyin" }.fail()
    }

    /// Copy `src[src_off..src_off+dest.len()]` out into host bytes.
    fn _copyout(&self, _dest: &mut [u8], _src: &dyn Storage, _src_off: usize) -> Result<()> {
        UnsupportedSnafu { op: "copyout" }.fail()
    }

    /// Same-device copy of `sz` bytes.
    fn _transfer(
        &self,
        _dest: &dyn Storage,
        _dest_off: usize,
        _src: &dyn Storage,
        _src_off: usize,
        _sz: usize,
    ) -> Result<()> {
        UnsupportedSnafu { op: "transfer" }.fail()
    }

    /// Allocate fresh storage matching `req` (and optionally `src`'s backend
    /// layout metadata), copying `src`'s contents when `copy_contents` is true.
    /// Overridable by non-linear handle allocators (e.g. ANE `IOSurface`, RKNN).
    fn replicate_storage(
        &self,
        src: &dyn Storage,
        req: &AllocSpec<'_>,
        copy_contents: bool,
    ) -> Result<Box<dyn Storage>> {
        let dst = self.alloc(req, false)?;
        if copy_contents && req.size > 0 {
            self._transfer(dst.as_ref(), 0, src, 0, req.size)?;
        }
        Ok(dst)
    }

    /// Whether this allocator implements a direct peer/unified-memory transfer
    /// via [`Self::try_copy_from_foreign`] for copies originating from `src_device`.
    ///
    /// When `true`, `ExecutionPlan`'s HCQ topology planner schedules a single
    /// `CopyLeg::Direct` operation instead of splitting into host-staged
    /// `ToHost` + `FromHost` legs.
    fn supports_foreign_copy_from(&self, _src_device: &svod_dtype::DeviceSpec) -> bool {
        false
    }

    /// Whether this allocator implements a direct peer/unified-memory transfer
    /// via [`Self::try_copy_to_foreign`] for copies targeting `dst_device`.
    ///
    /// When `true`, `ExecutionPlan`'s HCQ topology planner schedules a single
    /// `CopyLeg::Direct` operation instead of splitting into host-staged
    /// `ToHost` + `FromHost` legs.
    fn supports_foreign_copy_to(&self, _dst_device: &svod_dtype::DeviceSpec) -> bool {
        false
    }

    /// Attempt a direct cross-allocator copy from a foreign `src` storage into
    /// `dst` (e.g. unified-memory `IOSurface` ↔ Metal/CPU or `dma-buf` ↔ GPU/CPU).
    /// Returning `Ok(false)` falls back to [`Self::try_copy_to_foreign`], direct
    /// host-mapped copyout, or host staging (`_copyout` → `_copyin`).
    fn try_copy_from_foreign(
        &self,
        _dst: &dyn Storage,
        _dst_off: usize,
        _src: &dyn Storage,
        _src_off: usize,
        _size: usize,
    ) -> Result<bool> {
        Ok(false)
    }

    /// Attempt a direct cross-allocator copy from this allocator's `src` storage
    /// into a foreign `dst` storage (e.g. unified-memory `IOSurface` → Metal/CPU
    /// or `dma-buf` → GPU/CPU). Returning `Ok(false)` falls back to direct
    /// host-mapped copyout or host staging (`_copyout` → `_copyin`).
    fn try_copy_to_foreign(
        &self,
        _dst: &dyn Storage,
        _dst_off: usize,
        _src: &dyn Storage,
        _src_off: usize,
        _size: usize,
    ) -> Result<bool> {
        Ok(false)
    }

    /// Whether storages from this allocator support `Buffer::view` sub-aliasing
    /// and TLSF arena packing. Non-offsettable handle allocators return `false`.
    fn supports_views(&self) -> bool {
        true
    }

    fn synchronize(&self) -> Result<()> {
        Ok(())
    }

    fn name(&self) -> &str;

    /// Get the device specification for this allocator.
    fn device_spec(&self) -> svod_dtype::DeviceSpec;

    /// Whether this allocator can keep intermediate buffers device-local (no
    /// host mapping), so the scheduler should allocate non-output intermediates
    /// with `cpu_access: false`. Defaults to `false` (host-visible everywhere);
    /// backends with a device→device + host↔device copy path (e.g. AMD via the
    /// SDMA copy queue) override it. Decorators forward to their inner allocator.
    fn supports_device_local(&self) -> bool {
        false
    }
}

/// CPU allocator using system memory.
#[derive(Debug, Clone)]
pub struct CpuAllocator;

impl Allocator for CpuAllocator {
    fn _alloc(&self, req: &AllocSpec<'_>, _zero: bool) -> Result<Box<dyn Storage>> {
        // `AlignedBuffer::new_zeroed` always zeroes, so `_zero` is implicitly
        // satisfied on CPU regardless of the flag.
        Ok(Box::new(CpuStorage::new_zeroed(req.size, req.spec.cpu_access)))
    }

    fn _copyin(&self, dest: &dyn Storage, dest_off: usize, src: &[u8]) -> Result<()> {
        let Some(cpu) = dest.as_any().downcast_ref::<CpuStorage>() else {
            return UnsupportedSnafu { op: "copyin" }.fail();
        };
        // SAFETY: scheduler guarantees exclusive access during buffer ops.
        let buf = unsafe { cpu.as_mut_slice() };
        buf[dest_off..dest_off + src.len()].copy_from_slice(src);
        Ok(())
    }

    fn _copyout(&self, dest: &mut [u8], src: &dyn Storage, src_off: usize) -> Result<()> {
        let Some(cpu) = src.as_any().downcast_ref::<CpuStorage>() else {
            return UnsupportedSnafu { op: "copyout" }.fail();
        };
        // SAFETY: scheduler guarantees no concurrent writes during buffer ops.
        let buf = unsafe { cpu.as_slice() };
        dest.copy_from_slice(&buf[src_off..src_off + dest.len()]);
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
        let (Some(dst), Some(src)) =
            (dest.as_any().downcast_ref::<CpuStorage>(), src.as_any().downcast_ref::<CpuStorage>())
        else {
            return UnsupportedSnafu { op: "transfer" }.fail();
        };
        if std::ptr::eq(dst, src) {
            // Avoid creating aliased references when two buffer handles share
            // the same allocation.
            let buf = unsafe { dst.as_mut_slice() };
            buf.copy_within(src_off..src_off + sz, dest_off);
            return Ok(());
        }
        // SAFETY: distinct allocations; scheduler guarantees exclusivity.
        let dst_buf = unsafe { dst.as_mut_slice() };
        let src_buf = unsafe { src.as_slice() };
        dst_buf[dest_off..dest_off + sz].copy_from_slice(&src_buf[src_off..src_off + sz]);
        Ok(())
    }

    fn name(&self) -> &str {
        "CPU"
    }

    fn device_spec(&self) -> svod_dtype::DeviceSpec {
        svod_dtype::DeviceSpec::cpu()
    }
}

/// Minimum allocation size (64 KiB) for per-allocation Linux `mmap` + `mbind`
/// NUMA placement. Smaller allocations stay on the 64-byte-aligned heap fast
/// path to avoid VMA exhaustion and page-fault overhead.
const NUMA_MMAP_MIN_BYTES: usize = 64 * 1024;

/// Per-NUMA-node host CPU allocator (`CPU:k`).
///
/// On multi-NUMA Linux systems (`bind_numa == true`), allocates page-aligned
/// memory via `mmap` + `mbind` for allocations `>= 64 KiB` so large tensors on
/// `CPU:k` reside in node `k`'s local DRAM. Smaller allocations, single-node
/// Linux, and macOS retain the 64-byte heap [`AlignedBuffer`] fast path.
#[derive(Debug, Clone)]
pub struct NumaCpuAllocator {
    numa_node: usize,
    bind_numa: bool,
}

impl NumaCpuAllocator {
    /// Construct an allocator for NUMA node `numa_node`. Enables `mbind`
    /// automatically when the host reports multiple online NUMA nodes.
    pub fn for_node(numa_node: usize) -> Self {
        let bind_numa = cfg!(target_os = "linux") && crate::cpu_profile::CpuNodeProfile::online_numa_nodes().len() > 1;
        Self { numa_node, bind_numa }
    }

    /// Construct with explicit NUMA binding toggle (useful in tests).
    pub fn with_numa_binding(numa_node: usize, bind_numa: bool) -> Self {
        Self { numa_node, bind_numa }
    }

    pub fn numa_node(&self) -> usize {
        self.numa_node
    }
}

impl Allocator for NumaCpuAllocator {
    fn _alloc(&self, req: &AllocSpec<'_>, _zero: bool) -> Result<Box<dyn Storage>> {
        if self.bind_numa && req.size >= NUMA_MMAP_MIN_BYTES {
            let node = u32::try_from(self.numa_node).unwrap_or(0);
            Ok(Box::new(CpuStorage::new_zeroed_on_numa(req.size, req.spec.cpu_access, node)))
        } else {
            Ok(Box::new(CpuStorage::new_zeroed(req.size, req.spec.cpu_access)))
        }
    }

    fn _copyin(&self, dest: &dyn Storage, dest_off: usize, src: &[u8]) -> Result<()> {
        CpuAllocator._copyin(dest, dest_off, src)
    }

    fn _copyout(&self, dest: &mut [u8], src: &dyn Storage, src_off: usize) -> Result<()> {
        CpuAllocator._copyout(dest, src, src_off)
    }

    fn _transfer(
        &self,
        dest: &dyn Storage,
        dest_off: usize,
        src: &dyn Storage,
        src_off: usize,
        sz: usize,
    ) -> Result<()> {
        CpuAllocator._transfer(dest, dest_off, src, src_off, sz)
    }

    fn name(&self) -> &str {
        "CPU"
    }

    fn device_spec(&self) -> svod_dtype::DeviceSpec {
        svod_dtype::DeviceSpec::cpu_node(self.numa_node)
    }
}

/// DISK allocator using memory-mapped files.
/// Read-only — cannot execute kernels. Data is transferred via COPY.
#[derive(Debug, Clone)]
pub struct DiskAllocator {
    path: std::path::PathBuf,
}

impl DiskAllocator {
    pub fn new(path: std::path::PathBuf) -> Self {
        Self { path }
    }
}

impl Allocator for DiskAllocator {
    fn _alloc(&self, req: &AllocSpec<'_>, _zero: bool) -> Result<Box<dyn Storage>> {
        let file = std::fs::File::open(&self.path).map_err(|e| crate::Error::CopyFailed {
            reason: format!("DISK: failed to open {}: {e}", self.path.display()),
        })?;
        let file_size = file
            .metadata()
            .map_err(|e| crate::Error::CopyFailed {
                reason: format!("DISK: failed to read metadata for {}: {e}", self.path.display()),
            })?
            .len() as usize;
        if req.size > file_size {
            return Err(crate::Error::CopyFailed {
                reason: format!(
                    "DISK: requested {} bytes but {} is only {file_size} bytes",
                    req.size,
                    self.path.display()
                ),
            });
        }
        let mmap = unsafe { memmap2::Mmap::map(&file) }.map_err(|e| crate::Error::CopyFailed {
            reason: format!("DISK: mmap failed for {}: {e}", self.path.display()),
        })?;
        Ok(Box::new(MmapStorage::new(mmap, req.size)))
    }

    fn _copyout(&self, dest: &mut [u8], src: &dyn Storage, src_off: usize) -> Result<()> {
        let Some(mmap) = src.as_any().downcast_ref::<MmapStorage>() else {
            return UnsupportedSnafu { op: "copyout" }.fail();
        };
        dest.copy_from_slice(&mmap.data[src_off..src_off + dest.len()]);
        Ok(())
    }

    fn _copyin(&self, _dest: &dyn Storage, _dest_off: usize, _src: &[u8]) -> Result<()> {
        // DISK is read-only: never write through the mmap.
        Err(crate::Error::CopyFailed { reason: "DISK device is read-only: copyin not supported".into() })
    }

    fn name(&self) -> &str {
        "DISK"
    }

    fn device_spec(&self) -> svod_dtype::DeviceSpec {
        svod_dtype::DeviceSpec::disk(&self.path)
    }
}

/// Storage handed out through [`Allocator::alloc`] and not yet freed, and
/// storage held for reuse. The observation point for a device's memory: a
/// `allocated_bytes` that does not return to its baseline after a model is
/// dropped is a leak, a `pooled_bytes` that only grows is retention.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct AllocatorStats {
    /// Handed out and not yet freed.
    pub allocated_bytes: usize,
    /// Freed and held for reuse.
    pub pooled_bytes: usize,
    /// Buffers held for reuse.
    pub pool_entries: usize,
}

/// The bytes the pool may hold for reuse: `SVOD_POOL_BUDGET_MB` in MiB (0 keeps
/// nothing), 1 GiB when unset or unparsable.
fn default_budget() -> usize {
    const MIB: usize = 1024 * 1024;
    match std::env::var("SVOD_POOL_BUDGET_MB") {
        Ok(mb) => match mb.trim().parse::<usize>() {
            Ok(mb) => mb.saturating_mul(MIB),
            Err(error) => {
                tracing::warn!(%mb, %error, "SVOD_POOL_BUDGET_MB is not a number of MiB; using 1024");
                1024 * MIB
            }
        },
        Err(_) => 1024 * MIB,
    }
}

/// Device memory pool: freed storage is recycled by size under a byte budget,
/// so a workload's shape churn does not pin device memory.
///
/// - `free` only pushes: no fence, no ioctl, no wait, no synchronous drop.
///   Reuse is gated when an entry is handed out again via
///   [`Storage::fence_reuse`] and [`Storage::try_zero_in_place`].
/// - A request takes the smallest free block of its spec that fits, as PyTorch's
///   block pool does, but never one more than twice its size: distinct sizes do
///   not strand, and a large block is not spent on a small one. Nothing is
///   rounded, so a block always holds exactly what the backend allocated.
/// - `free` never evicts, since a backend release can wait on the device. The
///   allocation path does, with hysteresis: past the budget, the least recently
///   freed entries go until the pool is back under half of it. When the backend
///   itself cannot allocate (`Error::is_out_of_memory`), the ladder is: release
///   the older half and retry, then everything and retry, then the error.
#[derive(Debug)]
pub(crate) struct BufferPool {
    inner: Arc<dyn Allocator>,
    state: Mutex<PoolState>,
    budget: usize,
    name: String,
}

type FreeBuckets = BTreeMap<usize, VecDeque<(u64, Box<dyn Storage>)>>;

type ShapeDTypeKey = (SmallVec<[usize; 4]>, DType);

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct PoolKey {
    spec: BufferSpec,
    /// Populated only for non-viewable handle allocators (`!supports_views()`)
    /// so layout-typed handles (e.g. ANE `IOSurface`) are never recycled across
    /// mismatched `(shape, dtype)`.
    shape_dtype: Option<ShapeDTypeKey>,
}

fn storage_addr(storage: &dyn Storage) -> usize {
    (storage as *const dyn Storage) as *const () as usize
}

#[derive(Debug, Default)]
struct PoolState {
    /// Freed storage by pool key, then size in bytes, least recently freed first.
    free: HashMap<PoolKey, FreeBuckets>,
    /// Live `(shape, dtype)` for handed-out storages of non-viewable allocators,
    /// keyed by the boxed storage's stable heap data pointer.
    live_layouts: HashMap<usize, ShapeDTypeKey>,
    stats: AllocatorStats,
    /// A logical clock stamping entries as they are freed, for "least recently
    /// freed".
    tick: u64,
}

impl BufferPool {
    pub fn new(inner: Arc<dyn Allocator>) -> Self {
        Self::with_budget(inner, default_budget())
    }

    pub fn with_budget(inner: Arc<dyn Allocator>, budget: usize) -> Self {
        let name = inner.name().to_string();
        Self { inner, state: Mutex::new(PoolState::default()), budget, name }
    }

    fn pool_key(&self, req: &AllocSpec<'_>) -> PoolKey {
        if self.inner.supports_views() {
            PoolKey { spec: req.spec, shape_dtype: None }
        } else {
            PoolKey { spec: req.spec, shape_dtype: Some((SmallVec::from_slice(req.shape), req.dtype.clone())) }
        }
    }

    fn record_live_layout(&self, storage: &dyn Storage, req: &AllocSpec<'_>) {
        if !self.inner.supports_views() {
            self.state
                .lock()
                .live_layouts
                .insert(storage_addr(storage), (SmallVec::from_slice(req.shape), req.dtype.clone()));
        }
    }

    /// For viewable allocators: the smallest free block of `req.spec` that fits
    /// `req.size` up to `2 * req.size`. For non-viewable handle allocators:
    /// requires exact `(spec, size, shape, dtype)` match.
    fn pop(&self, req: &AllocSpec<'_>) -> Option<Box<dyn Storage>> {
        let key = self.pool_key(req);
        let mut state = self.state.lock();
        let blocks = state.free.get_mut(&key)?;
        let capacity = if self.inner.supports_views() {
            *blocks
                .range(req.size..)
                .take_while(|(capacity, _)| **capacity <= req.size.saturating_mul(2))
                .next()
                .map(|(c, _)| c)?
        } else {
            blocks.contains_key(&req.size).then_some(req.size)?
        };
        let (_, storage) = blocks.get_mut(&capacity)?.pop_front()?;
        if blocks[&capacity].is_empty() {
            blocks.remove(&capacity);
        }
        if blocks.is_empty() {
            state.free.remove(&key);
        }
        state.stats.pooled_bytes -= capacity;
        state.stats.pool_entries -= 1;
        Some(storage)
    }

    fn account(&self, size: usize) {
        self.state.lock().stats.allocated_bytes += size;
    }

    /// Release pooled entries, least recently freed first, while `cont` holds
    /// on the shrinking pool. The backend drops run outside the lock: a
    /// release can wait on the device.
    fn evict_while(&self, mut cont: impl FnMut(&PoolState) -> bool) {
        let drained = {
            let mut state = self.state.lock();
            let mut drained = Vec::new();
            // A plain loop: a `while let` chain would keep the scan's borrow of
            // the map alive across the body's mutation of it.
            loop {
                if !cont(&state) {
                    break;
                }
                let oldest = state
                    .free
                    .iter()
                    .flat_map(|(key, classes)| {
                        classes.iter().filter_map(move |(capacity, entries)| {
                            entries.front().map(|(tick, _)| (*tick, key.clone(), *capacity))
                        })
                    })
                    .min_by_key(|(tick, _, _)| *tick);
                let Some((_, key, capacity)) = oldest else { break };
                let Some((_, storage)) =
                    state.free.get_mut(&key).and_then(|c| c.get_mut(&capacity)).and_then(|q| q.pop_front())
                else {
                    break;
                };
                if state.free[&key][&capacity].is_empty() {
                    state.free.get_mut(&key).unwrap().remove(&capacity);
                }
                if state.free[&key].is_empty() {
                    state.free.remove(&key);
                }
                state.stats.pooled_bytes -= capacity;
                state.stats.pool_entries -= 1;
                drained.push((storage, capacity, key.spec));
            }
            drained
        };
        for (storage, capacity, spec) in drained {
            self.inner.free(storage, capacity, &spec);
        }
    }

    /// Release everything: order does not matter, so drain the maps outright
    /// rather than paying `evict_while`'s scan per entry.
    fn drain(&self) {
        let drained: Vec<(Box<dyn Storage>, usize, BufferSpec)> = {
            let mut state = self.state.lock();
            let drained = std::mem::take(&mut state.free)
                .into_iter()
                .flat_map(|(key, blocks)| {
                    let spec = key.spec;
                    blocks.into_iter().flat_map(move |(capacity, entries)| {
                        entries.into_iter().map(move |(_, storage)| (storage, capacity, spec))
                    })
                })
                .collect();
            state.stats.pooled_bytes = 0;
            state.stats.pool_entries = 0;
            drained
        };
        for (storage, capacity, spec) in drained {
            self.inner.free(storage, capacity, &spec);
        }
    }

    /// Past the budget, back under half of it: the gap is the headroom before
    /// the next trim, so a workload at the budget does not pay a release per
    /// allocation. Runs after a request took what it could from the pool, so a
    /// block the request fits is never released in front of it.
    fn trim(&self) {
        if self.state.lock().stats.pooled_bytes > self.budget {
            self.evict_while(|state| state.stats.pooled_bytes > self.budget / 2);
        }
    }

    /// Run an allocation closure against the inner allocator with the OOM
    /// eviction ladder (release older half → retry → release all → retry).
    fn alloc_with_oom_ladder(
        &self,
        size: usize,
        mut allocate: impl FnMut() -> Result<Box<dyn Storage>>,
    ) -> Result<Box<dyn Storage>> {
        match allocate() {
            Ok(storage) => {
                self.account(size);
                Ok(storage)
            }
            // Only a device out of memory is worth releasing the pool for.
            Err(error) if !error.is_out_of_memory() => Err(error),
            Err(error) => {
                let half = self.state.lock().stats.pool_entries / 2;
                let mut released = 0;
                self.evict_while(|_| {
                    released += 1;
                    released <= half
                });
                if let Ok(storage) = allocate() {
                    self.account(size);
                    return Ok(storage);
                }
                self.empty_cache();
                allocate().inspect(|_| self.account(size)).map_err(|_| error)
            }
        }
    }

    /// A recycled storage, fenced and optionally re-zeroed. On failure, or when
    /// it cannot be re-zeroed in place, it is released back to the backend and
    /// a fresh allocation falls back through [`Self::alloc_with_oom_ladder`].
    /// Accounts `req.size` exactly once on every `Ok` path.
    fn recycled(&self, storage: Box<dyn Storage>, req: &AllocSpec<'_>, zero: bool) -> Result<Box<dyn Storage>> {
        let ready = match storage.fence_reuse() {
            Ok(()) if !zero => Ok(true),
            Ok(()) => storage.try_zero_in_place(),
            Err(error) => Err(error),
        };
        match ready {
            Ok(true) => {
                self.account(req.size);
                Ok(storage)
            }
            Ok(false) => {
                let capacity = storage.size();
                self.inner.free(storage, capacity, &req.spec);
                self.alloc_with_oom_ladder(req.size, || self.inner.alloc(req, zero))
            }
            Err(error) => {
                let capacity = storage.size();
                self.inner.free(storage, capacity, &req.spec);
                Err(error)
            }
        }
    }
}

impl Drop for BufferPool {
    fn drop(&mut self) {
        self.empty_cache();
    }
}

impl Allocator for BufferPool {
    fn alloc(&self, req: &AllocSpec<'_>, zero: bool) -> Result<Box<dyn Storage>> {
        let storage = if let Some(storage) = self.pop(req) {
            let storage = self.recycled(storage, req, zero)?;
            self.trim();
            storage
        } else {
            self.trim();
            self.alloc_with_oom_ladder(req.size, || self.inner.alloc(req, zero))?
        };
        self.record_live_layout(storage.as_ref(), req);
        Ok(storage)
    }

    fn free(&self, storage: Box<dyn Storage>, size: usize, options: &BufferSpec) {
        // Keyed by what the backend holds: a block recycled for a smaller request
        // keeps its full size for the next one.
        let capacity = storage.size();
        let shape_dtype = {
            let mut state = self.state.lock();
            debug_assert!(state.stats.allocated_bytes >= size, "freeing {size} bytes never handed out through alloc");
            state.stats.allocated_bytes = state.stats.allocated_bytes.saturating_sub(size);
            if self.inner.supports_views() { None } else { state.live_layouts.remove(&storage_addr(storage.as_ref())) }
        };
        // A zero-size block is nothing to recycle, and would be invisible to
        // the budget. Non-viewable handles without a tracked layout also bypass
        // pooling so they can never be handed out to a mismatched shape/dtype.
        if capacity == 0 || (!self.inner.supports_views() && shape_dtype.is_none()) {
            return self.inner.free(storage, capacity, options);
        }
        let mut state = self.state.lock();
        state.tick += 1;
        let tick = state.tick;
        let key = PoolKey { spec: *options, shape_dtype };
        state.free.entry(key).or_default().entry(capacity).or_default().push_back((tick, storage));
        state.stats.pooled_bytes += capacity;
        state.stats.pool_entries += 1;
    }

    fn alloc_direct(&self, req: &AllocSpec<'_>, zero: bool) -> Result<Box<dyn Storage>> {
        self.inner.alloc_direct(req, zero)
    }

    fn stats(&self) -> AllocatorStats {
        self.state.lock().stats
    }

    fn empty_cache(&self) {
        self.drain();
    }

    // The decorator forwards the backend hooks to the wrapped allocator.
    fn _alloc(&self, req: &AllocSpec<'_>, zero: bool) -> Result<Box<dyn Storage>> {
        self.inner._alloc(req, zero)
    }

    fn _copyin(&self, dest: &dyn Storage, dest_off: usize, src: &[u8]) -> Result<()> {
        self.inner._copyin(dest, dest_off, src)
    }

    fn _copyout(&self, dest: &mut [u8], src: &dyn Storage, src_off: usize) -> Result<()> {
        self.inner._copyout(dest, src, src_off)
    }

    fn _transfer(
        &self,
        dest: &dyn Storage,
        dest_off: usize,
        src: &dyn Storage,
        src_off: usize,
        sz: usize,
    ) -> Result<()> {
        self.inner._transfer(dest, dest_off, src, src_off, sz)
    }

    fn replicate_storage(
        &self,
        src: &dyn Storage,
        req: &AllocSpec<'_>,
        copy_contents: bool,
    ) -> Result<Box<dyn Storage>> {
        self.trim();
        let storage = self.alloc_with_oom_ladder(req.size, || self.inner.replicate_storage(src, req, copy_contents))?;
        self.record_live_layout(storage.as_ref(), req);
        Ok(storage)
    }

    fn supports_foreign_copy_from(&self, src_device: &svod_dtype::DeviceSpec) -> bool {
        self.inner.supports_foreign_copy_from(src_device)
    }

    fn supports_foreign_copy_to(&self, dst_device: &svod_dtype::DeviceSpec) -> bool {
        self.inner.supports_foreign_copy_to(dst_device)
    }

    fn try_copy_from_foreign(
        &self,
        dst: &dyn Storage,
        dst_off: usize,
        src: &dyn Storage,
        src_off: usize,
        size: usize,
    ) -> Result<bool> {
        self.inner.try_copy_from_foreign(dst, dst_off, src, src_off, size)
    }

    fn try_copy_to_foreign(
        &self,
        dst: &dyn Storage,
        dst_off: usize,
        src: &dyn Storage,
        src_off: usize,
        size: usize,
    ) -> Result<bool> {
        self.inner.try_copy_to_foreign(dst, dst_off, src, src_off, size)
    }

    fn supports_views(&self) -> bool {
        self.inner.supports_views()
    }

    fn synchronize(&self) -> Result<()> {
        self.inner.synchronize()
    }

    fn name(&self) -> &str {
        &self.name
    }

    fn device_spec(&self) -> svod_dtype::DeviceSpec {
        self.inner.device_spec()
    }

    fn supports_device_local(&self) -> bool {
        self.inner.supports_device_local()
    }
}
