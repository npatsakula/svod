use std::alloc::Layout;
use std::cell::UnsafeCell;
use std::collections::{BTreeMap, VecDeque};
use std::ops::{Deref, DerefMut};
use std::ptr::NonNull;
use std::sync::Mutex;

use crate::error::*;

/// 64-byte aligned buffer for SIMD operations (covers SSE/AVX/AVX-512).
///
/// The C codegen emits vector types with alignment attributes (e.g. `aligned(32)` for
/// `double4`). Clang then generates aligned load/store instructions (`vmovaps`) that
/// segfault on unaligned pointers. This buffer guarantees all allocations are
/// 64-byte aligned to satisfy any current SIMD width.
pub struct AlignedBuffer {
    ptr: NonNull<u8>,
    len: usize,
}

const BUFFER_ALIGN: usize = 64;

impl AlignedBuffer {
    pub fn new_zeroed(size: usize) -> Self {
        if size == 0 {
            return Self { ptr: NonNull::dangling(), len: 0 };
        }
        let layout = Layout::from_size_align(size, BUFFER_ALIGN).expect("invalid buffer layout");
        let ptr = unsafe { std::alloc::alloc_zeroed(layout) };
        let ptr = NonNull::new(ptr).unwrap_or_else(|| std::alloc::handle_alloc_error(layout));
        Self { ptr, len: size }
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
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
            let layout = Layout::from_size_align(self.len, BUFFER_ALIGN).unwrap();
            unsafe { std::alloc::dealloc(self.ptr.as_ptr(), layout) };
        }
    }
}

/// Opaque handle to device memory.
///
/// # Safety
///
/// `RawBuffer` uses `UnsafeCell` for interior mutability without locking overhead.
/// Thread safety is guaranteed at a higher level by the scheduler:
///
/// 1. **Allocation**: `OnceLock` in `BufferData` ensures single initialization
/// 2. **Buffer Access**: The scheduler guarantees exclusive access to each buffer
///    during kernel execution - no two kernels access the same buffer concurrently
/// 3. **Kernel Execution**: Raw pointers passed to JIT code; Rust doesn't access
///    buffer data during execution
///
/// Buffer synchronization is the scheduler's responsibility, not the buffer's.
pub enum RawBuffer {
    Cpu {
        data: UnsafeCell<AlignedBuffer>,
        cpu_accessible: bool,
    },
    /// Memory-mapped file region (read-only). Used by DISK device.
    Mmap {
        data: memmap2::Mmap,
        size: usize,
    },
    /// AMD GPU VRAM/GTT buffer allocated via KFD ioctls.
    ///
    /// `gpu_addr` is the GPU virtual address that kernels see in their
    /// kernarg slot. `host_ptr` is `Some(_)` only when `cpu_accessible`; the
    /// pointer is a host-side mmap of the same buffer, suitable for memcpy.
    /// `handle` is KFD's opaque allocation handle, used for the matching
    /// free/unmap ioctls. `device` keeps the underlying KFD/DRM fds alive
    /// for the lifetime of the buffer.
    AmdDevice {
        gpu_addr: u64,
        host_ptr: Option<std::ptr::NonNull<u8>>,
        size: usize,
        handle: u64,
        device: std::sync::Arc<crate::amd::AmdDevice>,
        /// Device VRAM, whose host stores pass HDP; else uncached GTT.
        vram: bool,
    },
    /// Metal buffer with `MTLResourceStorageModeShared` storage.
    ///
    /// `contents` is the host mapping of the same unified-memory allocation:
    /// what the CPU memcpys through and, plus the view offset, what
    /// `Buffer::as_raw_ptr` hands to `Program::execute`, which resolves it back
    /// to `(MTLBuffer, offset)` through the device's pointer registry.
    Metal {
        buffer: crate::metal::objc::ObjcId,
        contents: std::ptr::NonNull<u8>,
        size: usize,
        device: std::sync::Arc<crate::metal::MetalDevice>,
    },
    /// CUDA allocation. `device_ptr` is what kernels receive in their kernarg
    /// slot; `host_ptr` is `Some` for managed and pinned memory (`memory`
    /// says which), the CPU side of the same allocation.
    Cuda {
        device_ptr: u64,
        host_ptr: Option<std::ptr::NonNull<u8>>,
        size: usize,
        memory: crate::cuda::CudaMemory,
        device: std::sync::Arc<crate::cuda::CudaDevice>,
    },
    /// Ascend device storage. It is never host-accessible: copies use CANN's
    /// pinned staging buffer on the device's sole in-order stream.
    Ascend {
        device_ptr: u64,
        size: usize,
        device: std::sync::Arc<crate::ascend::AscendDevice>,
    },
}

// SAFETY: RawBuffer access is synchronized by the scheduler at a higher level.
// See RawBuffer documentation for detailed safety invariants.
unsafe impl Send for RawBuffer {}
unsafe impl Sync for RawBuffer {}

impl RawBuffer {
    /// Free this buffer's GPU-side backing if it's an AMD device buffer.
    ///
    /// `AmdAllocator::_free` consumes the buffer via destructure; for
    /// containers that hold `RawBuffer` directly without going through the
    /// allocator (queue rings / GART / EOP / ctx-save / pm4_ibs and kernarg
    /// arenas), this method is the cleanup hook. Internal to the crate so
    /// only owners that know their resource is AMD-device-backed call it.
    pub(crate) fn free_amd_device_in_place(&self) {
        if let RawBuffer::AmdDevice { gpu_addr, size, handle, device, .. } = self {
            if std::thread::panicking() {
                tracing::warn!(gpu_addr, size, "quarantining AMD allocation during panic unwind");
                return;
            }
            if device.core().poison_error().is_some() {
                tracing::warn!(gpu_addr, size, "quarantining AMD allocation referenced by a poisoned device");
                return;
            }
            device.core().iface().free_raw(*gpu_addr, *size, *handle);
        }
    }
}

/// Construction guard for an AMD allocation before ownership is transferred to
/// a long-lived object. Ordinary failures reclaim it; poisoned devices retain
/// the mapping through `free_amd_device_in_place`'s quarantine policy.
pub(crate) struct AmdBufferGuard(Option<RawBuffer>);

impl AmdBufferGuard {
    pub(crate) fn new(buffer: RawBuffer) -> Self {
        Self(Some(buffer))
    }

    pub(crate) fn buffer(&self) -> &RawBuffer {
        self.0.as_ref().expect("AMD buffer guard already disarmed")
    }

    pub(crate) fn into_inner(mut self) -> RawBuffer {
        self.0.take().expect("AMD buffer guard already disarmed")
    }
}

impl Drop for AmdBufferGuard {
    fn drop(&mut self) {
        if let Some(buffer) = self.0.as_ref() {
            buffer.free_amd_device_in_place();
        }
    }
}

// UnsafeCell doesn't implement Debug, so we implement it manually
impl std::fmt::Debug for RawBuffer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            RawBuffer::Cpu { cpu_accessible, .. } => {
                f.debug_struct("Cpu").field("cpu_accessible", cpu_accessible).finish_non_exhaustive()
            }
            RawBuffer::Mmap { size, .. } => f.debug_struct("Mmap").field("size", size).finish_non_exhaustive(),
            RawBuffer::AmdDevice { gpu_addr, size, host_ptr, .. } => f
                .debug_struct("AmdDevice")
                .field("gpu_addr", gpu_addr)
                .field("size", size)
                .field("cpu_accessible", &host_ptr.is_some())
                .finish_non_exhaustive(),
            RawBuffer::Metal { contents, size, .. } => {
                f.debug_struct("Metal").field("contents", contents).field("size", size).finish_non_exhaustive()
            }
            RawBuffer::Cuda { device_ptr, size, memory, .. } => f
                .debug_struct("Cuda")
                .field("device_ptr", &format_args!("{device_ptr:#x}"))
                .field("size", size)
                .field("memory", memory)
                .finish_non_exhaustive(),
            RawBuffer::Ascend { device_ptr, size, .. } => f
                .debug_struct("Ascend")
                .field("device_ptr", &format_args!("{device_ptr:#x}"))
                .field("size", size)
                .finish_non_exhaustive(),
        }
    }
}

impl RawBuffer {
    /// Get the size of the buffer in bytes.
    pub fn size(&self) -> usize {
        // SAFETY: Reading .len() doesn't alias with content access and is immutable after allocation
        match self {
            RawBuffer::Cpu { data, .. } => unsafe { (&*data.get()).len() },
            RawBuffer::Mmap { size, .. } => *size,
            RawBuffer::AmdDevice { size, .. } => *size,
            RawBuffer::Metal { size, .. } => *size,
            RawBuffer::Cuda { size, .. } => *size,
            RawBuffer::Ascend { size, .. } => *size,
        }
    }

    /// Get whether this buffer is CPU-accessible.
    pub fn cpu_accessible(&self) -> bool {
        match self {
            RawBuffer::Cpu { cpu_accessible, .. } => *cpu_accessible,
            RawBuffer::Mmap { .. } => true,
            RawBuffer::AmdDevice { host_ptr, .. } => host_ptr.is_some(),
            RawBuffer::Metal { .. } => true,
            RawBuffer::Cuda { host_ptr, .. } => host_ptr.is_some(),
            RawBuffer::Ascend { .. } => false,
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
#[cfg_attr(feature = "proptest", derive(proptest_derive::Arbitrary))]
pub struct BufferSpec {
    /// GTT-coherent uncached memory. Distinct cache type
    /// from VRAM — can't be reused as cached.
    pub uncached: bool,
    /// CPU-accessible mapping.
    ///
    /// CPU allocator: always honored (host memory is always accessible).
    /// AMD allocator: adds a host BAR mmap (`host_ptr: Some`).
    /// Metal allocator: always honored (shared storage mode).
    /// Ascend allocator: storage remains device-only; host access uses staged copies.
    pub cpu_access: bool,
    /// Host (GTT/userptr) memory rather than device VRAM.
    pub host: bool,
}

impl Default for BufferSpec {
    fn default() -> Self {
        Self { uncached: false, cpu_access: true, host: false }
    }
}

/// Device memory allocator: the public `alloc`/`free` are thin wrappers over
/// the runtime-implemented `_alloc`/`_free`; copy/transfer/offset/map are
/// overridable hooks that default to "unsupported".
///
/// Object-safe (used as `Arc<dyn Allocator>`): the opaque is the single
/// [`RawBuffer`] enum, so copy hooks take `&RawBuffer` + an explicit byte
/// offset (the view offset lives on [`crate::Buffer`], not on `RawBuffer`).
pub trait Allocator: Send + Sync + std::fmt::Debug {
    /// Allocate `size` bytes. `zero` requests zero-initialized memory (a Svod
    /// extension applied on top of `_alloc`, not part of the cache key).
    fn alloc(&self, size: usize, options: &BufferSpec, zero: bool) -> Result<RawBuffer> {
        self._alloc(size, options, zero)
    }

    /// Free a buffer. `size` is the size it was handed out at; a pool keys by
    /// it, the base allocator ignores it and just releases the handle. The
    /// `RawBuffer` is consumed (and dropped) here.
    fn free(&self, buffer: RawBuffer, size: usize, options: &BufferSpec) {
        let _ = size;
        self._free(buffer, options);
    }

    /// Allocate storage straight from the backend, never recycled: for device
    /// infrastructure whose lifetime the backend itself must see (code objects,
    /// queue and signal rings). Free it with [`Allocator::free_direct`]; it is
    /// outside [`Allocator::stats`]. Forwarded through every decorator, so it
    /// stays direct under a pool.
    fn alloc_direct(&self, size: usize, options: &BufferSpec, zero: bool) -> Result<RawBuffer> {
        self._alloc(size, options, zero)
    }

    /// Free storage from [`Allocator::alloc_direct`], straight to the backend.
    fn free_direct(&self, buffer: RawBuffer, _size: usize, options: &BufferSpec) {
        self._free(buffer, options);
    }

    /// Storage handed out through [`Allocator::alloc`] and not yet freed, and
    /// storage held for reuse.
    fn stats(&self) -> AllocatorStats {
        AllocatorStats::default()
    }

    /// Release every buffer held for reuse through the backend.
    fn empty_cache(&self) {}

    /// Backend allocation.
    fn _alloc(&self, size: usize, options: &BufferSpec, zero: bool) -> Result<RawBuffer>;

    /// Backend free. Default drops the `RawBuffer` (CPU/host memory frees via
    /// `Drop`); device backends override to release driver handles.
    fn _free(&self, _buffer: RawBuffer, _options: &BufferSpec) {}

    /// Copy host bytes into `dest[dest_off..dest_off+src.len()]`.
    fn _copyin(&self, _dest: &RawBuffer, _dest_off: usize, _src: &[u8]) -> Result<()> {
        UnsupportedSnafu { op: "copyin" }.fail()
    }

    /// Copy `src[src_off..src_off+dest.len()]` out into host bytes.
    fn _copyout(&self, _dest: &mut [u8], _src: &RawBuffer, _src_off: usize) -> Result<()> {
        UnsupportedSnafu { op: "copyout" }.fail()
    }

    /// Same-device copy of `sz` bytes.
    fn _transfer(
        &self,
        _dest: &RawBuffer,
        _dest_off: usize,
        _src: &RawBuffer,
        _src_off: usize,
        _sz: usize,
    ) -> Result<()> {
        UnsupportedSnafu { op: "transfer" }.fail()
    }

    /// Mint a sub-buffer view (for cross-device base views).
    fn _offset(&self, _buf: &RawBuffer, _size: usize, _offset: usize) -> Result<RawBuffer> {
        UnsupportedSnafu { op: "offset" }.fail()
    }

    /// Map a foreign buffer into this device's address space.
    fn _map(&self, _buf: &RawBuffer) -> Result<RawBuffer> {
        UnsupportedSnafu { op: "map" }.fail()
    }

    /// Unmap a previously mapped buffer.
    fn _unmap(&self, _mb: &RawBuffer) {}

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
    fn _alloc(&self, size: usize, options: &BufferSpec, _zero: bool) -> Result<RawBuffer> {
        // `AlignedBuffer::new_zeroed` always zeroes, so `_zero` is implicitly
        // satisfied on CPU regardless of the flag.
        let data = AlignedBuffer::new_zeroed(size);
        Ok(RawBuffer::Cpu { data: UnsafeCell::new(data), cpu_accessible: options.cpu_access })
    }

    fn _copyin(&self, dest: &RawBuffer, dest_off: usize, src: &[u8]) -> Result<()> {
        match dest {
            RawBuffer::Cpu { data, .. } => {
                // SAFETY: scheduler guarantees exclusive access during buffer ops.
                let buf = unsafe { &mut *data.get() };
                buf[dest_off..dest_off + src.len()].copy_from_slice(src);
                Ok(())
            }
            other => unreachable!("CpuAllocator::_copyin on non-CPU buffer: {other:?}"),
        }
    }

    fn _copyout(&self, dest: &mut [u8], src: &RawBuffer, src_off: usize) -> Result<()> {
        match src {
            RawBuffer::Cpu { data, .. } => {
                // SAFETY: scheduler guarantees no concurrent writes during buffer ops.
                let buf = unsafe { &*data.get() };
                dest.copy_from_slice(&buf[src_off..src_off + dest.len()]);
                Ok(())
            }
            other => unreachable!("CpuAllocator::_copyout on non-CPU buffer: {other:?}"),
        }
    }

    fn _transfer(&self, dest: &RawBuffer, dest_off: usize, src: &RawBuffer, src_off: usize, sz: usize) -> Result<()> {
        match (dest, src) {
            (RawBuffer::Cpu { data: dst, .. }, RawBuffer::Cpu { data: src, .. }) => {
                if std::ptr::eq(dst, src) {
                    // Avoid creating aliased references when two buffer
                    // handles share the same allocation.
                    let buf = unsafe { &mut *dst.get() };
                    buf.copy_within(src_off..src_off + sz, dest_off);
                    return Ok(());
                }
                // SAFETY: distinct allocations; scheduler guarantees exclusivity.
                let dst_buf = unsafe { &mut *dst.get() };
                let src_buf = unsafe { &*src.get() };
                dst_buf[dest_off..dest_off + sz].copy_from_slice(&src_buf[src_off..src_off + sz]);
                Ok(())
            }
            _ => UnsupportedSnafu { op: "transfer" }.fail(),
        }
    }

    fn name(&self) -> &str {
        "CPU"
    }

    fn device_spec(&self) -> svod_dtype::DeviceSpec {
        svod_dtype::DeviceSpec::Cpu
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
    fn _alloc(&self, size: usize, _options: &BufferSpec, _zero: bool) -> Result<RawBuffer> {
        let file = std::fs::File::open(&self.path).map_err(|e| crate::Error::CopyFailed {
            reason: format!("DISK: failed to open {}: {e}", self.path.display()),
        })?;
        let file_size = file
            .metadata()
            .map_err(|e| crate::Error::CopyFailed {
                reason: format!("DISK: failed to read metadata for {}: {e}", self.path.display()),
            })?
            .len() as usize;
        if size > file_size {
            return Err(crate::Error::CopyFailed {
                reason: format!("DISK: requested {size} bytes but {} is only {file_size} bytes", self.path.display()),
            });
        }
        let mmap = unsafe { memmap2::Mmap::map(&file) }.map_err(|e| crate::Error::CopyFailed {
            reason: format!("DISK: mmap failed for {}: {e}", self.path.display()),
        })?;
        Ok(RawBuffer::Mmap { data: mmap, size })
    }

    fn _copyout(&self, dest: &mut [u8], src: &RawBuffer, src_off: usize) -> Result<()> {
        match src {
            RawBuffer::Mmap { data, .. } => {
                dest.copy_from_slice(&data[src_off..src_off + dest.len()]);
                Ok(())
            }
            other => unreachable!("DiskAllocator::_copyout on non-Mmap buffer: {other:?}"),
        }
    }

    fn _copyin(&self, _dest: &RawBuffer, _dest_off: usize, _src: &[u8]) -> Result<()> {
        // DISK is read-only: never write through the mmap.
        Err(crate::Error::CopyFailed { reason: "DISK device is read-only: copyin not supported".into() })
    }

    fn name(&self) -> &str {
        "DISK"
    }

    fn device_spec(&self) -> svod_dtype::DeviceSpec {
        svod_dtype::DeviceSpec::Disk { path: self.path.clone() }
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
/// - `free` only pushes: no fence, no ioctl, no wait. Reuse is gated when an
///   entry is handed out again — its recorded producers are waited for first,
///   and it is re-zeroed on demand — as it always was.
/// - A request takes the smallest free block of its spec that fits, as PyTorch's
///   block pool does, but never one more than twice its size: distinct sizes do
///   not strand, and a large block is not spent on a small one. Nothing is
///   rounded, so a block always holds exactly what the backend allocated.
/// - `free` never evicts, since a backend release can wait on the device. The
///   allocation path does, with hysteresis: past the budget, the least recently
///   freed entries go until the pool is back under half of it. When the backend
///   itself cannot allocate, the ladder is: release the older half and retry,
///   then everything and retry, then the error.
#[derive(Debug)]
pub(crate) struct BufferPool {
    inner: Box<dyn Allocator>,
    state: Mutex<PoolState>,
    budget: usize,
    name: String,
}

#[derive(Debug, Default)]
struct PoolState {
    /// Freed storage by spec, then size in bytes, least recently freed first.
    free: BTreeMap<BufferSpec, BTreeMap<usize, VecDeque<(u64, RawBuffer)>>>,
    stats: AllocatorStats,
    /// A logical clock stamping entries as they are freed, for "least recently
    /// freed".
    tick: u64,
}

impl BufferPool {
    pub fn new(inner: Box<dyn Allocator>) -> Self {
        Self::with_budget(inner, default_budget())
    }

    pub fn with_budget(inner: Box<dyn Allocator>, budget: usize) -> Self {
        let name = inner.name().to_string();
        Self { inner, state: Mutex::new(PoolState::default()), budget, name }
    }

    /// The smallest free block of `spec` that fits `size`, if one is at most
    /// twice its size. The block keeps its own size, a lower bound on what the
    /// caller may use.
    fn pop(&self, spec: &BufferSpec, size: usize) -> Option<RawBuffer> {
        let mut state = self.state.lock().unwrap();
        let blocks = state.free.get_mut(spec)?;
        let capacity = *blocks
            .range(size..)
            .take_while(|(capacity, _)| **capacity <= size.saturating_mul(2))
            .next()
            .map(|(c, _)| c)?;
        let (_, buffer) = blocks.get_mut(&capacity)?.pop_front()?;
        if blocks[&capacity].is_empty() {
            blocks.remove(&capacity);
        }
        if blocks.is_empty() {
            state.free.remove(spec);
        }
        state.stats.pooled_bytes -= capacity;
        state.stats.pool_entries -= 1;
        Some(buffer)
    }

    fn account(&self, size: usize) {
        self.state.lock().unwrap().stats.allocated_bytes += size;
    }

    /// Release pooled entries, least recently freed first, while `cont` holds
    /// on the shrinking pool. The backend frees run outside the lock: a
    /// release can wait on the device.
    fn evict_while(&self, mut cont: impl FnMut(&PoolState) -> bool) {
        let drained = {
            let mut state = self.state.lock().unwrap();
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
                    .flat_map(|(spec, classes)| {
                        classes.iter().filter_map(move |(capacity, entries)| {
                            entries.front().map(|(tick, _)| (*tick, *spec, *capacity))
                        })
                    })
                    .min_by_key(|(tick, _, _)| *tick);
                let Some((_, spec, capacity)) = oldest else { break };
                let Some((_, buffer)) =
                    state.free.get_mut(&spec).and_then(|c| c.get_mut(&capacity)).and_then(|q| q.pop_front())
                else {
                    break;
                };
                if state.free[&spec][&capacity].is_empty() {
                    state.free.get_mut(&spec).unwrap().remove(&capacity);
                }
                if state.free[&spec].is_empty() {
                    state.free.remove(&spec);
                }
                state.stats.pooled_bytes -= capacity;
                state.stats.pool_entries -= 1;
                drained.push((buffer, capacity, spec));
            }
            drained
        };
        for (buffer, capacity, spec) in drained {
            self.inner.free(buffer, capacity, &spec);
        }
    }

    /// Release everything: order does not matter, so drain the maps outright
    /// rather than paying `evict_while`'s scan per entry.
    fn drain(&self) {
        let drained: Vec<(RawBuffer, usize, BufferSpec)> = {
            let mut state = self.state.lock().unwrap();
            let drained = std::mem::take(&mut state.free)
                .into_iter()
                .flat_map(|(spec, blocks)| {
                    blocks.into_iter().flat_map(move |(capacity, entries)| {
                        entries.into_iter().map(move |(_, buffer)| (buffer, capacity, spec))
                    })
                })
                .collect();
            state.stats.pooled_bytes = 0;
            state.stats.pool_entries = 0;
            drained
        };
        for (buffer, capacity, spec) in drained {
            self.inner.free(buffer, capacity, &spec);
        }
    }

    /// Past the budget, back under half of it: the gap is the headroom before
    /// the next trim, so a workload at the budget does not pay a release per
    /// allocation. Runs after a request took what it could from the pool, so a
    /// block the request fits is never released in front of it.
    fn trim(&self) {
        if self.state.lock().unwrap().stats.pooled_bytes > self.budget {
            self.evict_while(|state| state.stats.pooled_bytes > self.budget / 2);
        }
    }

    /// Re-zero a recycled buffer. Returns `Err` to signal "drop this buffer and
    /// allocate fresh instead" (device-only AMD VRAM, where a host memset is
    /// impossible until SDMA lands).
    fn zero_cached(&self, buffer: &RawBuffer) -> Result<bool> {
        // SAFETY: buffer just popped from the pool — no other references exist.
        match buffer {
            RawBuffer::Cpu { data, .. } => {
                unsafe { (*data.get()).fill(0) };
                Ok(true)
            }
            // DISK is read-only and never pooled (the registry hands out a
            // bare DiskAllocator), so this arm is unreachable in practice; if a
            // recycle ever routed here, a host memset through the read-only mmap
            // is impossible — surface it instead of panicking.
            RawBuffer::Mmap { .. } => UnsupportedSnafu { op: "zero-init read-only DISK mmap" }.fail(),
            RawBuffer::AmdDevice { host_ptr: Some(ptr), size, gpu_addr, device, vram, .. } => {
                // This VA was just recycled from the pool: wait its recorded
                // producers (usually already retired via the pop fence) before
                // the host memset, which isn't ordered on the GPU timeline.
                device.core().wait_storage(*gpu_addr)?;
                unsafe { std::ptr::write_bytes(ptr.as_ptr(), 0, *size) };
                if *vram {
                    device.core().hdp().flush();
                }
                Ok(true)
            }
            RawBuffer::AmdDevice { host_ptr: None, .. } => Ok(false),
            RawBuffer::Metal { contents, size, device, .. } => {
                // A recycled buffer may still be read by in-flight kernels; the
                // host memset is not ordered on the GPU timeline.
                device.synchronize()?;
                unsafe { std::ptr::write_bytes(contents.as_ptr(), 0, *size) };
                Ok(true)
            }
            // A device-side memset on the copy lane, ordered after the
            // storage's in-flight producers; works for every CUDA memory kind.
            RawBuffer::Cuda { device_ptr, size, device, .. } => {
                device.zero(*device_ptr, (*size).max(1))?;
                Ok(true)
            }
            RawBuffer::Ascend { device_ptr, size, device } => {
                device.zero(*device_ptr, (*size).max(1))?;
                Ok(true)
            }
        }
    }

    /// A recycled buffer, fenced and optionally re-zeroed. On failure, or when
    /// it cannot be re-zeroed on the host, it goes back to the backend first.
    fn recycled(&self, buffer: RawBuffer, size: usize, options: &BufferSpec, zero: bool) -> Result<RawBuffer> {
        // A recycled VA may still be referenced by the previous owner's
        // in-flight kernels (`free` never drains). Fence on the storage's
        // recorded producers before handing it out — nearly free once
        // everything has retired.
        let fenced = match &buffer {
            RawBuffer::AmdDevice { gpu_addr, device, .. } => device.core().wait_storage(*gpu_addr),
            RawBuffer::Cuda { device_ptr, device, .. } => device.wait_storage(*device_ptr),
            RawBuffer::Ascend { device, .. } => device.synchronize(),
            _ => Ok(()),
        };
        let ready = match fenced {
            Ok(()) if !zero => Ok(true),
            Ok(()) => self.zero_cached(&buffer),
            Err(error) => Err(error),
        };
        match ready {
            Ok(true) => Ok(buffer),
            Ok(false) => {
                // Device-only buffer we can't memset on the host: free it and
                // allocate fresh rather than returning stale data.
                let capacity = buffer.size();
                self.inner.free(buffer, capacity, options);
                self.inner.alloc(size, options, zero)
            }
            Err(error) => {
                let capacity = buffer.size();
                self.inner.free(buffer, capacity, options);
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
    fn alloc(&self, size: usize, options: &BufferSpec, zero: bool) -> Result<RawBuffer> {
        if let Some(buffer) = self.pop(options, size) {
            let buffer = self.recycled(buffer, size, options, zero)?;
            self.account(size);
            self.trim();
            return Ok(buffer);
        }
        self.trim();
        match self.inner.alloc(size, options, zero) {
            Ok(buffer) => {
                self.account(size);
                Ok(buffer)
            }
            // Only a device out of memory is worth releasing the pool for.
            Err(error) if !error.is_out_of_memory() => Err(error),
            Err(error) => {
                // The pool may hold what the device lacks: the older half, then
                // everything, retrying after each.
                let half = self.state.lock().unwrap().stats.pool_entries / 2;
                let mut released = 0;
                self.evict_while(|_| {
                    released += 1;
                    released <= half
                });
                if let Ok(buffer) = self.inner.alloc(size, options, zero) {
                    self.account(size);
                    return Ok(buffer);
                }
                self.empty_cache();
                self.inner.alloc(size, options, zero).inspect(|_| self.account(size)).map_err(|_| error)
            }
        }
    }

    fn free(&self, buffer: RawBuffer, size: usize, options: &BufferSpec) {
        // Keyed by what the backend holds: a block recycled for a smaller request
        // keeps its full size for the next one.
        let capacity = buffer.size();
        {
            let mut state = self.state.lock().unwrap();
            debug_assert!(state.stats.allocated_bytes >= size, "freeing {size} bytes never handed out through alloc");
            state.stats.allocated_bytes = state.stats.allocated_bytes.saturating_sub(size);
        }
        // A zero-size block is nothing to recycle, and would be invisible to
        // the budget.
        if capacity == 0 {
            return self.inner.free(buffer, 0, options);
        }
        let mut state = self.state.lock().unwrap();
        state.tick += 1;
        let tick = state.tick;
        state.free.entry(*options).or_default().entry(capacity).or_default().push_back((tick, buffer));
        state.stats.pooled_bytes += capacity;
        state.stats.pool_entries += 1;
    }

    fn alloc_direct(&self, size: usize, options: &BufferSpec, zero: bool) -> Result<RawBuffer> {
        self.inner.alloc_direct(size, options, zero)
    }

    fn free_direct(&self, buffer: RawBuffer, size: usize, options: &BufferSpec) {
        self.inner.free_direct(buffer, size, options);
    }

    fn stats(&self) -> AllocatorStats {
        self.state.lock().unwrap().stats
    }

    fn empty_cache(&self) {
        self.drain();
    }

    // The decorator forwards the backend hooks to the wrapped allocator.
    fn _alloc(&self, size: usize, options: &BufferSpec, zero: bool) -> Result<RawBuffer> {
        self.inner._alloc(size, options, zero)
    }
    fn _free(&self, buffer: RawBuffer, options: &BufferSpec) {
        self.inner._free(buffer, options);
    }
    fn _copyin(&self, dest: &RawBuffer, dest_off: usize, src: &[u8]) -> Result<()> {
        self.inner._copyin(dest, dest_off, src)
    }
    fn _copyout(&self, dest: &mut [u8], src: &RawBuffer, src_off: usize) -> Result<()> {
        self.inner._copyout(dest, src, src_off)
    }
    fn _transfer(&self, dest: &RawBuffer, dest_off: usize, src: &RawBuffer, src_off: usize, sz: usize) -> Result<()> {
        self.inner._transfer(dest, dest_off, src, src_off, sz)
    }
    fn _offset(&self, buf: &RawBuffer, size: usize, offset: usize) -> Result<RawBuffer> {
        self.inner._offset(buf, size, offset)
    }
    fn _map(&self, buf: &RawBuffer) -> Result<RawBuffer> {
        self.inner._map(buf)
    }
    fn _unmap(&self, mb: &RawBuffer) {
        self.inner._unmap(mb);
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
