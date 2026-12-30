use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, OnceLock, Weak};

use smallvec::{SmallVec, smallvec};
use snafu::ResultExt;
use svod_dtype::DType;
use svod_dtype::ext::HasDType;

use crate::allocator::{AllocSpec, Allocator, BufferSpec, Storage};
use crate::error::{
    HostWriteLiveSnafu, ImmutableBufferSnafu, InvalidBoolBufferSnafu, InvalidViewSnafu, MisalignedHostWriteSnafu,
    NdarrayShapeSnafu, Result, SizeMismatchSnafu, TypeMismatchSnafu, UnsupportedSnafu,
};

mod host_write;

pub use host_write::HostWrite;

/// Global counter for unique buffer IDs.
///
/// Uses `AtomicU64` to generate unique IDs across threads.
/// IDs are monotonically increasing and never reused.
static BUFFER_ID_COUNTER: AtomicU64 = AtomicU64::new(0);

fn next_buffer_id() -> u64 {
    BUFFER_ID_COUNTER.fetch_add(1, Ordering::Relaxed)
}

/// Unique identifier for a buffer handle.
///
/// Distinct identity per view: each `Buffer` value carries its own `BufferId`,
/// including views — so two disjoint slices of a shared arena have different
/// ids and the parallel hazard model can treat them as independent. Use
/// [`Buffer::storage_id`] when storage-identity (rather than handle-identity)
/// matters.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct BufferId(pub u64);

/// Shared buffer data that can be referenced by multiple views.
#[derive(Debug)]
struct BufferData {
    /// Stable per-storage identifier minted when the underlying allocation
    /// is created. Distinct from the per-handle [`Buffer::id`]: every
    /// `Buffer` value (including views) gets a fresh handle id, but every
    /// view of one allocation shares the same `storage_id`. Used by code
    /// that needs storage identity (e.g. alias detection in the memory
    /// planner) without falling into the `Arc::as_ptr` aliasing trap.
    storage_id: BufferId,
    /// Lazily-initialized backing storage (lock-free after first allocation).
    raw: OnceLock<Box<dyn Storage>>,
    allocator: Arc<dyn Allocator>,
    /// Total size of the underlying allocation in bytes.
    total_size: usize,
    /// Allocation spec (the pool key alongside `total_size`).
    options: BufferSpec,
    /// Tensor shape hint of the base allocation (for non-linear allocators).
    shape: SmallVec<[usize; 4]>,
    /// Tensor dtype hint of the base allocation (for non-linear allocators).
    dtype: DType,
    /// Whether to zero-initialize on allocation. Threaded into `alloc` as a
    /// side argument rather than a `BufferSpec` field so it does not split the
    /// cache (see [`BufferSpec`]).
    zero_init: bool,
    /// One-way immutability seal for shared weight storages: host writes
    /// through any handle or view are refused once set (see
    /// [`Buffer::mark_immutable`]).
    immutable: AtomicBool,
    /// A [`HostWrite`] into this storage is live, through any handle or view.
    host_writer: AtomicBool,
    /// Storage wrapped externally via [`Buffer::from_storage`]: dropped directly
    /// instead of returning it to `allocator.free()` (so external DMA-BUF /
    /// ION / `AHardwareBuffer` / `IOSurface` handles never enter `BufferPool`).
    external: bool,
}

impl BufferData {
    fn new(
        allocator: Arc<dyn Allocator>,
        size: usize,
        options: BufferSpec,
        shape: SmallVec<[usize; 4]>,
        dtype: DType,
        zero_init: bool,
    ) -> Self {
        Self {
            storage_id: BufferId(next_buffer_id()),
            raw: OnceLock::new(),
            allocator,
            total_size: size,
            options,
            shape,
            dtype,
            zero_init,
            immutable: AtomicBool::new(false),
            host_writer: AtomicBool::new(false),
            external: false,
        }
    }

    fn from_external_storage(
        allocator: Arc<dyn Allocator>,
        storage: Box<dyn Storage>,
        options: BufferSpec,
        shape: SmallVec<[usize; 4]>,
        dtype: DType,
    ) -> Self {
        let total_size = storage.size();
        let raw = OnceLock::new();
        let _ = raw.set(storage);
        Self {
            storage_id: BufferId(next_buffer_id()),
            raw,
            allocator,
            total_size,
            options,
            shape,
            dtype,
            zero_init: false,
            immutable: AtomicBool::new(false),
            host_writer: AtomicBool::new(false),
            external: true,
        }
    }

    fn alloc_spec(&self) -> AllocSpec<'_> {
        AllocSpec::new(self.total_size, self.options, &self.shape, &self.dtype)
    }

    /// Ensure the buffer is allocated, allocating if necessary.
    /// Uses lock-free OnceLock for efficient repeated checks.
    fn ensure_allocated(&self) -> Result<()> {
        if self.raw.get().is_some() {
            return Ok(());
        }

        // Allocate - if another thread beat us, that's fine
        let req = self.alloc_spec();
        let storage = self.allocator.alloc(&req, self.zero_init)?;

        // Try to set - if another thread beat us, free this allocation
        if let Err(storage) = self.raw.set(storage) {
            self.allocator.free(storage, self.total_size, &self.options);
        }

        Ok(())
    }

    /// Check if the buffer is currently allocated.
    fn is_allocated(&self) -> bool {
        self.raw.get().is_some()
    }

    /// Get backing storage reference (buffer must be allocated).
    fn storage(&self) -> &dyn Storage {
        self.raw.get().expect("buffer not allocated").as_ref()
    }
}

impl Drop for BufferData {
    fn drop(&mut self) {
        // Return allocator-owned storage to the allocator; externally wrapped
        // storages drop directly without entering any allocator pool.
        if let Some(storage) = self.raw.take() {
            if self.external {
                drop(storage);
            } else {
                self.allocator.free(storage, self.total_size, &self.options);
            }
        }
    }
}

/// A device buffer that may be a view into another buffer.
///
/// Handle-identity (`id`) is per-`Buffer` value, including views — each view
/// produces a distinct identity. Storage-identity (the underlying
/// `Arc<BufferData>`) is shared between a buffer and its views; use
/// [`Buffer::storage_id`] to compare it.
#[derive(Debug, Clone)]
pub struct Buffer {
    /// Per-handle unique identifier. Views get fresh ids; storage is shared
    /// via `data` independently.
    id: BufferId,
    /// Shared data for the base allocation.
    data: Arc<BufferData>,
    /// Offset into the base buffer (in bytes).
    offset: usize,
    /// Size of this view (in bytes).
    size: usize,
    /// Data type of the buffer elements.
    dtype: DType,
    /// Shape of the tensor (stack-allocated for 0-4D tensors).
    shape: SmallVec<[usize; 4]>,
}

impl Buffer {
    /// A weak handle on this buffer's storage: alive while any handle — a
    /// tensor's node, a plan, a view — still holds it. What it observes is
    /// the last handle letting go; the allocator may then keep the memory
    /// for reuse before the backend sees it again.
    pub fn storage_weak(&self) -> StorageWeak {
        StorageWeak { data: Arc::downgrade(&self.data) }
    }

    /// Device which owns the underlying allocation.
    pub fn device_spec(&self) -> svod_dtype::DeviceSpec {
        self.data.allocator.device_spec()
    }

    /// Inspect the backing [`Storage`], allocating it lazily if needed.
    pub fn with_storage<R>(&self, f: impl FnOnce(&dyn Storage) -> R) -> Result<R> {
        self.ensure_allocated()?;
        Ok(f(self.data.storage()))
    }

    /// Inspect the backing [`Storage`] if it has already been allocated.
    pub fn with_allocated_storage<R>(&self, f: impl FnOnce(&dyn Storage) -> R) -> Option<R> {
        self.data.raw.get().map(|storage| f(storage.as_ref()))
    }

    /// Whether sub-buffer views (and TLSF arena packing) are legal on this
    /// buffer's allocator and storage.
    pub fn supports_views(&self) -> bool {
        self.data.allocator.supports_views() && self.data.raw.get().is_none_or(|storage| storage.supports_views())
    }

    /// Create a new buffer with lazy allocation (not zero-initialized).
    pub fn new(allocator: Arc<dyn Allocator>, dtype: DType, shape: Vec<usize>, options: BufferSpec) -> Self {
        Self::new_with_zero_init(allocator, dtype, shape, options, false)
    }

    /// Create a new buffer with lazy allocation, controlling zero-initialization.
    pub fn new_with_zero_init(
        allocator: Arc<dyn Allocator>,
        dtype: DType,
        shape: Vec<usize>,
        options: BufferSpec,
        zero_init: bool,
    ) -> Self {
        let size = dtype.bytes() * shape.iter().product::<usize>();
        let shape = SmallVec::from_vec(shape);
        Self {
            id: BufferId(next_buffer_id()),
            data: Arc::new(BufferData::new(allocator, size, options, shape.clone(), dtype.clone(), zero_init)),
            offset: 0,
            size,
            dtype,
            shape,
        }
    }

    /// Wrap externally allocated [`Storage`] (e.g., DMA-BUF, ION,
    /// `AHardwareBuffer`, or `IOSurface`) into a [`Buffer`] zero-copy.
    ///
    /// Validates `storage.size() >= expected_bytes` where
    /// `expected_bytes = product(shape) * dtype.bytes()`. The wrapped storage is
    /// considered immediately allocated (`is_allocated() == true`) and drops
    /// directly when the last handle drops without returning to `allocator`'s
    /// pool.
    pub fn from_storage(
        allocator: Arc<dyn Allocator>,
        storage: Box<dyn Storage>,
        dtype: DType,
        shape: Vec<usize>,
        spec: BufferSpec,
    ) -> Result<Self> {
        let actual = storage.size();
        let numel = shape
            .iter()
            .try_fold(1usize, |acc, &d| acc.checked_mul(d))
            .ok_or(crate::error::Error::SizeMismatch { expected: usize::MAX, actual })?;
        let expected_bytes = numel
            .checked_mul(dtype.bytes())
            .ok_or(crate::error::Error::SizeMismatch { expected: usize::MAX, actual })?;
        snafu::ensure!(actual >= expected_bytes, SizeMismatchSnafu { expected: expected_bytes, actual });

        let shape = SmallVec::from_vec(shape);
        Ok(Self {
            id: BufferId(next_buffer_id()),
            data: Arc::new(BufferData::from_external_storage(allocator, storage, spec, shape.clone(), dtype.clone())),
            offset: 0,
            size: expected_bytes,
            dtype,
            shape,
        })
    }

    /// Create a new buffer with immediate allocation (not zero-initialized).
    pub fn allocate(
        allocator: Arc<dyn Allocator>,
        dtype: DType,
        shape: Vec<usize>,
        options: BufferSpec,
    ) -> Result<Self> {
        let buffer = Self::new(allocator, dtype, shape, options);
        buffer.ensure_allocated()?;
        Ok(buffer)
    }

    /// Create a new buffer with immediate allocation, controlling zero-initialization.
    pub fn allocate_with_zero_init(
        allocator: Arc<dyn Allocator>,
        dtype: DType,
        shape: Vec<usize>,
        options: BufferSpec,
        zero_init: bool,
    ) -> Result<Self> {
        let buffer = Self::new_with_zero_init(allocator, dtype, shape, options, zero_init);
        buffer.ensure_allocated()?;
        Ok(buffer)
    }

    /// Create a view into this buffer with an explicit logical `dtype` and `shape`.
    ///
    /// Like [`Self::view`], shares storage with `self` (`storage_id`) while minting
    /// a fresh handle [`BufferId`], and validates `supports_views()`, byte bounds,
    /// and that `shape.product() * dtype.bytes() == size`.
    pub fn view_as(
        &self,
        offset: usize,
        size: usize,
        dtype: DType,
        shape: impl Into<SmallVec<[usize; 4]>>,
    ) -> Result<Self> {
        snafu::ensure!(self.supports_views(), UnsupportedSnafu { op: "view" });
        snafu::ensure!(dtype.bytes() > 0, UnsupportedSnafu { op: "view_as with zero-sized dtype" });
        if offset.checked_add(size).is_none_or(|end| end > self.size) {
            return InvalidViewSnafu { offset, size, buffer_size: self.size }.fail();
        }
        let shape: SmallVec<[usize; 4]> = shape.into();
        let actual = shape
            .iter()
            .try_fold(1usize, |acc, &d| acc.checked_mul(d))
            .and_then(|numel| numel.checked_mul(dtype.bytes()))
            .ok_or(crate::error::Error::SizeMismatch { expected: size, actual: usize::MAX })?;
        snafu::ensure!(actual == size, SizeMismatchSnafu { expected: size, actual });

        Ok(Self {
            id: BufferId(next_buffer_id()),
            data: Arc::clone(&self.data),
            offset: self.offset + offset,
            size,
            dtype,
            shape,
        })
    }

    /// Create a view into this buffer.
    ///
    /// The view shares storage with `self` (same `Arc<BufferData>`) but gets
    /// a **fresh `BufferId`** so the runtime parallel-hazard model treats
    /// disjoint views of one arena as independent (each view is a distinct
    /// identity). Use [`Buffer::storage_id`] to compare storage identity
    /// instead.
    ///
    /// Returns `Err(Error::Unsupported { op: "view" })` when the underlying
    /// allocator or storage does not support sub-views (e.g. handle-only NPU
    /// surfaces).
    pub fn view(&self, offset: usize, size: usize) -> Result<Self> {
        snafu::ensure!(self.supports_views(), UnsupportedSnafu { op: "view" });
        let elem_bytes = self.dtype.bytes();
        snafu::ensure!(elem_bytes > 0, UnsupportedSnafu { op: "view with zero-sized dtype" });
        if offset.checked_add(size).is_none_or(|end| end > self.size) {
            return InvalidViewSnafu { offset, size, buffer_size: self.size }.fail();
        }

        Ok(Self {
            id: BufferId(next_buffer_id()),
            data: Arc::clone(&self.data),
            offset: self.offset + offset,
            size,
            dtype: self.dtype.clone(),
            // For views, shape is not well-defined without reshaping logic
            shape: smallvec![size / elem_bytes],
        })
    }

    /// Fork the single storage shared by `views` into a fresh, unshared
    /// allocation (same allocator, total size, [`BufferSpec`], shape/dtype hint,
    /// and zero-init flag) and re-mint every view onto it at its original
    /// offset/size/dtype/shape, with fresh handle ids. When the source storage
    /// is allocated (and either `copy_contents` is set or `zero_init` is false),
    /// allocation/copy goes through [`Allocator::replicate_storage`].
    pub fn fork_views(views: &[&Buffer], copy_contents: bool) -> Result<Vec<Buffer>> {
        let Some(first) = views.first() else { return Ok(Vec::new()) };
        let storage = first.storage_id();
        for view in views {
            snafu::ensure!(view.storage_id() == storage, UnsupportedSnafu { op: "fork_views across storages" });
        }
        let total_size = first.data.total_size;
        let expected_external_bytes = first
            .data
            .shape
            .iter()
            .try_fold(1usize, |a, &d| a.checked_mul(d))
            .and_then(|n| n.checked_mul(first.data.dtype.bytes()));
        let is_whole_external =
            views.len() == 1 && first.offset == 0 && first.data.external && expected_external_bytes == Some(first.size);
        let has_sub_views = !is_whole_external && (views.len() > 1 || first.offset != 0 || first.size != total_size);
        if has_sub_views {
            snafu::ensure!(first.supports_views(), UnsupportedSnafu { op: "view" });
        }
        let alloc_size = if is_whole_external { first.size } else { total_size };
        let fresh = BufferData::new(
            Arc::clone(&first.data.allocator),
            alloc_size,
            first.data.options,
            first.data.shape.clone(),
            first.data.dtype.clone(),
            first.data.zero_init,
        );
        if first.data.is_allocated() && (copy_contents || !first.data.zero_init) {
            let req = AllocSpec::new(alloc_size, first.data.options, &first.data.shape, &first.data.dtype);
            let replicated = first.data.allocator.replicate_storage(first.data.storage(), &req, copy_contents)?;
            let _ = fresh.raw.set(replicated);
        }
        let fresh = Arc::new(fresh);
        Ok(views
            .iter()
            .map(|view| Self {
                id: BufferId(next_buffer_id()),
                data: Arc::clone(&fresh),
                offset: view.offset,
                size: view.size,
                dtype: view.dtype.clone(),
                shape: view.shape.clone(),
            })
            .collect())
    }

    /// Whether the underlying storage was sealed immutable.
    pub fn is_immutable(&self) -> bool {
        self.data.immutable.load(std::sync::atomic::Ordering::Acquire)
    }

    /// Seal the underlying storage against host writes (one-way). Used for
    /// shared weight storages: a write through ANY handle or view would
    /// corrupt every model reading it, so `copyin*`, `host_write*` and
    /// copy-destination paths fail with `Error::ImmutableBuffer` afterwards.
    /// Device-side kernel writes are not intercepted here — the planner and
    /// replicate write-set analyses keep sealed storages out of kernel write
    /// positions. Forking (`fork_views`) stays legal and yields fresh,
    /// mutable storage.
    pub fn mark_immutable(&self) {
        self.data.immutable.store(true, std::sync::atomic::Ordering::Release);
    }

    fn ensure_mutable(&self, op: &'static str) -> Result<()> {
        if self.is_immutable() {
            return ImmutableBufferSnafu { op, storage: self.data.storage_id.0 }.fail();
        }
        self.ensure_no_host_write(op)
    }

    /// Whether a [`HostWrite`] into this buffer's storage is live, through
    /// any handle or view of it.
    pub fn is_host_writing(&self) -> bool {
        self.data.host_writer.load(Ordering::Acquire)
    }

    /// Fail with `HostWriteLive` while a [`HostWrite`] into this buffer's
    /// storage is live: `op` would race its stores. Launch paths call it on
    /// every buffer they bind.
    pub fn ensure_no_host_write(&self, op: &'static str) -> Result<()> {
        snafu::ensure!(!self.is_host_writing(), HostWriteLiveSnafu { op, storage: self.data.storage_id.0 });
        Ok(())
    }

    /// Exclusive host write access to this buffer as `[T]`, after the GPU
    /// work on its storage has finished. `T` must be the buffer's dtype.
    ///
    /// # Errors
    /// - `TypeMismatch` if `T` is not the buffer's dtype
    /// - `HostWriteLive` while another guard into the same storage is live
    /// - `ImmutableBuffer`, `NotCpuAccessible` as for `copyin`
    pub fn host_write<T: HasDType + Copy>(&mut self) -> Result<HostWrite<'_, T>> {
        snafu::ensure!(self.dtype == T::DTYPE, TypeMismatchSnafu { expected: T::DTYPE, actual: self.dtype.clone() });
        HostWrite::acquire(self)
    }

    /// [`Self::host_write`] over the raw bytes, whatever the dtype.
    pub fn host_write_bytes(&mut self) -> Result<HostWrite<'_, u8>> {
        HostWrite::acquire(self)
    }

    /// Run `f` under a [`Self::host_write`] guard, dropped before returning.
    pub fn with_host_write<T: HasDType + Copy, R>(
        &mut self,
        f: impl FnOnce(&mut HostWrite<'_, T>) -> Result<R>,
    ) -> Result<R> {
        f(&mut self.host_write::<T>()?)
    }

    /// The host address of this view for a [`HostWrite`], once the GPU work
    /// on its storage has finished.
    fn host_write_ptr(&self) -> Result<*mut u8> {
        let mapped = self.data.storage().host_mapped().ok_or(crate::error::Error::NotCpuAccessible)?;
        mapped.host_write_ptr(self.offset)
    }

    /// Ensure the underlying buffer is allocated.
    pub fn ensure_allocated(&self) -> Result<()> {
        self.data.ensure_allocated()
    }

    /// Check if the buffer is allocated.
    pub fn is_allocated(&self) -> bool {
        self.data.is_allocated()
    }

    /// Get the size of this buffer view in bytes.
    pub fn size(&self) -> usize {
        self.size
    }

    /// Get the offset of this view in bytes.
    pub fn offset(&self) -> usize {
        self.offset
    }

    /// Get the data type.
    pub fn dtype(&self) -> DType {
        self.dtype.clone()
    }

    /// Get the shape of this buffer.
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    /// Get a byte slice of the buffer data (CPU-accessible buffers only).
    ///
    /// Zero-copy. For realized tensors after `realize()`, this is safe because
    /// the scheduler guarantees no concurrent kernel writes.
    ///
    /// # Errors
    /// - `NotCpuAccessible` for device-only or handle-only buffers (use `copyout` instead)
    pub fn as_host_bytes(&self) -> Result<&[u8]> {
        self.ensure_no_host_write("as_host_bytes")?;
        self.ensure_allocated()?;
        let mapped = self.data.storage().host_mapped().ok_or(crate::error::Error::NotCpuAccessible)?;
        let base = mapped.host_read_ptr(self.offset)?;
        if self.size == 0 {
            return Ok(&[]);
        }
        // SAFETY: scheduler guarantees exclusivity after backend fence; view
        // offset + size is bounded by the allocation.
        Ok(unsafe { std::slice::from_raw_parts(base, self.size) })
    }

    fn typed_slice<T: HasDType>(&self, op: &'static str) -> Result<&[T]> {
        self.ensure_no_host_write(op)?;
        self.ensure_allocated()?;
        if self.dtype != T::DTYPE {
            return TypeMismatchSnafu { expected: T::DTYPE, actual: self.dtype.clone() }.fail();
        }
        let mapped = self.data.storage().host_mapped().ok_or(crate::error::Error::NotCpuAccessible)?;
        let base = mapped.host_read_ptr(self.offset)?;
        let count = self.size / T::DTYPE.bytes();
        if count == 0 {
            return Ok(&[]);
        }
        let align = align_of::<T>();
        snafu::ensure!((base as usize).is_multiple_of(align), MisalignedHostWriteSnafu { offset: self.offset, align });
        if T::DTYPE == DType::Bool {
            // SAFETY: `count > 0` and `T::DTYPE == DType::Bool` (1 byte per element),
            // so `base..base + count` lies within the allocated view and `host_read_ptr`
            // already ran the backend read-fence.
            let raw = unsafe { std::slice::from_raw_parts(base, count) };
            if let Some((idx, &byte)) = raw.iter().enumerate().find(|&(_, &b)| b > 1) {
                return InvalidBoolBufferSnafu { offset: self.offset + idx, value: byte }.fail();
            }
        }
        // SAFETY: dtype, alignment, and bool bit-pattern validity checked above;
        // count > 0 and backend read-fence ran in `host_read_ptr`.
        Ok(unsafe { std::slice::from_raw_parts(base as *const T, count) })
    }

    /// Typed immutable view over CPU-accessible buffer memory.
    ///
    /// Returns an ndarray view shaped according to the buffer's concrete dimensions.
    /// Only works for CPU-accessible buffers — fails for device-only memory.
    ///
    /// # Errors
    /// - `TypeMismatch` if `T::DTYPE` doesn't match buffer dtype
    /// - `NotCpuAccessible` for non-CPU-accessible buffers
    /// - `MisalignedHostWrite` if the view address is not aligned to `T`
    pub fn as_array<T: HasDType>(&self) -> Result<ndarray::ArrayViewD<'_, T>> {
        let typed = self.typed_slice::<T>("as_array")?;
        ndarray::ArrayViewD::from_shape(ndarray::IxDyn(&self.shape), typed).context(NdarrayShapeSnafu)
    }

    /// Zero-copy typed slice view (CPU-accessible only).
    pub fn as_slice<T: HasDType>(&self) -> Result<&[T]> {
        self.typed_slice::<T>("as_slice")
    }

    /// Read a single scalar value from the buffer (CPU-accessible only).
    ///
    /// Panics if the buffer contains more than one element.
    pub fn item<T: HasDType + Copy>(&self) -> Result<T> {
        let slice = self.as_slice::<T>()?;
        assert_eq!(slice.len(), 1, "item() requires exactly 1 element, got {}", slice.len());
        Ok(slice[0])
    }

    /// Get the allocator used by this buffer.
    pub fn allocator(&self) -> &dyn Allocator {
        &*self.data.allocator
    }

    /// Get an `Arc`-cloned handle to the allocator, suitable for constructing
    /// new buffers on the same device (used by the arena memory planner to
    /// allocate per-lane arenas matching prototype buffers' device).
    pub fn allocator_arc(&self) -> Arc<dyn Allocator> {
        Arc::clone(&self.data.allocator)
    }

    /// The class of memory behind this buffer (device-local, host-visible…).
    pub fn spec(&self) -> BufferSpec {
        self.data.options
    }

    /// Get the unique identifier for this buffer **handle**.
    ///
    /// Each `Buffer` value (including each view) carries its own `BufferId`;
    /// disjoint views of one arena therefore have different ids. Used by the
    /// runtime parallel-hazard model. To compare storage identity (i.e. "do
    /// these two buffers share the same underlying allocation"), use
    /// [`Buffer::storage_id`] instead.
    pub fn id(&self) -> BufferId {
        self.id
    }

    /// Size of the underlying allocation in bytes (shared by every view of
    /// this buffer's storage). Distinct from [`Buffer::size`], which returns
    /// the view's size — for a non-view buffer the two are equal; for a view
    /// into an arena, `total_size` reports the arena's allocation size while
    /// `size` reports just the view's window.
    pub fn total_size(&self) -> usize {
        self.data.total_size
    }

    /// Stable identifier for this buffer's underlying allocation.
    ///
    /// Equal across a base buffer and all of its views, distinct between
    /// independent allocations. Unlike a heap-pointer probe, this id is
    /// minted once at allocation time and never reused — safe to use as a
    /// hash key or alias-detection key without worrying about
    /// allocator-reuse aliasing.
    pub fn storage_id(&self) -> BufferId {
        self.data.storage_id
    }

    /// Copy data from host memory into this buffer.
    ///
    /// Delegates to the allocator's `_copyin`. The per-backend logic lives on
    /// the allocator, not here.
    pub fn copyin(&mut self, src: &[u8]) -> Result<()> {
        self.ensure_mutable("copyin")?;
        self.ensure_allocated()?;

        let expected = self.size;
        let actual = src.len();
        snafu::ensure!(expected == actual, SizeMismatchSnafu { expected, actual });

        self.data.allocator._copyin(self.data.storage(), self.offset, src)
    }

    /// Copy `src` into this buffer starting at byte `dst_off`. Partial-write
    /// counterpart to [`copyout_prefix`](Self::copyout_prefix) — used to seed a region of a
    /// device-local buffer (e.g. one lane's KV-cache row) from host memory
    /// via the copy engine, without a host-visible mapping.
    pub fn copyin_at(&mut self, dst_off: usize, src: &[u8]) -> Result<()> {
        self.ensure_mutable("copyin_at")?;
        self.ensure_allocated()?;
        let end = dst_off
            .checked_add(src.len())
            .ok_or(crate::error::Error::SizeMismatch { expected: self.size, actual: usize::MAX })?;
        snafu::ensure!(end <= self.size, SizeMismatchSnafu { expected: self.size, actual: end });
        self.data.allocator._copyin(self.data.storage(), self.offset + dst_off, src)
    }

    /// Copy data from this buffer to host memory.
    ///
    /// Delegates to the allocator's `_copyout`. Device backends synchronize
    /// their timeline inside `_copyout` before reading.
    pub fn copyout(&self, dst: &mut [u8]) -> Result<()> {
        self.ensure_no_host_write("copyout")?;
        self.ensure_allocated()?;

        let expected = self.size;
        let actual = dst.len();
        snafu::ensure!(expected == actual, SizeMismatchSnafu { expected, actual });

        self.data.allocator._copyout(dst, self.data.storage(), self.offset)
    }

    /// Copy the buffer's first `dst.len()` bytes to host memory — a prefix
    /// read for const-shaped outputs whose active region is shorter than the
    /// allocation (e.g. a partial last batch in `[max_batch, …]` buffers).
    pub fn copyout_prefix(&self, dst: &mut [u8]) -> Result<()> {
        self.ensure_no_host_write("copyout_prefix")?;
        self.ensure_allocated()?;

        snafu::ensure!(dst.len() <= self.size, SizeMismatchSnafu { expected: self.size, actual: dst.len() });

        self.data.allocator._copyout(dst, self.data.storage(), self.offset)
    }

    /// Copy data from another buffer to this buffer.
    ///
    /// Same allocator instance (same device) → on-device `_transfer`.
    /// Cross-allocator →
    /// 1. [`Allocator::try_copy_from_foreign`] on destination allocator,
    /// 2. [`Allocator::try_copy_to_foreign`] on source allocator,
    /// 3. Direct `_copyout` into destination's [`crate::HostMapped`] slice
    ///    (avoiding intermediate staging allocation + double copy for
    ///    Device → CPU/Metal copies),
    /// 4. Fallback host staging (`_copyout` → `_copyin`).
    pub fn copy_from(&mut self, src: &Buffer) -> Result<()> {
        self.ensure_mutable("copy_from")?;
        src.ensure_no_host_write("copy_from")?;
        self.ensure_allocated()?;
        src.ensure_allocated()?;

        let expected = self.size;
        let actual = src.size;
        snafu::ensure!(expected == actual, SizeMismatchSnafu { expected, actual });
        if self.size == 0 {
            return Ok(());
        }

        if Arc::ptr_eq(&self.data.allocator, &src.data.allocator) {
            self.data.allocator._transfer(self.data.storage(), self.offset, src.data.storage(), src.offset, self.size)
        } else {
            // Synchronize any async producer on `src` before reading its storage
            // via direct foreign transfer, direct host-mapped copyout, or host staging.
            src.synchronize()?;
            if self.data.allocator.try_copy_from_foreign(
                self.data.storage(),
                self.offset,
                src.data.storage(),
                src.offset,
                self.size,
            )? {
                return Ok(());
            }
            // Synchronize any pending async writes on `self` before `src`'s
            // allocator writes directly into `self`'s storage.
            self.synchronize()?;
            if src.data.allocator.try_copy_to_foreign(
                self.data.storage(),
                self.offset,
                src.data.storage(),
                src.offset,
                self.size,
            )? {
                return Ok(());
            }
            if let Some(dst_mapped) = self.data.storage().host_mapped() {
                match dst_mapped.host_write_ptr(self.offset) {
                    Ok(dst_ptr) => {
                        struct CopyHostWriteGuard<'a> {
                            flag: &'a AtomicBool,
                            mapped: &'a dyn crate::allocator::HostMapped,
                        }
                        impl Drop for CopyHostWriteGuard<'_> {
                            fn drop(&mut self) {
                                self.mapped.finish_host_write();
                                self.flag.store(false, Ordering::Release);
                            }
                        }
                        snafu::ensure!(
                            self.data
                                .host_writer
                                .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
                                .is_ok(),
                            HostWriteLiveSnafu { op: "copy_from", storage: self.data.storage_id.0 }
                        );
                        let _guard = CopyHostWriteGuard { flag: &self.data.host_writer, mapped: dst_mapped };
                        // SAFETY: `self` is exclusively borrowed (`&mut self`), `host_writer` CAS
                        // acquired exclusive write access, `host_write_ptr` fenced `self`, and
                        // `self.offset + self.size <= self.data.total_size`.
                        let dst_slice = unsafe { std::slice::from_raw_parts_mut(dst_ptr, self.size) };
                        return src.data.allocator._copyout(dst_slice, src.data.storage(), src.offset);
                    }
                    Err(crate::error::Error::NotCpuAccessible) => {}
                    Err(err) => return Err(err),
                }
            }
            let mut staging = vec![0u8; self.size];
            src.data.allocator._copyout(&mut staging, src.data.storage(), src.offset)?;
            self.data.allocator._copyin(self.data.storage(), self.offset, &staging)
        }
    }

    /// Copy `len` bytes from `src[src_off..]` into `self[dst_off..]`. Both
    /// buffers must live on the same allocator — this is the on-device
    /// `_transfer` path (SDMA when either side is device-local), so recurrent
    /// state rows can be recycled output→input without touching the host.
    pub fn copy_region_from(&mut self, dst_off: usize, src: &Buffer, src_off: usize, len: usize) -> Result<()> {
        self.ensure_mutable("copy_region_from")?;
        src.ensure_no_host_write("copy_region_from")?;
        self.ensure_allocated()?;
        src.ensure_allocated()?;
        let dst_end = dst_off
            .checked_add(len)
            .ok_or(crate::error::Error::SizeMismatch { expected: self.size, actual: usize::MAX })?;
        let src_end = src_off
            .checked_add(len)
            .ok_or(crate::error::Error::SizeMismatch { expected: src.size, actual: usize::MAX })?;
        snafu::ensure!(dst_end <= self.size, SizeMismatchSnafu { expected: self.size, actual: dst_end });
        snafu::ensure!(src_end <= src.size, SizeMismatchSnafu { expected: src.size, actual: src_end });
        snafu::ensure!(
            Arc::ptr_eq(&self.data.allocator, &src.data.allocator),
            UnsupportedSnafu { op: "copy_region_from across allocators" }
        );
        self.data.allocator._transfer(
            self.data.storage(),
            self.offset + dst_off,
            src.data.storage(),
            src.offset + src_off,
            len,
        )
    }

    /// Copy a region within this buffer to another region in the same buffer
    /// (on-device SDMA, no host round-trip). Used to relocate a cache row when
    /// lane compaction shifts a surviving lane to a new row. The regions must
    /// not overlap.
    pub fn copy_within(&mut self, dst_off: usize, src_off: usize, len: usize) -> Result<()> {
        self.ensure_mutable("copy_within")?;
        self.ensure_allocated()?;
        let dst_end = dst_off
            .checked_add(len)
            .ok_or(crate::error::Error::SizeMismatch { expected: self.size, actual: usize::MAX })?;
        let src_end = src_off
            .checked_add(len)
            .ok_or(crate::error::Error::SizeMismatch { expected: self.size, actual: usize::MAX })?;
        snafu::ensure!(dst_end <= self.size, SizeMismatchSnafu { expected: self.size, actual: dst_end });
        snafu::ensure!(src_end <= self.size, SizeMismatchSnafu { expected: self.size, actual: src_end });
        snafu::ensure!(
            len == 0 || dst_end <= src_off || src_end <= dst_off,
            crate::error::RuntimeSnafu { message: "copy_within regions must not overlap" }
        );
        let storage = self.data.storage();
        self.data.allocator._transfer(storage, self.offset + dst_off, storage, self.offset + src_off, len)
    }

    /// Synchronize the device (wait for all operations to complete).
    pub fn synchronize(&self) -> Result<()> {
        self.data.allocator.synchronize()
    }

    /// Record `token` as an in-flight reader of this buffer's storage, and
    /// its writer when `writes`, for scoped synchronization (e.g. AMD and CUDA
    /// `wait_storage`, CUDA cross-lane ordering). No-op on backends without
    /// scoped sync and on storage that was never allocated.
    pub fn record_completion(&self, token: &Arc<dyn crate::sync::CompletionToken>, writes: bool) {
        if let Some(storage) = self.data.raw.get() {
            storage.record_completion(Arc::clone(token), writes);
        }
    }

    /// Resolve this buffer view to the flat virtual address consumed by a
    /// target program (Tinygrad HCQ's host-side GETADDR stage). Handle-only
    /// storages (e.g. ANE `IOSurface`) return `Err(Error::Unsupported { op: "device_address" })`.
    pub fn device_address(&self) -> Result<u64> {
        self.ensure_allocated()?;
        self.data.storage().device_address(self.offset)
    }

    /// Get the base device/host address for testing buffer identity.
    #[cfg(test)]
    pub(crate) fn raw_data_ptr(&self) -> usize {
        self.data.storage().device_address(0).expect("raw_data_ptr requires addressable storage") as usize
    }
}

/// A weak handle on a [`Buffer`]'s storage, from [`Buffer::storage_weak`]: the
/// observation point for when no handle holds the storage any more — the last
/// handle's drop, not any one tensor's. Device memory is released to the
/// backend when the allocator's pool lets go of it, which may be later.
#[derive(Clone, Debug)]
pub struct StorageWeak {
    data: Weak<BufferData>,
}

impl StorageWeak {
    /// Whether a handle to the storage is still alive.
    pub fn is_alive(&self) -> bool {
        self.data.strong_count() != 0
    }
}
