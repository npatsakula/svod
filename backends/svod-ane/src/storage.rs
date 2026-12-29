//! Handle-only `IOSurface`-backed storage and allocator for Apple Neural Engine.

use std::any::Any;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use svod_device::{AllocSpec, Allocator, Error, Result, Storage};
use svod_dtype::{DType, DeviceSpec};

use crate::ffi::IoSurfaceHandle;

/// Observable runtime counters for the ANE backend.
#[derive(Debug, Default)]
pub struct AneMetrics {
    pub allocs: AtomicUsize,
    pub drops: AtomicUsize,
    pub replicates: AtomicUsize,
    pub foreign_copies: AtomicUsize,
    pub copyins: AtomicUsize,
    pub copyouts: AtomicUsize,
    pub planner_calls: AtomicUsize,
    pub planner_claims: AtomicUsize,
    pub planner_declines: AtomicUsize,
    pub companion_fallbacks: AtomicUsize,
    pub sessions_started: AtomicUsize,
    pub sessions_finished: AtomicUsize,
    pub compiles: AtomicUsize,
    pub compile_cache_hits: AtomicUsize,
    pub executions: AtomicUsize,
    pub stream_submits: AtomicUsize,
    pub replay_states_created: AtomicUsize,
}

impl AneMetrics {
    pub fn new() -> Arc<Self> {
        Arc::new(Self::default())
    }
}

/// Handle-only, non-viewable `IOSurfaceRef` backing storage for `ANE:0`.
///
/// Matches the hardware constraints verified on Apple M4 Max:
/// - `supports_views() == false` (no sub-buffer aliasing / TLSF arena packing)
/// - `host_mapped() == None` (explicit `IOSurfaceLock`/`Unlock` in `_copyin`/`_copyout`)
/// - `device_address()` returns `Err(Error::Unsupported { op: "device_address" })`
/// - Preserves the `AllocSpec` `(shape, dtype)` hint
/// - Releases the `IOSurfaceRef` via `CFRelease` in `Drop`
#[derive(Debug)]
pub struct AneSurfaceStorage {
    surface: IoSurfaceHandle,
    size: usize,
    shape: Vec<usize>,
    dtype: DType,
    metrics: Arc<AneMetrics>,
}

impl AneSurfaceStorage {
    pub fn allocate(req: &AllocSpec<'_>, zero: bool, metrics: Arc<AneMetrics>) -> Result<Self> {
        let surface = IoSurfaceHandle::allocate(req.size)?;
        if zero && req.size > 0 {
            surface.with_write_lock(|dst| dst.fill(0))?;
        }
        Ok(Self { surface, size: req.size, shape: req.shape.to_vec(), dtype: req.dtype.clone(), metrics })
    }

    pub fn surface(&self) -> &IoSurfaceHandle {
        &self.surface
    }

    pub fn surface_id(&self) -> u32 {
        self.surface.surface_id()
    }

    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    pub fn dtype(&self) -> &DType {
        &self.dtype
    }
}

impl Drop for AneSurfaceStorage {
    fn drop(&mut self) {
        self.metrics.drops.fetch_add(1, Ordering::Relaxed);
    }
}

impl Storage for AneSurfaceStorage {
    fn size(&self) -> usize {
        self.size
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn supports_views(&self) -> bool {
        false
    }

    fn try_zero_in_place(&self) -> Result<bool> {
        if self.size > 0 {
            self.surface.with_write_lock(|dst| dst.fill(0))?;
        }
        Ok(true)
    }
}

/// `IOSurface`-backed allocator for `ANE:<id>`.
#[derive(Debug)]
pub struct AneAllocator {
    spec: DeviceSpec,
    metrics: Arc<AneMetrics>,
}

impl AneAllocator {
    pub fn new(spec: DeviceSpec, metrics: Arc<AneMetrics>) -> Self {
        Self { spec, metrics }
    }

    fn downcast<'a>(storage: &'a dyn Storage, role: &str) -> Result<&'a AneSurfaceStorage> {
        storage
            .as_any()
            .downcast_ref::<AneSurfaceStorage>()
            .ok_or_else(|| Error::Runtime { message: format!("AneAllocator expected AneSurfaceStorage for {role}") })
    }
}

impl Allocator for AneAllocator {
    fn name(&self) -> &str {
        "ANE"
    }

    fn device_spec(&self) -> DeviceSpec {
        self.spec
    }

    fn supports_views(&self) -> bool {
        false
    }

    fn _alloc(&self, req: &AllocSpec<'_>, zero: bool) -> Result<Box<dyn Storage>> {
        self.metrics.allocs.fetch_add(1, Ordering::Relaxed);
        Ok(Box::new(AneSurfaceStorage::allocate(req, zero, Arc::clone(&self.metrics))?))
    }

    fn _copyin(&self, dst: &dyn Storage, offset: usize, src: &[u8]) -> Result<()> {
        self.metrics.copyins.fetch_add(1, Ordering::Relaxed);
        let surf = Self::downcast(dst, "copyin")?;
        let end =
            offset.checked_add(src.len()).ok_or(Error::SizeMismatch { expected: surf.size, actual: usize::MAX })?;
        if end > surf.size {
            return Err(Error::SizeMismatch { expected: surf.size, actual: end });
        }
        if src.is_empty() {
            return Ok(());
        }
        surf.surface.with_write_lock(|buf| {
            if end > buf.len() {
                return Err(Error::SizeMismatch { expected: end, actual: buf.len() });
            }
            buf[offset..end].copy_from_slice(src);
            Ok(())
        })?
    }

    fn _copyout(&self, dst: &mut [u8], src: &dyn Storage, offset: usize) -> Result<()> {
        self.metrics.copyouts.fetch_add(1, Ordering::Relaxed);
        let surf = Self::downcast(src, "copyout")?;
        let end =
            offset.checked_add(dst.len()).ok_or(Error::SizeMismatch { expected: surf.size, actual: usize::MAX })?;
        if end > surf.size {
            return Err(Error::SizeMismatch { expected: surf.size, actual: end });
        }
        if dst.is_empty() {
            return Ok(());
        }
        surf.surface.with_read_lock(|buf| {
            if end > buf.len() {
                return Err(Error::SizeMismatch { expected: end, actual: buf.len() });
            }
            dst.copy_from_slice(&buf[offset..end]);
            Ok(())
        })?
    }

    fn _transfer(
        &self,
        dst: &dyn Storage,
        dst_off: usize,
        src: &dyn Storage,
        src_off: usize,
        size: usize,
    ) -> Result<()> {
        let dst_surf = Self::downcast(dst, "transfer dst")?;
        let src_surf = Self::downcast(src, "transfer src")?;
        let dst_end =
            dst_off.checked_add(size).ok_or(Error::SizeMismatch { expected: dst_surf.size, actual: usize::MAX })?;
        let src_end =
            src_off.checked_add(size).ok_or(Error::SizeMismatch { expected: src_surf.size, actual: usize::MAX })?;
        if dst_end > dst_surf.size {
            return Err(Error::SizeMismatch { expected: dst_surf.size, actual: dst_end });
        }
        if src_end > src_surf.size {
            return Err(Error::SizeMismatch { expected: src_surf.size, actual: src_end });
        }
        if size == 0 {
            return Ok(());
        }
        if std::ptr::eq(dst_surf.surface.raw(), src_surf.surface.raw())
            || dst_surf.surface_id() == src_surf.surface_id()
        {
            return dst_surf.surface.with_write_lock(|buf| {
                let req_len = dst_end.max(src_end);
                if req_len > buf.len() {
                    return Err(Error::SizeMismatch { expected: req_len, actual: buf.len() });
                }
                buf.copy_within(src_off..src_end, dst_off);
                Ok(())
            })?;
        }
        let copy_slices = |dst_bytes: &mut [u8], src_bytes: &[u8]| -> Result<()> {
            if src_end > src_bytes.len() {
                return Err(Error::SizeMismatch { expected: src_end, actual: src_bytes.len() });
            }
            if dst_end > dst_bytes.len() {
                return Err(Error::SizeMismatch { expected: dst_end, actual: dst_bytes.len() });
            }
            dst_bytes[dst_off..dst_end].copy_from_slice(&src_bytes[src_off..src_end]);
            Ok(())
        };
        if (src_surf.surface.raw() as usize) < (dst_surf.surface.raw() as usize) {
            src_surf.surface.with_read_lock(|src_bytes| {
                dst_surf.surface.with_write_lock(|dst_bytes| copy_slices(dst_bytes, src_bytes))?
            })?
        } else {
            dst_surf.surface.with_write_lock(|dst_bytes| {
                src_surf.surface.with_read_lock(|src_bytes| copy_slices(dst_bytes, src_bytes))?
            })?
        }
    }

    fn replicate_storage(
        &self,
        src: &dyn Storage,
        req: &AllocSpec<'_>,
        copy_contents: bool,
    ) -> Result<Box<dyn Storage>> {
        self.metrics.replicates.fetch_add(1, Ordering::Relaxed);
        let src_surf = if copy_contents && req.size > 0 {
            let s = Self::downcast(src, "replicate_storage")?;
            if req.size > s.size {
                return Err(Error::SizeMismatch { expected: s.size, actual: req.size });
            }
            Some(s)
        } else {
            None
        };
        let dst = AneSurfaceStorage::allocate(req, false, Arc::clone(&self.metrics))?;
        if let Some(src_surf) = src_surf {
            src_surf.surface.with_read_lock(|src_bytes| {
                if req.size > src_bytes.len() {
                    return Err(Error::SizeMismatch { expected: req.size, actual: src_bytes.len() });
                }
                dst.surface.with_write_lock(|dst_bytes| {
                    if req.size > dst_bytes.len() {
                        return Err(Error::SizeMismatch { expected: req.size, actual: dst_bytes.len() });
                    }
                    dst_bytes[..req.size].copy_from_slice(&src_bytes[..req.size]);
                    Ok(())
                })?
            })??;
        }
        Ok(Box::new(dst))
    }

    fn supports_foreign_copy_from(&self, src_device: &DeviceSpec) -> bool {
        src_device.is_cpu() || src_device.base_type() == "METAL"
    }

    fn supports_foreign_copy_to(&self, dst_device: &DeviceSpec) -> bool {
        dst_device.is_cpu() || dst_device.base_type() == "METAL"
    }

    fn try_copy_from_foreign(
        &self,
        dst: &dyn Storage,
        dst_off: usize,
        src: &dyn Storage,
        src_off: usize,
        size: usize,
    ) -> Result<bool> {
        // Unified-memory SoC direct 1-copy path: any host-mapped peer storage
        // (CPU or Metal shared buffer) copies directly into the locked IOSurface
        // without allocating an intermediate staging Vec.
        let Some(mapped) = src.host_mapped() else {
            return Ok(false);
        };
        let dst_surf = Self::downcast(dst, "try_copy_from_foreign")?;
        let dst_end =
            dst_off.checked_add(size).ok_or(Error::SizeMismatch { expected: dst_surf.size, actual: usize::MAX })?;
        let src_end =
            src_off.checked_add(size).ok_or(Error::SizeMismatch { expected: src.size(), actual: usize::MAX })?;
        if dst_end > dst_surf.size {
            return Err(Error::SizeMismatch { expected: dst_surf.size, actual: dst_end });
        }
        if src_end > src.size() {
            return Err(Error::SizeMismatch { expected: src.size(), actual: src_end });
        }
        if size == 0 {
            return Ok(true);
        }
        let ptr = mapped.host_read_ptr(src_off)?;
        // SAFETY: `host_read_ptr` fenced `src` (CPU/Metal) and `src_off + size <= src.size()`.
        let src_bytes = unsafe { std::slice::from_raw_parts(ptr, size) };
        dst_surf.surface.with_write_lock(|dst_bytes| {
            if dst_end > dst_bytes.len() {
                return Err(Error::SizeMismatch { expected: dst_end, actual: dst_bytes.len() });
            }
            dst_bytes[dst_off..dst_end].copy_from_slice(src_bytes);
            Ok(())
        })??;
        self.metrics.foreign_copies.fetch_add(1, Ordering::Relaxed);
        Ok(true)
    }

    fn try_copy_to_foreign(
        &self,
        dst: &dyn Storage,
        dst_off: usize,
        src: &dyn Storage,
        src_off: usize,
        size: usize,
    ) -> Result<bool> {
        // Unified-memory SoC direct 1-copy path: locked IOSurface copies directly
        // into a host-mapped peer storage (CPU or Metal shared buffer) without
        // allocating an intermediate staging Vec.
        let Some(mapped) = dst.host_mapped() else {
            return Ok(false);
        };
        let src_surf = Self::downcast(src, "try_copy_to_foreign")?;
        let dst_end =
            dst_off.checked_add(size).ok_or(Error::SizeMismatch { expected: dst.size(), actual: usize::MAX })?;
        let src_end =
            src_off.checked_add(size).ok_or(Error::SizeMismatch { expected: src_surf.size, actual: usize::MAX })?;
        if dst_end > dst.size() {
            return Err(Error::SizeMismatch { expected: dst.size(), actual: dst_end });
        }
        if src_end > src_surf.size {
            return Err(Error::SizeMismatch { expected: src_surf.size, actual: src_end });
        }
        if size == 0 {
            return Ok(true);
        }
        struct FinishHostWriteGuard<'a>(&'a dyn svod_device::HostMapped);
        impl Drop for FinishHostWriteGuard<'_> {
            fn drop(&mut self) {
                self.0.finish_host_write();
            }
        }
        let ptr = mapped.host_write_ptr(dst_off)?;
        let _finish_guard = FinishHostWriteGuard(mapped);
        // SAFETY: `host_write_ptr` fenced `dst` (CPU/Metal) and `dst_off + size <= dst.size()`.
        let dst_bytes = unsafe { std::slice::from_raw_parts_mut(ptr, size) };
        src_surf.surface.with_read_lock(|src_bytes| {
            if src_end > src_bytes.len() {
                return Err(Error::SizeMismatch { expected: src_end, actual: src_bytes.len() });
            }
            dst_bytes.copy_from_slice(&src_bytes[src_off..src_end]);
            Ok(())
        })??;
        drop(_finish_guard);
        self.metrics.foreign_copies.fetch_add(1, Ordering::Relaxed);
        Ok(true)
    }
}
