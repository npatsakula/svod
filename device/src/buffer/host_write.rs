//! [`HostWrite`]: exclusive host stores into a buffer between launches.

use std::marker::PhantomData;
use std::mem::MaybeUninit;
use std::ptr::NonNull;
use std::sync::atomic::Ordering;

use super::Buffer;
use crate::allocator::RawBuffer;
use crate::error::{HostWriteLiveSnafu, HostWriteRowSnafu, MisalignedHostWriteSnafu, Result, SizeMismatchSnafu};

struct StagedHostWrite<T> {
    _elements: Box<[MaybeUninit<T>]>,
    dirty: bool,
}

/// Exclusive host write access to a buffer as `[T]`, from
/// [`Buffer::host_write`]. While it lives, no other guard, host read or copy
/// of the same storage succeeds through any handle or view, and a plan that
/// binds the storage refuses to launch. Dropping it publishes the stores: on
/// AMD VRAM, the device's next doorbell flushes them out of HDP; on Ascend,
/// the guard's owned staging is copied back through the device stream.
///
/// Host-visible VRAM is write-combined over the PCIe BAR: stores stream, but
/// every read is an uncached round trip. Prefer the bulk writers
/// ([`copy_from`](Self::copy_from), [`copy_at`](Self::copy_at),
/// [`fill`](Self::fill), [`rows`](Self::rows)) to read-modify-write through
/// [`as_mut_slice`](Self::as_mut_slice). Ascend staging makes reads ordinary
/// host reads, but publication still requires a device copy.
pub struct HostWrite<'b, T> {
    buffer: &'b Buffer,
    ptr: NonNull<T>,
    len: usize,
    staging: Option<StagedHostWrite<T>>,
    _elements: PhantomData<&'b mut [T]>,
}

/// Run a staged publication if dirty. A failed publication stays dirty so the
/// caller or `Drop` can retry; a successful one is not repeated needlessly.
pub(crate) fn flush_staged(dirty: &mut bool, publish: impl FnOnce() -> Result<()>) -> Result<()> {
    if !*dirty {
        return Ok(());
    }
    publish()?;
    *dirty = false;
    Ok(())
}

impl<T> HostWrite<'_, T> {
    fn publish(&mut self) -> Result<()> {
        let Self { buffer, ptr, staging, .. } = self;
        let Some(staging) = staging else { return Ok(()) };
        flush_staged(&mut staging.dirty, || {
            // SAFETY: staged acquisition initialized all `buffer.size` bytes and
            // the owned allocation remains live and exclusively accessed.
            let bytes = unsafe { std::slice::from_raw_parts(ptr.as_ptr().cast::<u8>(), buffer.size) };
            buffer.data.allocator._copyin(buffer.data.raw(), buffer.offset, bytes)
        })
    }
}

impl<'b, T: Copy> HostWrite<'b, T> {
    pub(super) fn acquire(buffer: &'b mut Buffer) -> Result<Self> {
        buffer.ensure_mutable("host_write")?;
        buffer.ensure_allocated()?;
        let storage = buffer.data.storage_id.0;
        let claimed = buffer.data.host_writer.compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed);
        snafu::ensure!(claimed.is_ok(), HostWriteLiveSnafu { op: "host_write", storage });
        let buffer = &*buffer;
        let acquired = if matches!(buffer.data.raw(), RawBuffer::Ascend { .. }) {
            Self::acquire_staged(buffer)
        } else {
            buffer.host_write_ptr().and_then(|ptr| {
                let align = align_of::<T>();
                snafu::ensure!(
                    (ptr as usize).is_multiple_of(align),
                    MisalignedHostWriteSnafu { offset: buffer.offset, align }
                );
                Ok((NonNull::new(ptr.cast::<T>()).expect("host mappings are non-null"), None))
            })
        };
        match acquired {
            Ok((ptr, staging)) => {
                Ok(Self { buffer, ptr, len: buffer.size / size_of::<T>(), staging, _elements: PhantomData })
            }
            Err(error) => {
                buffer.data.host_writer.store(false, Ordering::Release);
                Err(error)
            }
        }
    }

    fn acquire_staged(buffer: &Buffer) -> Result<(NonNull<T>, Option<StagedHostWrite<T>>)> {
        let align = align_of::<T>();
        snafu::ensure!(buffer.offset.is_multiple_of(align), MisalignedHostWriteSnafu { offset: buffer.offset, align });
        // Round up so even a view with trailing bytes beyond its last complete
        // element has enough owned storage for the full byte-wise copyout.
        let len = buffer.size.div_ceil(size_of::<T>());
        let mut elements = Vec::with_capacity(len);
        elements.resize_with(len, MaybeUninit::uninit);
        let mut elements = elements.into_boxed_slice();
        // SAFETY: the allocation has `len * size_of::<T>()` bytes. A successful
        // copyout initializes the complete view before it is exposed as `[T]`.
        let bytes = unsafe { std::slice::from_raw_parts_mut(elements.as_mut_ptr().cast::<u8>(), buffer.size) };
        buffer.data.allocator._copyout(bytes, buffer.data.raw(), buffer.offset)?;
        let ptr = NonNull::new(elements.as_mut_ptr().cast::<T>()).expect("typed staging is non-null");
        Ok((ptr, Some(StagedHostWrite { _elements: elements, dirty: false })))
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Publish staged writes now, reporting any device copy or synchronization
    /// failure. Direct host mappings need no publication. After success, `Drop`
    /// does not write back again unless more stores are made.
    pub fn flush(&mut self) -> Result<()> {
        self.publish()
    }

    /// Overwrite the whole buffer with `src`, which must be as long, and publish it.
    pub fn copy_from(&mut self, src: &[T]) -> Result<()> {
        snafu::ensure!(src.len() == self.len, SizeMismatchSnafu { expected: self.len, actual: src.len() });
        self.as_mut_slice().copy_from_slice(src);
        self.flush()
    }

    /// Overwrite the elements from `offset` on with `src` and publish them.
    pub fn copy_at(&mut self, offset: usize, src: &[T]) -> Result<()> {
        let end = offset.saturating_add(src.len());
        snafu::ensure!(end <= self.len, SizeMismatchSnafu { expected: self.len, actual: end });
        self.as_mut_slice()[offset..end].copy_from_slice(src);
        self.flush()
    }

    /// Fill the staged or mapped view. Ascend publication occurs on [`flush`](Self::flush)
    /// or guard drop; call `flush` to observe a write-back error.
    pub fn fill(&mut self, value: T) {
        self.as_mut_slice().fill(value);
    }

    /// Store each `(index, value)` and publish. Every index is checked before any store.
    pub fn rows(&mut self, rows: &[(usize, T)]) -> Result<()> {
        if let Some(&(row, _)) = rows.iter().find(|(row, _)| *row >= self.len) {
            return HostWriteRowSnafu { row, len: self.len }.fail();
        }
        let slice = self.as_mut_slice();
        for &(row, value) in rows {
            slice[row] = value;
        }
        self.flush()
    }

    /// The buffer as a mutable slice. Reading it back is slow on host-visible
    /// VRAM. On Ascend this is owned staging initialized from the complete view;
    /// its stores are published on [`flush`](Self::flush) or guard drop.
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        if let Some(staging) = &mut self.staging {
            staging.dirty = true;
        }
        // SAFETY: the storage's writer flag makes this the only host access to
        // `len` elements. Direct mappings remain live with the buffer; staged
        // mappings are owned by this guard.
        unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len) }
    }
}

impl<T> Drop for HostWrite<'_, T> {
    fn drop(&mut self) {
        if let Err(error) = self.publish() {
            tracing::error!(
                ?error,
                storage = self.buffer.data.storage_id.0,
                "HostWrite publication failed; device contents may be partially updated"
            );
        }
        // Mark before releasing the flag: a launch that sees the flag clear
        // also sees the deferred flush.
        if let Some(RawBuffer::AmdDevice { vram: true, device, .. }) = self.buffer.data.raw.get() {
            device.core().hdp().defer();
        }
        self.buffer.data.host_writer.store(false, Ordering::Release);
    }
}

impl<T> std::fmt::Debug for HostWrite<'_, T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HostWrite").field("storage", &self.buffer.storage_id()).field("len", &self.len).finish()
    }
}
