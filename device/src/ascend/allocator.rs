use std::sync::Arc;

use svod_dtype::DeviceSpec;

use super::device::AscendDevice;
use crate::allocator::{Allocator, BufferSpec, RawBuffer};
use crate::error::UnsupportedSnafu;
use crate::{Error, Result};

#[derive(Clone)]
pub struct AscendAllocator {
    pub dev: Arc<AscendDevice>,
    pub device_id: usize,
}

impl AscendAllocator {
    pub fn new(device_id: usize) -> Result<Self> {
        Ok(Self { dev: AscendDevice::open(device_id)?, device_id })
    }

    fn device_ptr(buffer: &RawBuffer) -> u64 {
        match buffer {
            RawBuffer::Ascend { device_ptr, .. } => *device_ptr,
            other => unreachable!("AscendAllocator used with a non-Ascend buffer: {other:?}"),
        }
    }
}

impl std::fmt::Debug for AscendAllocator {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AscendAllocator").field("device_id", &self.device_id).field("device", &self.dev).finish()
    }
}

impl Allocator for AscendAllocator {
    fn _alloc(&self, size: usize, _options: &BufferSpec, zero: bool) -> Result<RawBuffer> {
        let device_ptr =
            self.dev.allocate(size).map_err(|error| Error::AscendAllocFailed { size, reason: error.to_string() })?;
        let buffer = RawBuffer::Ascend { device_ptr, size, device: Arc::clone(&self.dev) };
        if zero && let Err(error) = self.dev.zero(device_ptr, size) {
            self._free(buffer, &BufferSpec::default());
            return Err(error);
        }
        Ok(buffer)
    }

    fn _free(&self, buffer: RawBuffer, _options: &BufferSpec) {
        let RawBuffer::Ascend { device_ptr, size, device } = &buffer else {
            tracing::debug!(?buffer, "AscendAllocator::free called with non-Ascend buffer; dropping");
            return;
        };
        if let Err(error) = device.free(*device_ptr) {
            tracing::warn!(?error, size, "Ascend allocation quarantined");
        }
    }

    fn _copyin(&self, dest: &RawBuffer, dest_off: usize, src: &[u8]) -> Result<()> {
        self.dev.copyin(Self::device_ptr(dest), dest_off, src)
    }

    fn _copyout(&self, dest: &mut [u8], src: &RawBuffer, src_off: usize) -> Result<()> {
        self.dev.copyout(dest, Self::device_ptr(src), src_off)
    }

    fn _transfer(&self, dest: &RawBuffer, dest_off: usize, src: &RawBuffer, src_off: usize, sz: usize) -> Result<()> {
        if !matches!((dest, src), (RawBuffer::Ascend { .. }, RawBuffer::Ascend { .. })) {
            return UnsupportedSnafu { op: "transfer" }.fail();
        }
        let dst_base = Self::device_ptr(dest);
        let src_base = Self::device_ptr(src);
        let dst = dst_base as usize + dest_off;
        let source = src_base as usize + src_off;
        if sz == 0 || dst == source {
            return Ok(());
        }
        let overlaps = dst < source.saturating_add(sz) && source < dst.saturating_add(sz);
        if !overlaps {
            return self.dev.transfer(dst_base, dest_off, src_base, src_off, sz);
        }

        // CANN does not specify memmove semantics for overlapping D2D ranges.
        // A temporary on the same stream preserves them and is reclaimed only
        // after a successful stream wait.
        let options = BufferSpec { cpu_access: false, ..BufferSpec::default() };
        let temporary = self._alloc(sz, &options, false)?;
        let temporary_ptr = Self::device_ptr(&temporary);
        let result = self
            .dev
            .transfer(temporary_ptr, 0, src_base, src_off, sz)
            .and_then(|()| self.dev.transfer(dst_base, dest_off, temporary_ptr, 0, sz));
        self._free(temporary, &options);
        result
    }

    fn synchronize(&self) -> Result<()> {
        self.dev.synchronize()
    }

    fn name(&self) -> &str {
        "ASCEND"
    }

    fn device_spec(&self) -> DeviceSpec {
        DeviceSpec::Ascend { device_id: self.device_id }
    }

    fn supports_device_local(&self) -> bool {
        true
    }
}
