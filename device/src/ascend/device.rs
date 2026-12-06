use std::collections::HashMap;
use std::ffi::c_void;
use std::ptr::{NonNull, null_mut};
use std::sync::{Arc, LazyLock, OnceLock};

use parking_lot::Mutex;
use svod_dtype::AscendArch;

use super::sys::{
    ACL_MEM_MALLOC_HUGE_FIRST, ACL_MEMCPY_DEVICE_TO_DEVICE, ACL_MEMCPY_DEVICE_TO_HOST, ACL_MEMCPY_HOST_TO_DEVICE,
    AclrtBinHandle, AclrtStream, Api, api,
};
use crate::{Error, Result};

pub(crate) const STAGING_BYTES: usize = 4 << 20;

static DEVICE_CACHE: LazyLock<Mutex<HashMap<usize, Arc<AscendDevice>>>> = LazyLock::new(Default::default);
static HAS_DEVICES: OnceLock<bool> = OnceLock::new();

pub fn has_devices() -> bool {
    *HAS_DEVICES.get_or_init(|| {
        api()
            .and_then(|api| {
                api.init().and_then(|()| {
                    let count = api.device_count()?;
                    for device_id in 0..count {
                        api.set_device(device_id as i32)?;
                        if api.soc_name().as_deref().and_then(AscendArch::parse).is_some() {
                            return Ok(true);
                        }
                    }
                    Ok(false)
                })
            })
            .unwrap_or(false)
    })
}

pub struct AscendDevice {
    api: &'static Api,
    device_id: usize,
    soc_name: String,
    arch: AscendArch,
    stream: AclrtStream,
    operation: Mutex<()>,
    staging: Mutex<Option<NonNull<u8>>>,
}

// SAFETY: the operation mutex serializes the shared stream and staging buffer.
// Every operation makes this device current on its calling thread first.
unsafe impl Send for AscendDevice {}
unsafe impl Sync for AscendDevice {}

impl std::fmt::Debug for AscendDevice {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AscendDevice")
            .field("device_id", &self.device_id)
            .field("soc_name", &self.soc_name)
            .field("arch", &self.arch)
            .finish_non_exhaustive()
    }
}

impl AscendDevice {
    pub fn open(device_id: usize) -> Result<Arc<Self>> {
        let mut cache = DEVICE_CACHE.lock();
        if let Some(device) = cache.get(&device_id) {
            return Ok(Arc::clone(device));
        }
        let device = Arc::new(Self::open_uncached(device_id)?);
        cache.insert(device_id, Arc::clone(&device));
        Ok(device)
    }

    /// Return an already-opened device without probing hardware or loading CANN.
    pub fn opened(device_id: usize) -> Option<Arc<Self>> {
        DEVICE_CACHE.lock().get(&device_id).cloned()
    }

    fn open_uncached(device_id: usize) -> Result<Self> {
        let api = api()?;
        api.init().map_err(|error| Error::NoAscendDevice { reason: error.to_string() })?;
        let count = api.device_count()?;
        let device_id =
            i32::try_from(device_id).ok().filter(|id| *id >= 0 && (*id as u32) < count).ok_or_else(|| {
                Error::NoAscendDevice {
                    reason: format!("device_id {device_id} out of range; {count} device(s) present"),
                }
            })?;
        api.set_device(device_id)?;
        let soc_name = api.soc_name().ok_or_else(|| Error::DeviceUnavailable {
            reason: "CANN does not export aclrtGetSocName; the Ascend SoC cannot be resolved".into(),
        })?;
        let arch = AscendArch::parse(&soc_name).ok_or_else(|| Error::NoAscendDevice {
            reason: format!("unsupported Ascend SoC {soc_name:?}; only Ascend 910B is supported"),
        })?;
        let mut stream = AclrtStream::NULL;
        // SAFETY: out-pointer to a live handle slot in the current device context.
        unsafe { (api.create_stream)(&mut stream) }.check("aclrtCreateStream")?;
        tracing::info!(device_id, soc_name = %soc_name, %arch, "opened Ascend device");
        Ok(Self {
            api,
            device_id: device_id as usize,
            soc_name,
            arch,
            stream,
            operation: Mutex::new(()),
            staging: Mutex::new(None),
        })
    }

    pub fn arch(&self) -> AscendArch {
        self.arch
    }

    pub fn soc_name(&self) -> &str {
        &self.soc_name
    }

    pub fn device_id(&self) -> usize {
        self.device_id
    }

    fn enter(&self) -> Result<&'static Api> {
        self.api.set_device(self.device_id as i32)?;
        Ok(self.api)
    }

    fn synchronize_unlocked(&self, api: &Api) -> Result<()> {
        // SAFETY: this device's live stream; the caller serializes operations.
        unsafe { (api.synchronize_stream)(self.stream) }.check("aclrtSynchronizeStream")
    }

    pub fn synchronize(&self) -> Result<()> {
        let _operation = self.operation.lock();
        let api = self.enter()?;
        self.synchronize_unlocked(api)
    }

    pub(crate) fn with_stream<T>(&self, f: impl FnOnce(&Api, AclrtStream) -> Result<T>) -> Result<T> {
        let _operation = self.operation.lock();
        let api = self.enter()?;
        f(api, self.stream)
    }

    pub(crate) fn synchronize_on_stream(&self, api: &Api) -> Result<()> {
        self.synchronize_unlocked(api)
    }

    pub(crate) fn allocate(&self, size: usize) -> Result<u64> {
        let _operation = self.operation.lock();
        let api = self.enter()?;
        let mut pointer = null_mut();
        // SAFETY: out-pointer to a live pointer slot; zero-sized allocations use
        // one byte so every RawBuffer still owns a unique device allocation.
        unsafe { (api.malloc)(&mut pointer, size.max(1), ACL_MEM_MALLOC_HUGE_FIRST) }.check("aclrtMalloc")?;
        NonNull::new(pointer)
            .map(|pointer| pointer.as_ptr() as usize as u64)
            .ok_or_else(|| Error::Runtime { message: "aclrtMalloc returned null".into() })
    }

    pub(crate) fn zero(&self, device_ptr: u64, size: usize) -> Result<()> {
        self.with_stream(|api, stream| {
            // SAFETY: the caller owns the device range; zero-sized allocations
            // still have one backing byte.
            unsafe { (api.memset_async)(device_ptr as usize as *mut c_void, size.max(1), 0, size.max(1), stream) }
                .check("aclrtMemsetAsync")
        })
    }

    fn staging_pointer(&self, api: &Api) -> Result<NonNull<u8>> {
        let mut staging = self.staging.lock();
        if let Some(pointer) = *staging {
            return Ok(pointer);
        }
        let mut pointer = null_mut();
        // SAFETY: out-pointer to a live pointer slot.
        unsafe { (api.malloc_host)(&mut pointer, STAGING_BYTES) }.check("aclrtMallocHost")?;
        let pointer = NonNull::new(pointer.cast::<u8>())
            .ok_or_else(|| Error::Runtime { message: "aclrtMallocHost returned null".into() })?;
        *staging = Some(pointer);
        Ok(pointer)
    }

    pub(crate) fn for_each_chunk(len: usize, mut step: impl FnMut(usize, usize) -> Result<()>) -> Result<()> {
        let mut done = 0;
        while done < len {
            let chunk = STAGING_BYTES.min(len - done);
            step(done, chunk)?;
            done += chunk;
        }
        Ok(())
    }

    pub(crate) fn copyin(&self, device_ptr: u64, offset: usize, src: &[u8]) -> Result<()> {
        self.with_stream(|api, stream| {
            let staging = self.staging_pointer(api)?;
            Self::for_each_chunk(src.len(), |done, chunk| {
                // SAFETY: chunk fits both the source and pinned staging buffer.
                unsafe { std::ptr::copy_nonoverlapping(src.as_ptr().add(done), staging.as_ptr(), chunk) };
                let dst = (device_ptr as usize + offset + done) as *mut c_void;
                // SAFETY: bounded by the caller; staging stays alive and is not
                // reused until the checked stream wait completes.
                unsafe {
                    (api.memcpy_async)(dst, chunk, staging.as_ptr().cast(), chunk, ACL_MEMCPY_HOST_TO_DEVICE, stream)
                }
                .check("aclrtMemcpyAsync(H2D)")?;
                self.synchronize_unlocked(api)
            })
        })
    }

    pub(crate) fn copyout(&self, dest: &mut [u8], device_ptr: u64, offset: usize) -> Result<()> {
        self.with_stream(|api, stream| {
            let staging = self.staging_pointer(api)?;
            Self::for_each_chunk(dest.len(), |done, chunk| {
                let src = (device_ptr as usize + offset + done) as *const c_void;
                // SAFETY: bounded by the caller; staging is exclusively held by
                // the operation lock and is read only after the checked wait.
                unsafe {
                    (api.memcpy_async)(staging.as_ptr().cast(), chunk, src, chunk, ACL_MEMCPY_DEVICE_TO_HOST, stream)
                }
                .check("aclrtMemcpyAsync(D2H)")?;
                self.synchronize_unlocked(api)?;
                unsafe { std::ptr::copy_nonoverlapping(staging.as_ptr(), dest.as_mut_ptr().add(done), chunk) };
                Ok(())
            })
        })
    }

    pub(crate) fn transfer(&self, dst: u64, dst_offset: usize, src: u64, src_offset: usize, size: usize) -> Result<()> {
        self.with_stream(|api, stream| {
            let dst = (dst as usize + dst_offset) as *mut c_void;
            let src = (src as usize + src_offset) as *const c_void;
            // SAFETY: the allocator validates buffer kinds and the caller bounds
            // both ranges. Overlap is handled with a temporary by the allocator.
            unsafe { (api.memcpy_async)(dst, size, src, size, ACL_MEMCPY_DEVICE_TO_DEVICE, stream) }
                .check("aclrtMemcpyAsync(D2D)")
        })
    }

    pub(crate) fn reclaim(sync: Result<()>, release: impl FnOnce() -> Result<()>) -> Result<()> {
        sync?;
        release()
    }

    pub(crate) fn free(&self, device_ptr: u64) -> Result<()> {
        let _operation = self.operation.lock();
        let api = self.enter()?;
        Self::reclaim(self.synchronize_unlocked(api), || {
            // SAFETY: successful synchronization retired every use of this
            // allocation on the sole stream; this is its owning allocation.
            unsafe { (api.free)(device_ptr as usize as *mut c_void) }.check("aclrtFree")
        })
    }

    pub(crate) fn unload(&self, binary: AclrtBinHandle) -> Result<()> {
        let _operation = self.operation.lock();
        let api = self.enter()?;
        Self::reclaim(self.synchronize_unlocked(api), || {
            // SAFETY: all launches on the sole stream completed successfully.
            unsafe { (api.binary_unload)(binary) }.check("aclrtBinaryUnLoad")
        })
    }
}

impl Drop for AscendDevice {
    fn drop(&mut self) {
        let Ok(()) = self.api.set_device(self.device_id as i32) else {
            tracing::warn!(device_id = self.device_id, "Ascend device cleanup could not set its context");
            return;
        };
        if let Err(error) = self.synchronize_unlocked(self.api) {
            tracing::warn!(?error, device_id = self.device_id, "Ascend device cleanup quarantined");
            return;
        }
        if let Some(staging) = self.staging.get_mut().take() {
            // SAFETY: staging was allocated by aclrtMallocHost and all work retired.
            unsafe { (self.api.free_host)(staging.as_ptr().cast()) };
        }
        // SAFETY: this device's stream, with all work retired.
        unsafe { (self.api.destroy_stream)(self.stream) };
    }
}
