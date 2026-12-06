use std::ffi::{CStr, c_char, c_int, c_void};
use std::ptr::null_mut;
use std::sync::OnceLock;

use libloading::Library;

use crate::error::describe;
use crate::{Error, Result};

macro_rules! handles {
    ($($name:ident),* $(,)?) => {$(
        #[repr(transparent)]
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        pub struct $name(pub *mut c_void);

        impl $name {
            pub const NULL: Self = Self(null_mut());
        }

        // SAFETY: CANN handles are process-wide identifiers. Device context
        // affinity is handled by AscendDevice::enter on every calling thread.
        unsafe impl Send for $name {}
        unsafe impl Sync for $name {}
    )*};
}

handles!(AclrtStream, AclrtBinHandle, AclrtFuncHandle, AclrtArgsHandle, AclrtParamHandle);

#[repr(transparent)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AclError(pub c_int);

impl AclError {
    pub const SUCCESS: Self = Self(0);

    pub fn check(self, call: &'static str) -> Result<()> {
        if self == Self::SUCCESS { Ok(()) } else { Err(Error::AscendRuntime { call, code: self.0 }) }
    }
}

#[repr(C)]
pub struct AclrtLaunchKernelCfg {
    pub attrs: *mut c_void,
    pub num_attrs: usize,
}

#[repr(C)]
pub struct AclrtBinaryLoadOptions {
    pub options: *mut c_void,
    pub num_opt: usize,
}

pub const ACL_MEM_MALLOC_HUGE_FIRST: c_int = 0;
pub const ACL_MEMCPY_HOST_TO_HOST: c_int = 0;
pub const ACL_MEMCPY_HOST_TO_DEVICE: c_int = 1;
pub const ACL_MEMCPY_DEVICE_TO_HOST: c_int = 2;
pub const ACL_MEMCPY_DEVICE_TO_DEVICE: c_int = 3;

macro_rules! dl_api {
    ($($field:ident = $symbol:literal: fn($($arg:ty),* $(,)?);)*
      @optional $($optional:ident = $optional_symbol:literal: fn($($optional_arg:ty),* $(,)?)-> $optional_result:ty;)*) => {
        pub struct Api {
            $(pub $field: unsafe extern "C" fn($($arg),*) -> AclError,)*
            $(pub $optional: Option<unsafe extern "C" fn($($optional_arg),*) -> $optional_result>,)*
            _library: Library,
            init_status: OnceLock<AclError>,
        }

        impl Api {
            fn bind(library: Library, library_name: &str) -> Result<Self> {
                $(let $optional = unsafe { library.get::<unsafe extern "C" fn($($optional_arg),*) -> $optional_result>(
                    $optional_symbol.as_bytes()
                ) }.ok().map(|symbol| *symbol);)*
                Ok(Self {
                    $($field: crate::error::dlsym(&library, library_name, $symbol.as_bytes())
                        .map_err(unavailable)?,)*
                    $($optional,)*
                    _library: library,
                    init_status: OnceLock::new(),
                })
            }
        }

        pub const SYMBOLS: &[(&str, &str)] = &[$((stringify!($field), $symbol)),*];
        pub const OPTIONAL_SYMBOLS: &[(&str, &str)] = &[$((stringify!($optional), $optional_symbol)),*];
    };
}

dl_api! {
    init = "aclInit": fn(*const c_char);
    get_device_count = "aclrtGetDeviceCount": fn(*mut u32);
    set_device = "aclrtSetDevice": fn(c_int);
    malloc = "aclrtMalloc": fn(*mut *mut c_void, usize, c_int);
    free = "aclrtFree": fn(*mut c_void);
    malloc_host = "aclrtMallocHost": fn(*mut *mut c_void, usize);
    free_host = "aclrtFreeHost": fn(*mut c_void);
    create_stream = "aclrtCreateStream": fn(*mut AclrtStream);
    destroy_stream = "aclrtDestroyStream": fn(AclrtStream);
    synchronize_stream = "aclrtSynchronizeStream": fn(AclrtStream);
    memcpy_async = "aclrtMemcpyAsync": fn(*mut c_void, usize, *const c_void, usize, c_int, AclrtStream);
    memset_async = "aclrtMemsetAsync": fn(*mut c_void, usize, c_int, usize, AclrtStream);
    binary_load_from_data =
        "aclrtBinaryLoadFromData": fn(*const c_void, usize, *const AclrtBinaryLoadOptions, *mut AclrtBinHandle);
    binary_load_from_file =
        "aclrtBinaryLoadFromFile": fn(*const c_char, *mut AclrtBinaryLoadOptions, *mut AclrtBinHandle);
    binary_get_function = "aclrtBinaryGetFunction": fn(AclrtBinHandle, *const c_char, *mut AclrtFuncHandle);
    binary_unload = "aclrtBinaryUnLoad": fn(AclrtBinHandle);
    kernel_args_init = "aclrtKernelArgsInit": fn(AclrtFuncHandle, *mut AclrtArgsHandle);
    kernel_args_append =
        "aclrtKernelArgsAppend": fn(AclrtArgsHandle, *mut c_void, usize, *mut AclrtParamHandle);
    kernel_args_finalize = "aclrtKernelArgsFinalize": fn(AclrtArgsHandle);
    launch_kernel_with_config = "aclrtLaunchKernelWithConfig": fn(
        AclrtFuncHandle, u32, AclrtStream, *mut AclrtLaunchKernelCfg, AclrtArgsHandle, *mut c_void
    );
    @optional
    get_soc_name = "aclrtGetSocName": fn() -> *const c_char;
}

// SAFETY: immutable after construction, the library is retained forever, and
// all device/context affinity is handled by the opened-device layer.
unsafe impl Send for Api {}
unsafe impl Sync for Api {}

pub const LIBRARIES: &[&str] = &["libacl_rt.so", "libascendcl.so"];

fn unavailable(reason: String) -> Error {
    Error::DeviceUnavailable { reason }
}

impl Api {
    fn load() -> Result<Self> {
        let mut failures = Vec::new();
        for name in LIBRARIES {
            // SAFETY: loading a shared library does not call any CANN entry point.
            match unsafe { Library::new(*name) } {
                Ok(library) => match Self::bind(library, name) {
                    Ok(api) => return Ok(api),
                    Err(error) => failures.push(error.to_string()),
                },
                Err(error) => failures.push(format!("cannot load {name}: {}", describe(&error))),
            }
        }
        Err(unavailable(failures.join("; ")))
    }

    pub fn init(&self) -> Result<()> {
        let status = *self.init_status.get_or_init(|| {
            // SAFETY: null requests the default CANN configuration.
            unsafe { (self.init)(std::ptr::null()) }
        });
        status.check("aclInit")
    }

    pub fn device_count(&self) -> Result<u32> {
        let mut count = 0;
        // SAFETY: out-pointer to a live integer.
        unsafe { (self.get_device_count)(&mut count) }.check("aclrtGetDeviceCount")?;
        Ok(count)
    }

    pub fn set_device(&self, device_id: c_int) -> Result<()> {
        // SAFETY: callers range-check the ordinal at open; subsequent calls use
        // the same opened ordinal to establish this thread's current context.
        unsafe { (self.set_device)(device_id) }.check("aclrtSetDevice")
    }

    pub fn soc_name(&self) -> Option<String> {
        let get_soc_name = self.get_soc_name?;
        // SAFETY: CANN returns a NUL-terminated SoC label, or null.
        let name = unsafe { get_soc_name() };
        if name.is_null() {
            return None;
        }
        // SAFETY: guaranteed by the aclrtGetSocName contract. Copy the label so
        // no Rust reference borrows CANN-owned storage.
        unsafe { CStr::from_ptr(name) }.to_str().ok().map(str::to_owned)
    }
}

static API: OnceLock<std::result::Result<Api, String>> = OnceLock::new();

pub fn api() -> Result<&'static Api> {
    API.get_or_init(|| Api::load().map_err(|error| error.to_string()))
        .as_ref()
        .map_err(|reason| unavailable(reason.clone()))
}
