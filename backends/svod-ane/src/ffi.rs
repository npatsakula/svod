//! Runtime-bound CoreFoundation, IOSurface, and Espresso `e5rt` FFI shim.
//!
//! Nothing here links against Apple frameworks at build time: all libraries are
//! `dlopen`ed on first use via `libloading`, so `svod-ane` compiles on Linux
//! and macOS alike and reports [`svod_device::Error::DeviceUnavailable`] when
//! the Apple runtime is absent.

use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::marker::PhantomData;
use std::path::Path;
use std::ptr;
use std::sync::OnceLock;

use libloading::Library;
use parking_lot::RwLock;
use svod_device::{Error, Result};

pub type E5Error = u32;
pub type E5Obj = *mut c_void;
pub type CfTypeRef = *const c_void;
pub type CfDictionaryRef = *const c_void;
pub type CfNumberRef = *const c_void;
pub type IoSurfaceRef = *mut c_void;

/// `e5rt_e5_compiler_options_set_compute_device_types_mask` bit for ANE only.
pub const E5RT_COMPUTE_DEVICE_ANE_ONLY: u64 = 0x4;

/// macOS `QOS_CLASS_USER_INTERACTIVE` (`0x21`) for low-latency ANE execution streams.
const QOS_CLASS_USER_INTERACTIVE: u32 = 0x21;

/// `kIOSurfaceLockReadOnly`.
pub const IOSURFACE_LOCK_READ_ONLY: u32 = 1;

/// `kCFNumberSInt64Type`.
const CF_NUMBER_SINT64_TYPE: isize = 4;

const CORE_FOUNDATION_PATH: &str = "/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation";
const IOKIT_PATH: &str = "/System/Library/Frameworks/IOKit.framework/IOKit";
const IOSURFACE_PATH: &str = "/System/Library/Frameworks/IOSurface.framework/IOSurface";
const ESPRESSO_PATH: &str = "/System/Library/PrivateFrameworks/Espresso.framework/Espresso";

fn unavailable(reason: impl Into<String>) -> Error {
    Error::DeviceUnavailable { reason: reason.into() }
}

fn load_lib(path: &str) -> Result<Library> {
    // SAFETY: Apple system frameworks resolved through the dyld shared cache.
    unsafe { Library::new(path) }.map_err(|e| unavailable(format!("cannot load {path}: {e}")))
}

unsafe fn load_sym<T: Copy>(lib: &Library, name: &[u8]) -> Result<T> {
    // SAFETY: caller matches `T` to the exported C ABI signature.
    let sym: libloading::Symbol<'_, T> = unsafe { lib.get(name) }.map_err(|e| {
        let sym_name = String::from_utf8_lossy(name);
        unavailable(format!("missing symbol {sym_name}: {e}"))
    })?;
    Ok(*sym)
}

unsafe fn load_opt_sym<T: Copy>(lib: &Library, name: &[u8]) -> Option<T> {
    // SAFETY: caller matches `T` to the exported C ABI signature.
    unsafe { lib.get::<T>(name) }.ok().map(|s| *s)
}

/// Return the raw address of an exported global symbol (exact `dlsym` pointer).
unsafe fn load_global_addr(lib: &Library, name: &[u8]) -> Result<*const c_void> {
    let sym: libloading::Symbol<'_, *const c_void> = unsafe { lib.get(name) }.map_err(|e| {
        let sym_name = String::from_utf8_lossy(name);
        unavailable(format!("missing global {sym_name}: {e}"))
    })?;
    Ok(*sym)
}

/// Read the value of an exported global variable of type `T`.
unsafe fn load_global_val<T: Copy>(lib: &Library, name: &[u8]) -> Result<T> {
    let sym: libloading::Symbol<'_, *const T> = unsafe { lib.get(name) }.map_err(|e| {
        let sym_name = String::from_utf8_lossy(name);
        unavailable(format!("missing global {sym_name}: {e}"))
    })?;
    Ok(unsafe { **sym })
}

pub(crate) struct AneLibs {
    _cf: Library,
    _iosurface: Library,
    _espresso: Library,

    // CoreFoundation
    cf_dictionary_create: unsafe extern "C" fn(
        CfTypeRef,
        *const CfTypeRef,
        *const CfTypeRef,
        isize,
        *const c_void,
        *const c_void,
    ) -> CfDictionaryRef,
    cf_number_create: unsafe extern "C" fn(CfTypeRef, isize, *const c_void) -> CfNumberRef,
    cf_release: unsafe extern "C" fn(CfTypeRef),
    cf_key_callbacks: *const c_void,
    cf_val_callbacks: *const c_void,

    // IOSurface
    k_width: CfTypeRef,
    k_height: CfTypeRef,
    k_bytes_per_element: CfTypeRef,
    k_bytes_per_row: CfTypeRef,
    k_alloc_size: CfTypeRef,
    k_pixel_format: CfTypeRef,
    iosurface_create: unsafe extern "C" fn(CfDictionaryRef) -> IoSurfaceRef,
    iosurface_lock: unsafe extern "C" fn(IoSurfaceRef, u32, *mut u32) -> c_int,
    iosurface_unlock: unsafe extern "C" fn(IoSurfaceRef, u32, *mut u32) -> c_int,
    iosurface_get_base_address: unsafe extern "C" fn(IoSurfaceRef) -> *mut c_void,
    iosurface_get_alloc_size: unsafe extern "C" fn(IoSurfaceRef) -> usize,
    iosurface_get_id: unsafe extern "C" fn(IoSurfaceRef) -> u32,

    // Espresso e5rt
    e5rt_get_last_error_message: unsafe extern "C" fn() -> *const c_char,
    e5rt_error_code_get_string: unsafe extern "C" fn(E5Error) -> *const c_char,

    e5rt_e5_compiler_config_options_create: unsafe extern "C" fn(*mut E5Obj) -> E5Error,
    e5rt_e5_compiler_config_options_set_cache_bundle_location: unsafe extern "C" fn(E5Obj, *const c_char) -> E5Error,
    e5rt_e5_compiler_config_options_release: unsafe extern "C" fn(*mut E5Obj) -> E5Error,

    e5rt_e5_compiler_create_with_config: unsafe extern "C" fn(*mut E5Obj, E5Obj) -> E5Error,
    e5rt_e5_compiler_release: unsafe extern "C" fn(*mut E5Obj) -> E5Error,

    e5rt_e5_compiler_options_create: unsafe extern "C" fn(*mut E5Obj) -> E5Error,
    e5rt_e5_compiler_options_set_compute_device_types_mask: unsafe extern "C" fn(E5Obj, u64) -> E5Error,
    e5rt_e5_compiler_options_set_force_recompilation: unsafe extern "C" fn(E5Obj, u8) -> E5Error,
    e5rt_e5_compiler_options_release: unsafe extern "C" fn(*mut E5Obj) -> E5Error,

    e5rt_e5_compiler_compile: unsafe extern "C" fn(E5Obj, *const c_char, E5Obj, *mut E5Obj) -> E5Error,
    e5rt_program_library_release: unsafe extern "C" fn(*mut E5Obj) -> E5Error,

    e5rt_program_library_retain_program_function: unsafe extern "C" fn(E5Obj, *const c_char, *mut E5Obj) -> E5Error,
    e5rt_program_function_release: unsafe extern "C" fn(*mut E5Obj) -> E5Error,

    e5rt_precompiled_compute_op_create_options_create_with_program_function:
        unsafe extern "C" fn(*mut E5Obj, E5Obj) -> E5Error,
    e5rt_precompiled_compute_op_create_options_release: unsafe extern "C" fn(*mut E5Obj) -> E5Error,

    e5rt_execution_stream_operation_create_precompiled_compute_operation_with_options:
        unsafe extern "C" fn(*mut E5Obj, E5Obj) -> E5Error,
    e5rt_execution_stream_operation_release: unsafe extern "C" fn(*mut E5Obj) -> E5Error,

    e5rt_execution_stream_operation_retain_input_port:
        unsafe extern "C" fn(E5Obj, *const c_char, *mut E5Obj) -> E5Error,
    e5rt_execution_stream_operation_retain_output_port:
        unsafe extern "C" fn(E5Obj, *const c_char, *mut E5Obj) -> E5Error,
    e5rt_io_port_retain_tensor_desc: unsafe extern "C" fn(E5Obj, *mut E5Obj) -> E5Error,
    e5rt_io_port_bind_buffer_object: unsafe extern "C" fn(E5Obj, E5Obj) -> E5Error,
    e5rt_io_port_release: unsafe extern "C" fn(*mut E5Obj) -> E5Error,

    e5rt_tensor_desc_get_size: unsafe extern "C" fn(E5Obj, *mut usize) -> E5Error,
    e5rt_tensor_desc_get_rank: unsafe extern "C" fn(E5Obj, *mut usize) -> E5Error,
    e5rt_tensor_desc_get_shape: unsafe extern "C" fn(E5Obj, *mut usize, *mut *const usize) -> E5Error,
    e5rt_tensor_desc_get_strides: unsafe extern "C" fn(E5Obj, *mut usize, *mut *const isize) -> E5Error,
    e5rt_tensor_desc_release: unsafe extern "C" fn(*mut E5Obj) -> E5Error,

    e5rt_buffer_object_create_from_iosurface: unsafe extern "C" fn(*mut E5Obj, IoSurfaceRef) -> E5Error,
    e5rt_buffer_object_release: unsafe extern "C" fn(*mut E5Obj) -> E5Error,

    e5rt_execution_stream_create: unsafe extern "C" fn(*mut E5Obj) -> E5Error,
    e5rt_execution_stream_operation_prepare_op_for_encode: unsafe extern "C" fn(E5Obj) -> E5Error,
    e5rt_execution_stream_encode_operation: unsafe extern "C" fn(E5Obj, E5Obj) -> E5Error,
    e5rt_execution_stream_execute_sync: unsafe extern "C" fn(E5Obj) -> E5Error,
    e5rt_execution_stream_reset: unsafe extern "C" fn(E5Obj) -> E5Error,
    e5rt_execution_stream_release: unsafe extern "C" fn(*mut E5Obj) -> E5Error,

    // Optional e5rt performance & warm-start symbols (gracefully skipped if absent)
    e5rt_e5_compiler_options_set_enable_reshape_with_minimal_allocations:
        Option<unsafe extern "C" fn(E5Obj, u8) -> E5Error>,
    e5rt_execution_stream_set_quality_of_service: Option<unsafe extern "C" fn(E5Obj, u32) -> E5Error>,
    e5rt_execution_stream_prewire_in_use_allocations: Option<unsafe extern "C" fn(E5Obj) -> E5Error>,
    e5rt_program_library_get_e5_bundle_path: Option<unsafe extern "C" fn(E5Obj, *mut *const c_char) -> E5Error>,
    e5rt_program_library_create: Option<unsafe extern "C" fn(*const c_char, *mut E5Obj) -> E5Error>,
}

// SAFETY: `AneLibs` stores only immutable function pointers and static
// CoreFoundation key pointers from loaded system dylibs.
unsafe impl Send for AneLibs {}
unsafe impl Sync for AneLibs {}

static ANE_LIBS: OnceLock<std::result::Result<AneLibs, String>> = OnceLock::new();

pub(crate) fn libs() -> Result<&'static AneLibs> {
    match ANE_LIBS.get_or_init(|| AneLibs::load().map_err(|e| e.to_string())) {
        Ok(libs) => Ok(libs),
        Err(reason) => Err(unavailable(reason.clone())),
    }
}

/// Whether the Apple ANE runtime (`CoreFoundation` + `IOSurface` + Espresso `e5rt`)
/// is available on this host.
pub fn has_ane_runtime() -> bool {
    libs().is_ok()
}

/// Diagnostic reason why the ANE runtime failed to load, or `None` when available.
pub fn runtime_unavailable_reason() -> Option<String> {
    libs().err().map(|e| e.to_string())
}

fn probe_ane_hardware() -> Result<()> {
    let iokit = load_lib(IOKIT_PATH)?;
    // SAFETY: `IOServiceMatching`, `IOServiceGetMatchingService`, and
    // `IOObjectRelease` are standard IOKit C exports on macOS.
    unsafe {
        let io_service_matching: unsafe extern "C" fn(*const c_char) -> CfDictionaryRef =
            load_sym(&iokit, b"IOServiceMatching\0")?;
        let io_service_get_matching_service: unsafe extern "C" fn(u32, CfDictionaryRef) -> u32 =
            load_sym(&iokit, b"IOServiceGetMatchingService\0")?;
        let io_object_release: unsafe extern "C" fn(u32) -> c_int = load_sym(&iokit, b"IOObjectRelease\0")?;

        for class_name in [c"H1xANELoadBalancer", c"H11ANEIn", c"AppleH11ANEInterface", c"AppleH13ANEInterface"] {
            let matching = io_service_matching(class_name.as_ptr());
            if matching.is_null() {
                continue;
            }
            // `IOServiceGetMatchingService` consumes one reference to `matching`.
            let service = io_service_get_matching_service(0, matching);
            if service != 0 {
                let _ = io_object_release(service);
                return Ok(());
            }
        }
    }
    Err(unavailable("no Apple Neural Engine IOKit hardware service found on this host"))
}

impl AneLibs {
    fn load() -> Result<Self> {
        if !cfg!(all(target_os = "macos", target_arch = "aarch64")) {
            return Err(unavailable("Apple Neural Engine is only available on Apple Silicon (aarch64) macOS"));
        }
        probe_ane_hardware()?;
        let cf = load_lib(CORE_FOUNDATION_PATH)?;
        let iosurface = load_lib(IOSURFACE_PATH)?;
        let espresso = load_lib(ESPRESSO_PATH)?;

        // SAFETY: symbol names and signatures verified against macOS
        // CoreFoundation, IOSurface, and Espresso.framework exports.
        unsafe {
            let cf_key_callbacks = load_global_addr(&cf, b"kCFTypeDictionaryKeyCallBacks\0")?;
            let cf_val_callbacks = load_global_addr(&cf, b"kCFTypeDictionaryValueCallBacks\0")?;

            let k_width = load_global_val::<CfTypeRef>(&iosurface, b"kIOSurfaceWidth\0")?;
            let k_height = load_global_val::<CfTypeRef>(&iosurface, b"kIOSurfaceHeight\0")?;
            let k_bytes_per_element = load_global_val::<CfTypeRef>(&iosurface, b"kIOSurfaceBytesPerElement\0")?;
            let k_bytes_per_row = load_global_val::<CfTypeRef>(&iosurface, b"kIOSurfaceBytesPerRow\0")?;
            let k_alloc_size = load_global_val::<CfTypeRef>(&iosurface, b"kIOSurfaceAllocSize\0")?;
            let k_pixel_format = load_global_val::<CfTypeRef>(&iosurface, b"kIOSurfacePixelFormat\0")?;

            Ok(Self {
                cf_dictionary_create: load_sym(&cf, b"CFDictionaryCreate\0")?,
                cf_number_create: load_sym(&cf, b"CFNumberCreate\0")?,
                cf_release: load_sym(&cf, b"CFRelease\0")?,
                cf_key_callbacks,
                cf_val_callbacks,

                k_width,
                k_height,
                k_bytes_per_element,
                k_bytes_per_row,
                k_alloc_size,
                k_pixel_format,
                iosurface_create: load_sym(&iosurface, b"IOSurfaceCreate\0")?,
                iosurface_lock: load_sym(&iosurface, b"IOSurfaceLock\0")?,
                iosurface_unlock: load_sym(&iosurface, b"IOSurfaceUnlock\0")?,
                iosurface_get_base_address: load_sym(&iosurface, b"IOSurfaceGetBaseAddress\0")?,
                iosurface_get_alloc_size: load_sym(&iosurface, b"IOSurfaceGetAllocSize\0")?,
                iosurface_get_id: load_sym(&iosurface, b"IOSurfaceGetID\0")?,

                e5rt_get_last_error_message: load_sym(&espresso, b"e5rt_get_last_error_message\0")?,
                e5rt_error_code_get_string: load_sym(&espresso, b"e5rt_error_code_get_string\0")?,

                e5rt_e5_compiler_config_options_create: load_sym(
                    &espresso,
                    b"e5rt_e5_compiler_config_options_create\0",
                )?,
                e5rt_e5_compiler_config_options_set_cache_bundle_location: load_sym(
                    &espresso,
                    b"e5rt_e5_compiler_config_options_set_cache_bundle_location\0",
                )?,
                e5rt_e5_compiler_config_options_release: load_sym(
                    &espresso,
                    b"e5rt_e5_compiler_config_options_release\0",
                )?,

                e5rt_e5_compiler_create_with_config: load_sym(&espresso, b"e5rt_e5_compiler_create_with_config\0")?,
                e5rt_e5_compiler_release: load_sym(&espresso, b"e5rt_e5_compiler_release\0")?,

                e5rt_e5_compiler_options_create: load_sym(&espresso, b"e5rt_e5_compiler_options_create\0")?,
                e5rt_e5_compiler_options_set_compute_device_types_mask: load_sym(
                    &espresso,
                    b"e5rt_e5_compiler_options_set_compute_device_types_mask\0",
                )?,
                e5rt_e5_compiler_options_set_force_recompilation: load_sym(
                    &espresso,
                    b"e5rt_e5_compiler_options_set_force_recompilation\0",
                )?,
                e5rt_e5_compiler_options_release: load_sym(&espresso, b"e5rt_e5_compiler_options_release\0")?,

                e5rt_e5_compiler_compile: load_sym(&espresso, b"e5rt_e5_compiler_compile\0")?,
                e5rt_program_library_release: load_sym(&espresso, b"e5rt_program_library_release\0")?,

                e5rt_program_library_retain_program_function: load_sym(
                    &espresso,
                    b"e5rt_program_library_retain_program_function\0",
                )?,
                e5rt_program_function_release: load_sym(&espresso, b"e5rt_program_function_release\0")?,

                e5rt_precompiled_compute_op_create_options_create_with_program_function: load_sym(
                    &espresso,
                    b"e5rt_precompiled_compute_op_create_options_create_with_program_function\0",
                )?,
                e5rt_precompiled_compute_op_create_options_release: load_sym(
                    &espresso,
                    b"e5rt_precompiled_compute_op_create_options_release\0",
                )?,

                e5rt_execution_stream_operation_create_precompiled_compute_operation_with_options: load_sym(
                    &espresso,
                    b"e5rt_execution_stream_operation_create_precompiled_compute_operation_with_options\0",
                )?,
                e5rt_execution_stream_operation_release: load_sym(
                    &espresso,
                    b"e5rt_execution_stream_operation_release\0",
                )?,

                e5rt_execution_stream_operation_retain_input_port: load_sym(
                    &espresso,
                    b"e5rt_execution_stream_operation_retain_input_port\0",
                )?,
                e5rt_execution_stream_operation_retain_output_port: load_sym(
                    &espresso,
                    b"e5rt_execution_stream_operation_retain_output_port\0",
                )?,
                e5rt_io_port_retain_tensor_desc: load_sym(&espresso, b"e5rt_io_port_retain_tensor_desc\0")?,
                e5rt_io_port_bind_buffer_object: load_sym(&espresso, b"e5rt_io_port_bind_buffer_object\0")?,
                e5rt_io_port_release: load_sym(&espresso, b"e5rt_io_port_release\0")?,

                e5rt_tensor_desc_get_size: load_sym(&espresso, b"e5rt_tensor_desc_get_size\0")?,
                e5rt_tensor_desc_get_rank: load_sym(&espresso, b"e5rt_tensor_desc_get_rank\0")?,
                e5rt_tensor_desc_get_shape: load_sym(&espresso, b"e5rt_tensor_desc_get_shape\0")?,
                e5rt_tensor_desc_get_strides: load_sym(&espresso, b"e5rt_tensor_desc_get_strides\0")?,
                e5rt_tensor_desc_release: load_sym(&espresso, b"e5rt_tensor_desc_release\0")?,

                e5rt_buffer_object_create_from_iosurface: load_sym(
                    &espresso,
                    b"e5rt_buffer_object_create_from_iosurface\0",
                )?,
                e5rt_buffer_object_release: load_sym(&espresso, b"e5rt_buffer_object_release\0")?,

                e5rt_execution_stream_create: load_sym(&espresso, b"e5rt_execution_stream_create\0")?,
                e5rt_execution_stream_operation_prepare_op_for_encode: load_sym(
                    &espresso,
                    b"e5rt_execution_stream_operation_prepare_op_for_encode\0",
                )?,
                e5rt_execution_stream_encode_operation: load_sym(
                    &espresso,
                    b"e5rt_execution_stream_encode_operation\0",
                )?,
                e5rt_execution_stream_execute_sync: load_sym(&espresso, b"e5rt_execution_stream_execute_sync\0")?,
                e5rt_execution_stream_reset: load_sym(&espresso, b"e5rt_execution_stream_reset\0")?,
                e5rt_execution_stream_release: load_sym(&espresso, b"e5rt_execution_stream_release\0")?,

                e5rt_e5_compiler_options_set_enable_reshape_with_minimal_allocations: load_opt_sym(
                    &espresso,
                    b"e5rt_e5_compiler_options_set_enable_reshape_with_minimal_allocations\0",
                ),
                e5rt_execution_stream_set_quality_of_service: load_opt_sym(
                    &espresso,
                    b"e5rt_execution_stream_set_quality_of_service\0",
                ),
                e5rt_execution_stream_prewire_in_use_allocations: load_opt_sym(
                    &espresso,
                    b"e5rt_execution_stream_prewire_in_use_allocations\0",
                ),
                e5rt_program_library_get_e5_bundle_path: load_opt_sym(
                    &espresso,
                    b"e5rt_program_library_get_e5_bundle_path\0",
                ),
                e5rt_program_library_create: load_opt_sym(&espresso, b"e5rt_program_library_create\0"),

                _cf: cf,
                _iosurface: iosurface,
                _espresso: espresso,
            })
        }
    }

    pub(crate) fn check(&self, step: &str, rc: E5Error) -> Result<()> {
        if rc == 0 {
            return Ok(());
        }
        // SAFETY: e5rt returns static/thread-local C strings or null.
        let code_str = unsafe {
            let p = (self.e5rt_error_code_get_string)(rc);
            if p.is_null() { "unknown".to_string() } else { CStr::from_ptr(p).to_string_lossy().into_owned() }
        };
        let msg = unsafe {
            let p = (self.e5rt_get_last_error_message)();
            if p.is_null() { String::new() } else { CStr::from_ptr(p).to_string_lossy().into_owned() }
        };
        Err(Error::GraphOffload { reason: format!("e5rt {step} failed ({rc} / {code_str}): {msg}") })
    }
}

/// RAII guard for temporary `e5rt` handles that must be released on exit
/// without clobbering `e5rt_get_last_error_message()` before `libs.check(...)`.
struct E5ObjGuard {
    raw: E5Obj,
    release: unsafe extern "C" fn(*mut E5Obj) -> E5Error,
}

impl E5ObjGuard {
    fn new(raw: E5Obj, release: unsafe extern "C" fn(*mut E5Obj) -> E5Error) -> Self {
        Self { raw, release }
    }

    fn as_ptr(&self) -> E5Obj {
        self.raw
    }
}

impl Drop for E5ObjGuard {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            // SAFETY: `self.raw` was created with +1 retain count matching `self.release`.
            unsafe { (self.release)(&mut self.raw) };
        }
    }
}

/// RAII guard ensuring `IOSurfaceUnlock` always runs even on early error or panic.
struct IoSurfaceLockGuard<'a> {
    libs: &'static AneLibs,
    raw: IoSurfaceRef,
    options: u32,
    unlocked: bool,
    _marker: PhantomData<&'a IoSurfaceHandle>,
}

impl IoSurfaceLockGuard<'_> {
    fn unlock(mut self) -> Result<()> {
        self.unlocked = true;
        // SAFETY: `self.raw` is currently locked with `self.options`.
        let urc = unsafe { (self.libs.iosurface_unlock)(self.raw, self.options, ptr::null_mut()) };
        if urc != 0 {
            let mode = if self.options == IOSURFACE_LOCK_READ_ONLY { "read" } else { "write" };
            return Err(Error::Runtime { message: format!("IOSurfaceUnlock({mode}) failed: {urc}") });
        }
        Ok(())
    }
}

impl Drop for IoSurfaceLockGuard<'_> {
    fn drop(&mut self) {
        if !self.unlocked {
            // SAFETY: `self.raw` is still locked because `unlock()` did not run.
            unsafe { (self.libs.iosurface_unlock)(self.raw, self.options, ptr::null_mut()) };
        }
    }
}

/// Owned RAII handle to a macOS `IOSurfaceRef`.
#[derive(Debug)]
pub struct IoSurfaceHandle {
    raw: IoSurfaceRef,
    requested_bytes: usize,
    alloc_bytes: usize,
    surface_id: u32,
    rw: RwLock<()>,
}

// SAFETY: `IOSurfaceRef` is an opaque kernel-backed handle; concurrent CPU
// accesses are synchronized via `self.rw` (preventing `&mut [u8]` aliasing UB)
// and `IOSurfaceLock`/`IOSurfaceUnlock`.
unsafe impl Send for IoSurfaceHandle {}
unsafe impl Sync for IoSurfaceHandle {}

impl IoSurfaceHandle {
    /// Allocate a 1D byte-addressed `IOSurface` of at least `bytes` bytes.
    pub fn allocate(bytes: usize) -> Result<Self> {
        let libs = libs()?;
        // IOSurface requires non-zero width/allocSize.
        let alloc_req = i64::try_from(bytes.max(1)).map_err(|_| Error::OutOfMemory {
            size: bytes,
            reason: format!("IOSurface allocation size {bytes} overflows i64"),
        })?;
        let one: i64 = 1;
        let zero: i64 = 0;

        // SAFETY: CoreFoundation dictionary creation + immediate release of temporary CFNumber/CFDictionary.
        unsafe {
            let cf_width =
                (libs.cf_number_create)(ptr::null(), CF_NUMBER_SINT64_TYPE, (&alloc_req as *const i64).cast());
            let cf_height = (libs.cf_number_create)(ptr::null(), CF_NUMBER_SINT64_TYPE, (&one as *const i64).cast());
            let cf_bpe = (libs.cf_number_create)(ptr::null(), CF_NUMBER_SINT64_TYPE, (&one as *const i64).cast());
            let cf_bpr = (libs.cf_number_create)(ptr::null(), CF_NUMBER_SINT64_TYPE, (&alloc_req as *const i64).cast());
            let cf_alloc =
                (libs.cf_number_create)(ptr::null(), CF_NUMBER_SINT64_TYPE, (&alloc_req as *const i64).cast());
            let cf_pf = (libs.cf_number_create)(ptr::null(), CF_NUMBER_SINT64_TYPE, (&zero as *const i64).cast());

            let keys = [
                libs.k_width,
                libs.k_height,
                libs.k_bytes_per_element,
                libs.k_bytes_per_row,
                libs.k_alloc_size,
                libs.k_pixel_format,
            ];
            let vals = [cf_width, cf_height, cf_bpe, cf_bpr, cf_alloc, cf_pf];

            if vals.iter().any(|v| v.is_null()) {
                for v in vals {
                    if !v.is_null() {
                        (libs.cf_release)(v);
                    }
                }
                return Err(Error::OutOfMemory { size: bytes, reason: "CFNumberCreate returned null".into() });
            }

            let dict = (libs.cf_dictionary_create)(
                ptr::null(),
                keys.as_ptr(),
                vals.as_ptr(),
                keys.len() as isize,
                libs.cf_key_callbacks,
                libs.cf_val_callbacks,
            );
            for v in vals {
                (libs.cf_release)(v);
            }
            if dict.is_null() {
                return Err(Error::OutOfMemory { size: bytes, reason: "CFDictionaryCreate returned null".into() });
            }

            let raw = (libs.iosurface_create)(dict);
            (libs.cf_release)(dict);

            if raw.is_null() {
                return Err(Error::OutOfMemory {
                    size: bytes,
                    reason: format!("IOSurfaceCreate failed for {bytes} bytes"),
                });
            }

            let alloc_bytes = (libs.iosurface_get_alloc_size)(raw);
            if alloc_bytes < bytes {
                (libs.cf_release)(raw.cast());
                return Err(Error::OutOfMemory {
                    size: bytes,
                    reason: format!("IOSurfaceCreate allocated {alloc_bytes} bytes, fewer than requested {bytes}"),
                });
            }
            let surface_id = (libs.iosurface_get_id)(raw);
            Ok(Self { raw, requested_bytes: bytes, alloc_bytes, surface_id, rw: RwLock::new(()) })
        }
    }

    pub fn raw(&self) -> IoSurfaceRef {
        self.raw
    }

    pub fn surface_id(&self) -> u32 {
        self.surface_id
    }

    pub fn requested_bytes(&self) -> usize {
        self.requested_bytes
    }

    pub fn alloc_bytes(&self) -> usize {
        self.alloc_bytes
    }

    /// Lock the surface read-only and run `f` with its byte slice.
    pub fn with_read_lock<R>(&self, f: impl FnOnce(&[u8]) -> R) -> Result<R> {
        let libs = libs()?;
        let _rw_guard = self.rw.read();
        // SAFETY: `self.raw` is a valid retained IOSurfaceRef; `_rw_guard` prevents
        // concurrent writers and `lock_guard` guarantees `IOSurfaceUnlock` runs
        // before `_rw_guard` drops even on error or panic.
        unsafe {
            let rc = (libs.iosurface_lock)(self.raw, IOSURFACE_LOCK_READ_ONLY, ptr::null_mut());
            if rc != 0 {
                return Err(Error::Runtime { message: format!("IOSurfaceLock(read) failed: {rc}") });
            }
            let lock_guard = IoSurfaceLockGuard {
                libs,
                raw: self.raw,
                options: IOSURFACE_LOCK_READ_ONLY,
                unlocked: false,
                _marker: PhantomData,
            };
            let base = (libs.iosurface_get_base_address)(self.raw) as *const u8;
            let len = self.requested_bytes.min(self.alloc_bytes);
            if len > 0 && base.is_null() {
                return Err(Error::Runtime {
                    message: format!("IOSurfaceGetBaseAddress(read) returned null for {len}-byte surface"),
                });
            }
            let slice = if len == 0 { &[] } else { std::slice::from_raw_parts(base, len) };
            let out = f(slice);
            lock_guard.unlock()?;
            Ok(out)
        }
    }

    /// Lock the surface read-write and run `f` with its mutable byte slice.
    pub fn with_write_lock<R>(&self, f: impl FnOnce(&mut [u8]) -> R) -> Result<R> {
        let libs = libs()?;
        let _rw_guard = self.rw.write();
        // SAFETY: `self.raw` is a valid retained IOSurfaceRef; `_rw_guard` guarantees
        // exclusive CPU access to `&mut [u8]` and `lock_guard` guarantees
        // `IOSurfaceUnlock` runs before `_rw_guard` drops even on error or panic.
        unsafe {
            let rc = (libs.iosurface_lock)(self.raw, 0, ptr::null_mut());
            if rc != 0 {
                return Err(Error::Runtime { message: format!("IOSurfaceLock(write) failed: {rc}") });
            }
            let lock_guard =
                IoSurfaceLockGuard { libs, raw: self.raw, options: 0, unlocked: false, _marker: PhantomData };
            let base = (libs.iosurface_get_base_address)(self.raw) as *mut u8;
            let len = self.requested_bytes.min(self.alloc_bytes);
            if len > 0 && base.is_null() {
                return Err(Error::Runtime {
                    message: format!("IOSurfaceGetBaseAddress(write) returned null for {len}-byte surface"),
                });
            }
            let slice = if len == 0 { &mut [] } else { std::slice::from_raw_parts_mut(base, len) };
            let out = f(slice);
            lock_guard.unlock()?;
            Ok(out)
        }
    }
}

impl Drop for IoSurfaceHandle {
    fn drop(&mut self) {
        if !self.raw.is_null()
            && let Ok(libs) = libs()
        {
            // SAFETY: `self.raw` was created by `IOSurfaceCreate` with +1 retain count.
            unsafe { (libs.cf_release)(self.raw.cast()) };
        }
    }
}

/// Tensor descriptor metadata queried from an `e5rt` I/O port.
#[derive(Debug, Clone)]
pub struct E5PortLayout {
    pub size_bytes: usize,
    pub shape: Vec<usize>,
    pub strides_bytes: Vec<isize>,
}

impl E5PortLayout {
    /// True if the port layout is tightly packed row-major matching `compact_bytes`.
    pub fn is_compact(&self, compact_bytes: usize) -> bool {
        self.size_bytes == compact_bytes
    }
}

/// Owned `e5rt_program_library` handle.
pub struct E5ProgramLibrary {
    raw: E5Obj,
}

unsafe impl Send for E5ProgramLibrary {}
unsafe impl Sync for E5ProgramLibrary {}

impl Drop for E5ProgramLibrary {
    fn drop(&mut self) {
        if !self.raw.is_null()
            && let Ok(libs) = libs()
        {
            unsafe { (libs.e5rt_program_library_release)(&mut self.raw) };
        }
    }
}

/// Owned `e5rt_program_function` handle.
pub struct E5ProgramFunction {
    raw: E5Obj,
    _library: std::sync::Arc<E5ProgramLibrary>,
}

unsafe impl Send for E5ProgramFunction {}
unsafe impl Sync for E5ProgramFunction {}

impl E5ProgramFunction {
    /// Query the on-disk compiled `e5` bundle path if the runtime exports
    /// `e5rt_program_library_get_e5_bundle_path`.
    pub fn bundle_path(&self) -> Option<std::path::PathBuf> {
        let libs = libs().ok()?;
        let getter = libs.e5rt_program_library_get_e5_bundle_path?;
        let mut raw_path: *const c_char = ptr::null();
        // SAFETY: `self._library.raw` is a live `e5rt_program_library`.
        let rc = unsafe { getter(self._library.raw, &mut raw_path) };
        if rc != 0 || raw_path.is_null() {
            return None;
        }
        // SAFETY: `e5rt` returns a borrowed NUL-terminated path string while library is live.
        let s = unsafe { CStr::from_ptr(raw_path) }.to_str().ok()?;
        if s.is_empty() { None } else { Some(std::path::PathBuf::from(s)) }
    }
}

impl Drop for E5ProgramFunction {
    fn drop(&mut self) {
        if !self.raw.is_null()
            && let Ok(libs) = libs()
        {
            unsafe { (libs.e5rt_program_function_release)(&mut self.raw) };
        }
    }
}

/// Owned `e5rt_buffer_object` wrapping an `IOSurfaceRef`.
pub struct E5BufferObject {
    raw: E5Obj,
}

unsafe impl Send for E5BufferObject {}
unsafe impl Sync for E5BufferObject {}

impl E5BufferObject {
    pub fn from_iosurface(surface: &IoSurfaceHandle) -> Result<Self> {
        let libs = libs()?;
        let mut raw: E5Obj = ptr::null_mut();
        unsafe {
            libs.check(
                "buffer_object_create_from_iosurface",
                (libs.e5rt_buffer_object_create_from_iosurface)(&mut raw, surface.raw()),
            )?;
        }
        if raw.is_null() {
            return Err(Error::GraphOffload {
                reason: "e5rt buffer_object_create_from_iosurface returned null handle".into(),
            });
        }
        Ok(Self { raw })
    }
}

impl Drop for E5BufferObject {
    fn drop(&mut self) {
        if !self.raw.is_null()
            && let Ok(libs) = libs()
        {
            unsafe { (libs.e5rt_buffer_object_release)(&mut self.raw) };
        }
    }
}

/// Owned `e5rt_io_port` handle.
pub struct E5IoPort {
    raw: E5Obj,
}

// SAFETY: `e5rt_io_port` handles may be moved across threads; mutating binds
// require `&mut self` (so `E5IoPort` is intentionally `!Sync`).
unsafe impl Send for E5IoPort {}

impl E5IoPort {
    pub fn layout(&self) -> Result<E5PortLayout> {
        let libs = libs()?;
        unsafe {
            let mut desc_raw: E5Obj = ptr::null_mut();
            libs.check("io_port_retain_tensor_desc", (libs.e5rt_io_port_retain_tensor_desc)(self.raw, &mut desc_raw))?;
            if desc_raw.is_null() {
                return Err(Error::GraphOffload {
                    reason: "e5rt io_port_retain_tensor_desc returned null handle".into(),
                });
            }
            let desc = E5ObjGuard::new(desc_raw, libs.e5rt_tensor_desc_release);

            let mut size_bytes = 0usize;
            let mut rank = 0usize;
            let mut shape_rank = 0usize;
            let mut strides_rank = 0usize;
            let mut shape_ptr: *const usize = ptr::null();
            let mut strides_ptr: *const isize = ptr::null();

            libs.check("tensor_desc_get_size", (libs.e5rt_tensor_desc_get_size)(desc.as_ptr(), &mut size_bytes))?;
            libs.check("tensor_desc_get_rank", (libs.e5rt_tensor_desc_get_rank)(desc.as_ptr(), &mut rank))?;
            libs.check(
                "tensor_desc_get_shape",
                (libs.e5rt_tensor_desc_get_shape)(desc.as_ptr(), &mut shape_rank, &mut shape_ptr),
            )?;
            libs.check(
                "tensor_desc_get_strides",
                (libs.e5rt_tensor_desc_get_strides)(desc.as_ptr(), &mut strides_rank, &mut strides_ptr),
            )?;
            if shape_rank != rank || strides_rank != rank {
                return Err(Error::GraphOffload {
                    reason: format!(
                        "e5rt tensor_desc rank mismatch: rank={rank}, shape_rank={shape_rank}, strides_rank={strides_rank}"
                    ),
                });
            }
            if rank > 0 && (shape_ptr.is_null() || strides_ptr.is_null()) {
                return Err(Error::GraphOffload {
                    reason: format!("e5rt tensor_desc returned null shape/strides pointer for rank {rank}"),
                });
            }
            let shape = if rank == 0 { Vec::new() } else { std::slice::from_raw_parts(shape_ptr, rank).to_vec() };
            let strides_bytes =
                if rank == 0 { Vec::new() } else { std::slice::from_raw_parts(strides_ptr, rank).to_vec() };
            Ok(E5PortLayout { size_bytes, shape, strides_bytes })
        }
    }

    pub fn bind(&mut self, buffer: &E5BufferObject) -> Result<()> {
        let libs = libs()?;
        unsafe {
            libs.check("io_port_bind_buffer_object", (libs.e5rt_io_port_bind_buffer_object)(self.raw, buffer.raw))
        }
    }
}

impl Drop for E5IoPort {
    fn drop(&mut self) {
        if !self.raw.is_null()
            && let Ok(libs) = libs()
        {
            unsafe { (libs.e5rt_io_port_release)(&mut self.raw) };
        }
    }
}

/// Owned `e5rt_execution_stream_operation` created from a compiled program function.
pub struct E5ComputeOp {
    raw: E5Obj,
}

// SAFETY: `e5rt_execution_stream_operation` may be moved across threads;
// concurrent mutation/prepare is prevented by `&mut self` (intentionally `!Sync`).
unsafe impl Send for E5ComputeOp {}

impl E5ComputeOp {
    pub fn from_function(func: &E5ProgramFunction) -> Result<Self> {
        let libs = libs()?;
        unsafe {
            let mut opts_raw: E5Obj = ptr::null_mut();
            libs.check(
                "precompiled_compute_op_create_options",
                (libs.e5rt_precompiled_compute_op_create_options_create_with_program_function)(&mut opts_raw, func.raw),
            )?;
            if opts_raw.is_null() {
                return Err(Error::GraphOffload {
                    reason: "e5rt precompiled_compute_op_create_options returned null handle".into(),
                });
            }
            let opts = E5ObjGuard::new(opts_raw, libs.e5rt_precompiled_compute_op_create_options_release);

            let mut op: E5Obj = ptr::null_mut();
            libs.check(
                "create_precompiled_compute_operation",
                (libs.e5rt_execution_stream_operation_create_precompiled_compute_operation_with_options)(
                    &mut op,
                    opts.as_ptr(),
                ),
            )?;
            if op.is_null() {
                return Err(Error::GraphOffload {
                    reason: "e5rt create_precompiled_compute_operation returned null handle".into(),
                });
            }
            Ok(Self { raw: op })
        }
    }

    pub fn retain_input_port(&self, name: &str) -> Result<E5IoPort> {
        let libs = libs()?;
        let cname =
            CString::new(name).map_err(|_| Error::GraphOffload { reason: format!("invalid port name {name:?}") })?;
        let mut port: E5Obj = ptr::null_mut();
        unsafe {
            libs.check(
                "retain_input_port",
                (libs.e5rt_execution_stream_operation_retain_input_port)(self.raw, cname.as_ptr(), &mut port),
            )?;
        }
        if port.is_null() {
            return Err(Error::GraphOffload { reason: format!("e5rt retain_input_port({name:?}) returned null") });
        }
        Ok(E5IoPort { raw: port })
    }

    pub fn retain_output_port(&self, name: &str) -> Result<E5IoPort> {
        let libs = libs()?;
        let cname =
            CString::new(name).map_err(|_| Error::GraphOffload { reason: format!("invalid port name {name:?}") })?;
        let mut port: E5Obj = ptr::null_mut();
        unsafe {
            libs.check(
                "retain_output_port",
                (libs.e5rt_execution_stream_operation_retain_output_port)(self.raw, cname.as_ptr(), &mut port),
            )?;
        }
        if port.is_null() {
            return Err(Error::GraphOffload { reason: format!("e5rt retain_output_port({name:?}) returned null") });
        }
        Ok(E5IoPort { raw: port })
    }

    pub fn prepare_for_encode(&mut self) -> Result<()> {
        let libs = libs()?;
        unsafe {
            libs.check("prepare_op_for_encode", (libs.e5rt_execution_stream_operation_prepare_op_for_encode)(self.raw))
        }
    }

    pub fn raw_id(&self) -> usize {
        self.raw as usize
    }
}

impl Drop for E5ComputeOp {
    fn drop(&mut self) {
        if !self.raw.is_null()
            && let Ok(libs) = libs()
        {
            unsafe { (libs.e5rt_execution_stream_operation_release)(&mut self.raw) };
        }
    }
}

/// Owned `e5rt_execution_stream` handle.
pub struct E5ExecutionStream {
    raw: E5Obj,
}

// SAFETY: `e5rt_execution_stream` may be moved across threads; all operations
// require `&mut self` (intentionally `!Sync`, wrapped in `Mutex` when shared).
unsafe impl Send for E5ExecutionStream {}

impl E5ExecutionStream {
    pub fn new() -> Result<Self> {
        let libs = libs()?;
        let mut raw: E5Obj = ptr::null_mut();
        unsafe {
            libs.check("execution_stream_create", (libs.e5rt_execution_stream_create)(&mut raw))?;
        }
        if raw.is_null() {
            return Err(Error::GraphOffload { reason: "e5rt execution_stream_create returned null handle".into() });
        }
        if let Some(set_qos) = libs.e5rt_execution_stream_set_quality_of_service {
            // SAFETY: `raw` is a valid `e5rt_execution_stream`; ignore non-zero return if unsupported.
            let _ = unsafe { set_qos(raw, QOS_CLASS_USER_INTERACTIVE) };
        }
        Ok(Self { raw })
    }

    pub fn prewire_in_use_allocations(&mut self) {
        if let Ok(libs) = libs()
            && let Some(prewire) = libs.e5rt_execution_stream_prewire_in_use_allocations
        {
            // SAFETY: `self.raw` is a valid `e5rt_execution_stream`.
            let _ = unsafe { prewire(self.raw) };
        }
    }

    pub fn reset(&mut self) -> Result<()> {
        let libs = libs()?;
        unsafe { libs.check("execution_stream_reset", (libs.e5rt_execution_stream_reset)(self.raw)) }
    }

    pub fn encode(&mut self, op: &E5ComputeOp) -> Result<()> {
        let libs = libs()?;
        unsafe {
            libs.check(
                "execution_stream_encode_operation",
                (libs.e5rt_execution_stream_encode_operation)(self.raw, op.raw),
            )
        }
    }

    pub fn execute_sync(&mut self) -> Result<()> {
        let libs = libs()?;
        unsafe { libs.check("execution_stream_execute_sync", (libs.e5rt_execution_stream_execute_sync)(self.raw)) }
    }
}

impl Drop for E5ExecutionStream {
    fn drop(&mut self) {
        if !self.raw.is_null()
            && let Ok(libs) = libs()
        {
            unsafe { (libs.e5rt_execution_stream_release)(&mut self.raw) };
        }
    }
}

/// Compile a MIL file (`model.mil`) to an ANE-only (`mask = 0x4`) `E5ProgramFunction`,
/// persisting the compiled `H16C.bundle` inside `cache_bundle_dir`.
pub fn compile_mil_ane_only(
    mil_path: &Path,
    cache_bundle_dir: &Path,
    force_recompile: bool,
) -> Result<E5ProgramFunction> {
    let libs = libs()?;
    let c_mil = CString::new(mil_path.to_string_lossy().as_bytes())
        .map_err(|_| Error::GraphOffload { reason: "MIL path contains NUL byte".into() })?;
    let c_cache = CString::new(cache_bundle_dir.to_string_lossy().as_bytes())
        .map_err(|_| Error::GraphOffload { reason: "cache path contains NUL byte".into() })?;
    let c_main = CString::new("main").expect("valid C string");

    unsafe {
        let mut cfg_raw: E5Obj = ptr::null_mut();
        libs.check("compiler_config_options_create", (libs.e5rt_e5_compiler_config_options_create)(&mut cfg_raw))?;
        if cfg_raw.is_null() {
            return Err(Error::GraphOffload {
                reason: "e5rt compiler_config_options_create returned null handle".into(),
            });
        }
        let cfg = E5ObjGuard::new(cfg_raw, libs.e5rt_e5_compiler_config_options_release);

        libs.check(
            "set_cache_bundle_location",
            (libs.e5rt_e5_compiler_config_options_set_cache_bundle_location)(cfg.as_ptr(), c_cache.as_ptr()),
        )?;

        let mut compiler_raw: E5Obj = ptr::null_mut();
        libs.check(
            "compiler_create_with_config",
            (libs.e5rt_e5_compiler_create_with_config)(&mut compiler_raw, cfg.as_ptr()),
        )?;
        if compiler_raw.is_null() {
            return Err(Error::GraphOffload { reason: "e5rt compiler_create_with_config returned null handle".into() });
        }
        let compiler = E5ObjGuard::new(compiler_raw, libs.e5rt_e5_compiler_release);
        drop(cfg);

        let mut opts_raw: E5Obj = ptr::null_mut();
        libs.check("compiler_options_create", (libs.e5rt_e5_compiler_options_create)(&mut opts_raw))?;
        if opts_raw.is_null() {
            return Err(Error::GraphOffload { reason: "e5rt compiler_options_create returned null handle".into() });
        }
        let opts = E5ObjGuard::new(opts_raw, libs.e5rt_e5_compiler_options_release);

        libs.check(
            "set_compute_device_types_mask(ANE)",
            (libs.e5rt_e5_compiler_options_set_compute_device_types_mask)(opts.as_ptr(), E5RT_COMPUTE_DEVICE_ANE_ONLY),
        )?;
        if let Some(set_min_alloc) = libs.e5rt_e5_compiler_options_set_enable_reshape_with_minimal_allocations {
            let _ = set_min_alloc(opts.as_ptr(), 1);
        }
        if force_recompile {
            libs.check(
                "set_force_recompilation",
                (libs.e5rt_e5_compiler_options_set_force_recompilation)(opts.as_ptr(), 1),
            )?;
        }

        let mut lib_raw: E5Obj = ptr::null_mut();
        libs.check(
            "e5_compiler_compile(ANE)",
            (libs.e5rt_e5_compiler_compile)(compiler.as_ptr(), c_mil.as_ptr(), opts.as_ptr(), &mut lib_raw),
        )?;
        if lib_raw.is_null() {
            return Err(Error::GraphOffload {
                reason: "e5rt e5_compiler_compile(ANE) returned null library handle".into(),
            });
        }
        drop(opts);
        drop(compiler);

        let library = std::sync::Arc::new(E5ProgramLibrary { raw: lib_raw });
        let mut fn_raw: E5Obj = ptr::null_mut();
        libs.check(
            "program_library_retain_program_function(main)",
            (libs.e5rt_program_library_retain_program_function)(library.raw, c_main.as_ptr(), &mut fn_raw),
        )?;
        if fn_raw.is_null() {
            return Err(Error::GraphOffload {
                reason: "e5rt program_library_retain_program_function(main) returned null handle".into(),
            });
        }

        Ok(E5ProgramFunction { raw: fn_raw, _library: library })
    }
}

/// Load a previously compiled `e5` bundle directly via `e5rt_program_library_create`
/// without invoking the MIL frontend compiler.
pub fn load_precompiled_e5_bundle(bundle_path: &Path) -> Result<E5ProgramFunction> {
    let libs = libs()?;
    let create_lib = libs.e5rt_program_library_create.ok_or_else(|| Error::GraphOffload {
        reason: "e5rt_program_library_create symbol is unavailable on this host".into(),
    })?;
    let c_bundle = CString::new(bundle_path.to_string_lossy().as_bytes())
        .map_err(|_| Error::GraphOffload { reason: "e5 bundle path contains NUL byte".into() })?;
    let c_main = CString::new("main").expect("valid C string");

    unsafe {
        let mut lib_raw: E5Obj = ptr::null_mut();
        libs.check("program_library_create", create_lib(c_bundle.as_ptr(), &mut lib_raw))?;
        if lib_raw.is_null() {
            return Err(Error::GraphOffload {
                reason: "e5rt program_library_create returned null library handle".into(),
            });
        }
        let library = std::sync::Arc::new(E5ProgramLibrary { raw: lib_raw });
        let mut fn_raw: E5Obj = ptr::null_mut();
        libs.check(
            "program_library_retain_program_function(main)",
            (libs.e5rt_program_library_retain_program_function)(library.raw, c_main.as_ptr(), &mut fn_raw),
        )?;
        if fn_raw.is_null() {
            return Err(Error::GraphOffload {
                reason: "e5rt program_library_retain_program_function(main) returned null handle".into(),
            });
        }
        Ok(E5ProgramFunction { raw: fn_raw, _library: library })
    }
}
