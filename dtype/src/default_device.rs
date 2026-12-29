//! Thread-local default `DeviceSpec` for tensor construction and rangeify.
//!
//! Lives in `svod-dtype` (the lowest dep) so any crate — `svod-tensor`
//! constructors, `svod-schedule` rangeify intermediates, etc. — can read the
//! same default without forming a dependency cycle.
//!
//! Precedence:
//!   1. `with_default_device(spec, fn)` scope (thread-local).
//!   2. `set_default_device(spec)` thread-local override.
//!   3. `SVOD_DEVICE` env var (parsed once at first access; never falls back silently
//!      on unknown or malformed values).
//!   4. [`platform_default`]: `Metal:0` on macOS, `CPU` elsewhere (or a registered
//!      platform-default provider).

use std::cell::RefCell;
use std::sync::{OnceLock, RwLock};

use crate::DeviceSpec;

/// Parser hook used to resolve `SVOD_DEVICE` against registered device classes.
pub type DeviceParser = fn(&str) -> Result<DeviceSpec, String>;

/// Provider hook for the process platform default when `SVOD_DEVICE` is unset.
pub type PlatformDefaultProvider = fn() -> DeviceSpec;

thread_local! {
    static THREAD_DEFAULT: RefCell<Option<DeviceSpec>> = const { RefCell::new(None) };
}

static PROCESS_DEFAULT: OnceLock<DeviceSpec> = OnceLock::new();
static DEVICE_PARSER: RwLock<Option<DeviceParser>> = RwLock::new(None);
static PLATFORM_DEFAULT_PROVIDER: RwLock<Option<PlatformDefaultProvider>> = RwLock::new(None);

/// Install a custom parser for `SVOD_DEVICE` (called automatically by `svod-device`
/// when its `DeviceClass` registry initializes). Must be registered before the
/// first call to [`default_device`] that reads `SVOD_DEVICE`.
pub fn set_device_parser(parser: DeviceParser) {
    *DEVICE_PARSER.write().expect("device parser lock poisoned") = Some(parser);
}

/// Install a custom platform-default provider used when `SVOD_DEVICE` is unset.
/// Must be registered before the first call to [`default_device`].
pub fn set_platform_default(provider: PlatformDefaultProvider) {
    *PLATFORM_DEFAULT_PROVIDER.write().expect("platform default lock poisoned") = Some(provider);
}

/// Set the current thread's default device.
pub fn set_default_device(spec: DeviceSpec) {
    THREAD_DEFAULT.with(|t| *t.borrow_mut() = Some(spec));
}

/// Clear the thread-local override; subsequent calls fall back to env / platform default.
pub fn clear_default_device() {
    THREAD_DEFAULT.with(|t| *t.borrow_mut() = None);
}

/// Parse a `SVOD_DEVICE` string using the registered parser hook if present,
/// or the built-in fallback parser otherwise. Never silently falls back to CPU.
pub fn parse_env_device(s: &str) -> Result<DeviceSpec, String> {
    let trimmed = s.trim();
    if trimmed.is_empty() {
        return Err("empty SVOD_DEVICE specification".to_string());
    }
    if let Some(parser) = *DEVICE_PARSER.read().expect("device parser lock poisoned") {
        return parser(trimmed);
    }
    parse_simple(trimmed).ok_or_else(|| {
        format!(
            "unrecognized or malformed SVOD_DEVICE={trimmed:?} (register external device classes before reading default_device)"
        )
    })
}

/// Resolve the active default device, returning an error if `SVOD_DEVICE` is set
/// to an invalid or unregistered value and has not yet been cached.
pub fn try_default_device() -> Result<DeviceSpec, String> {
    if let Some(d) = THREAD_DEFAULT.with(|t| *t.borrow()) {
        return Ok(d);
    }
    if let Some(d) = PROCESS_DEFAULT.get() {
        return Ok(*d);
    }
    let resolved = match std::env::var("SVOD_DEVICE") {
        Ok(raw) if !raw.trim().is_empty() => parse_env_device(&raw)?,
        _ => platform_default(),
    };
    Ok(*PROCESS_DEFAULT.get_or_init(|| resolved))
}

/// Resolve the active default device.
///
/// Panics if `SVOD_DEVICE` is set to a non-empty value that is malformed or
/// names an unregistered device class (never silently falls back to CPU).
pub fn default_device() -> DeviceSpec {
    try_default_device().unwrap_or_else(|err| panic!("{err}"))
}

/// The device used when nothing selects one: the registered platform-default
/// provider if set, otherwise the Apple GPU on macOS and the CPU elsewhere.
/// `SVOD_DEVICE=CPU` opts out.
pub fn platform_default() -> DeviceSpec {
    if let Some(provider) = *PLATFORM_DEFAULT_PROVIDER.read().expect("platform default lock poisoned") {
        return provider();
    }
    builtin_platform_default()
}

fn builtin_platform_default() -> DeviceSpec {
    if cfg!(target_os = "macos") { DeviceSpec::metal(0) } else { DeviceSpec::cpu() }
}

/// Scoped override: runs `f` with `spec` as the default device, restoring
/// the previous value when the scope ends — including if `f` panics. The
/// restore is RAII so a caught unwind can't leak the override onto the thread.
pub fn with_default_device<R>(spec: DeviceSpec, f: impl FnOnce() -> R) -> R {
    let _guard = DefaultDeviceGuard { prev: THREAD_DEFAULT.with(|t| *t.borrow()) };
    set_default_device(spec);
    f()
}

/// Restores the captured thread-local default on drop.
struct DefaultDeviceGuard {
    prev: Option<DeviceSpec>,
}

impl Drop for DefaultDeviceGuard {
    fn drop(&mut self) {
        THREAD_DEFAULT.with(|t| *t.borrow_mut() = self.prev.take());
    }
}

/// Spawn a thread that inherits the CALLER's effective default device.
///
/// `default_device()` is thread-local: a bare `std::thread::spawn` silently
/// falls back to the process default (env var / CPU) even when the spawning
/// thread has an override, so tensors built on the worker land on the wrong
/// device. This captures the caller's effective default and installs it as a
/// scoped override on the new thread.
pub fn spawn_with_default_device<F, T>(f: F) -> std::thread::JoinHandle<T>
where
    F: FnOnce() -> T + Send + 'static,
    T: Send + 'static,
{
    let device = default_device();
    std::thread::spawn(move || with_default_device(device, f))
}

/// Minimal fallback `DeviceSpec` parser for `SVOD_DEVICE` before `svod-device`
/// installs its `DeviceClass`-backed parser. Supports `CPU`, `AMD[:N]` / `HIP`,
/// `METAL[:N]`, and `CUDA[:N]` / `GPU` (`NV` stays reserved for a userspace
/// driver, as in `svod-device`).
fn parse_simple(s: &str) -> Option<DeviceSpec> {
    let (kind, id) = match s.split_once(':') {
        Some((k, id)) => (k, Some(id)),
        None => (s, None),
    };
    let upper = kind.to_ascii_uppercase();
    let device_id = || -> Option<usize> {
        match id {
            Some(n) => n.parse().ok(),
            None => Some(0),
        }
    };
    match upper.as_str() {
        "CPU" => match id {
            None | Some("0") => Some(DeviceSpec::cpu()),
            _ => None,
        },
        "AMD" | "HIP" => Some(DeviceSpec::amd(device_id()?)),
        "METAL" => Some(DeviceSpec::metal(device_id()?)),
        "CUDA" | "GPU" => Some(DeviceSpec::cuda(device_id()?)),
        _ => None,
    }
}

#[cfg(test)]
#[path = "test/unit/default_device.rs"]
mod tests;
