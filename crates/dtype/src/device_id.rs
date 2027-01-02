//! Open, interned device identity (`DeviceId`, aliased as [`DeviceSpec`]).
//!
//! `DeviceId` replaces the closed `enum DeviceSpec` so out-of-tree backends
//! (ANE, Ascend, RKNN, QNN, etc.) can register and flow through Svod's IR,
//! scheduler, wire protocol, and caches without editing `svod-dtype`.
//!
//! # Cross-process hash invariant
//!
//! [`Hash`] hashes the canonical `(kind, instance)` pair — never the pointer or
//! any process-local intern slot — because `OptimizerWireGraph::decode_root`
//! asserts `rebuilt.content_hash == node.content_hash` across BEAM worker
//! processes and disk caches key on `UOp::content_hash`.

use std::collections::HashMap;
use std::fmt;
use std::hash::{Hash, Hasher};
use std::path::Path;
use std::sync::{LazyLock, RwLock};

struct DeviceIdData {
    /// Canonical uppercase family name (e.g. `"CPU"`, `"CUDA"`, `"METAL"`, `"ANE"`).
    kind: &'static str,
    /// Optional instance suffix (e.g. `Some("0")`, `Some("/path/to/file")`).
    instance: Option<&'static str>,
    /// Parsed numeric device index for indexed devices (`None` for singletons and `DISK`).
    device_id: Option<usize>,
    /// Canonical display string (`"CPU:0"`, `"CUDA:0"`, `"Metal:0"`, `"WebGPU"`, `"DISK:/path"`).
    canonical: &'static str,
}

static CPU0_DATA: DeviceIdData =
    DeviceIdData { kind: "CPU", instance: Some("0"), device_id: Some(0), canonical: "CPU:0" };
static WEBGPU_DATA: DeviceIdData =
    DeviceIdData { kind: "WEBGPU", instance: None, device_id: None, canonical: "WebGPU" };
static CUDA0_DATA: DeviceIdData =
    DeviceIdData { kind: "CUDA", instance: Some("0"), device_id: Some(0), canonical: "CUDA:0" };
static AMD0_DATA: DeviceIdData =
    DeviceIdData { kind: "AMD", instance: Some("0"), device_id: Some(0), canonical: "AMD:0" };
static METAL0_DATA: DeviceIdData =
    DeviceIdData { kind: "METAL", instance: Some("0"), device_id: Some(0), canonical: "Metal:0" };

static INTERNER: LazyLock<RwLock<HashMap<&'static str, &'static DeviceIdData>>> = LazyLock::new(|| {
    let mut map = HashMap::new();
    for entry in [&CPU0_DATA, &WEBGPU_DATA, &CUDA0_DATA, &AMD0_DATA, &METAL0_DATA] {
        map.insert(entry.canonical, entry);
    }
    RwLock::new(map)
});

/// Hook registered by `svod-device` to query `DeviceClass::max_buffers`.
pub type MaxBuffersHook = fn(&DeviceId) -> Option<Option<usize>>;

static MAX_BUFFERS_HOOK: RwLock<Option<MaxBuffersHook>> = RwLock::new(None);

/// Install the lookup hook used by [`DeviceId::max_buffers`].
pub fn set_max_buffers_hook(hook: MaxBuffersHook) {
    *MAX_BUFFERS_HOOK.write().expect("max_buffers hook lock poisoned") = Some(hook);
}

/// Open, interned device identifier.
///
/// Cheap (`Copy`, pointer-sized) and open to any backend family. Equality is
/// defined on canonical `(kind, instance)`; hashing is strictly deterministic
/// across processes.
#[derive(Clone, Copy)]
pub struct DeviceId(&'static DeviceIdData);

/// Compatibility alias for [`DeviceId`].
pub type DeviceSpec = DeviceId;

impl PartialEq for DeviceId {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        std::ptr::eq(self.0, other.0) || (self.0.kind == other.0.kind && self.0.instance == other.0.instance)
    }
}

impl Eq for DeviceId {}

impl PartialOrd for DeviceId {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for DeviceId {
    #[inline]
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        if std::ptr::eq(self.0, other.0) {
            return std::cmp::Ordering::Equal;
        }
        self.0.kind.cmp(other.0.kind).then_with(|| self.0.instance.cmp(&other.0.instance))
    }
}

impl Hash for DeviceId {
    #[inline]
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.0.kind.hash(state);
        self.0.instance.hash(state);
    }
}

impl fmt::Debug for DeviceId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "DeviceId({:?})", self.0.canonical)
    }
}

impl fmt::Display for DeviceId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.0.canonical)
    }
}

fn format_canonical(kind: &str, instance: Option<&str>) -> String {
    match (kind, instance) {
        ("METAL", Some(inst)) => format!("Metal:{inst}"),
        ("WEBGPU", None) => "WebGPU".to_string(),
        (k, Some(inst)) => format!("{k}:{inst}"),
        (k, None) => k.to_string(),
    }
}

fn intern(kind: &str, instance: Option<&str>, device_id: Option<usize>) -> DeviceId {
    assert!(!kind.is_empty() && !kind.contains(':'), "device kind must be non-empty without ':': {kind:?}");
    let kind_upper = kind.to_ascii_uppercase();

    // Lock-free fast paths for common built-ins.
    match (kind_upper.as_str(), instance) {
        ("CPU", None | Some("0")) => return DeviceId(&CPU0_DATA),
        ("WEBGPU", None) => return DeviceId(&WEBGPU_DATA),
        ("CUDA", Some("0")) => return DeviceId(&CUDA0_DATA),
        ("AMD", Some("0")) => return DeviceId(&AMD0_DATA),
        ("METAL", Some("0")) => return DeviceId(&METAL0_DATA),
        _ => {}
    }

    let canonical = format_canonical(&kind_upper, instance);

    if let Some(&existing) = INTERNER.read().expect("DeviceId interner lock poisoned").get(canonical.as_str()) {
        return DeviceId(existing);
    }

    let mut table = INTERNER.write().expect("DeviceId interner lock poisoned");
    if let Some(&existing) = table.get(canonical.as_str()) {
        return DeviceId(existing);
    }

    let kind_static: &'static str = Box::leak(kind_upper.into_boxed_str());
    let instance_static: Option<&'static str> =
        instance.map(|s| -> &'static str { Box::leak(s.to_owned().into_boxed_str()) });
    let canonical_static: &'static str = Box::leak(canonical.into_boxed_str());
    let data: &'static DeviceIdData = Box::leak(Box::new(DeviceIdData {
        kind: kind_static,
        instance: instance_static,
        device_id,
        canonical: canonical_static,
    }));
    table.insert(canonical_static, data);
    DeviceId(data)
}

impl DeviceId {
    /// Default host CPU device (`CPU:0`).
    #[inline]
    pub const fn cpu() -> Self {
        DeviceId(&CPU0_DATA)
    }

    /// Host CPU NUMA domain / socket `node_id` (`CPU:N`).
    #[inline]
    pub fn cpu_node(node_id: usize) -> Self {
        if node_id == 0 { DeviceId(&CPU0_DATA) } else { Self::indexed("CPU", node_id) }
    }

    /// WebGPU device.
    #[inline]
    pub const fn webgpu() -> Self {
        DeviceId(&WEBGPU_DATA)
    }

    /// CUDA GPU device `device_id`.
    #[inline]
    pub fn cuda(device_id: usize) -> Self {
        if device_id == 0 { DeviceId(&CUDA0_DATA) } else { Self::indexed("CUDA", device_id) }
    }

    /// AMD GPU device `device_id`.
    #[inline]
    pub fn amd(device_id: usize) -> Self {
        if device_id == 0 { DeviceId(&AMD0_DATA) } else { Self::indexed("AMD", device_id) }
    }

    /// Metal GPU device `device_id`.
    #[inline]
    pub fn metal(device_id: usize) -> Self {
        if device_id == 0 { DeviceId(&METAL0_DATA) } else { Self::indexed("METAL", device_id) }
    }

    /// File-backed `DISK` device (read-only mmap).
    pub fn disk(path: impl AsRef<Path>) -> Self {
        let lossy = path.as_ref().to_string_lossy();
        intern("DISK", Some(&lossy), None)
    }

    /// Construct a singleton device (no instance suffix), e.g. `DeviceId::singleton("WEBGPU")`.
    pub fn singleton(kind: &str) -> Self {
        intern(kind, None, None)
    }

    /// Construct an indexed device (`KIND:N`), e.g. `DeviceId::indexed("ANE", 0)`.
    pub fn indexed(kind: &str, device_id: usize) -> Self {
        let id_str = device_id.to_string();
        intern(kind, Some(&id_str), Some(device_id))
    }

    /// Construct a device with an arbitrary instance string (`KIND:instance`), preserving instance case.
    pub fn named(kind: &str, instance: &str) -> Self {
        let device_id = if kind.eq_ignore_ascii_case("DISK") { None } else { instance.parse::<usize>().ok() };
        intern(kind, Some(instance), device_id)
    }

    /// Parse a canonical device identifier string without requiring the device class
    /// to be registered in this process (used by serde and wire decoding).
    ///
    /// Preserves unknown device families (`"ANE:0"`, `"CUSTOM"`, `"NPU:foo/Bar"`)
    /// verbatim while normalizing built-in canonical formatting (`"Metal:0"`, `"WebGPU"`).
    pub fn from_canonical(s: &str) -> Option<Self> {
        if s.is_empty() {
            return None;
        }
        match s.split_once(':') {
            None => {
                if s.eq_ignore_ascii_case("CPU") {
                    Some(Self::cpu())
                } else {
                    Some(Self::singleton(s))
                }
            }
            Some((kind, instance)) => {
                if kind.is_empty() {
                    return None;
                }
                if kind.eq_ignore_ascii_case("DISK") {
                    Some(intern("DISK", Some(instance), None))
                } else if instance.is_empty() {
                    None
                } else {
                    Some(Self::named(kind, instance))
                }
            }
        }
    }

    /// Canonical string slice (e.g. `"CPU:0"`, `"CUDA:0"`, `"Metal:0"`, `"WebGPU"`, `"DISK:/path"`).
    #[inline]
    pub const fn canonical(&self) -> &'static str {
        self.0.canonical
    }

    /// Canonicalize the device spec to an owned `String`.
    ///
    /// # Examples
    ///
    /// ```
    /// use svod_dtype::DeviceSpec;
    ///
    /// assert_eq!(DeviceSpec::cpu().canonicalize(), "CPU:0");
    /// assert_eq!(DeviceSpec::cpu_node(1).canonicalize(), "CPU:1");
    /// assert_eq!(DeviceSpec::cuda(0).canonicalize(), "CUDA:0");
    /// assert_eq!(DeviceSpec::cuda(1).canonicalize(), "CUDA:1");
    /// ```
    #[inline]
    pub fn canonicalize(&self) -> String {
        self.0.canonical.to_string()
    }

    /// Canonical uppercase device family (strips instance/index/path).
    ///
    /// # Examples
    ///
    /// ```
    /// use svod_dtype::DeviceSpec;
    ///
    /// assert_eq!(DeviceSpec::cpu().base_type(), "CPU");
    /// assert_eq!(DeviceSpec::cuda(0).base_type(), "CUDA");
    /// assert_eq!(DeviceSpec::cuda(1).base_type(), "CUDA");
    /// ```
    #[inline]
    pub const fn base_type(&self) -> &'static str {
        self.0.kind
    }

    /// Optional instance suffix (e.g. `Some("0")` for `CUDA:0`, `Some("/tmp/a")` for `DISK:/tmp/a`).
    #[inline]
    pub const fn instance(&self) -> Option<&'static str> {
        self.0.instance
    }

    /// Numeric device index for indexed devices (`Some(0)` for `CPU:0`/`CUDA:0`, `None` for `WebGPU` or `DISK`).
    #[inline]
    pub const fn device_id(&self) -> Option<usize> {
        self.0.device_id
    }

    /// File path for a `DISK` device, or `None` for non-`DISK` devices or a pathless `DISK` spec.
    #[inline]
    pub fn disk_path(&self) -> Option<&Path> {
        self.is_disk().then_some(self.0.instance?).filter(|p| !p.is_empty()).map(Path::new)
    }

    /// Whether this is the host CPU device.
    #[inline]
    pub fn is_cpu(&self) -> bool {
        self.0.kind == "CPU"
    }

    /// Whether this is a file-backed `DISK` device.
    #[inline]
    pub fn is_disk(&self) -> bool {
        self.0.kind == "DISK"
    }

    /// Maximum buffer argument count for kernels on this device, or `None` if unlimited.
    ///
    /// Queries the `DeviceClass` hook installed by `svod-device` when available,
    /// falling back to built-in limits (`Metal: 31`, `WebGPU: 8`, `CUDA/AMD: 128`).
    pub fn max_buffers(&self) -> Option<usize> {
        if let Some(hook) = *MAX_BUFFERS_HOOK.read().expect("max_buffers hook lock poisoned")
            && let Some(limit) = hook(self)
        {
            return limit;
        }
        match self.0.kind {
            "CUDA" | "AMD" => Some(128),
            "METAL" => Some(31),
            "WEBGPU" => Some(8),
            _ => None,
        }
    }
}

#[cfg(feature = "serde")]
impl serde::Serialize for DeviceId {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(self.canonical())
    }
}

#[cfg(feature = "serde")]
impl<'de> serde::Deserialize<'de> for DeviceId {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct DeviceIdVisitor;

        impl serde::de::Visitor<'_> for DeviceIdVisitor {
            type Value = DeviceId;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a canonical device identifier string (e.g. \"CPU\", \"CUDA:0\", \"ANE:0\")")
            }

            fn visit_str<E: serde::de::Error>(self, value: &str) -> Result<Self::Value, E> {
                DeviceId::from_canonical(value)
                    .ok_or_else(|| E::custom(format!("invalid device identifier: {value:?}")))
            }
        }

        deserializer.deserialize_str(DeviceIdVisitor)
    }
}

#[cfg(test)]
#[path = "test/unit/device_id.rs"]
mod tests;
