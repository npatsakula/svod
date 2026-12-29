//! Capability declarations and tolerance helpers for conformance targets.

use std::ops::{BitOr, BitOrAssign};

use enumset::{EnumSet, enum_set};
use svod_dtype::{DType, DeviceSpec, ScalarDType};
use svod_tensor::{PrepareConfig, Tensor};

/// Set of scalar data types supported by a backend, backed by [`EnumSet<ScalarDType>`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct DTypeSet(pub EnumSet<ScalarDType>);

impl DTypeSet {
    pub const EMPTY: Self = Self(EnumSet::empty());
    pub const F16: Self = Self(enum_set!(ScalarDType::Float16));
    pub const BF16: Self = Self(enum_set!(ScalarDType::BFloat16));
    pub const F32: Self = Self(enum_set!(ScalarDType::Float32));
    pub const F64: Self = Self(enum_set!(ScalarDType::Float64));
    pub const FP8E4M3: Self = Self(enum_set!(ScalarDType::FP8E4M3));
    pub const FP8E5M2: Self = Self(enum_set!(ScalarDType::FP8E5M2));
    pub const FP8E4M3FNUZ: Self = Self(enum_set!(ScalarDType::FP8E4M3FNUZ));
    pub const FP8E5M2FNUZ: Self = Self(enum_set!(ScalarDType::FP8E5M2FNUZ));
    /// Standard OCP FP8 formats (`FP8E4M3` and `FP8E5M2`).
    pub const FP8: Self = Self(enum_set!(ScalarDType::FP8E4M3 | ScalarDType::FP8E5M2));
    pub const I8: Self = Self(enum_set!(ScalarDType::Int8));
    pub const I16: Self = Self(enum_set!(ScalarDType::Int16));
    pub const I32: Self = Self(enum_set!(ScalarDType::Int32));
    pub const I64: Self = Self(enum_set!(ScalarDType::Int64));
    pub const U8: Self = Self(enum_set!(ScalarDType::UInt8));
    pub const U16: Self = Self(enum_set!(ScalarDType::UInt16));
    pub const U32: Self = Self(enum_set!(ScalarDType::UInt32));
    pub const U64: Self = Self(enum_set!(ScalarDType::UInt64));
    pub const BOOL: Self = Self(enum_set!(ScalarDType::Bool));

    /// Standard floating-point dtypes eligible as a backend's primary float dtype.
    pub const ANY_FLOAT: Self = Self(enum_set!(ScalarDType::Float32 | ScalarDType::Float16 | ScalarDType::BFloat16));

    /// All standard scalar types supported by CPU backends (Clang and LLVM).
    pub const CPU_ALL: Self = Self(enum_set!(
        ScalarDType::Float16
            | ScalarDType::BFloat16
            | ScalarDType::Float32
            | ScalarDType::Float64
            | ScalarDType::Int8
            | ScalarDType::Int16
            | ScalarDType::Int32
            | ScalarDType::Int64
            | ScalarDType::UInt8
            | ScalarDType::UInt16
            | ScalarDType::UInt32
            | ScalarDType::UInt64
            | ScalarDType::Bool
    ));

    /// All scalar types supported by Apple Metal (no `f64`).
    pub const METAL_ALL: Self = Self(enum_set!(
        ScalarDType::Float16
            | ScalarDType::BFloat16
            | ScalarDType::Float32
            | ScalarDType::Int8
            | ScalarDType::Int16
            | ScalarDType::Int32
            | ScalarDType::Int64
            | ScalarDType::UInt8
            | ScalarDType::UInt16
            | ScalarDType::UInt32
            | ScalarDType::UInt64
            | ScalarDType::Bool
    ));

    /// All standard scalar types supported by CUDA GPUs.
    pub const CUDA_ALL: Self = Self::CPU_ALL;

    /// All standard scalar types supported by AMD GPUs (RDNA3 / CDNA).
    pub const AMD_ALL: Self = Self::CPU_ALL;

    /// FP16-centric NPU preset (native `f16` compute).
    pub const FP16_NPU: Self = Self::F16;

    pub const fn from_enum_set(set: EnumSet<ScalarDType>) -> Self {
        Self(set)
    }

    /// Query the registered [`svod_device::DeviceClass`] storage dtypes for `device`.
    /// Returns `None` if the device class is unregistered or declares no hook.
    pub fn from_registry(device: &DeviceSpec) -> Option<Self> {
        svod_device::registry::supported_storage_dtypes(device)
            .map(|set| Self::from_enum_set(set.into_iter().collect()))
    }

    pub const fn as_enum_set(self) -> EnumSet<ScalarDType> {
        self.0
    }

    pub fn from_scalar(dtype: ScalarDType) -> Self {
        Self(EnumSet::only(dtype))
    }

    pub const fn bits(self) -> u32 {
        self.0.as_repr()
    }

    pub const fn is_empty(self) -> bool {
        self.0.as_repr() == 0
    }

    /// Returns `true` if `self` contains every dtype in `other`.
    pub fn contains(self, other: Self) -> bool {
        self.contains_all(other)
    }

    /// Returns `true` if `self` contains every dtype in `other`.
    pub fn contains_all(self, other: Self) -> bool {
        self.0.is_superset(other.0)
    }

    /// Returns `true` if `self` contains at least one dtype in `other`.
    pub fn contains_any(self, other: Self) -> bool {
        !self.0.is_disjoint(other.0)
    }

    /// Returns `true` if `self` contains the scalar `dtype`.
    pub fn contains_scalar(self, dtype: ScalarDType) -> bool {
        self.0.contains(dtype)
    }

    pub fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    pub fn without(self, other: Self) -> Self {
        Self(self.0.difference(other.0))
    }
}

impl From<EnumSet<ScalarDType>> for DTypeSet {
    fn from(set: EnumSet<ScalarDType>) -> Self {
        Self(set)
    }
}

impl From<ScalarDType> for DTypeSet {
    fn from(dtype: ScalarDType) -> Self {
        Self::from_scalar(dtype)
    }
}

impl BitOr for DTypeSet {
    type Output = Self;

    fn bitor(self, rhs: Self) -> Self::Output {
        self.union(rhs)
    }
}

impl BitOrAssign for DTypeSet {
    fn bitor_assign(&mut self, rhs: Self) {
        self.0 |= rhs.0;
    }
}

/// Bitflag set of runtime and execution features supported by a backend.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct FeatureFlags(u32);

impl FeatureFlags {
    pub const NONE: Self = Self(0);
    pub const VIEWS: Self = Self(1 << 0);
    pub const DYNAMIC_SHAPES: Self = Self(1 << 1);
    pub const PROFILING: Self = Self(1 << 2);
    pub const REPLICATE: Self = Self(1 << 3);
    pub const MUTATING_INPUTS: Self = Self(1 << 4);
    pub const BAKED_WEIGHTS: Self = Self(1 << 5);
    pub const COMPANION_FALLBACK: Self = Self(1 << 6);
    pub const BITWISE: Self = Self(1 << 7);

    /// Standard feature preset for full kernel-backed targets (CPU, Metal, CUDA, AMD).
    pub const KERNEL_BACKEND_ALL: Self = Self(
        Self::VIEWS.0
            | Self::DYNAMIC_SHAPES.0
            | Self::PROFILING.0
            | Self::REPLICATE.0
            | Self::MUTATING_INPUTS.0
            | Self::BITWISE.0,
    );

    pub const fn bits(self) -> u32 {
        self.0
    }

    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }

    pub const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }

    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    pub const fn without(self, other: Self) -> Self {
        Self(self.0 & !other.0)
    }
}

impl BitOr for FeatureFlags {
    type Output = Self;

    fn bitor(self, rhs: Self) -> Self::Output {
        self.union(rhs)
    }
}

impl BitOrAssign for FeatureFlags {
    fn bitor_assign(&mut self, rhs: Self) {
        self.0 |= rhs.0;
    }
}

/// Capabilities required by a single conformance case.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Requirements {
    /// All dtypes in this set must be supported by the backend.
    pub dtypes: DTypeSet,
    /// When non-empty, at least one dtype in this set must be supported by the backend.
    pub requires_any_of: DTypeSet,
    /// All features in this set must be supported by the backend.
    pub features: FeatureFlags,
}

impl Requirements {
    pub const NONE: Self =
        Self { dtypes: DTypeSet::EMPTY, requires_any_of: DTypeSet::EMPTY, features: FeatureFlags::NONE };

    pub const fn dtypes(dtypes: DTypeSet) -> Self {
        Self { dtypes, requires_any_of: DTypeSet::EMPTY, features: FeatureFlags::NONE }
    }

    pub const fn features(features: FeatureFlags) -> Self {
        Self { dtypes: DTypeSet::EMPTY, requires_any_of: DTypeSet::EMPTY, features }
    }

    pub const fn new(dtypes: DTypeSet, features: FeatureFlags) -> Self {
        Self { dtypes, requires_any_of: DTypeSet::EMPTY, features }
    }

    /// Require at least one standard floating-point dtype (`Float32`, `Float16`, or `BFloat16`).
    pub const fn any_float() -> Self {
        Self { dtypes: DTypeSet::EMPTY, requires_any_of: DTypeSet::ANY_FLOAT, features: FeatureFlags::NONE }
    }

    pub fn with_dtypes(mut self, dtypes: DTypeSet) -> Self {
        self.dtypes |= dtypes;
        self
    }

    pub const fn with_features(mut self, features: FeatureFlags) -> Self {
        self.features = self.features.union(features);
        self
    }

    pub fn with_any_of(mut self, dtypes: DTypeSet) -> Self {
        self.requires_any_of |= dtypes;
        self
    }

    /// Returns `true` if `caps` satisfies all requirements.
    pub fn check(&self, caps: &BackendCapabilities) -> bool {
        caps.satisfies(self)
    }
}

/// Default absolute tolerance per dtype for `assert_close_f32`.
pub fn default_atol(dtype: &DType) -> f32 {
    match dtype.base() {
        ScalarDType::Float64 => 1e-6,
        ScalarDType::Float32 => 1e-4,
        ScalarDType::Float16 => 2e-2,
        ScalarDType::BFloat16 => 5e-2,
        _ => 1e-4,
    }
}

/// Default relative tolerance per dtype for `assert_close_f32`.
pub fn default_rtol(dtype: &DType) -> f32 {
    match dtype.base() {
        ScalarDType::Float64 => 1e-6,
        ScalarDType::Float32 => 1e-4,
        ScalarDType::Float16 => 2e-2,
        ScalarDType::BFloat16 => 5e-2,
        _ => 1e-4,
    }
}

/// Capability profile and execution configuration for a conformance target.
#[derive(Clone)]
pub struct BackendCapabilities {
    pub device: DeviceSpec,
    pub prepare_config: PrepareConfig,
    /// Optional explicit CPU reference config (e.g. cross-checking CPU Clang against LLVM
    /// and vice versa). When `None`, [`Self::cpu_reference`] uses [`PrepareConfig::default`].
    pub reference_config: Option<PrepareConfig>,
    pub dtypes: DTypeSet,
    pub features: FeatureFlags,
    pub atol: fn(&DType) -> f32,
    pub rtol: fn(&DType) -> f32,
    pub unsupported_cases: &'static [(&'static str, &'static str)],
}

impl BackendCapabilities {
    /// Override the [`PrepareConfig`] used by [`Self::cpu_reference`].
    pub fn with_reference_config(mut self, cfg: PrepareConfig) -> Self {
        self.reference_config = Some(cfg);
        self
    }

    /// Preferred floating-point dtype for parameterized generic cases:
    /// `Float32` if supported, else `Float16`, else `BFloat16`.
    pub fn primary_float_dtype(&self) -> Option<DType> {
        if self.dtypes.contains_scalar(ScalarDType::Float32) {
            Some(DType::Float32)
        } else if self.dtypes.contains_scalar(ScalarDType::Float16) {
            Some(DType::Float16)
        } else if self.dtypes.contains_scalar(ScalarDType::BFloat16) {
            Some(DType::BFloat16)
        } else {
            None
        }
    }

    /// Returns `true` if this backend satisfies every dtype and feature requirement.
    pub fn satisfies(&self, req: &Requirements) -> bool {
        let any_ok = req.requires_any_of.is_empty() || self.dtypes.contains_any(req.requires_any_of);
        any_ok && self.dtypes.contains_all(req.dtypes) && self.features.contains(req.features)
    }

    /// Returns the documented skip reason if `case_name` is explicitly listed as unsupported.
    pub fn unsupported_reason(&self, case_name: &str) -> Option<&'static str> {
        self.unsupported_cases.iter().find_map(|&(name, reason)| (name == case_name).then_some(reason))
    }

    /// Elementwise closeness check using this backend's `atol` and `rtol` for `dtype`.
    pub fn assert_close_f32(&self, dtype: &DType, actual: &[f32], expected: &[f32], ctx: &str) -> Result<(), String> {
        if actual.len() != expected.len() {
            return Err(format!("{ctx}: length mismatch (actual {}, expected {})", actual.len(), expected.len()));
        }
        let atol = (self.atol)(dtype);
        let rtol = (self.rtol)(dtype);

        let mut max_abs = 0.0f32;
        let mut worst: Option<(usize, f32, f32, f32)> = None;
        for (idx, (&a, &e)) in actual.iter().zip(expected.iter()).enumerate() {
            if a.is_nan() || e.is_nan() {
                if !(a.is_nan() && e.is_nan()) {
                    return Err(format!("{ctx}: NaN mismatch at index {idx}: actual={a}, expected={e}"));
                }
                continue;
            }
            if a.is_infinite() || e.is_infinite() {
                if a != e {
                    return Err(format!("{ctx}: Inf mismatch at index {idx}: actual={a}, expected={e}"));
                }
                continue;
            }
            let diff = (a - e).abs();
            let tol = atol + rtol * e.abs();
            if diff > tol && diff > max_abs {
                max_abs = diff;
                worst = Some((idx, a, e, tol));
            }
        }
        if let Some((idx, a, e, tol)) = worst {
            return Err(format!(
                "{ctx} ({dtype:?}): mismatch at index {idx}: actual={a}, expected={e}, diff={} > tol={tol} (atol={atol}, rtol={rtol})",
                (a - e).abs()
            ));
        }
        Ok(())
    }

    /// Evaluate a reference graph on `CPU` using `self.reference_config` (or
    /// [`PrepareConfig::default`] when `None`) and return its values as `Vec<f32>`.
    pub fn cpu_reference(&self, f: impl FnOnce() -> Tensor) -> Result<Vec<f32>, String> {
        let cfg = self.reference_config.clone().unwrap_or_default();
        svod_dtype::default_device::with_default_device(DeviceSpec::cpu(), || {
            let tensor = f();
            realize_to_f32(&tensor, &cfg)
        })
    }

    /// Realize a tensor on this backend using `self.prepare_config` and read it back as `Vec<f32>`.
    pub fn realize_f32(&self, tensor: &Tensor) -> Result<Vec<f32>, String> {
        realize_to_f32(tensor, &self.prepare_config)
    }
}

/// Realize `tensor` using `config` (making a view contiguous first so readback
/// never falls back to `PrepareConfig::from_env()`) and decode elements into `f32`.
pub(crate) fn realize_to_f32(tensor: &Tensor, config: &PrepareConfig) -> Result<Vec<f32>, String> {
    let owned = if tensor.uop().has_buffer_identity() { tensor.clone() } else { tensor.contiguous() };
    owned.realize_with(config).map_err(|e| format!("realize_with failed: {e}"))?;
    decode_realized_to_f32(&owned)
}

/// Round-to-nearest-even `f32` to IEEE `bfloat16` storage bits.
pub(crate) fn f32_to_bf16_bits(v: f32) -> u16 {
    if v.is_nan() {
        return 0x7fc0;
    }
    if !v.is_finite() {
        return (v.to_bits() >> 16) as u16;
    }
    let bits = v.to_bits();
    (bits.wrapping_add(0x7fff + ((bits >> 16) & 1)) >> 16) as u16
}

/// Encode `vals` into little-endian raw bytes for `Float32`, `Float16`, or `BFloat16`.
pub(crate) fn encode_float_bytes(dtype: &DType, vals: &[f32]) -> Result<Vec<u8>, String> {
    match dtype.base() {
        ScalarDType::Float32 => Ok(vals.iter().flat_map(|v| v.to_le_bytes()).collect()),
        ScalarDType::Float16 => {
            Ok(vals.iter().flat_map(|&v| svod_dtype::cast::float_to_f16_bits(f64::from(v)).to_le_bytes()).collect())
        }
        ScalarDType::BFloat16 => Ok(vals.iter().flat_map(|&v| f32_to_bf16_bits(v).to_le_bytes()).collect()),
        other => Err(format!("encode_float_bytes: unsupported float dtype {other:?}")),
    }
}

/// Decode little-endian raw bytes for `Float32`, `Float16`, or `BFloat16` into `Vec<f32>`.
pub(crate) fn decode_float_bytes(dtype: &DType, bytes: &[u8]) -> Result<Vec<f32>, String> {
    match dtype.base() {
        ScalarDType::Float32 => {
            if !bytes.len().is_multiple_of(4) {
                return Err(format!("decode_float_bytes f32: byte length {} not divisible by 4", bytes.len()));
            }
            Ok(bytes.as_chunks::<4>().0.iter().map(|&b| f32::from_le_bytes(b)).collect())
        }
        ScalarDType::Float16 => {
            if !bytes.len().is_multiple_of(2) {
                return Err(format!("decode_float_bytes f16: byte length {} not divisible by 2", bytes.len()));
            }
            Ok(bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&b| svod_dtype::cast::f16_bits_to_float(u16::from_le_bytes(b)) as f32)
                .collect())
        }
        ScalarDType::BFloat16 => {
            if !bytes.len().is_multiple_of(2) {
                return Err(format!("decode_float_bytes bf16: byte length {} not divisible by 2", bytes.len()));
            }
            Ok(bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&b| f32::from_bits(u32::from(u16::from_le_bytes(b)) << 16))
                .collect())
        }
        other => Err(format!("decode_float_bytes: unsupported float dtype {other:?}")),
    }
}

/// Decode an already-realized contiguous tensor into `Vec<f32>`.
pub(crate) fn decode_realized_to_f32(owned: &Tensor) -> Result<Vec<f32>, String> {
    let count = owned.numel().map_err(|e| format!("numel failed: {e}"))?;
    if count == 0 {
        return Ok(Vec::new());
    }

    let dtype = owned.dtype();
    let scalar = dtype.base();
    match scalar {
        ScalarDType::Float32 => owned.as_vec::<f32>().map_err(|e| format!("as_vec<f32> failed: {e}")),
        ScalarDType::Float64 => {
            let vals = owned.as_vec::<f64>().map_err(|e| format!("as_vec<f64> failed: {e}"))?;
            Ok(vals.into_iter().map(|v| v as f32).collect())
        }
        ScalarDType::Float16 | ScalarDType::BFloat16 => {
            let buf = owned.buffer().ok_or_else(|| format!("realized {scalar:?} tensor has no buffer"))?;
            let mut raw = vec![0u8; count * 2];
            buf.copyout_prefix(&mut raw).map_err(|e| format!("{scalar:?} copyout_prefix failed: {e}"))?;
            decode_float_bytes(&dtype, &raw)
        }
        ScalarDType::Int8 => {
            let vals = owned.as_vec::<i8>().map_err(|e| format!("as_vec<i8> failed: {e}"))?;
            Ok(vals.into_iter().map(f32::from).collect())
        }
        ScalarDType::Int16 => {
            let vals = owned.as_vec::<i16>().map_err(|e| format!("as_vec<i16> failed: {e}"))?;
            Ok(vals.into_iter().map(f32::from).collect())
        }
        ScalarDType::Int32 => {
            let vals = owned.as_vec::<i32>().map_err(|e| format!("as_vec<i32> failed: {e}"))?;
            Ok(vals.into_iter().map(|v| v as f32).collect())
        }
        ScalarDType::Int64 => {
            let vals = owned.as_vec::<i64>().map_err(|e| format!("as_vec<i64> failed: {e}"))?;
            Ok(vals.into_iter().map(|v| v as f32).collect())
        }
        ScalarDType::UInt8 => {
            let vals = owned.as_vec::<u8>().map_err(|e| format!("as_vec<u8> failed: {e}"))?;
            Ok(vals.into_iter().map(f32::from).collect())
        }
        ScalarDType::UInt16 => {
            let vals = owned.as_vec::<u16>().map_err(|e| format!("as_vec<u16> failed: {e}"))?;
            Ok(vals.into_iter().map(f32::from).collect())
        }
        ScalarDType::UInt32 => {
            let vals = owned.as_vec::<u32>().map_err(|e| format!("as_vec<u32> failed: {e}"))?;
            Ok(vals.into_iter().map(|v| v as f32).collect())
        }
        ScalarDType::UInt64 => {
            let vals = owned.as_vec::<u64>().map_err(|e| format!("as_vec<u64> failed: {e}"))?;
            Ok(vals.into_iter().map(|v| v as f32).collect())
        }
        ScalarDType::Bool => {
            let vals = owned.as_vec::<bool>().map_err(|e| format!("as_vec<bool> failed: {e}"))?;
            Ok(vals.into_iter().map(|v| if v { 1.0 } else { 0.0 }).collect())
        }
        ScalarDType::FP8E4M3 | ScalarDType::FP8E5M2 | ScalarDType::FP8E4M3FNUZ | ScalarDType::FP8E5M2FNUZ => {
            let buf = owned.buffer().ok_or_else(|| format!("realized {scalar:?} tensor has no buffer"))?;
            let mut raw = vec![0u8; count];
            buf.copyout_prefix(&mut raw).map_err(|e| format!("{scalar:?} copyout_prefix failed: {e}"))?;
            raw.into_iter()
                .map(|b| {
                    svod_dtype::cast::fp8_to_float(b, scalar)
                        .map(|v| v as f32)
                        .ok_or_else(|| format!("fp8_to_float failed for {scalar:?}"))
                })
                .collect()
        }
        other => Err(format!("realize_to_f32: unsupported dtype {other:?}")),
    }
}

/// Pluggable backend target executed by [`crate::run`].
pub trait ConformanceTarget: Send + Sync + 'static {
    fn name(&self) -> &str;
    fn init(&self) -> Result<BackendCapabilities, String>;
}
