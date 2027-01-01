//! Typed `Op::Wmma` builders for CPU SIMD dot-product instructions:
//! - ARM NEON `sdot` (`i8 × i8 -> i32`, 4 lanes × 4 K)
//! - ARM NEON `bfdot` (`bf16 × bf16 -> f32`, 4 lanes × 2 K)
//! - x86_64 AVX-512 VNNI `vpdpbusd` (`u8 × s8 -> i32`, 16 lanes × 4 K)
//! - x86_64 AVX-512 BF16 `vdpbf16ps` (`bf16 × bf16 -> f32`, 16 lanes × 2 K)

use std::sync::Arc;

use svod_dtype::{DType, ScalarDType};
use svod_ir::{RendererDevice, UOp, WmmaMetadata};

/// `0x8080_8080_u32 as i32`: XOR mask converting signed `i8` lanes into
/// unsigned `u8` (`x + 128`) for x86_64 AVX-512 `vpdpbusd` (`u8 × s8 -> i32`).
pub const AVX512_VNNI_SIGN_FLIP_I32: i32 = -2_139_062_144;

/// Hardware CPU SIMD dot-product instruction lowered via `Op::Wmma` in
/// [`crate::codegen::CpuTargetHooks`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CpuDotKind {
    /// ARM NEON `sdot`: `<4 x i32> += dot4(<16 x i8>, <16 x i8>)`.
    NeonSdot,
    /// ARM NEON `bfdot`: `<4 x float> += dot2(<8 x bfloat>, <8 x bfloat>)`.
    NeonBfdot,
    /// x86_64 AVX-512 VNNI `vpdpbusd`: `<16 x i32> += dot4_u8s8(<16 x i32>, <16 x i32>)`.
    Avx512Vnni,
    /// x86_64 AVX-512 BF16 `vdpbf16ps`: `<16 x float> += dot2(<32 x bfloat>, <32 x bfloat>)`.
    Avx512Bf16,
}

impl CpuDotKind {
    /// Number of accumulator lanes produced per instruction.
    pub const fn lanes(self) -> u32 {
        match self {
            Self::NeonSdot | Self::NeonBfdot => 4,
            Self::Avx512Vnni | Self::Avx512Bf16 => 16,
        }
    }

    /// K-elements consumed per accumulator lane.
    pub const fn k_step(self) -> u32 {
        match self {
            Self::NeonSdot | Self::Avx512Vnni => 4,
            Self::NeonBfdot | Self::Avx512Bf16 => 2,
        }
    }

    /// Input element size in bytes.
    pub const fn elem_bytes(self) -> u32 {
        match self {
            Self::NeonSdot | Self::Avx512Vnni => 1,
            Self::NeonBfdot | Self::Avx512Bf16 => 2,
        }
    }

    /// Input scalar dtype.
    pub const fn in_dtype(self) -> ScalarDType {
        match self {
            Self::NeonSdot | Self::Avx512Vnni => ScalarDType::Int8,
            Self::NeonBfdot | Self::Avx512Bf16 => ScalarDType::BFloat16,
        }
    }

    /// Accumulator scalar dtype.
    pub const fn out_dtype(self) -> ScalarDType {
        match self {
            Self::NeonSdot | Self::Avx512Vnni => ScalarDType::Int32,
            Self::NeonBfdot | Self::Avx512Bf16 => ScalarDType::Float32,
        }
    }

    /// Canonical `WmmaMetadata::name` recognized by [`crate::codegen::CpuTargetHooks`].
    pub const fn wmma_name(self) -> &'static str {
        match self {
            Self::NeonSdot => "cpu.neon.sdot",
            Self::NeonBfdot => "cpu.neon.bfdot",
            Self::Avx512Vnni => "cpu.avx512.vpdpbusd",
            Self::Avx512Bf16 => "cpu.avx512.vdpbf16ps",
        }
    }

    /// Construct [`WmmaMetadata`] for this CPU dot-product instruction.
    pub fn metadata(self) -> WmmaMetadata {
        WmmaMetadata {
            name: self.wmma_name().to_string(),
            dims: (self.lanes() as usize, 1, self.k_step() as usize),
            dtype_in: DType::Scalar(self.in_dtype()),
            dtype_out: DType::Scalar(self.out_dtype()),
            device: RendererDevice::Cpu,
            threads: 1,
            upcast_axes: None,
            reduce_axes: vec![],
        }
    }

    /// Build a value-level `Op::Wmma` dot-accumulate UOp `c + dot(a, b)`.
    pub fn wmma(self, a: Arc<UOp>, b: Arc<UOp>, c: Arc<UOp>) -> Arc<UOp> {
        UOp::wmma(a, b, c, self.metadata())
    }
}

/// Load a packed 32-bit K-group (`2 × bf16` or `4 × i8`) from `ptr` as scalar `i32`.
pub fn load_k_word(ptr: Arc<UOp>, align: u32, tag: u64) -> Arc<UOp> {
    UOp::custom(smallvec::smallvec![ptr], format!("load i32, ptr {{0}}, align {align}"), DType::Int32)
        .rtag(Some(smallvec::smallvec![tag as usize]))
}

/// Hoist x86_64/target LLVM `; target_feature:` hints for pure-UOp SIMD kernels
/// (e.g. `+avx512f,+fma` or `+avx2,+fma` for offline cross-target compilation).
pub fn feature_hint(features: &str, tag: u64) -> Arc<UOp> {
    UOp::custom(smallvec::smallvec![], format!("; target_feature: {features}\n"), DType::Void)
        .rtag(Some(smallvec::smallvec![tag as usize]))
}
