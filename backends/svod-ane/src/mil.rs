//! CoreML MIL (`program(1.3)` / `ios18`) and BlobFile v2 weight serializer.
//!
//! Pure Rust with zero Apple framework dependencies, so MIL lowering and weight
//! packing are unit-tested on both Linux and macOS CI.

use std::collections::{HashMap, HashSet};
use std::fmt::Write as _;
use std::sync::Arc;

use svod_device::{Buffer, Error, GraphCompileRequest, Result};
use svod_dtype::{DType, ScalarDType};
use svod_ir::{BinaryOp, ConstValue, Op, ReduceOp, TernaryOp, UOp, UnaryOp, ops};

/// Metadata for a compiled MIL input/output port mapped to a `PreparedGraph` slot.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MilPortSpec {
    pub slot: usize,
    pub name: String,
    pub shape: Vec<usize>,
    pub buffer_dtype: DType,
}

/// Output of lowering a Svod `OpaqueGraph` subgraph to MIL + BlobFile v2 weights.
#[derive(Debug, Clone)]
pub struct EmittedMil {
    pub mil_text: String,
    pub weights_blob: Vec<u8>,
    pub inputs: Vec<MilPortSpec>,
    pub output: MilPortSpec,
    pub est_flops: u64,
}

/// Convert IEEE-754 `f32` to IEEE-754 `f16` bits (round-to-nearest-even).
pub fn f32_to_f16_bits(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let frac = bits & 0x007f_ffff;

    if exp == 0xff {
        // Inf or NaN
        return if frac == 0 { sign | 0x7c00 } else { sign | 0x7e00 | ((frac >> 13) as u16) };
    }

    let unbiased = exp - 127;
    if unbiased > 15 {
        return sign | 0x7c00; // overflow -> Inf
    }
    if unbiased < -25 {
        return sign; // underflow -> 0
    }
    if unbiased == -25 {
        // Exactly 2^-25 ties with 0 (even) -> 0; any nonzero fraction > 2^-25 rounds up to 2^-24.
        return if frac != 0 { sign | 1 } else { sign };
    }
    if unbiased < -14 {
        // Subnormal f16
        let mant = frac | 0x0080_0000;
        let shift = (-14 - unbiased) + 13;
        let half = 1u32 << (shift - 1);
        let rounded = (mant + half - 1 + ((mant >> shift) & 1)) >> shift;
        return sign | (rounded as u16);
    }

    let f16_exp = ((unbiased + 15) as u32) << 10;
    let round_bit = 0x1000u32;
    let rounded_frac = frac + (round_bit - 1) + ((frac >> 13) & 1);
    if rounded_frac >= 0x0080_0000 {
        let next_exp = f16_exp + (1 << 10);
        if next_exp >= 0x7c00 {
            return sign | 0x7c00;
        }
        return sign | (next_exp as u16);
    }
    sign | (f16_exp as u16) | ((rounded_frac >> 13) as u16)
}

/// Convert IEEE-754 `f16` bits to `f32`.
pub fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = ((bits & 0x8000) as u32) << 16;
    let exp = ((bits >> 10) & 0x1f) as u32;
    let frac = (bits & 0x03ff) as u32;

    let f32_bits = if exp == 0 {
        if frac == 0 {
            sign
        } else {
            // Subnormal f16 -> normal f32
            let mut m = frac;
            let mut e: i32 = -14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03ff;
            sign | (((e + 127) as u32) << 23) | (m << 13)
        }
    } else if exp == 31 {
        sign | 0x7f80_0000 | (frac << 13)
    } else {
        sign | ((exp + 112) << 23) | (frac << 13)
    };
    f32::from_bits(f32_bits)
}

/// Batch-convert little-endian `f32` bytes (`src.len() == 4 * n`) into
/// little-endian `f16` bytes (`dst.len() >= 2 * n`), using ARMv8 NEON
/// `fcvtn`/`fcvtn2` on Apple Silicon macOS and scalar IEEE-754 conversion elsewhere.
pub(crate) fn convert_f32_bytes_to_f16_bytes(src: &[u8], dst: &mut [u8]) {
    assert!(src.len().is_multiple_of(4), "f32 src byte length {} is not a multiple of 4", src.len());
    let n = src.len() / 4;
    assert!(dst.len() >= n * 2, "f16 dst byte length {} < required {}", dst.len(), n * 2);

    #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
    {
        let chunks = n / 8;
        if chunks > 0 {
            // SAFETY: `s` reads `chunks * 32` bytes within `src` and `d` writes
            // `chunks * 16` bytes within `dst`; ARMv8 NEON `ldp`/`str` handle
            // arbitrary byte alignment on normal memory.
            unsafe {
                core::arch::asm!(
                    "2:",
                    "ldp q0, q1, [{s}], #32",
                    "fcvtn v2.4h, v0.4s",
                    "fcvtn2 v2.8h, v1.4s",
                    "str q2, [{d}], #16",
                    "subs {cnt}, {cnt}, #1",
                    "b.ne 2b",
                    s = inout(reg) src.as_ptr() => _,
                    d = inout(reg) dst.as_mut_ptr() => _,
                    cnt = inout(reg) chunks => _,
                    out("v0") _,
                    out("v1") _,
                    out("v2") _,
                    options(nostack),
                );
            }
        }
        for i in (chunks * 8)..n {
            let v = f32::from_le_bytes([src[i * 4], src[i * 4 + 1], src[i * 4 + 2], src[i * 4 + 3]]);
            let h = f32_to_f16_bits(v).to_le_bytes();
            dst[i * 2] = h[0];
            dst[i * 2 + 1] = h[1];
        }
    }

    #[cfg(not(all(target_arch = "aarch64", target_os = "macos")))]
    {
        for (i, chunk) in src.as_chunks::<4>().0.iter().enumerate() {
            let h = f32_to_f16_bits(f32::from_le_bytes(*chunk)).to_le_bytes();
            dst[i * 2] = h[0];
            dst[i * 2 + 1] = h[1];
        }
    }
}

/// Batch-convert little-endian `f16` bytes (`src.len() == 2 * n`) into
/// little-endian `f32` bytes (`dst.len() >= 4 * n`), using ARMv8 NEON
/// `fcvtl`/`fcvtl2` on Apple Silicon macOS and scalar IEEE-754 conversion elsewhere.
pub(crate) fn convert_f16_bytes_to_f32_bytes(src: &[u8], dst: &mut [u8]) {
    assert!(src.len().is_multiple_of(2), "f16 src byte length {} is not a multiple of 2", src.len());
    let n = src.len() / 2;
    assert!(dst.len() >= n * 4, "f32 dst byte length {} < required {}", dst.len(), n * 4);

    #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
    {
        let chunks = n / 8;
        if chunks > 0 {
            // SAFETY: `s` reads `chunks * 16` bytes within `src` and `d` writes
            // `chunks * 32` bytes within `dst`; ARMv8 NEON `ldr`/`stp` handle
            // arbitrary byte alignment on normal memory.
            unsafe {
                core::arch::asm!(
                    "2:",
                    "ldr q0, [{s}], #16",
                    "fcvtl v1.4s, v0.4h",
                    "fcvtl2 v2.4s, v0.8h",
                    "stp q1, q2, [{d}], #32",
                    "subs {cnt}, {cnt}, #1",
                    "b.ne 2b",
                    s = inout(reg) src.as_ptr() => _,
                    d = inout(reg) dst.as_mut_ptr() => _,
                    cnt = inout(reg) chunks => _,
                    out("v0") _,
                    out("v1") _,
                    out("v2") _,
                    options(nostack),
                );
            }
        }
        for i in (chunks * 8)..n {
            let v = f16_bits_to_f32(u16::from_le_bytes([src[i * 2], src[i * 2 + 1]]));
            dst[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
        }
    }

    #[cfg(not(all(target_arch = "aarch64", target_os = "macos")))]
    {
        for (i, chunk) in src.as_chunks::<2>().0.iter().enumerate() {
            let v = f16_bits_to_f32(u16::from_le_bytes(*chunk));
            dst[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
        }
    }
}

/// Batch-convert a `&[f32]` slice into packed little-endian `f16` bytes.
pub fn convert_f32_slice_to_f16_bytes(src: &[f32], dst: &mut [u8]) {
    assert!(dst.len() >= src.len() * 2, "dst length {} < required {}", dst.len(), src.len() * 2);
    // SAFETY: `[f32]` has no padding and is valid to view as initialized bytes.
    let src_bytes = unsafe { std::slice::from_raw_parts(src.as_ptr().cast::<u8>(), std::mem::size_of_val(src)) };
    convert_f32_bytes_to_f16_bytes(src_bytes, &mut dst[..src.len() * 2]);
}

/// Batch-convert packed little-endian `f16` bytes into a `&mut [f32]` slice.
pub fn convert_f16_bytes_to_f32_slice(src: &[u8], dst: &mut [f32]) {
    assert!(src.len() >= dst.len() * 2, "src length {} < required {}", src.len(), dst.len() * 2);
    // SAFETY: `[f32]` has no padding and every bit pattern written is a valid `f32`.
    let dst_bytes =
        unsafe { std::slice::from_raw_parts_mut(dst.as_mut_ptr().cast::<u8>(), std::mem::size_of_val(dst)) };
    convert_f16_bytes_to_f32_bytes(&src[..dst.len() * 2], dst_bytes);
}

/// Convert a host buffer (`Float16` or `Float32`) into packed little-endian `fp16` bytes.
pub fn buffer_bytes_to_fp16(bytes: &[u8], dtype: &DType) -> Result<Vec<u8>> {
    match dtype {
        DType::Scalar(ScalarDType::Float16) => Ok(bytes.to_vec()),
        DType::Scalar(ScalarDType::Float32) => {
            if !bytes.len().is_multiple_of(4) {
                return Err(Error::GraphOffload {
                    reason: format!("f32 weight byte length {} is not a multiple of 4", bytes.len()),
                });
            }
            let mut out = vec![0u8; bytes.len() / 2];
            convert_f32_bytes_to_f16_bytes(bytes, &mut out);
            Ok(out)
        }
        other => Err(Error::GraphOffload { reason: format!("ANE MIL only supports Float16/Float32, got {other:?}") }),
    }
}

/// CoreML MIL BlobFile v2 writer supporting multiple 64-byte-aligned fp16 weight chunks.
#[derive(Debug)]
pub struct WeightBlobBuilder {
    buf: Vec<u8>,
    count: u32,
}

impl WeightBlobBuilder {
    pub fn new() -> Self {
        // 64-byte global header: count at [0..4], version=2 at [4..8].
        let mut buf = vec![0u8; 64];
        buf[4..8].copy_from_slice(&2u32.to_le_bytes());
        Self { buf, count: 0 }
    }

    /// Append a weight payload (`fp16` little-endian bytes) and return the chunk
    /// header offset passed to `BLOBFILE(..., offset = uint64(<offset>))`.
    pub fn push_fp16(&mut self, data: &[u8]) -> u64 {
        // Align chunk header to 64 bytes.
        let rem = self.buf.len() % 64;
        if rem != 0 {
            self.buf.resize(self.buf.len() + (64 - rem), 0);
        }
        let header_offset = self.buf.len() as u64;
        let data_offset = header_offset + 64;

        let mut hdr = [0u8; 64];
        hdr[0..4].copy_from_slice(&0xDEAD_BEEFu32.to_le_bytes());
        hdr[4..8].copy_from_slice(&1u32.to_le_bytes()); // BlobDataType::Float16 = 1
        hdr[8..16].copy_from_slice(&(data.len() as u64).to_le_bytes());
        hdr[16..24].copy_from_slice(&data_offset.to_le_bytes());
        self.buf.extend_from_slice(&hdr);
        self.buf.extend_from_slice(data);

        self.count += 1;
        header_offset
    }

    pub fn is_empty(&self) -> bool {
        self.count == 0
    }

    pub fn finish(mut self) -> Vec<u8> {
        self.buf[0..4].copy_from_slice(&self.count.to_le_bytes());
        self.buf
    }
}

impl Default for WeightBlobBuilder {
    fn default() -> Self {
        Self::new()
    }
}

fn static_shape(node: &Arc<UOp>) -> Result<Vec<usize>> {
    let shape = node
        .shape()
        .map_err(|e| Error::GraphOffload { reason: format!("failed to query shape for MIL lowering: {e}") })?
        .ok_or_else(|| Error::GraphOffload { reason: format!("node {:?} has unknown shape", node.op()) })?;
    svod_ir::shape::to_static(shape)
        .map(|s| s.to_vec())
        .ok_or_else(|| Error::GraphOffload { reason: "ANE MIL requires static shapes".into() })
}

fn format_shape(shape: &[usize]) -> String {
    let parts: Vec<String> = shape.iter().map(|d| d.to_string()).collect();
    format!("[{}]", parts.join(", "))
}

fn format_type(shape: &[usize]) -> String {
    if shape.is_empty() { "fp16".to_string() } else { format!("tensor<fp16, {}>", format_shape(shape)) }
}

fn format_bool_type(shape: &[usize]) -> String {
    if shape.is_empty() { "bool".to_string() } else { format!("tensor<bool, {}>", format_shape(shape)) }
}

fn is_zero_const(node: &Arc<UOp>) -> bool {
    match node.op() {
        Op::Const(cv) => matches!(cv.0, ConstValue::Float(v) if v == 0.0) || matches!(cv.0, ConstValue::Int(0)),
        Op::Reshape(ops::Reshape { src, .. })
        | Op::Expand(ops::Expand { src, .. })
        | Op::Cast(ops::Cast { src, .. }) => is_zero_const(src),
        _ => false,
    }
}

/// Detect `Where(Gt(x, 0), x, 0)` or `Where(Lt(0, x), x, 0)` (`Tensor::relu()`).
fn match_relu_where<'a>(cond: &'a Arc<UOp>, t: &'a Arc<UOp>, f: &'a Arc<UOp>) -> Option<&'a Arc<UOp>> {
    if !is_zero_const(f) {
        return None;
    }
    match cond.op() {
        Op::Binary(BinaryOp::Gt, lhs, rhs) if lhs.id == t.id && is_zero_const(rhs) => Some(t),
        Op::Binary(BinaryOp::Lt, lhs, rhs) if rhs.id == t.id && is_zero_const(lhs) => Some(t),
        _ => None,
    }
}

fn format_elem_type(shape: &[usize], is_bool: bool) -> String {
    if is_bool { format_bool_type(shape) } else { format_type(shape) }
}

fn broadcast_shapes(a: &[usize], b: &[usize]) -> Vec<usize> {
    if a.is_empty() {
        return b.to_vec();
    }
    if b.is_empty() {
        return a.to_vec();
    }
    let rank = a.len().max(b.len());
    let mut out = vec![1usize; rank];
    for i in 0..rank {
        let da = if i + a.len() >= rank { a[i + a.len() - rank] } else { 1 };
        let db = if i + b.len() >= rank { b[i + b.len() - rank] } else { 1 };
        out[i] = da.max(db);
    }
    out
}

/// Peel explicit `Op::Expand` broadcast wrapper(s) so MIL elementwise ops
/// (`add`, `sub`, `mul`, `real_div`, `maximum`, comparisons, `select`) use
/// native hardware broadcasting instead of materializing `tile` buffers.
///
/// Besides saving ~hundreds of unnecessary `tile` ops in transformer graphs,
/// native broadcasting avoids an Apple `H16C` `ANECompiler` SRAM-liveness bug
/// where a long-lived `tile` of a `[1, 1, 1]` scalar reused across layers gets
/// clobbered on subsequent uses.
fn try_peel_expand(uop: &Arc<UOp>) -> Option<(&Arc<UOp>, Vec<usize>)> {
    let mut cur = uop;
    let mut peeled = false;
    while let Op::Expand(ops::Expand { src, .. }) = cur.op() {
        cur = src;
        peeled = true;
    }
    if peeled {
        let shape = static_shape(cur).ok()?;
        Some((cur, shape))
    } else {
        None
    }
}

fn extract_i32_shape_vec(uop: &Arc<UOp>) -> Result<Vec<i32>> {
    match uop.op() {
        Op::Cast(ops::Cast { src, .. }) | Op::BitCast(ops::BitCast { src, .. }) => extract_i32_shape_vec(src),
        Op::Const(cv) => match cv.0 {
            ConstValue::Int(v) => Ok(vec![v as i32]),
            ConstValue::UInt(v) => Ok(vec![v as i32]),
            other => Err(Error::GraphOffload { reason: format!("expected int const in shape arg, got {other:?}") }),
        },
        Op::VConst(ops::VConst { values }) => values
            .iter()
            .map(|v| match v {
                ConstValue::Int(n) => Ok(*n as i32),
                ConstValue::UInt(n) => Ok(*n as i32),
                other => Err(Error::GraphOffload { reason: format!("expected int in VConst shape, got {other:?}") }),
            })
            .collect(),
        Op::Stack(ops::Stack { sources }) => {
            let mut out = Vec::with_capacity(sources.len());
            for s in sources {
                out.extend(extract_i32_shape_vec(s)?);
            }
            Ok(out)
        }
        other => Err(Error::GraphOffload { reason: format!("ANE MIL requires static shape args, got {other:?}") }),
    }
}

pub(crate) fn clamp_to_fp16_f32(v: f32) -> f32 {
    if v.is_nan() {
        return f32::NAN;
    }
    // Clamp finite out-of-range f32 values (e.g. SDPA's `f32::MIN` = -3.4e38)
    // to fp16's finite extrema so MIL never emits `-inf` literals or produces
    // `(-inf) - (-inf) = NaN` inside softmax, and preserve tiny positive
    // denominators (e.g. `1e-9` masked-mean eps) above fp16 zero underflow.
    const FP16_MAX: f32 = 65504.0;
    const FP16_MIN_NONZERO: f32 = 1.2e-7;
    let clamped = if v.is_finite() {
        if v.abs() > FP16_MAX {
            FP16_MAX.copysign(v)
        } else if v != 0.0 && v.abs() < FP16_MIN_NONZERO {
            FP16_MIN_NONZERO.copysign(v)
        } else {
            v
        }
    } else {
        FP16_MAX.copysign(v)
    };
    f16_bits_to_f32(f32_to_f16_bits(clamped))
}

fn format_f32_literal(v: f32) -> String {
    let v = clamp_to_fp16_f32(v);
    if v.fract() == 0.0 && v.abs() < 1e6 { format!("{v:.1}") } else { format!("{v:?}") }
}

fn format_i32_array(vals: &[i32]) -> String {
    let parts: Vec<String> = vals.iter().map(|v| v.to_string()).collect();
    format!("[{}]", parts.join(", "))
}

/// Match `Reshape(Shrink(Reshape(src)))` expressing a strided slice along one
/// or more axes (e.g. `Conv::forward_with_time` lowering stride-2 4D views via
/// a 6D intermediate `[B, T', 2, F', 2, C]`), lowering directly to a single
/// rank-preserving MIL `slice_by_index(..., stride = ...)` within ANE's rank <= 5 limit.
struct StridedSliceMatch {
    src: Arc<UOp>,
    begin: Vec<i32>,
    end: Vec<i32>,
    stride: Vec<i32>,
    dst_shape: Vec<usize>,
}

fn match_strided_slice(node: &Arc<UOp>) -> Option<StridedSliceMatch> {
    let Op::Reshape(ops::Reshape { src: shrink_node, .. }) = node.op() else {
        return None;
    };
    let Op::Shrink(ops::Shrink { src: mid_reshape, offsets, sizes }) = shrink_node.op() else {
        return None;
    };
    let Op::Reshape(ops::Reshape { src, .. }) = mid_reshape.op() else {
        return None;
    };
    let src_shape = static_shape(src).ok()?;
    let mid_shape = static_shape(mid_reshape).ok()?;
    let dst_shape = static_shape(node).ok()?;
    if src_shape.len() != dst_shape.len() || src_shape.len() > 5 || mid_shape.len() <= src_shape.len() {
        return None;
    }
    let offs = extract_i32_shape_vec(offsets).ok()?;
    let lens = extract_i32_shape_vec(sizes).ok()?;
    if offs.len() != mid_shape.len() || lens.len() != mid_shape.len() {
        return None;
    }

    let mut begin = Vec::with_capacity(src_shape.len());
    let mut end = Vec::with_capacity(src_shape.len());
    let mut stride = Vec::with_capacity(src_shape.len());
    let mut j = 0usize;

    for (&s_dim, &d_dim) in src_shape.iter().zip(dst_shape.iter()) {
        if j >= mid_shape.len() {
            return None;
        }
        if mid_shape[j] == s_dim && d_dim == lens[j] as usize {
            let b = offs[j];
            let e = b + lens[j];
            begin.push(b);
            end.push(e);
            stride.push(1);
            j += 1;
        } else if j + 1 < mid_shape.len()
            && mid_shape[j] * mid_shape[j + 1] == s_dim
            && d_dim == lens[j] as usize
            && lens[j + 1] == 1
        {
            let st = mid_shape[j + 1] as i32;
            let b = offs[j] * st + offs[j + 1];
            let e = if d_dim == 0 { b } else { b + (d_dim as i32 - 1) * st + 1 };
            if e as usize > s_dim {
                return None;
            }
            begin.push(b);
            end.push(e);
            stride.push(st);
            j += 2;
        } else {
            return None;
        }
    }
    if j != mid_shape.len() {
        return None;
    }

    Some(StridedSliceMatch { src: Arc::clone(src), begin, end, stride, dst_shape })
}

/// Maximum fp16 byte size allowed when compile-time folding baked weight view
/// chains (e.g. `Op::Expand` / `Op::Shrink` / `Op::Permute`) into `weights.bin`.
pub(crate) const MAX_FOLDED_WEIGHT_BYTES: usize = 128 * 1024 * 1024;

/// Whether `node` matches a rank-preserving `Reshape(Shrink(Reshape(src)))`
/// strided slice.
pub(crate) fn is_strided_slice(node: &Arc<UOp>) -> bool {
    match_strided_slice(node).is_some()
}

/// If `node` is a rank-preserving `Reshape(Shrink(Reshape(src)))` strided slice
/// lowered directly to MIL `slice_by_index(..., stride = ...)`, return the two
/// internal UOp IDs (`[shrink_id, mid_reshape_id]`) whose transient rank may
/// exceed MIL's 5D tensor limit.
pub(crate) fn strided_slice_internal_ids(node: &Arc<UOp>) -> Option<[u64; 2]> {
    match_strided_slice(node)?;
    let Op::Reshape(ops::Reshape { src: shrink_node, .. }) = node.op() else {
        return None;
    };
    let Op::Shrink(ops::Shrink { src: mid_reshape, .. }) = shrink_node.op() else {
        return None;
    };
    Some([shrink_node.id, mid_reshape.id])
}

/// Peel redundant `Contiguous` and non-strided-slice `Reshape` chains so MIL
/// never emits consecutive `reshape(reshape(...(x)))` sequences (which Apple's
/// `ANECompiler` rejects on graph inputs feeding `matmul`).
fn peel_reshapes(mut node: &Arc<UOp>) -> &Arc<UOp> {
    loop {
        match node.op() {
            Op::Contiguous(ops::Contiguous { src, .. }) => node = src,
            Op::Reshape(ops::Reshape { src, .. }) if match_strided_slice(node).is_none() => node = src,
            _ => return node,
        }
    }
}

/// Matched `matmul` inside a `ReduceAxis(Add, [last])(Mul(lhs, rhs))` node.
struct MatmulMatch {
    a: Arc<UOp>,
    b: Arc<UOp>,
    a_shape: Vec<usize>,
    b_shape: Vec<usize>,
    transpose_y: bool,
    out_mat_shape: Vec<usize>,
}

fn peel_cast(mut node: &Arc<UOp>) -> &Arc<UOp> {
    while let Op::Cast(ops::Cast { src, .. }) = node.op() {
        node = src;
    }
    node
}

fn peel_cast_expand(mut node: &Arc<UOp>) -> &Arc<UOp> {
    loop {
        match node.op() {
            Op::Cast(ops::Cast { src, .. }) | Op::Expand(ops::Expand { src, .. }) => node = src,
            _ => return node,
        }
    }
}

fn const_f32_value(node: &Arc<UOp>) -> Option<f32> {
    match peel_cast_expand(node).op() {
        Op::Const(cv) => match cv.0 {
            ConstValue::Float(v) => Some(v as f32),
            ConstValue::Int(v) => Some(v as f32),
            ConstValue::UInt(v) => Some(v as f32),
            _ => None,
        },
        Op::Reshape(ops::Reshape { src, .. }) => const_f32_value(src),
        _ => None,
    }
}

/// Detect `Exp2(Mul(x, ±LOG2_E))` (`exp(±x)` lowered via `exp2` in Svod's
/// `sigmoid`/`silu`/`exp`) so MIL emits a single `exp(x)` or `exp(mul(x, -1))`
/// without the redundant fp16 round-trip `x * ±1.442695 * 0.693147`.
fn match_exp2_natural(arg: &Arc<UOp>) -> Option<(Arc<UOp>, bool)> {
    let Op::Binary(BinaryOp::Mul, l, r) = peel_cast(arg).op() else {
        return None;
    };
    const POS_LOG2_E: f32 = std::f32::consts::LOG2_E;
    const NEG_LOG2_E: f32 = -std::f32::consts::LOG2_E;
    if let Some(v) = const_f32_value(l) {
        if (v - NEG_LOG2_E).abs() < 1e-3 {
            return Some((Arc::clone(r), true));
        }
        if (v - POS_LOG2_E).abs() < 1e-3 {
            return Some((Arc::clone(r), false));
        }
    }
    if let Some(v) = const_f32_value(r) {
        if (v - NEG_LOG2_E).abs() < 1e-3 {
            return Some((Arc::clone(l), true));
        }
        if (v - POS_LOG2_E).abs() < 1e-3 {
            return Some((Arc::clone(l), false));
        }
    }
    None
}

/// Extract `(inner_src, reduced_axes)` when `Op::Reduce` reduces `Permute(inner, perm)`
/// with kept axes remaining in ascending order (Svod's `try_reduce_axis` lowering).
fn match_direct_axis_reduce(node: &Arc<UOp>) -> Option<(Arc<UOp>, ReduceOp, Vec<i32>)> {
    let Op::Reduce(ops::Reduce { src, ranges, reduce_op, num_axes }) = node.op() else {
        return None;
    };
    if !ranges.is_empty() || *num_axes == 0 {
        return None;
    }
    let Op::Permute(ops::Permute { src: inner, axes: perm }) = peel_cast(src).op() else {
        return None;
    };
    if *num_axes > perm.len() {
        return None;
    }
    let kept = &perm[*num_axes..];
    if !kept.windows(2).all(|w| w[0] < w[1]) {
        return None;
    }
    let red_axes: Vec<i32> = perm[..*num_axes].iter().map(|&a| a as i32).collect();
    Some((Arc::clone(inner), *reduce_op, red_axes))
}

/// Detect `RMSNorm` core: `Mul(x, Rsqrt(Add(Fdiv(ReduceSum(Square(x), axis), D), eps)))`
/// (with optional casts / reshapes / expands), returning `(x, axis, eps)`.
///
/// Lowering RMSNorm via `u = x / max(|x|)` avoids Apple ANE fp16 flush-to-zero
/// underflow on `x^2` and `eps = 1e-6` (`< 6.1e-5` min normal fp16) as well as
/// fp16 overflow on `sum(x^2)` for large hidden dimensions.
fn match_rms_norm(node: &Arc<UOp>) -> Option<(Arc<UOp>, i32, f32)> {
    let Op::Binary(BinaryOp::Mul, lhs, rhs) = node.op() else {
        return None;
    };
    fn parse_inv_rms(cand: &Arc<UOp>, x_id: u64) -> Option<(i32, f32)> {
        let r = peel_cast_expand(cand);
        let r = match r.op() {
            Op::Reshape(ops::Reshape { src, .. }) => peel_cast(src),
            _ => r,
        };
        let Op::Unary(UnaryOp::Rsqrt, add_node) = r.op() else {
            return None;
        };
        let Op::Binary(BinaryOp::Add, a, b) = peel_cast(add_node).op() else {
            return None;
        };
        let (mean_node, eps) = if let Some(v) = const_f32_value(a) {
            (peel_cast(b), v)
        } else {
            let v = const_f32_value(b)?;
            (peel_cast(a), v)
        };
        if eps < 0.0 {
            return None;
        }
        // `mean` is either `Fdiv(sum, D)` or `Mul(sum, 1/D)`.
        enum MeanScale {
            Div(f32),
            Mul(f32),
        }
        let (sum_side, scale) = match mean_node.op() {
            Op::Binary(BinaryOp::Fdiv, num, den) => {
                let d = const_f32_value(den)?;
                if d < 1.0 {
                    return None;
                }
                (num, MeanScale::Div(d))
            }
            Op::Binary(BinaryOp::Mul, l, r) => {
                if let Some(v) = const_f32_value(r)
                    && v > 0.0
                    && v <= 1.0
                {
                    (l, MeanScale::Mul(v))
                } else if let Some(v) = const_f32_value(l)
                    && v > 0.0
                    && v <= 1.0
                {
                    (r, MeanScale::Mul(v))
                } else {
                    return None;
                }
            }
            _ => return None,
        };
        let sum_red = match peel_cast_expand(sum_side).op() {
            Op::Reshape(ops::Reshape { src, .. }) => peel_cast(src),
            _ => peel_cast_expand(sum_side),
        };
        let (sq_src, ReduceOp::Add, red_axes) = match_direct_axis_reduce(sum_red)? else {
            return None;
        };
        if red_axes.len() != 1 {
            return None;
        }
        let sq = peel_cast(&sq_src);
        let sq_x = match sq.op() {
            Op::Unary(UnaryOp::Square, inner) => peel_cast(inner),
            Op::Binary(BinaryOp::Mul, a, b) if peel_cast(a).id == peel_cast(b).id => peel_cast(a),
            _ => return None,
        };
        if sq_x.id != x_id {
            return None;
        }
        let axis_idx = usize::try_from(red_axes[0]).ok()?;
        let x_shape = static_shape(sq_x).ok()?;
        let dim = *x_shape.get(axis_idx)? as f32;
        match scale {
            MeanScale::Div(d) if (d - dim).abs() < 1e-3 => {}
            MeanScale::Mul(v) if (v - 1.0 / dim).abs() < 1e-5 => {}
            _ => return None,
        }
        Some((red_axes[0], eps))
    }

    if let Some((axis, eps)) = parse_inv_rms(rhs, peel_cast(lhs).id) {
        return Some((Arc::clone(lhs), axis, eps));
    }
    if let Some((axis, eps)) = parse_inv_rms(lhs, peel_cast(rhs).id) {
        return Some((Arc::clone(rhs), axis, eps));
    }
    None
}

/// Detect `softmax(x, axis)` lowered as `exp(x - max(x)) / sum(exp(x - max(x)))`.
fn match_softmax(node: &Arc<UOp>) -> Option<(Arc<UOp>, i32)> {
    let Op::Binary(BinaryOp::Fdiv, num, den) = node.op() else {
        return None;
    };
    let exp_node = peel_cast(num);
    let Op::Unary(UnaryOp::Exp, shifted) = exp_node.op() else {
        return None;
    };
    // Denominator must be `Expand(Reshape(Reduce(Add, exp_node, [axis])))`.
    let den_red = match peel_cast_expand(den).op() {
        Op::Reshape(ops::Reshape { src, .. }) => peel_cast(src),
        _ => peel_cast_expand(den),
    };
    let (sum_src, ReduceOp::Add, sum_axes) = match_direct_axis_reduce(den_red)? else {
        return None;
    };
    if sum_axes.len() != 1 || peel_cast(&sum_src).id != exp_node.id {
        return None;
    }
    let axis = sum_axes[0];

    // Shifted must be `x - max(x, axis)` (or `x + (-1) * max(x, axis)`).
    let (x_node, max_side) = match peel_cast(shifted).op() {
        Op::Binary(BinaryOp::Sub, x, m) => (x, m),
        Op::Binary(BinaryOp::Add, a, b) => {
            fn neg_of(n: &Arc<UOp>) -> Option<&Arc<UOp>> {
                match peel_cast(n).op() {
                    Op::Unary(UnaryOp::Neg, inner) => Some(inner),
                    Op::Binary(BinaryOp::Mul, l, r) if const_f32_value(l).is_some_and(|v| (v + 1.0).abs() < 1e-4) => {
                        Some(r)
                    }
                    Op::Binary(BinaryOp::Mul, l, r) if const_f32_value(r).is_some_and(|v| (v + 1.0).abs() < 1e-4) => {
                        Some(l)
                    }
                    _ => None,
                }
            }
            if let Some(m) = neg_of(b) {
                (a, m)
            } else {
                let m = neg_of(a)?;
                (b, m)
            }
        }
        _ => return None,
    };
    let max_red = match peel_cast_expand(max_side).op() {
        Op::Reshape(ops::Reshape { src, .. }) => peel_cast(src),
        _ => peel_cast_expand(max_side),
    };
    let (max_src, ReduceOp::Max, max_axes) = match_direct_axis_reduce(max_red)? else {
        return None;
    };
    if max_axes != [axis] || peel_cast(&max_src).id != peel_cast(x_node).id {
        return None;
    }
    Some((Arc::clone(x_node), axis))
}

/// Matched unrolled single-input-channel / depthwise 2D/1D convolution tap sum
/// (`Conv::forward_with_time` with `input == 1, stride == 1`).
struct TapConvMatch {
    /// Input NHWC tensor `[B, H_in, W_in, C_in]` (where `C_in == 1` or `C_in == C_out`).
    x: Arc<UOp>,
    /// Baked weight slot index (from `Param(slot)` in `weight_slots`), layout `[C_out, 1, kH, kW]`.
    weight_slot: usize,
    c_in: usize,
    c_out: usize,
    kh: usize,
    kw: usize,
    h_in: usize,
    w_in: usize,
    b: usize,
    h_out: usize,
    w_out: usize,
    groups: usize,
    /// Optional additive bias term (`[1, 1, 1, C_out]` or `[B, H_out, W_out, C_out]`).
    bias: Option<Arc<UOp>>,
}

/// Extract `(base_src, axis_offsets)` by peeling up to 2 `Op::Shrink` nodes.
fn peel_shrinks(mut node: &Arc<UOp>) -> Option<(Arc<UOp>, Vec<i32>)> {
    let mut total_offs: Option<Vec<i32>> = None;
    for _ in 0..2 {
        node = peel_cast_expand(node);
        if let Op::Shrink(ops::Shrink { src, offsets, .. }) = node.op() {
            let offs = extract_i32_shape_vec(offsets).ok()?;
            match &mut total_offs {
                Some(acc) if acc.len() == offs.len() => {
                    for (a, o) in acc.iter_mut().zip(offs.iter()) {
                        *a += *o;
                    }
                }
                None => total_offs = Some(offs),
                _ => return None,
            }
            node = src;
        } else {
            break;
        }
    }
    Some((Arc::clone(node), total_offs?))
}

/// Extract `(weight_param_slot, [C_out, 1, kH, kW], row, col)` from a single conv tap weight slice.
fn match_conv_weight_tap(node: &Arc<UOp>, weight_slots: &HashSet<usize>) -> Option<(usize, [usize; 4], usize, usize)> {
    let n = peel_cast_expand(node);
    let inner = match n.op() {
        Op::Reshape(ops::Reshape { src, .. }) => src,
        _ => n,
    };
    let (w_base, w_offs) = peel_shrinks(inner)?;
    if w_offs.len() != 4 || w_offs[0] != 0 || w_offs[1] != 0 || w_offs[2] < 0 || w_offs[3] < 0 {
        return None;
    }
    let w_shape = static_shape(&w_base).ok()?;
    if w_shape.len() != 4 || w_shape[1] != 1 {
        return None;
    }
    let row = w_offs[2] as usize;
    let col = w_offs[3] as usize;
    if row >= w_shape[2] || col >= w_shape[3] {
        return None;
    }
    let param_node = match peel_cast(&w_base).op() {
        Op::Reshape(ops::Reshape { src, .. }) => peel_cast(src),
        _ => peel_cast(&w_base),
    };
    let Op::Param(ops::Param { arg, .. }) = param_node.op() else {
        return None;
    };
    if arg.addrspace.is_none() || !weight_slots.contains(&arg.slot) {
        return None;
    }
    Some((arg.slot, [w_shape[0], w_shape[1], w_shape[2], w_shape[3]], row, col))
}

/// Match an unrolled `Add` chain of `kH * kW` single-channel/depthwise conv taps
/// (`Mul(shrink(x, row, col), shrink(w, row, col))`) into one native MIL `conv`.
fn match_unrolled_tap_conv(node: &Arc<UOp>, weight_slots: &HashSet<usize>) -> Option<TapConvMatch> {
    if !matches!(node.op(), Op::Binary(BinaryOp::Add, ..)) {
        return None;
    }
    let out_shape = static_shape(node).ok()?;
    if out_shape.len() != 4 {
        return None;
    }

    // Flatten the top-level `Add` chain (only following `Add` nodes).
    let mut terms: Vec<Arc<UOp>> = Vec::new();
    let mut stack = vec![Arc::clone(node)];
    while let Some(cur) = stack.pop() {
        if let Op::Binary(BinaryOp::Add, lhs, rhs) = peel_cast(&cur).op() {
            stack.push(Arc::clone(rhs));
            stack.push(Arc::clone(lhs));
        } else {
            terms.push(cur);
        }
        if terms.len() > 64 {
            return None;
        }
    }
    if terms.len() < 3 {
        return None;
    }

    let mut x_ref: Option<Arc<UOp>> = None;
    let mut w_slot_ref: Option<usize> = None;
    let mut w_shape_ref: Option<[usize; 4]> = None;
    let mut seen_taps: HashSet<(usize, usize)> = HashSet::new();
    let mut bias: Option<Arc<UOp>> = None;

    for term in &terms {
        let mut matched_tap = false;
        if let Op::Binary(BinaryOp::Mul, lhs, rhs) = peel_cast(term).op() {
            let pair = if let Some(w_info) = match_conv_weight_tap(rhs, weight_slots) {
                Some((lhs, w_info))
            } else {
                match_conv_weight_tap(lhs, weight_slots).map(|w_info| (rhs, w_info))
            };
            if let Some((x_side, (w_slot, w_shape, w_row, w_col))) = pair
                && let Some((x_base, x_offs)) = peel_shrinks(x_side)
                && x_offs.len() == 4
                && x_offs[0] == 0
                && x_offs[3] == 0
                && x_offs[1] >= 0
                && x_offs[2] >= 0
                && x_offs[1] as usize == w_row
                && x_offs[2] as usize == w_col
            {
                match (&x_ref, w_slot_ref, w_shape_ref) {
                    (None, None, None) => {
                        x_ref = Some(x_base);
                        w_slot_ref = Some(w_slot);
                        w_shape_ref = Some(w_shape);
                    }
                    (Some(xr), Some(ws), Some(wsh)) if xr.id == x_base.id && ws == w_slot && wsh == w_shape => {}
                    _ => return None,
                }
                if !seen_taps.insert((w_row, w_col)) {
                    return None;
                }
                matched_tap = true;
            }
        }
        if !matched_tap {
            if bias.is_some() {
                return None;
            }
            bias = Some(Arc::clone(term));
        }
    }

    let x = x_ref?;
    let weight_slot = w_slot_ref?;
    let [c_out, _, kh, kw] = w_shape_ref?;
    // Apple ANE hardware accepts kW <= 15 (and kH up to 31+ natively).
    if kw > 15 || kh == 0 || kw == 0 || seen_taps.len() != kh * kw {
        return None;
    }
    let x_shape = static_shape(&x).ok()?;
    if x_shape.len() != 4 {
        return None;
    }
    let [b, h_in, w_in, c_in] = [x_shape[0], x_shape[1], x_shape[2], x_shape[3]];
    let [ob, h_out, w_out, oc] = [out_shape[0], out_shape[1], out_shape[2], out_shape[3]];
    if ob != b || oc != c_out || h_in != h_out + kh - 1 || w_in != w_out + kw - 1 {
        return None;
    }
    let groups = if c_in == c_out {
        c_out
    } else if c_in == 1 {
        1
    } else {
        return None;
    };

    Some(TapConvMatch { x, weight_slot, c_in, c_out, kh, kw, h_in, w_in, b, h_out, w_out, groups, bias })
}

/// Inspect an unrolled tap-conv node during planning and return
/// `(dynamic_input_x, weight_slot, optional_bias_slot)`.
pub(crate) fn match_unrolled_tap_conv_weight_slots(
    node: &Arc<UOp>,
    candidate_slots: &HashSet<usize>,
) -> Option<(Arc<UOp>, usize, Option<usize>)> {
    let tc = match_unrolled_tap_conv(node, candidate_slots)?;
    let bias_slot = tc.bias.as_ref().and_then(|b| {
        let mut cur = b;
        loop {
            match cur.op() {
                Op::Param(ops::Param { arg, .. }) if arg.addrspace.is_some() => return Some(arg.slot),
                Op::Cast(ops::Cast { src, .. })
                | Op::Expand(ops::Expand { src, .. })
                | Op::Reshape(ops::Reshape { src, .. })
                | Op::Contiguous(ops::Contiguous { src, .. }) => cur = src,
                _ => return None,
            }
        }
    });
    Some((tc.x, tc.weight_slot, bias_slot))
}
fn peel_expand(node: &Arc<UOp>) -> &Arc<UOp> {
    let n = peel_cast(node);
    match n.op() {
        Op::Expand(ops::Expand { src, .. }) => peel_cast(src),
        _ => n,
    }
}

/// Detect Svod's `Tensor::matmul` / `matmul_with` UOp lowering (including
/// `Float16 -> Float32` promotion `Cast`s inserted by `matmul_with`):
/// - `Op::Reduce { src: Permute([Cast(]Mul(lhs, rhs)[)], [rank-1, 0..rank-1]), ranges: [], reduce_op: Add, num_axes: 1 }`
/// - or `Op::ReduceAxis { src: [Cast(]Mul(lhs, rhs)[)], reduce_op: Add, axes: [rank-1] }`.
fn match_matmul_reduce(node: &Arc<UOp>) -> Option<MatmulMatch> {
    let mul_src: &Arc<UOp> = match node.op() {
        Op::Reduce(ops::Reduce { src, ranges, reduce_op: ReduceOp::Add, num_axes: 1 }) if ranges.is_empty() => {
            // `try_reduce_axis([rank - 1])` permutes axis `rank - 1` to front (`[rank-1, 0, 1, ..., rank-2]`).
            let Op::Permute(ops::Permute { src: inner, axes }) = peel_cast(src).op() else {
                return None;
            };
            let rank = axes.len();
            if rank < 3 || axes[0] != rank - 1 || !(1..rank).all(|i| axes[i] == i - 1) {
                return None;
            }
            peel_cast(inner)
        }
        Op::ReduceAxis(ops::ReduceAxis { src, reduce_op: ReduceOp::Add, axes }) => {
            if axes.len() != 1 {
                return None;
            }
            let red_shape = static_shape(node).ok()?;
            let rank = red_shape.len();
            if rank < 3 || axes[0] != rank - 1 {
                return None;
            }
            peel_cast(src)
        }
        _ => return None,
    };

    let Op::Binary(BinaryOp::Mul, lhs, rhs) = mul_src.op() else {
        return None;
    };
    let mul_shape = static_shape(mul_src).ok()?;
    let rank = mul_shape.len();
    if rank < 3 {
        return None;
    }
    let m = mul_shape[rank - 3];
    let n = mul_shape[rank - 2];
    let k = mul_shape[rank - 1];
    let batch = &mul_shape[..rank - 3];

    // LHS must have shape `[..., M, 1, K]` before expand.
    let lhs_pre = peel_expand(lhs);
    let lhs_pre_shape = static_shape(lhs_pre).ok()?;
    if lhs_pre_shape.len() != rank || lhs_pre_shape[rank - 2] != 1 || lhs_pre_shape[rank - 1] != k {
        return None;
    }
    let mut a_target: Vec<usize> = lhs_pre_shape[..rank - 2].to_vec();
    a_target.push(k);

    let a_node = match lhs_pre.op() {
        Op::Reshape(ops::Reshape { src: inner, .. }) if static_shape(inner).ok().as_deref() == Some(&a_target) => {
            Arc::clone(inner)
        }
        _ => Arc::clone(lhs_pre),
    };

    // RHS must have shape `[..., 1, N, K]` before expand.
    let rhs_pre = peel_expand(rhs);
    let rhs_pre_shape = static_shape(rhs_pre).ok()?;
    if rhs_pre_shape.len() != rank
        || rhs_pre_shape[rank - 3] != 1
        || rhs_pre_shape[rank - 2] != n
        || rhs_pre_shape[rank - 1] != k
    {
        return None;
    }
    let rhs_batch = &rhs_pre_shape[..rank - 3];
    let rhs_batch_prod: usize = rhs_batch.iter().product();
    let rhs_non_unit: Vec<usize> = rhs_batch.iter().copied().filter(|&d| d != 1).collect();

    // Iteratively peel trailing-axis transposes (`swap(r-2, r-1)`) and
    // unit-batch reshapes (e.g. `Tensor::linear`'s double-transpose
    // `Permute([0,2,1], Reshape([1,K,N], Permute([1,0], Reshape([N,K], W))))`).
    let mut cur = rhs_pre;
    let mut transpose_y = true; // `rhs_pre` ends in `[N, K]`, so `transpose_y = true` gives `[K, N]`.
    loop {
        cur = peel_cast(cur);
        match cur.op() {
            Op::Permute(ops::Permute { src, axes }) if axes.len() >= 2 => {
                let r = axes.len();
                let is_last_two_swap = (0..r - 2).all(|i| axes[i] == i) && axes[r - 2] == r - 1 && axes[r - 1] == r - 2;
                if is_last_two_swap {
                    cur = src;
                    transpose_y = !transpose_y;
                    continue;
                }
                break;
            }
            Op::Reshape(ops::Reshape { src, .. }) => {
                let Ok(src_shape) = static_shape(src) else {
                    break;
                };
                let (r_dim, c_dim) = if transpose_y { (n, k) } else { (k, n) };
                if src_shape.len() >= 2
                    && src_shape[src_shape.len() - 2] == r_dim
                    && src_shape[src_shape.len() - 1] == c_dim
                {
                    let src_non_unit: Vec<usize> =
                        src_shape[..src_shape.len() - 2].iter().copied().filter(|&d| d != 1).collect();
                    if src_non_unit == rhs_non_unit {
                        cur = src;
                        continue;
                    }
                }
                break;
            }
            _ => break,
        }
    }

    let (r_dim, c_dim) = if transpose_y { (n, k) } else { (k, n) };
    let b_node = Arc::clone(cur);
    let b_shape = if rhs_batch_prod == 1 {
        vec![r_dim, c_dim]
    } else {
        let mut s = rhs_batch.to_vec();
        s.push(r_dim);
        s.push(c_dim);
        s
    };

    let mut out_mat_shape: Vec<usize> = batch.to_vec();
    out_mat_shape.push(m);
    out_mat_shape.push(n);

    Some(MatmulMatch { a: a_node, b: b_node, a_shape: a_target, b_shape, transpose_y, out_mat_shape })
}

struct Emitter<'a> {
    buffers: &'a [&'a Buffer],
    weight_slots: HashSet<usize>,
    weight_offsets: HashMap<usize, u64>,
    weights: WeightBlobBuilder,
    inputs: Vec<MilPortSpec>,
    seen_inputs: HashMap<usize, (String, Vec<usize>, bool)>,
    emitted: HashMap<u64, (String, Vec<usize>, bool)>,
    reshape_origins: HashMap<String, (String, Vec<usize>, bool)>,
    const_scalars: HashSet<String>,
    const_fp16: HashMap<u32, String>,
    const_bool: HashMap<bool, String>,
    const_i32: HashMap<i32, String>,
    const_str: HashMap<String, String>,
    const_i32_vec: HashMap<Vec<i32>, String>,
    body: String,
    seq: usize,
    est_flops: u64,
}

impl<'a> Emitter<'a> {
    fn next_var(&mut self, prefix: &str) -> String {
        let id = self.seq;
        self.seq += 1;
        format!("{prefix}_{id}")
    }

    fn emit_fp16_const(&mut self, val: f32) -> String {
        let rounded = clamp_to_fp16_f32(val);
        let key = rounded.to_bits();
        if let Some(existing) = self.const_fp16.get(&key) {
            return existing.clone();
        }
        let name = self.next_var("c");
        let lit = format_f32_literal(rounded);
        let _ = writeln!(self.body, "        fp16 {name} = const()[name = string(\"{name}\"), val = fp16({lit})];");
        self.const_scalars.insert(name.clone());
        self.const_fp16.insert(key, name.clone());
        name
    }

    fn emit_bool_const(&mut self, val: bool) -> String {
        if let Some(existing) = self.const_bool.get(&val) {
            return existing.clone();
        }
        let name = self.next_var("b");
        let _ = writeln!(self.body, "        bool {name} = const()[name = string(\"{name}\"), val = bool({val})];");
        self.const_scalars.insert(name.clone());
        self.const_bool.insert(val, name.clone());
        name
    }

    fn emit_i32_const(&mut self, val: i32) -> String {
        if let Some(existing) = self.const_i32.get(&val) {
            return existing.clone();
        }
        let name = self.next_var("is");
        let _ = writeln!(self.body, "        int32 {name} = const()[name = string(\"{name}\"), val = int32({val})];");
        self.const_i32.insert(val, name.clone());
        name
    }

    fn emit_string_const(&mut self, val: &str) -> String {
        if let Some(existing) = self.const_str.get(val) {
            return existing.clone();
        }
        let name = self.next_var("s");
        let _ =
            writeln!(self.body, "        string {name} = const()[name = string(\"{name}\"), val = string(\"{val}\")];");
        self.const_str.insert(val.to_string(), name.clone());
        name
    }

    fn emit_i32_tensor_const(&mut self, vals: &[i32]) -> String {
        if let Some(existing) = self.const_i32_vec.get(vals) {
            return existing.clone();
        }
        let name = self.next_var("i");
        let len = vals.len();
        let arr = format_i32_array(vals);
        let _ = writeln!(
            self.body,
            "        tensor<int32, [{len}]> {name} = const()[name = string(\"{name}\"), val = tensor<int32, [{len}]>({arr})];"
        );
        self.const_i32_vec.insert(vals.to_vec(), name.clone());
        name
    }

    fn emit_fill(&mut self, scalar_var: &str, dst_shape: &[usize], is_bool: bool) -> (String, Vec<usize>, bool) {
        if dst_shape.is_empty() {
            return (scalar_var.to_string(), Vec::new(), is_bool);
        }
        let shape_i32: Vec<i32> = dst_shape.iter().map(|&d| d as i32).collect();
        let shape_const = self.emit_i32_tensor_const(&shape_i32);
        let ty = format_elem_type(dst_shape, is_bool);
        if self.const_scalars.contains(scalar_var) {
            let out_var = self.next_var("f");
            let _ = writeln!(
                self.body,
                "        {ty} {out_var} = fill(shape = {shape_const}, value = {scalar_var})[name = string(\"{out_var}\")];"
            );
            (out_var, dst_shape.to_vec(), is_bool)
        } else if is_bool {
            // CoreML MIL `fill(value = ...)` requires a `const` scalar, and ANE
            // does not support `ios18.logical_or`. Broadcast a computed rank-0
            // bool via `fp16` (`fill(0.0) + cast(scalar, fp16) > 0.0`).
            let (sf, _, _) = self.emit_cast(scalar_var, &[], true, false);
            let fty = format_type(dst_shape);
            let zero = self.emit_fp16_const(0.0);
            let base_var = self.next_var("f");
            let _ = writeln!(
                self.body,
                "        {fty} {base_var} = fill(shape = {shape_const}, value = {zero})[name = string(\"{base_var}\")];"
            );
            let sum_var = self.next_var("fbs");
            let _ = writeln!(
                self.body,
                "        {fty} {sum_var} = add(x = {base_var}, y = {sf})[name = string(\"{sum_var}\")];"
            );
            let out_var = self.next_var("fb");
            let _ = writeln!(
                self.body,
                "        {ty} {out_var} = greater(x = {sum_var}, y = {zero})[name = string(\"{out_var}\")];"
            );
            (out_var, dst_shape.to_vec(), true)
        } else {
            // CoreML MIL `fill(value = ...)` requires a `const` scalar; broadcast
            // computed rank-0 float scalars via a constant-zero fill + `add`.
            let zero = self.emit_fp16_const(0.0);
            let base_var = self.next_var("f");
            let _ = writeln!(
                self.body,
                "        {ty} {base_var} = fill(shape = {shape_const}, value = {zero})[name = string(\"{base_var}\")];"
            );
            let out_var = self.next_var("fb");
            let _ = writeln!(
                self.body,
                "        {ty} {out_var} = add(x = {base_var}, y = {scalar_var})[name = string(\"{out_var}\")];"
            );
            (out_var, dst_shape.to_vec(), false)
        }
    }

    fn emit_reshape(
        &mut self,
        src_var: &str,
        src_shape: &[usize],
        dst_shape: &[usize],
        is_bool: bool,
    ) -> (String, Vec<usize>, bool) {
        if src_shape == dst_shape {
            return (src_var.to_string(), dst_shape.to_vec(), is_bool);
        }
        if src_shape.is_empty() {
            return self.emit_fill(src_var, dst_shape, is_bool);
        }
        let (base_var, base_shape, base_bool) = self
            .reshape_origins
            .get(src_var)
            .cloned()
            .unwrap_or_else(|| (src_var.to_string(), src_shape.to_vec(), is_bool));
        if base_shape == dst_shape {
            return (base_var, dst_shape.to_vec(), base_bool);
        }
        let shape_i32: Vec<i32> = dst_shape.iter().map(|&d| d as i32).collect();
        let shape_const = self.emit_i32_tensor_const(&shape_i32);
        let out_var = self.next_var("r");
        let ty = format_elem_type(dst_shape, is_bool);
        let _ = writeln!(
            self.body,
            "        {ty} {out_var} = reshape(shape = {shape_const}, x = {base_var})[name = string(\"{out_var}\")];"
        );
        self.reshape_origins.insert(out_var.clone(), (base_var, base_shape, base_bool));
        (out_var, dst_shape.to_vec(), is_bool)
    }

    fn emit_expand(
        &mut self,
        src_var: &str,
        src_shape: &[usize],
        dst_shape: &[usize],
        is_bool: bool,
    ) -> Result<(String, Vec<usize>, bool)> {
        if src_shape == dst_shape {
            return Ok((src_var.to_string(), dst_shape.to_vec(), is_bool));
        }
        if src_shape.is_empty() {
            return Ok(self.emit_fill(src_var, dst_shape, is_bool));
        }
        if src_shape.len() > dst_shape.len() {
            return Err(Error::GraphOffload {
                reason: format!("ANE MIL emit_expand rank mismatch: src {src_shape:?} -> dst {dst_shape:?}"),
            });
        }
        // Align rank by prepending 1s if needed.
        let (aligned_var, aligned_shape, _) = if src_shape.len() < dst_shape.len() {
            let mut padded = vec![1usize; dst_shape.len() - src_shape.len()];
            padded.extend_from_slice(src_shape);
            self.emit_reshape(src_var, src_shape, &padded, is_bool)
        } else {
            (src_var.to_string(), src_shape.to_vec(), is_bool)
        };
        if aligned_shape == dst_shape {
            return Ok((aligned_var, dst_shape.to_vec(), is_bool));
        }
        let mut reps = Vec::with_capacity(dst_shape.len());
        for (&s, &d) in aligned_shape.iter().zip(dst_shape.iter()) {
            if s == d {
                reps.push(1);
            } else if s == 1 {
                let r = i32::try_from(d).map_err(|_| Error::GraphOffload {
                    reason: format!("ANE MIL emit_expand dim {d} overflows i32"),
                })?;
                reps.push(r);
            } else {
                return Err(Error::GraphOffload {
                    reason: format!("ANE MIL emit_expand incompatible broadcast {src_shape:?} -> {dst_shape:?}"),
                });
            }
        }
        let reps_const = self.emit_i32_tensor_const(&reps);
        let out_var = self.next_var("t");
        let ty = format_elem_type(dst_shape, is_bool);
        let _ = writeln!(
            self.body,
            "        {ty} {out_var} = tile(reps = {reps_const}, x = {aligned_var})[name = string(\"{out_var}\")];"
        );
        Ok((out_var, dst_shape.to_vec(), is_bool))
    }

    fn emit_cast(
        &mut self,
        src_var: &str,
        shape: &[usize],
        src_bool: bool,
        dst_bool: bool,
    ) -> (String, Vec<usize>, bool) {
        if src_bool == dst_bool {
            return (src_var.to_string(), shape.to_vec(), dst_bool);
        }
        let dtype_str = self.emit_string_const(if dst_bool { "bool" } else { "fp16" });
        let out_var = self.next_var("cast");
        let ty = format_elem_type(shape, dst_bool);
        let _ = writeln!(
            self.body,
            "        {ty} {out_var} = cast(dtype = {dtype_str}, x = {src_var})[name = string(\"{out_var}\")];"
        );
        (out_var, shape.to_vec(), dst_bool)
    }

    /// Push (or reuse) a weight slot's fp16 payload in `self.weights`.
    fn weight_blob_offset(&mut self, slot: usize) -> Result<u64> {
        if let Some(&off) = self.weight_offsets.get(&slot) {
            return Ok(off);
        }
        let buf = self.buffers.get(slot).ok_or_else(|| Error::GraphOffload {
            reason: format!("MIL weight slot {slot} out of bounds for {} buffers", self.buffers.len()),
        })?;
        let mut raw = vec![0u8; buf.size()];
        buf.copyout(&mut raw)?;
        let fp16_bytes = buffer_bytes_to_fp16(&raw, &buf.dtype())?;
        let off = self.weights.push_fp16(&fp16_bytes);
        self.weight_offsets.insert(slot, off);
        Ok(off)
    }

    /// Emit a compile-time static slice of a baked weight directly as a compact
    /// `BLOBFILE` constant (e.g. slicing `[1, 1, 10000, 48]` RoPE tables down to
    /// `[1, 1, T, 48]` at compile time instead of baking megabytes of dead rows).
    fn emit_sliced_baked_weight(
        &mut self,
        slot: usize,
        src_shape: &[usize],
        begin: &[i32],
        sizes: &[i32],
    ) -> Result<String> {
        let buf = self.buffers.get(slot).ok_or_else(|| Error::GraphOffload {
            reason: format!("MIL weight slot {slot} out of bounds for {} buffers", self.buffers.len()),
        })?;
        let mut raw = vec![0u8; buf.size()];
        buf.copyout(&mut raw)?;
        let fp16_bytes = buffer_bytes_to_fp16(&raw, &buf.dtype())?;

        let rank = src_shape.len();
        if begin.len() != rank || sizes.len() != rank {
            return Err(Error::GraphOffload {
                reason: format!(
                    "MIL weight slice rank mismatch: shape={src_shape:?}, begin={begin:?}, sizes={sizes:?}"
                ),
            });
        }
        let src_bytes_expected = src_shape
            .iter()
            .try_fold(1usize, |acc, &d| acc.checked_mul(d))
            .and_then(|n| n.checked_mul(2))
            .ok_or_else(|| Error::GraphOffload { reason: format!("MIL weight shape overflow: {src_shape:?}") })?;
        if fp16_bytes.len() != src_bytes_expected {
            return Err(Error::GraphOffload {
                reason: format!(
                    "MIL weight slot {slot} fp16 byte length {} != expected {src_bytes_expected} for {src_shape:?}",
                    fp16_bytes.len()
                ),
            });
        }
        let mut dst_shape = Vec::with_capacity(rank);
        for d in 0..rank {
            let b = usize::try_from(begin[d]).map_err(|_| Error::GraphOffload {
                reason: format!("MIL weight slice negative begin {} at axis {d}", begin[d]),
            })?;
            let l = usize::try_from(sizes[d]).map_err(|_| Error::GraphOffload {
                reason: format!("MIL weight slice negative size {} at axis {d}", sizes[d]),
            })?;
            if l == 0 || b.checked_add(l).is_none_or(|end| end > src_shape[d]) {
                return Err(Error::GraphOffload {
                    reason: format!("MIL weight slice [{b}..+{l}] out of bounds for dim {}", src_shape[d]),
                });
            }
            dst_shape.push(l);
        }

        let mut src_strides = vec![1usize; rank];
        for d in (0..rank.saturating_sub(1)).rev() {
            src_strides[d] = src_strides[d + 1] * src_shape[d + 1];
        }
        let dst_numel: usize = dst_shape
            .iter()
            .try_fold(1usize, |acc, &d| acc.checked_mul(d))
            .ok_or_else(|| Error::GraphOffload { reason: format!("MIL sliced shape overflow: {dst_shape:?}") })?;
        let mut sliced = Vec::with_capacity(dst_numel * 2);
        let mut coords = vec![0usize; rank];
        for _ in 0..dst_numel {
            let mut src_flat = 0usize;
            for d in 0..rank {
                src_flat += (begin[d] as usize + coords[d]) * src_strides[d];
            }
            sliced.push(fp16_bytes[src_flat * 2]);
            sliced.push(fp16_bytes[src_flat * 2 + 1]);
            for d in (0..rank).rev() {
                coords[d] += 1;
                if coords[d] < dst_shape[d] {
                    break;
                }
                coords[d] = 0;
            }
        }

        let blob_offset = self.weights.push_fp16(&sliced);
        let w_var = self.next_var(&format!("ws{slot}"));
        let ty = format_type(&dst_shape);
        let _ = writeln!(
            self.body,
            "        {ty} {w_var} = const()[name = string(\"{w_var}\"), val = {ty}(BLOBFILE(path = string(\"@model_path/weights/weight.bin\"), offset = uint64({blob_offset})))];"
        );
        Ok(w_var)
    }

    /// Emit a baked `BLOBFILE` constant directly at `shape` (reusing the packed
    /// fp16 bytes if this weight slot was already pushed to `self.weights`).
    fn emit_baked_weight_at_shape(&mut self, slot: usize, shape: &[usize]) -> Result<String> {
        let buf = self.buffers.get(slot).ok_or_else(|| Error::GraphOffload {
            reason: format!("MIL weight slot {slot} out of bounds for {} buffers", self.buffers.len()),
        })?;
        let expected_numel = shape
            .iter()
            .try_fold(1usize, |acc, &d| acc.checked_mul(d))
            .ok_or_else(|| Error::GraphOffload { reason: format!("MIL weight shape overflow: {shape:?}") })?;
        let actual_numel = buf.size() / buf.dtype().bytes().max(1);
        if expected_numel != actual_numel {
            return Err(Error::GraphOffload {
                reason: format!(
                    "MIL weight slot {slot} has {actual_numel} elements, cannot emit as {shape:?} ({expected_numel})"
                ),
            });
        }
        let blob_offset = self.weight_blob_offset(slot)?;
        let w_var = self.next_var(&format!("w{slot}"));
        let ty = format_type(shape);
        let _ = writeln!(
            self.body,
            "        {ty} {w_var} = const()[name = string(\"{w_var}\"), val = {ty}(BLOBFILE(path = string(\"@model_path/weights/weight.bin\"), offset = uint64({blob_offset})))];"
        );
        Ok(w_var)
    }

    /// If `node` peels through layout-preserving wrappers (`Contiguous`,
    /// `Reshape`, `Cast`) directly to a baked weight `Param(slot)`, return `slot`.
    fn peel_layout_preserving_baked_slot(&self, mut node: &Arc<UOp>) -> Option<usize> {
        loop {
            match node.op() {
                Op::Param(ops::Param { arg, .. })
                    if arg.addrspace.is_some() && self.weight_slots.contains(&arg.slot) =>
                {
                    return Some(arg.slot);
                }
                Op::Contiguous(ops::Contiguous { src, .. }) | Op::Cast(ops::Cast { src, .. }) => node = src,
                Op::Reshape(ops::Reshape { src, .. }) if match_strided_slice(node).is_none() => node = src,
                _ => return None,
            }
        }
    }

    /// Evaluate a compile-time static view chain (`Const` / `Param` -> `Reshape`
    /// / `Cast` / `Contiguous` / `Shrink` / `Permute` / `Expand` / `Flip`) over
    /// a constant or baked weight slot into flat row-major fp16 bytes and its
    /// shape. Returns `Ok(None)` if `node` depends on any runtime input or
    /// compute op.
    fn try_eval_baked_weight_f16(&self, node: &Arc<UOp>) -> Result<Option<(Vec<u8>, Vec<usize>)>> {
        if !matches!(node.dtype(), DType::Scalar(ScalarDType::Float16 | ScalarDType::Float32)) {
            return Ok(None);
        }
        match node.op() {
            Op::Const(cv) => {
                let v = match cv.0 {
                    ConstValue::Float(v) if !v.is_nan() => clamp_to_fp16_f32(v as f32),
                    ConstValue::Int(v) => clamp_to_fp16_f32(v as f32),
                    ConstValue::UInt(v) => clamp_to_fp16_f32(v as f32),
                    _ => return Ok(None),
                };
                Ok(Some((f32_to_f16_bits(v).to_le_bytes().to_vec(), Vec::new())))
            }
            Op::Param(ops::Param { arg, .. }) if arg.addrspace.is_some() && self.weight_slots.contains(&arg.slot) => {
                let shape = static_shape(node)?;
                let Some(expected) =
                    shape.iter().try_fold(1usize, |acc, &d| acc.checked_mul(d)).and_then(|n| n.checked_mul(2))
                else {
                    return Ok(None);
                };
                if expected > MAX_FOLDED_WEIGHT_BYTES {
                    return Ok(None);
                }
                let buf = self.buffers.get(arg.slot).ok_or_else(|| Error::GraphOffload {
                    reason: format!("MIL weight slot {} out of bounds for {} buffers", arg.slot, self.buffers.len()),
                })?;
                let mut raw = vec![0u8; buf.size()];
                buf.copyout(&mut raw)?;
                let fp16_bytes = buffer_bytes_to_fp16(&raw, &buf.dtype())?;
                if expected != fp16_bytes.len() {
                    return Ok(None);
                }
                Ok(Some((fp16_bytes, shape)))
            }
            Op::Contiguous(ops::Contiguous { src, .. }) | Op::Cast(ops::Cast { src, .. }) => {
                self.try_eval_baked_weight_f16(src)
            }
            Op::Reshape(ops::Reshape { src, .. }) if match_strided_slice(node).is_none() => {
                let Some((bytes, _)) = self.try_eval_baked_weight_f16(src)? else {
                    return Ok(None);
                };
                let dst_shape = static_shape(node)?;
                let expected =
                    dst_shape.iter().try_fold(1usize, |acc, &d| acc.checked_mul(d)).and_then(|n| n.checked_mul(2));
                if expected != Some(bytes.len()) {
                    return Ok(None);
                }
                Ok(Some((bytes, dst_shape)))
            }
            Op::Expand(ops::Expand { src, .. }) => {
                let Some((src_bytes, src_shape)) = self.try_eval_baked_weight_f16(src)? else {
                    return Ok(None);
                };
                let dst_shape = static_shape(node)?;
                if src_shape.len() > dst_shape.len() {
                    return Ok(None);
                }
                let rank = dst_shape.len();
                let mut aligned = vec![1usize; rank - src_shape.len()];
                aligned.extend_from_slice(&src_shape);
                let src_expected =
                    aligned.iter().try_fold(1usize, |acc, &d| acc.checked_mul(d)).and_then(|n| n.checked_mul(2));
                if src_expected != Some(src_bytes.len()) {
                    return Ok(None);
                }
                if !aligned.iter().zip(dst_shape.iter()).all(|(&s, &d)| s == d || s == 1) {
                    return Ok(None);
                }
                let Some(dst_numel) = dst_shape.iter().try_fold(1usize, |acc, &d| acc.checked_mul(d)) else {
                    return Ok(None);
                };
                let Some(dst_bytes) = dst_numel.checked_mul(2) else {
                    return Ok(None);
                };
                if dst_bytes > MAX_FOLDED_WEIGHT_BYTES {
                    return Ok(None);
                }
                let mut src_strides = vec![1usize; rank];
                for d in (0..rank.saturating_sub(1)).rev() {
                    src_strides[d] = src_strides[d + 1] * aligned[d + 1];
                }
                let mut expanded = Vec::with_capacity(dst_bytes);
                let mut coords = vec![0usize; rank];
                for _ in 0..dst_numel {
                    let mut src_flat = 0usize;
                    for d in 0..rank {
                        if aligned[d] != 1 {
                            src_flat += coords[d] * src_strides[d];
                        }
                    }
                    expanded.push(src_bytes[src_flat * 2]);
                    expanded.push(src_bytes[src_flat * 2 + 1]);
                    for d in (0..rank).rev() {
                        coords[d] += 1;
                        if coords[d] < dst_shape[d] {
                            break;
                        }
                        coords[d] = 0;
                    }
                }
                Ok(Some((expanded, dst_shape)))
            }
            Op::Flip(ops::Flip { src, axes }) => {
                let Some((src_bytes, src_shape)) = self.try_eval_baked_weight_f16(src)? else {
                    return Ok(None);
                };
                let rank = src_shape.len();
                if axes.len() != rank {
                    return Ok(None);
                }
                let Some(numel) = src_shape.iter().try_fold(1usize, |acc, &d| acc.checked_mul(d)) else {
                    return Ok(None);
                };
                if numel.checked_mul(2) != Some(src_bytes.len()) || src_bytes.len() > MAX_FOLDED_WEIGHT_BYTES {
                    return Ok(None);
                }
                let mut strides = vec![1usize; rank];
                for d in (0..rank.saturating_sub(1)).rev() {
                    strides[d] = strides[d + 1] * src_shape[d + 1];
                }
                let mut flipped = Vec::with_capacity(src_bytes.len());
                let mut coords = vec![0usize; rank];
                for _ in 0..numel {
                    let mut src_flat = 0usize;
                    for d in 0..rank {
                        let c = if axes[d] { src_shape[d] - 1 - coords[d] } else { coords[d] };
                        src_flat += c * strides[d];
                    }
                    flipped.push(src_bytes[src_flat * 2]);
                    flipped.push(src_bytes[src_flat * 2 + 1]);
                    for d in (0..rank).rev() {
                        coords[d] += 1;
                        if coords[d] < src_shape[d] {
                            break;
                        }
                        coords[d] = 0;
                    }
                }
                Ok(Some((flipped, src_shape)))
            }
            Op::Shrink(ops::Shrink { src, offsets, sizes }) => {
                let Some((src_bytes, src_shape)) = self.try_eval_baked_weight_f16(src)? else {
                    return Ok(None);
                };
                let Ok(begin) = extract_i32_shape_vec(offsets) else {
                    return Ok(None);
                };
                let Ok(lens) = extract_i32_shape_vec(sizes) else {
                    return Ok(None);
                };
                let rank = src_shape.len();
                if begin.len() != rank || lens.len() != rank {
                    return Ok(None);
                }
                let src_expected =
                    src_shape.iter().try_fold(1usize, |acc, &d| acc.checked_mul(d)).and_then(|n| n.checked_mul(2));
                if src_expected != Some(src_bytes.len()) {
                    return Ok(None);
                }
                let mut dst_shape = Vec::with_capacity(rank);
                for d in 0..rank {
                    let Ok(b) = usize::try_from(begin[d]) else { return Ok(None) };
                    let Ok(l) = usize::try_from(lens[d]) else { return Ok(None) };
                    if l == 0 || b.checked_add(l).is_none_or(|end| end > src_shape[d]) {
                        return Ok(None);
                    }
                    dst_shape.push(l);
                }
                let mut src_strides = vec![1usize; rank];
                for d in (0..rank.saturating_sub(1)).rev() {
                    src_strides[d] = src_strides[d + 1] * src_shape[d + 1];
                }
                let Some(dst_numel) = dst_shape.iter().try_fold(1usize, |acc, &d| acc.checked_mul(d)) else {
                    return Ok(None);
                };
                let Some(dst_bytes) = dst_numel.checked_mul(2) else {
                    return Ok(None);
                };
                if dst_bytes > MAX_FOLDED_WEIGHT_BYTES {
                    return Ok(None);
                }
                let mut sliced = Vec::with_capacity(dst_bytes);
                let mut coords = vec![0usize; rank];
                for _ in 0..dst_numel {
                    let mut src_flat = 0usize;
                    for d in 0..rank {
                        src_flat += (begin[d] as usize + coords[d]) * src_strides[d];
                    }
                    sliced.push(src_bytes[src_flat * 2]);
                    sliced.push(src_bytes[src_flat * 2 + 1]);
                    for d in (0..rank).rev() {
                        coords[d] += 1;
                        if coords[d] < dst_shape[d] {
                            break;
                        }
                        coords[d] = 0;
                    }
                }
                Ok(Some((sliced, dst_shape)))
            }
            Op::Permute(ops::Permute { src, axes }) => {
                let Some((src_bytes, src_shape)) = self.try_eval_baked_weight_f16(src)? else {
                    return Ok(None);
                };
                let rank = src_shape.len();
                if axes.len() != rank {
                    return Ok(None);
                }
                let mut seen_axes = vec![false; rank];
                for &a in axes {
                    if a >= rank || seen_axes[a] {
                        return Ok(None);
                    }
                    seen_axes[a] = true;
                }
                let src_expected =
                    src_shape.iter().try_fold(1usize, |acc, &d| acc.checked_mul(d)).and_then(|n| n.checked_mul(2));
                if src_expected != Some(src_bytes.len()) {
                    return Ok(None);
                }
                let mut src_strides = vec![1usize; rank];
                for d in (0..rank.saturating_sub(1)).rev() {
                    src_strides[d] = src_strides[d + 1] * src_shape[d + 1];
                }
                let dst_shape: Vec<usize> = axes.iter().map(|&a| src_shape[a]).collect();
                let Some(dst_numel) = dst_shape.iter().try_fold(1usize, |acc, &d| acc.checked_mul(d)) else {
                    return Ok(None);
                };
                let Some(dst_bytes) = dst_numel.checked_mul(2) else {
                    return Ok(None);
                };
                let mut permuted = Vec::with_capacity(dst_bytes);
                let mut coords = vec![0usize; rank];
                for _ in 0..dst_numel {
                    let mut src_flat = 0usize;
                    for d in 0..rank {
                        src_flat += coords[d] * src_strides[axes[d]];
                    }
                    permuted.push(src_bytes[src_flat * 2]);
                    permuted.push(src_bytes[src_flat * 2 + 1]);
                    for d in (0..rank).rev() {
                        coords[d] += 1;
                        if coords[d] < dst_shape[d] {
                            break;
                        }
                        coords[d] = 0;
                    }
                }
                Ok(Some((permuted, dst_shape)))
            }
            _ => Ok(None),
        }
    }

    /// If `node` folds cleanly to a compile-time `BLOBFILE` constant at
    /// `target_shape`, emit and return its MIL `const` variable name.
    fn try_emit_const_weight(&mut self, node: &Arc<UOp>, target_shape: &[usize]) -> Result<Option<String>> {
        let target_bytes = target_shape
            .iter()
            .try_fold(1usize, |acc, &d| acc.checked_mul(d))
            .and_then(|n| n.checked_mul(2))
            .ok_or_else(|| Error::GraphOffload { reason: format!("MIL weight shape overflow: {target_shape:?}") })?;
        if let Some(slot) = self.peel_layout_preserving_baked_slot(node) {
            let buf = self.buffers.get(slot).ok_or_else(|| Error::GraphOffload {
                reason: format!("MIL weight slot {slot} out of bounds for {} buffers", self.buffers.len()),
            })?;
            let actual_numel = buf.size() / buf.dtype().bytes().max(1);
            if actual_numel * 2 == target_bytes {
                return Ok(Some(self.emit_baked_weight_at_shape(slot, target_shape)?));
            }
            return Ok(None);
        }
        if let Some((bytes, _)) = self.try_eval_baked_weight_f16(node)?
            && bytes.len() == target_bytes
        {
            let blob_offset = self.weights.push_fp16(&bytes);
            let w_var = self.next_var("wf");
            let ty = format_type(target_shape);
            let _ = writeln!(
                self.body,
                "        {ty} {w_var} = const()[name = string(\"{w_var}\"), val = {ty}(BLOBFILE(path = string(\"@model_path/weights/weight.bin\"), offset = uint64({blob_offset})))];"
            );
            return Ok(Some(w_var));
        }
        Ok(None)
    }

    /// Emit a normalization weight/bias parameter at `norm_shape`, broadcasting
    /// smaller compatible parameters via `emit_expand`.
    fn emit_norm_param(&mut self, arg: &Arc<UOp>, norm_shape: &[usize]) -> Result<String> {
        let arg_shape = static_shape(arg)?;
        let arg_numel: usize = arg_shape.iter().product();
        let norm_numel: usize = norm_shape.iter().product();
        if arg_numel == norm_numel {
            return self.emit_shaped_weight_or_node(arg, norm_shape);
        }
        let v = self.emit_shaped_weight_or_node(arg, &arg_shape)?;
        let (expanded, _, _) = self.emit_expand(&v, &arg_shape, norm_shape, false)?;
        Ok(expanded)
    }

    /// Emit `node` reshaped to `target_shape`, emitting a direct shaped
    /// `BLOBFILE` constant whenever `node` folds to a baked weight view.
    fn emit_shaped_weight_or_node(&mut self, node: &Arc<UOp>, target_shape: &[usize]) -> Result<String> {
        if let Some(w_var) = self.try_emit_const_weight(node, target_shape)? {
            return Ok(w_var);
        }
        let (v, s, _) = self.emit_node(peel_reshapes(node))?;
        let (v, _, _) = self.emit_reshape(&v, &s, target_shape, false);
        Ok(v)
    }

    /// Emit fp16-safe scale-invariant RMSNorm over `axes` using a single
    /// reciprocal `inv_m = real_div(1.0, m_safe)` on the reduced `[..., 1]`
    /// shape (`D`x fewer divisions than dividing the full activation tensor).
    fn emit_fp16_safe_rms_norm(
        &mut self,
        x_var: &str,
        x_shape: &[usize],
        axes: &[i32],
        eps: f32,
    ) -> (String, Vec<usize>, bool) {
        let ty = format_type(x_shape);
        let mut red_shape = x_shape.to_vec();
        for &ax in axes {
            red_shape[ax as usize] = 1;
        }
        let rty = format_type(&red_shape);

        let abs_v = self.next_var("rn_abs");
        let _ = writeln!(self.body, "        {ty} {abs_v} = abs(x = {x_var})[name = string(\"{abs_v}\")];");
        let axes_c = self.emit_i32_tensor_const(axes);
        let kd_true = self.emit_bool_const(true);
        let max_v = self.next_var("rn_max");
        let _ = writeln!(
            self.body,
            "        {rty} {max_v} = reduce_max(axes = {axes_c}, keep_dims = {kd_true}, x = {abs_v})[name = string(\"{max_v}\")];"
        );
        // Clamp scale >= max(min_normal_fp16, sqrt(eps)) so `inv_m = 1 / m_safe`,
        // `u = x * inv_m`, and `(sqrt(eps) * inv_m)^2 <= 1.0` stay cleanly in fp16
        // normal range and never overflow even for large `eps` with tiny `x`.
        let floor_val = 6.1035156e-5_f32.max(eps.sqrt());
        let min_norm = self.emit_fp16_const(floor_val);
        let m_safe = self.next_var("rn_ms");
        let _ = writeln!(
            self.body,
            "        {rty} {m_safe} = maximum(x = {max_v}, y = {min_norm})[name = string(\"{m_safe}\")];"
        );
        let one_c = self.emit_fp16_const(1.0);
        let inv_m = self.next_var("rn_invm");
        let _ = writeln!(
            self.body,
            "        {rty} {inv_m} = real_div(x = {one_c}, y = {m_safe})[name = string(\"{inv_m}\")];"
        );
        let u_v = self.next_var("rn_u");
        let _ = writeln!(self.body, "        {ty} {u_v} = mul(x = {x_var}, y = {inv_m})[name = string(\"{u_v}\")];");
        let u2_v = self.next_var("rn_u2");
        let _ = writeln!(self.body, "        {ty} {u2_v} = mul(x = {u_v}, y = {u_v})[name = string(\"{u2_v}\")];");
        let mean_v = self.next_var("rn_mean");
        let _ = writeln!(
            self.body,
            "        {rty} {mean_v} = reduce_mean(axes = {axes_c}, keep_dims = {kd_true}, x = {u2_v})[name = string(\"{mean_v}\")];"
        );
        let sqrt_eps = self.emit_fp16_const(eps.sqrt());
        let eps_r = self.next_var("rn_er");
        let _ = writeln!(
            self.body,
            "        {rty} {eps_r} = mul(x = {sqrt_eps}, y = {inv_m})[name = string(\"{eps_r}\")];"
        );
        let eps_sq = self.next_var("rn_esq");
        let _ =
            writeln!(self.body, "        {rty} {eps_sq} = mul(x = {eps_r}, y = {eps_r})[name = string(\"{eps_sq}\")];");
        let den_v = self.next_var("rn_den");
        let _ =
            writeln!(self.body, "        {rty} {den_v} = add(x = {mean_v}, y = {eps_sq})[name = string(\"{den_v}\")];");
        let zero_c = self.emit_fp16_const(0.0);
        let inv_v = self.next_var("rn_inv");
        let _ = writeln!(
            self.body,
            "        {rty} {inv_v} = rsqrt(epsilon = {zero_c}, x = {den_v})[name = string(\"{inv_v}\")];"
        );
        let out_var = self.next_var("rn_out");
        let _ =
            writeln!(self.body, "        {ty} {out_var} = mul(x = {u_v}, y = {inv_v})[name = string(\"{out_var}\")];");
        let numel: u64 = x_shape.iter().map(|&d| d as u64).product::<u64>().max(1);
        self.est_flops += 6 * numel;
        (out_var, x_shape.to_vec(), false)
    }

    /// Returns true if `node` resolves purely to a compile-time constant or
    /// baked weight slot (no runtime input dependence).
    fn is_const_or_baked(&self, node: &Arc<UOp>) -> bool {
        let mut cur = node;
        loop {
            match cur.op() {
                Op::Cast(ops::Cast { src, .. })
                | Op::Reshape(ops::Reshape { src, .. })
                | Op::Expand(ops::Expand { src, .. })
                | Op::Permute(ops::Permute { src, .. })
                | Op::Shrink(ops::Shrink { src, .. })
                | Op::Flip(ops::Flip { src, .. })
                | Op::Contiguous(ops::Contiguous { src, .. }) => cur = src,
                Op::Const(_) | Op::VConst(_) => return true,
                Op::Param(ops::Param { arg, .. }) if arg.addrspace.is_some() => {
                    return self.weight_slots.contains(&arg.slot);
                }
                _ => return false,
            }
        }
    }

    /// Lower a supported `"svod.*"` named `Op::Function` directly to native
    /// CoreML MIL `ios18` op(s).
    fn emit_semantic_function(
        &mut self,
        node: &Arc<UOp>,
        name: &str,
        info: &svod_ir::CallInfo,
        args: &[Arc<UOp>],
    ) -> Result<(String, Vec<usize>, bool)> {
        let out_shape = static_shape(node)?;
        let out_numel: u64 = out_shape.iter().map(|&d| d as u64).product::<u64>().max(1);
        let out_ty = format_type(&out_shape);

        match name {
            "svod.silu" | "svod.sigmoid" | "svod.tanh" => {
                let (x_var, x_shape, _) = self.emit_node(&args[0])?;
                let (x_var, _, _) = self.emit_reshape(&x_var, &x_shape, &out_shape, false);
                let mil_op = match name {
                    "svod.silu" => "silu",
                    "svod.sigmoid" => "sigmoid",
                    "svod.tanh" => "tanh",
                    _ => unreachable!(),
                };
                let out_var = self.next_var(mil_op);
                let _ = writeln!(
                    self.body,
                    "        {out_ty} {out_var} = {mil_op}(x = {x_var})[name = string(\"{out_var}\")];"
                );
                self.est_flops += 2 * out_numel;
                Ok((out_var, out_shape, false))
            }
            "svod.gelu" => {
                let (x_var, x_shape, _) = self.emit_node(&args[0])?;
                let (x_var, _, _) = self.emit_reshape(&x_var, &x_shape, &out_shape, false);
                let approx = info.attr_bool("approximate").unwrap_or(false);
                let mode_c = self.emit_string_const(if approx { "TANH_APPROXIMATION" } else { "EXACT" });
                let out_var = self.next_var("gelu");
                let _ = writeln!(
                    self.body,
                    "        {out_ty} {out_var} = gelu(mode = {mode_c}, x = {x_var})[name = string(\"{out_var}\")];"
                );
                self.est_flops += 4 * out_numel;
                Ok((out_var, out_shape, false))
            }
            "svod.softmax" => {
                let (x_var, x_shape, _) = self.emit_node(&args[0])?;
                let (x_var, _, _) = self.emit_reshape(&x_var, &x_shape, &out_shape, false);
                let raw_axis = info
                    .attr_int("axis")
                    .ok_or_else(|| Error::GraphOffload { reason: "svod.softmax missing axis attribute".into() })?;
                let rank = out_shape.len() as i64;
                let axis = if raw_axis < 0 { raw_axis + rank } else { raw_axis } as i32;
                let ax_c = self.emit_i32_const(axis);
                let out_var = self.next_var("sm");
                let _ = writeln!(
                    self.body,
                    "        {out_ty} {out_var} = softmax(axis = {ax_c}, x = {x_var})[name = string(\"{out_var}\")];"
                );
                self.est_flops += 5 * out_numel;
                Ok((out_var, out_shape, false))
            }
            "svod.layernorm" => {
                let (x_var, x_shape, _) = self.emit_node(&args[0])?;
                let (x_var, _, _) = self.emit_reshape(&x_var, &x_shape, &out_shape, false);
                let raw_axis = info
                    .attr_int("axis")
                    .ok_or_else(|| Error::GraphOffload { reason: "svod.layernorm missing axis attribute".into() })?;
                let rank = out_shape.len() as i64;
                let norm_axis = if raw_axis < 0 { raw_axis + rank } else { raw_axis } as usize;
                let axes: Vec<i32> = (norm_axis..out_shape.len()).map(|a| a as i32).collect();
                let norm_shape = &out_shape[norm_axis..];
                let eps = info.attr_f64("eps").unwrap_or(1e-5) as f32;
                let has_weight = info.attr_bool("has_weight").unwrap_or(false);
                let has_bias = info.attr_bool("has_bias").unwrap_or(false);

                let axes_c = self.emit_i32_tensor_const(&axes);
                let eps_c = self.emit_fp16_const(eps);
                let gamma_var = if has_weight { Some(self.emit_norm_param(&args[1], norm_shape)?) } else { None };
                let beta_var = if has_bias {
                    let b_idx = if has_weight { 2 } else { 1 };
                    Some(self.emit_norm_param(&args[b_idx], norm_shape)?)
                } else {
                    None
                };

                let out_var = self.next_var("ln");
                match (gamma_var, beta_var) {
                    (Some(g), Some(b)) => {
                        let _ = writeln!(
                            self.body,
                            "        {out_ty} {out_var} = layer_norm(axes = {axes_c}, beta = {b}, epsilon = {eps_c}, gamma = {g}, x = {x_var})[name = string(\"{out_var}\")];"
                        );
                    }
                    (Some(g), None) => {
                        let _ = writeln!(
                            self.body,
                            "        {out_ty} {out_var} = layer_norm(axes = {axes_c}, epsilon = {eps_c}, gamma = {g}, x = {x_var})[name = string(\"{out_var}\")];"
                        );
                    }
                    (None, Some(b)) => {
                        let _ = writeln!(
                            self.body,
                            "        {out_ty} {out_var} = layer_norm(axes = {axes_c}, beta = {b}, epsilon = {eps_c}, x = {x_var})[name = string(\"{out_var}\")];"
                        );
                    }
                    (None, None) => {
                        let _ = writeln!(
                            self.body,
                            "        {out_ty} {out_var} = layer_norm(axes = {axes_c}, epsilon = {eps_c}, x = {x_var})[name = string(\"{out_var}\")];"
                        );
                    }
                }
                self.est_flops += 6 * out_numel;
                Ok((out_var, out_shape, false))
            }
            "svod.rmsnorm" => {
                let (x_var, x_shape, _) = self.emit_node(&args[0])?;
                let (x_var, _, _) = self.emit_reshape(&x_var, &x_shape, &out_shape, false);
                let raw_axis = info
                    .attr_int("axis")
                    .ok_or_else(|| Error::GraphOffload { reason: "svod.rmsnorm missing axis attribute".into() })?;
                let rank = out_shape.len() as i64;
                let norm_axis = if raw_axis < 0 { raw_axis + rank } else { raw_axis } as usize;
                let axes: Vec<i32> = (norm_axis..out_shape.len()).map(|a| a as i32).collect();
                let eps = info.attr_f64("eps").unwrap_or(1e-5) as f32;
                let has_weight = info.attr_bool("has_weight").unwrap_or(false);

                let (mut rn_var, _, _) = self.emit_fp16_safe_rms_norm(&x_var, &out_shape, &axes, eps);
                if has_weight {
                    let norm_shape = &out_shape[norm_axis..];
                    let w_var = self.emit_norm_param(&args[1], norm_shape)?;
                    let scaled = self.next_var("rn_w");
                    let _ = writeln!(
                        self.body,
                        "        {out_ty} {scaled} = mul(x = {rn_var}, y = {w_var})[name = string(\"{scaled}\")];"
                    );
                    self.est_flops += out_numel;
                    rn_var = scaled;
                }
                Ok((rn_var, out_shape, false))
            }
            "svod.conv" => {
                let x_shape = static_shape(&args[0])?;
                let w_shape = static_shape(&args[1])?;
                let strides: Vec<i32> = info
                    .attr_ints("strides")
                    .ok_or_else(|| Error::GraphOffload { reason: "svod.conv missing strides".into() })?
                    .iter()
                    .map(|&v| v as i32)
                    .collect();
                let dilations: Vec<i32> = info
                    .attr_ints("dilations")
                    .ok_or_else(|| Error::GraphOffload { reason: "svod.conv missing dilations".into() })?
                    .iter()
                    .map(|&v| v as i32)
                    .collect();
                let padding: Vec<i32> = info
                    .attr_ints("padding")
                    .ok_or_else(|| Error::GraphOffload { reason: "svod.conv missing padding".into() })?
                    .iter()
                    .map(|&v| v as i32)
                    .collect();
                let groups = info
                    .attr_int("groups")
                    .ok_or_else(|| Error::GraphOffload { reason: "svod.conv missing groups".into() })?
                    as i32;
                let has_bias = info.attr_bool("has_bias").unwrap_or(false);

                let (x_var, x_cur_shape, _) = self.emit_node(&args[0])?;
                let (mut x_var, _, _) = self.emit_reshape(&x_var, &x_cur_shape, &x_shape, false);

                // Apple ANE hardware limits 1D / horizontal kernel width to `kW <= 15`,
                // while vertical `kH` in 2D convs supports `K = 20..31+` natively (e.g.
                // FireRedVAD depthwise 1D FSMN `K=20`, Conformer `K=31`). Lift 1D convs
                // with `K > 15` to 2D `[N, C, L, 1]` with weight `[C_out, C_in/g, K, 1]`.
                let lift_1d_to_2d_h = strides.len() == 1 && w_shape[2] > 15;
                let (eff_x_shape, eff_w_shape, eff_out_shape, eff_strides, eff_dilations, eff_padding) =
                    if lift_1d_to_2d_h {
                        let ex = vec![x_shape[0], x_shape[1], x_shape[2], 1];
                        let ew = vec![w_shape[0], w_shape[1], w_shape[2], 1];
                        let eo = vec![out_shape[0], out_shape[1], out_shape[2], 1];
                        let (lifted_x, _, _) = self.emit_reshape(&x_var, &x_shape, &ex, false);
                        x_var = lifted_x;
                        (ex, ew, eo, vec![strides[0], 1], vec![dilations[0], 1], vec![padding[0], padding[1], 0, 0])
                    } else {
                        (x_shape.clone(), w_shape.clone(), out_shape.clone(), strides, dilations, padding)
                    };

                let w_var = self.try_emit_const_weight(&args[1], &eff_w_shape)?.ok_or_else(|| Error::GraphOffload {
                    reason: "svod.conv requires a compile-time constant weight on ANE".into(),
                })?;
                let const_bias = if has_bias { self.try_emit_const_weight(&args[2], &[eff_w_shape[0]])? } else { None };

                // Apple's `ANECompiler` (`H16C`) rejects asymmetric or large
                // (`pad >= kernel_size`) `conv(pad_type = "custom")` padding, and
                // silently mis-fuses MIL `pad` + `conv` when `pad > 15` (shifting
                // output indices on `H16C`). Materialize such padding via explicit
                // `fill(0.0)` + `concat` along each padded spatial axis followed
                // by `pad_type = "valid"` conv!
                let spatial_dims = eff_strides.len();
                let needs_explicit_pad = (0..spatial_dims).any(|i| {
                    let p_lo = eff_padding[2 * i];
                    let p_hi = eff_padding[2 * i + 1];
                    let k = eff_w_shape[2 + i] as i32;
                    p_lo != p_hi || p_lo >= k || p_hi >= k || p_lo > 15 || p_hi > 15
                });
                let conv_padding = if needs_explicit_pad {
                    let mut cur_shape = eff_x_shape.clone();
                    let zero_c = self.emit_fp16_const(0.0);
                    let interleave_f = self.emit_bool_const(false);
                    for i in 0..spatial_dims {
                        let p_lo = eff_padding[2 * i] as usize;
                        let p_hi = eff_padding[2 * i + 1] as usize;
                        if p_lo == 0 && p_hi == 0 {
                            continue;
                        }
                        let axis = 2 + i;
                        let mut parts: Vec<String> = Vec::with_capacity(3);
                        if p_lo > 0 {
                            let mut s = cur_shape.clone();
                            s[axis] = p_lo;
                            let (z, _, _) = self.emit_fill(&zero_c, &s, false);
                            parts.push(z);
                        }
                        parts.push(x_var);
                        if p_hi > 0 {
                            let mut s = cur_shape.clone();
                            s[axis] = p_hi;
                            let (z, _, _) = self.emit_fill(&zero_c, &s, false);
                            parts.push(z);
                        }
                        cur_shape[axis] += p_lo + p_hi;
                        let ax_c = self.emit_i32_const(axis as i32);
                        let cat_var = self.next_var("conv_pad");
                        let cat_ty = format_type(&cur_shape);
                        let joined = parts.join(", ");
                        let _ = writeln!(
                            self.body,
                            "        {cat_ty} {cat_var} = concat(axis = {ax_c}, interleave = {interleave_f}, values = ({joined}))[name = string(\"{cat_var}\")];"
                        );
                        x_var = cat_var;
                    }
                    vec![0i32; eff_padding.len()]
                } else {
                    eff_padding
                };

                let st_c = self.emit_i32_tensor_const(&eff_strides);
                let dl_c = self.emit_i32_tensor_const(&eff_dilations);
                let pd_c = self.emit_i32_tensor_const(&conv_padding);
                let pt_c =
                    self.emit_string_const(if conv_padding.iter().all(|&p| p == 0) { "valid" } else { "custom" });
                let gr_c = self.emit_i32_const(groups);

                let eff_out_ty = format_type(&eff_out_shape);
                let mut out_var = self.next_var("conv");
                if let Some(b_var) = const_bias {
                    let _ = writeln!(
                        self.body,
                        "        {eff_out_ty} {out_var} = conv(bias = {b_var}, dilations = {dl_c}, groups = {gr_c}, pad = {pd_c}, pad_type = {pt_c}, strides = {st_c}, weight = {w_var}, x = {x_var})[name = string(\"{out_var}\")];"
                    );
                } else {
                    let _ = writeln!(
                        self.body,
                        "        {eff_out_ty} {out_var} = conv(dilations = {dl_c}, groups = {gr_c}, pad = {pd_c}, pad_type = {pt_c}, strides = {st_c}, weight = {w_var}, x = {x_var})[name = string(\"{out_var}\")];"
                    );
                    if has_bias {
                        let (b_raw, b_s, _) = self.emit_node(peel_reshapes(&args[2]))?;
                        let mut b_bcast_shape = vec![1usize; eff_out_shape.len()];
                        b_bcast_shape[1] = eff_w_shape[0];
                        let (b_var, _, _) = self.emit_reshape(&b_raw, &b_s, &b_bcast_shape, false);
                        let added = self.next_var("conv_b");
                        let _ = writeln!(
                            self.body,
                            "        {eff_out_ty} {added} = add(x = {out_var}, y = {b_var})[name = string(\"{added}\")];"
                        );
                        out_var = added;
                    }
                }
                if lift_1d_to_2d_h {
                    let (unlift, _, _) = self.emit_reshape(&out_var, &eff_out_shape, &out_shape, false);
                    out_var = unlift;
                }
                let k_prod: u64 = w_shape.iter().skip(1).map(|&d| d as u64).product();
                self.est_flops += 2u64.saturating_mul(out_numel).saturating_mul(k_prod);
                Ok((out_var, out_shape, false))
            }
            "svod.linear" => {
                let x_shape = static_shape(&args[0])?;
                let w_shape = static_shape(&args[1])?;
                let d_out = w_shape[0];
                let d_in = w_shape[1];
                let has_bias = info.attr_bool("has_bias").unwrap_or(false);

                // Always flatten activations to 2D `[rows, d_in]` before native MIL `linear`.
                // Apple's `ios18` `ANECompiler` rejects downstream 4D `matmul` graphs when fed
                // from a rank-3 `linear -> reshape -> transpose`, whereas 2D `linear` maps
                // directly onto ANE's matrix unit and composes cleanly with 4D attention.
                let (x_raw, x_raw_shape, _) = self.emit_node(peel_reshapes(&args[0]))?;
                let rows: usize = if x_shape.len() <= 1 { 1 } else { x_shape[..x_shape.len() - 1].iter().product() };
                let lin_x_shape = vec![rows, d_in];
                let lin_out_shape = vec![rows, d_out];
                let (x_in, _, _) = self.emit_reshape(&x_raw, &x_raw_shape, &lin_x_shape, false);
                let const_w = self.try_emit_const_weight(&args[1], &[d_out, d_in])?;
                let const_b = if has_bias { self.try_emit_const_weight(&args[2], &[d_out])? } else { None };

                // CoreML MIL `linear` requires compile-time `const` `weight` (and
                // `bias` when present). Emit native `linear` whenever weight/bias
                // fold to baked constants, and fall back to `matmul(transpose_y=true)`
                // (+ `add` bias) for runtime-computed weights/biases.
                let lin_ty = format_type(&lin_out_shape);
                let lin_var = if let Some(ref w_var) = const_w
                    && (!has_bias || const_b.is_some())
                {
                    let out_v = self.next_var("lin");
                    if let Some(ref b_var) = const_b {
                        let _ = writeln!(
                            self.body,
                            "        {lin_ty} {out_v} = linear(bias = {b_var}, weight = {w_var}, x = {x_in})[name = string(\"{out_v}\")];"
                        );
                    } else {
                        let _ = writeln!(
                            self.body,
                            "        {lin_ty} {out_v} = linear(weight = {w_var}, x = {x_in})[name = string(\"{out_v}\")];"
                        );
                    }
                    out_v
                } else {
                    let w_var = match const_w {
                        Some(w) => w,
                        None => {
                            let (v, s, _) = self.emit_node(peel_reshapes(&args[1]))?;
                            self.emit_reshape(&v, &s, &[d_out, d_in], false).0
                        }
                    };
                    let bf = self.emit_bool_const(false);
                    let bt = self.emit_bool_const(true);
                    let mut out_v = self.next_var("mm");
                    let _ = writeln!(
                        self.body,
                        "        {lin_ty} {out_v} = matmul(transpose_x = {bf}, transpose_y = {bt}, x = {x_in}, y = {w_var})[name = string(\"{out_v}\")];"
                    );
                    if has_bias {
                        let b_var = match const_b {
                            Some(b) => b,
                            None => {
                                let (v, s, _) = self.emit_node(peel_reshapes(&args[2]))?;
                                self.emit_reshape(&v, &s, &[1, d_out], false).0
                            }
                        };
                        let added = self.next_var("lin_b");
                        let _ = writeln!(
                            self.body,
                            "        {lin_ty} {added} = add(x = {out_v}, y = {b_var})[name = string(\"{added}\")];"
                        );
                        out_v = added;
                    }
                    out_v
                };
                self.est_flops += 2u64.saturating_mul(out_numel).saturating_mul(d_in as u64);
                Ok(self.emit_reshape(&lin_var, &lin_out_shape, &out_shape, false))
            }
            "svod.sdpa" => {
                let q_shape = static_shape(&args[0])?;
                let k_shape = static_shape(&args[1])?;
                let v_shape = static_shape(&args[2])?;
                let is_causal = info.attr_bool("is_causal").unwrap_or(false);
                let has_attn_mask = info.attr_bool("has_attn_mask").unwrap_or(false);
                let custom_scale = info.attr_f64("scale");

                let to_4d =
                    |s: &[usize]| -> Vec<usize> { if s.len() == 3 { vec![1, s[0], s[1], s[2]] } else { s.to_vec() } };
                let q4 = to_4d(&q_shape);
                let k4 = to_4d(&k_shape);
                let v4 = to_4d(&v_shape);
                let batch_b = q4[0];
                let heads_h = q4[1];
                let q_len = q4[2];
                let d = q4[3];
                let k_len = k4[2];
                let dv = v4[3];

                let mask_is_const_blob = has_attn_mask && self.is_const_or_baked(&args[3]);
                let needs_kv_broadcast = k4[0] != batch_b || v4[0] != batch_b || k4[1] != heads_h || v4[1] != heads_h;
                // Apple's `ios18` `ANECompiler` (`H16C`) silently drops a compile-time
                // constant `BLOBFILE` `attn_mask` passed to `scaled_dot_product_attention`
                // (compiling with status 0 and producing unmasked attention!).
                // - When `is_causal` is false, `attn_mask` is absent or a runtime tensor,
                //   and K/V match Q's `[B, H]` directly, emit native MIL 3D
                //   `scaled_dot_product_attention` (`[B*H, Q, D]`).
                // - Otherwise (causal, const mask, GQA head repeat, or batch broadcast),
                //   emit 4D `matmul(Q, K^T) * scale + mask -> softmax -> matmul(probs, V)`.
                let use_decomposed = is_causal || mask_is_const_blob || needs_kv_broadcast;

                let batch = (batch_b * heads_h) as u64;
                self.est_flops += 2u64
                    .saturating_mul(batch)
                    .saturating_mul(q_len as u64)
                    .saturating_mul(k_len as u64)
                    .saturating_mul((d + dv) as u64);

                if use_decomposed {
                    let (q_raw, q_rs, _) = self.emit_node(&args[0])?;
                    let (q_var, _, _) = self.emit_reshape(&q_raw, &q_rs, &q4, false);
                    let (k_raw, k_rs, _) = self.emit_node(&args[1])?;
                    let (mut k_var, mut k_cur, _) = self.emit_reshape(&k_raw, &k_rs, &k4, false);
                    let (v_raw, v_rs, _) = self.emit_node(&args[2])?;
                    let (mut v_var, mut v_cur, _) = self.emit_reshape(&v_raw, &v_rs, &v4, false);

                    // Support batch broadcast (`k_cur[0] == 1 < batch_b`).
                    if k_cur[0] != batch_b {
                        let kb = vec![batch_b, k_cur[1], k_len, d];
                        (k_var, k_cur, _) = self.emit_expand(&k_var, &k_cur, &kb, false)?;
                    }
                    if v_cur[0] != batch_b {
                        let vb = vec![batch_b, v_cur[1], k_len, dv];
                        (v_var, v_cur, _) = self.emit_expand(&v_var, &v_cur, &vb, false)?;
                    }

                    // Support GQA (`k_cur[1] < heads_h`) via head repeat when needed.
                    if k_cur[1] != heads_h && k_cur[1] > 0 && heads_h.is_multiple_of(k_cur[1]) {
                        let rep = heads_h / k_cur[1];
                        let k_split = vec![batch_b, k_cur[1], 1, k_len, d];
                        let k_exp = vec![batch_b, k_cur[1], rep, k_len, d];
                        let k_rep = vec![batch_b, heads_h, k_len, d];
                        let (ks, _, _) = self.emit_reshape(&k_var, &k_cur, &k_split, false);
                        let (ke, _, _) = self.emit_expand(&ks, &k_split, &k_exp, false)?;
                        let (kr, _, _) = self.emit_reshape(&ke, &k_exp, &k_rep, false);
                        k_var = kr;

                        let v_split = vec![batch_b, v_cur[1], 1, k_len, dv];
                        let v_exp = vec![batch_b, v_cur[1], rep, k_len, dv];
                        let v_rep = vec![batch_b, heads_h, k_len, dv];
                        let (vs, _, _) = self.emit_reshape(&v_var, &v_cur, &v_split, false);
                        let (ve, _, _) = self.emit_expand(&vs, &v_split, &v_exp, false)?;
                        let (vr, _, _) = self.emit_reshape(&ve, &v_exp, &v_rep, false);
                        v_var = vr;
                    }

                    // Flatten 4D `[B, H, ...]` -> 3D `[B*H, ...]` for both
                    // matmuls so Apple's `ANECompiler` never hits its 4D
                    // `B > 1, H > 1` batched matmul restriction.
                    let merged_bh = batch_b * heads_h;
                    let q3_shape = vec![merged_bh, q_len, d];
                    let k3_shape = vec![merged_bh, k_len, d];
                    let v3_shape = vec![merged_bh, k_len, dv];
                    let scores3_shape = vec![merged_bh, q_len, k_len];
                    let out3_shape = vec![merged_bh, q_len, dv];
                    let (q3_var, _, _) = self.emit_reshape(&q_var, &q4, &q3_shape, false);
                    let (k3_var, _, _) = self.emit_reshape(&k_var, &[batch_b, heads_h, k_len, d], &k3_shape, false);
                    let (v3_var, _, _) = self.emit_reshape(&v_var, &[batch_b, heads_h, k_len, dv], &v3_shape, false);

                    let bf = self.emit_bool_const(false);
                    let bt = self.emit_bool_const(true);
                    let scores3_ty = format_type(&scores3_shape);
                    let qk3_var = self.next_var("sdpa_qk");
                    let _ = writeln!(
                        self.body,
                        "        {scores3_ty} {qk3_var} = matmul(transpose_x = {bf}, transpose_y = {bt}, x = {q3_var}, y = {k3_var})[name = string(\"{qk3_var}\")];"
                    );

                    let scores_shape = vec![batch_b, heads_h, q_len, k_len];
                    let scores_ty = format_type(&scores_shape);
                    let (qk_var, _, _) = self.emit_reshape(&qk3_var, &scores3_shape, &scores_shape, false);

                    let scale_val = custom_scale.unwrap_or_else(|| 1.0 / (d as f64).sqrt()) as f32;
                    let sc_c = self.emit_fp16_const(scale_val);
                    let mut scores_var = self.next_var("sdpa_sc");
                    let _ = writeln!(
                        self.body,
                        "        {scores_ty} {scores_var} = mul(x = {qk_var}, y = {sc_c})[name = string(\"{scores_var}\")];"
                    );

                    if is_causal {
                        let zero_bits = f32_to_f16_bits(0.0).to_le_bytes();
                        let neg_bits = f32_to_f16_bits(-65504.0).to_le_bytes();
                        let mut bytes = Vec::with_capacity(q_len * k_len * 2);
                        for qi in 0..q_len {
                            for ki in 0..k_len {
                                let b = if ki <= qi { zero_bits } else { neg_bits };
                                bytes.extend_from_slice(&b);
                            }
                        }
                        let offset = self.weights.push_fp16(&bytes);
                        let cm_shape = vec![1, 1, q_len, k_len];
                        let cm_var = self.next_var("causal");
                        let cm_ty = format_type(&cm_shape);
                        let _ = writeln!(
                            self.body,
                            "        {cm_ty} {cm_var} = const()[name = string(\"{cm_var}\"), val = {cm_ty}(BLOBFILE(path = string(\"@model_path/weights/weight.bin\"), offset = uint64({offset})))];"
                        );
                        let masked = self.next_var("sdpa_cm");
                        let _ = writeln!(
                            self.body,
                            "        {scores_ty} {masked} = add(x = {scores_var}, y = {cm_var})[name = string(\"{masked}\")];"
                        );
                        scores_var = masked;
                    }

                    if has_attn_mask {
                        let (m_var, m_shape, m_bool) = self.emit_node(&args[3])?;
                        let mut m4_shape = m_shape.clone();
                        while m4_shape.len() < 4 {
                            m4_shape.insert(0, 1);
                        }
                        let (m4_var, _, _) = self.emit_reshape(&m_var, &m_shape, &m4_shape, m_bool);
                        let masked = self.next_var("sdpa_um");
                        if m_bool {
                            let neg_inf = self.emit_fp16_const(-65504.0);
                            // Svod bool attn_mask polarity: `true` = masked OUT -> -65504.0.
                            let _ = writeln!(
                                self.body,
                                "        {scores_ty} {masked} = select(cond = {m4_var}, a = {neg_inf}, b = {scores_var})[name = string(\"{masked}\")];"
                            );
                        } else {
                            let _ = writeln!(
                                self.body,
                                "        {scores_ty} {masked} = add(x = {scores_var}, y = {m4_var})[name = string(\"{masked}\")];"
                            );
                        }
                        scores_var = masked;
                    }

                    let ax3 = self.emit_i32_const(3);
                    let probs_var = self.next_var("sdpa_sm");
                    let _ = writeln!(
                        self.body,
                        "        {scores_ty} {probs_var} = softmax(axis = {ax3}, x = {scores_var})[name = string(\"{probs_var}\")];"
                    );

                    let (probs3_var, _, _) = self.emit_reshape(&probs_var, &scores_shape, &scores3_shape, false);
                    let out3_ty = format_type(&out3_shape);
                    let out_var = self.next_var("sdpa_out");
                    let _ = writeln!(
                        self.body,
                        "        {out3_ty} {out_var} = matmul(transpose_x = {bf}, transpose_y = {bf}, x = {probs3_var}, y = {v3_var})[name = string(\"{out_var}\")];"
                    );
                    Ok(self.emit_reshape(&out_var, &out3_shape, &out_shape, false))
                } else {
                    // Apple's `ANECompiler` handles 3D `scaled_dot_product_attention`
                    // (`[B*H, Q, D]`) reliably across standalone SDPA and full
                    // multi-head transformer blocks when `attn_mask` is absent or runtime.
                    let merged_bh = batch_b * heads_h;
                    let sdpa_q3 = vec![merged_bh, q_len, d];
                    let sdpa_k3 = vec![k4[0] * k4[1], k_len, d];
                    let sdpa_v3 = vec![v4[0] * v4[1], k_len, dv];
                    let sdpa_out3 = vec![merged_bh, q_len, dv];

                    let (q_raw, q_rs, _) = self.emit_node(&args[0])?;
                    let (mut q_var, _, _) = self.emit_reshape(&q_raw, &q_rs, &sdpa_q3, false);
                    let (k_raw, k_rs, _) = self.emit_node(&args[1])?;
                    let (k_var, _, _) = self.emit_reshape(&k_raw, &k_rs, &sdpa_k3, false);
                    let (v_raw, v_rs, _) = self.emit_node(&args[2])?;
                    let (v_var, _, _) = self.emit_reshape(&v_raw, &v_rs, &sdpa_v3, false);

                    // MIL `scaled_dot_product_attention` scales by `1 / sqrt(D)`.
                    // Adjust `q` when a custom `scale` was requested.
                    if let Some(s) = custom_scale {
                        let default_scale = 1.0 / (d as f64).sqrt();
                        if (s - default_scale).abs() > 1e-6 {
                            let factor = (s * (d as f64).sqrt()) as f32;
                            let fc = self.emit_fp16_const(factor);
                            let q_sc = self.next_var("sdpa_q");
                            let q_ty = format_type(&sdpa_q3);
                            let _ = writeln!(
                                self.body,
                                "        {q_ty} {q_sc} = mul(x = {q_var}, y = {fc})[name = string(\"{q_sc}\")];"
                            );
                            q_var = q_sc;
                        }
                    }

                    // Build optional runtime additive fp16 attention mask (0.0 = keep, -65504.0 = mask out)
                    // shaped as 3D `[1 | B*H, Q_or_1, K_or_1]`.
                    let final_mask: Option<String> = if has_attn_mask {
                        let (m_var, m_shape, m_bool) = self.emit_node(&args[3])?;
                        let (add_m, add_shape) = if m_bool {
                            let neg_inf = self.emit_fp16_const(-65504.0);
                            let zero = self.emit_fp16_const(0.0);
                            let sel = self.next_var("sdpa_m");
                            let m_ty = format_type(&m_shape);
                            // Svod bool attn_mask polarity: `true` = masked OUT -> -65504.0.
                            let _ = writeln!(
                                self.body,
                                "        {m_ty} {sel} = select(cond = {m_var}, a = {neg_inf}, b = {zero})[name = string(\"{sel}\")];"
                            );
                            (sel, m_shape)
                        } else {
                            (m_var, m_shape)
                        };
                        let mut m4_shape = add_shape.clone();
                        while m4_shape.len() < 4 {
                            m4_shape.insert(0, 1);
                        }
                        let m_merged_var = if m4_shape[0] == 1 && m4_shape[1] == 1 {
                            let target = vec![1, m4_shape[2], m4_shape[3]];
                            let (mv, _, _) = self.emit_reshape(&add_m, &add_shape, &target, false);
                            mv
                        } else if m4_shape[0] == batch_b && m4_shape[1] == heads_h {
                            let target = vec![merged_bh, m4_shape[2], m4_shape[3]];
                            let (mv, _, _) = self.emit_reshape(&add_m, &add_shape, &target, false);
                            mv
                        } else {
                            let (m4_var, _, _) = self.emit_reshape(&add_m, &add_shape, &m4_shape, false);
                            let exp_shape = vec![batch_b, heads_h, m4_shape[2], m4_shape[3]];
                            let (ev, _, _) = self.emit_expand(&m4_var, &m4_shape, &exp_shape, false)?;
                            let target = vec![merged_bh, m4_shape[2], m4_shape[3]];
                            let (mv, _, _) = self.emit_reshape(&ev, &exp_shape, &target, false);
                            mv
                        };
                        Some(m_merged_var)
                    } else {
                        None
                    };

                    let sdpa_var = self.next_var("sdpa");
                    let sdpa_ty = format_type(&sdpa_out3);
                    if let Some(mask_var) = final_mask {
                        let _ = writeln!(
                            self.body,
                            "        {sdpa_ty} {sdpa_var} = scaled_dot_product_attention(attn_mask = {mask_var}, key = {k_var}, query = {q_var}, value = {v_var})[name = string(\"{sdpa_var}\")];"
                        );
                    } else {
                        let _ = writeln!(
                            self.body,
                            "        {sdpa_ty} {sdpa_var} = scaled_dot_product_attention(key = {k_var}, query = {q_var}, value = {v_var})[name = string(\"{sdpa_var}\")];"
                        );
                    }
                    Ok(self.emit_reshape(&sdpa_var, &sdpa_out3, &out_shape, false))
                }
            }
            other => Err(Error::GraphOffload { reason: format!("unsupported ANE semantic function {other}") }),
        }
    }

    fn emit_node(&mut self, node: &Arc<UOp>) -> Result<(String, Vec<usize>, bool)> {
        if let Some(existing) = self.emitted.get(&node.id) {
            return Ok(existing.clone());
        }

        // 0. Direct native MIL `ios18` lowering for named `"svod.*"` Op::Functions.
        if let Some((name, info, args)) = crate::planner::as_supported_semantic_function(node) {
            let out = self.emit_semantic_function(node, name, info, args)?;
            self.emitted.insert(node.id, out.clone());
            return Ok(out);
        }

        // 1. Check for unrolled depthwise / stem Conv tap sum -> native MIL `conv`!
        if let Some(tc) = match_unrolled_tap_conv(node, &self.weight_slots) {
            let (x_var, x_shape, _) = self.emit_node(&tc.x)?;
            let (x_var, _, _) = self.emit_reshape(&x_var, &x_shape, &[tc.b, tc.h_in, tc.w_in, tc.c_in], false);
            // NHWC [B, H, W, C] -> NCHW [B, C, H, W]
            let p_in = self.emit_i32_tensor_const(&[0, 3, 1, 2]);
            let x_nchw = self.next_var("cn_in");
            let x_nchw_ty = format_type(&[tc.b, tc.c_in, tc.h_in, tc.w_in]);
            let _ = writeln!(
                self.body,
                "        {x_nchw_ty} {x_nchw} = transpose(perm = {p_in}, x = {x_var})[name = string(\"{x_nchw}\")];"
            );

            let w_var = self.emit_baked_weight_at_shape(tc.weight_slot, &[tc.c_out, 1, tc.kh, tc.kw])?;
            let st = self.emit_i32_tensor_const(&[1, 1]);
            let dl = self.emit_i32_tensor_const(&[1, 1]);
            let pd = self.emit_i32_tensor_const(&[0, 0, 0, 0]);
            let pt = self.emit_string_const("valid");
            let gr = self.emit_i32_const(tc.groups as i32);
            let y_nchw = self.next_var("conv");
            let y_nchw_ty = format_type(&[tc.b, tc.c_out, tc.h_out, tc.w_out]);
            let _ = writeln!(
                self.body,
                "        {y_nchw_ty} {y_nchw} = conv(dilations = {dl}, groups = {gr}, pad = {pd}, pad_type = {pt}, strides = {st}, weight = {w_var}, x = {x_nchw})[name = string(\"{y_nchw}\")];"
            );

            // NCHW [B, C_out, H_out, W_out] -> NHWC [B, H_out, W_out, C_out]
            let p_out = self.emit_i32_tensor_const(&[0, 2, 3, 1]);
            let out_shape = vec![tc.b, tc.h_out, tc.w_out, tc.c_out];
            let mut y_var = self.next_var("cn_out");
            let y_ty = format_type(&out_shape);
            let _ = writeln!(
                self.body,
                "        {y_ty} {y_var} = transpose(perm = {p_out}, x = {y_nchw})[name = string(\"{y_var}\")];"
            );

            if let Some(bias_node) = &tc.bias {
                let eff_bias = match try_peel_expand(bias_node) {
                    Some((cand, cand_s)) if broadcast_shapes(&out_shape, &cand_s) == out_shape => cand,
                    _ => bias_node,
                };
                let (b_var, _, _) = self.emit_node(eff_bias)?;
                let added = self.next_var("cn_bias");
                let _ = writeln!(
                    self.body,
                    "        {y_ty} {added} = add(x = {y_var}, y = {b_var})[name = string(\"{added}\")];"
                );
                y_var = added;
            }

            self.est_flops += 2 * (tc.b * tc.h_out * tc.w_out * tc.c_out * tc.kh * tc.kw) as u64;
            let out = (y_var, out_shape, false);
            self.emitted.insert(node.id, out.clone());
            return Ok(out);
        }

        // 2. Check for native MIL `softmax` and scale-invariant fp16 `rms_norm`.
        if let Some((x_src, axis)) = match_softmax(node) {
            let (x_var, x_shape, _) = self.emit_node(&x_src)?;
            let (x_var, x_shape, _) = if x_shape.is_empty() {
                let target = static_shape(&x_src)?;
                self.emit_fill(&x_var, &target, false)
            } else {
                (x_var, x_shape, false)
            };
            let ax = self.emit_i32_const(axis);
            let out_var = self.next_var("sm");
            let ty = format_type(&x_shape);
            let _ = writeln!(
                self.body,
                "        {ty} {out_var} = softmax(axis = {ax}, x = {x_var})[name = string(\"{out_var}\")];"
            );
            let numel: u64 = x_shape.iter().map(|&d| d as u64).product::<u64>().max(1);
            self.est_flops += 5 * numel;
            let out = (out_var, x_shape, false);
            self.emitted.insert(node.id, out.clone());
            return Ok(out);
        }
        if let Some((x_src, axis, eps)) = match_rms_norm(node) {
            let (x_var, x_shape, _) = self.emit_node(&x_src)?;
            let (x_var, x_shape, _) = if x_shape.is_empty() {
                let target = static_shape(&x_src)?;
                self.emit_fill(&x_var, &target, false)
            } else {
                (x_var, x_shape, false)
            };
            if usize::try_from(axis).ok().is_none_or(|a| a >= x_shape.len()) {
                return Err(Error::GraphOffload {
                    reason: format!("MIL rms_norm axis {axis} out of range for shape {x_shape:?}"),
                });
            }
            let out = self.emit_fp16_safe_rms_norm(&x_var, &x_shape, &[axis], eps);
            self.emitted.insert(node.id, out.clone());
            return Ok(out);
        }

        // 3. Check if this `Reduce` / `ReduceAxis` is a `matmul` pattern!
        if let Some(mm) = match_matmul_reduce(node) {
            // Canonicalize matmul ranks before emitting:
            // - Shared 2D weight (`b_batch_prod == 1`, as in `Linear`/`FFN`):
            //   flatten to 2D `[batch*M, K] @ [K, N]` (`[N, K]^T`).
            // - Matching multi-dim batch (`a_batch == b_batch`, `len >= 2`, as
            //   in 4D `[B, H, M, K]` SDPA / batched matmul): merge batch dims to
            //   3D `[B*H, M, K] @ [B*H, K, N]`, since Apple's `ANECompiler`
            //   rejects 4D `B > 1, H > 1` batched matmuls with reshaped inputs.
            let a_batch = &mm.a_shape[..mm.a_shape.len().saturating_sub(2)];
            let b_batch = &mm.b_shape[..mm.b_shape.len().saturating_sub(2)];
            let b_batch_prod: usize = b_batch.iter().product();
            let k = *mm.a_shape.last().unwrap_or(&1);
            let m = mm.a_shape[mm.a_shape.len().saturating_sub(2)];
            let b_r = mm.b_shape[mm.b_shape.len().saturating_sub(2)];
            let b_c = *mm.b_shape.last().unwrap_or(&1);
            let n = if mm.transpose_y { b_r } else { b_c };

            let (target_a_shape, target_b_shape, mm_out_shape) = if mm.a_shape.len() > 2 && b_batch_prod == 1 {
                let a_rows: usize = mm.a_shape[..mm.a_shape.len() - 1].iter().product();
                (vec![a_rows, k], vec![b_r, b_c], vec![a_rows, n])
            } else if a_batch.len() >= 2 && a_batch == b_batch {
                let batch_prod: usize = a_batch.iter().product();
                (vec![batch_prod, m, k], vec![batch_prod, b_r, b_c], vec![batch_prod, m, n])
            } else {
                (mm.a_shape.clone(), mm.b_shape.clone(), mm.out_mat_shape.clone())
            };

            let (a_raw_var, a_raw_shape, _) = self.emit_node(peel_reshapes(&mm.a))?;
            let (mm_a_var, _, _) = self.emit_reshape(&a_raw_var, &a_raw_shape, &target_a_shape, false);

            // Note: Apple's `ios18` `ANECompiler` mis-packs weights when a 2D
            // `BLOBFILE` constant is passed directly to `matmul(..., transpose_y = true)`.
            // Always emit via `emit_node(peel_reshapes(&mm.b))` (`1D BLOBFILE -> single reshape([N, K])`),
            // which `ANECompiler` constant-folds accurately with identical latency.
            let (b_raw_var, b_raw_shape, _) = self.emit_node(peel_reshapes(&mm.b))?;
            let (mm_b_var, _, _) = self.emit_reshape(&b_raw_var, &b_raw_shape, &target_b_shape, false);

            let tx = self.emit_bool_const(false);
            let ty = self.emit_bool_const(mm.transpose_y);
            let mm_var = self.next_var("mm");
            let mm_ty = format_type(&mm_out_shape);
            let _ = writeln!(
                self.body,
                "        {mm_ty} {mm_var} = matmul(transpose_x = {tx}, transpose_y = {ty}, x = {mm_a_var}, y = {mm_b_var})[name = string(\"{mm_var}\")];"
            );

            // Account 2 * batch * M * N * K FLOPs.
            let k = *target_a_shape.last().unwrap_or(&1) as u64;
            let mn_batch: u64 = mm.out_mat_shape.iter().map(|&d| d as u64).product();
            self.est_flops += 2 * mn_batch * k;

            let red_shape = static_shape(node)?;
            let out = self.emit_reshape(&mm_var, &mm_out_shape, &red_shape, false);
            self.emitted.insert(node.id, out.clone());
            return Ok(out);
        }

        let out = match node.op() {
            Op::Param(ops::Param { arg, .. }) if arg.addrspace.is_some() => {
                let slot = arg.slot;
                let shape = static_shape(node)?;
                let is_bool = node.dtype() == DType::Bool;
                let buf = self.buffers.get(slot).ok_or_else(|| Error::GraphOffload {
                    reason: format!("MIL param slot {slot} out of bounds for {} buffers", self.buffers.len()),
                })?;

                if self.weight_slots.contains(&slot) {
                    let w_var = self.emit_baked_weight_at_shape(slot, &shape)?;
                    (w_var, shape, false)
                } else if let Some(existing) = self.seen_inputs.get(&slot) {
                    existing.clone()
                } else {
                    let port_name = format!("in_{slot}");
                    self.inputs.push(MilPortSpec {
                        slot,
                        name: port_name.clone(),
                        shape: shape.clone(),
                        buffer_dtype: buf.dtype(),
                    });
                    // Bool inputs arrive on fp16 IOSurface ports (0.0 / 1.0) and
                    // convert to `tensor<bool>` inside MIL via `greater(x, 0.5)`.
                    let binding = if is_bool {
                        let half = self.emit_fp16_const(0.5);
                        let b_var = self.next_var(&format!("bin_{slot}"));
                        let b_ty = format_bool_type(&shape);
                        let _ = writeln!(
                            self.body,
                            "        {b_ty} {b_var} = greater(x = {port_name}, y = {half})[name = string(\"{b_var}\")];"
                        );
                        (b_var, shape, true)
                    } else {
                        (port_name, shape, false)
                    };
                    self.seen_inputs.insert(slot, binding.clone());
                    binding
                }
            }
            Op::Const(cv) => match cv.0 {
                ConstValue::Bool(v) => (self.emit_bool_const(v), Vec::new(), true),
                ConstValue::Float(v) => {
                    if v.is_nan() {
                        return Err(Error::GraphOffload {
                            reason: "ANE MIL does not support NaN scalar constants".into(),
                        });
                    }
                    (self.emit_fp16_const(v as f32), Vec::new(), false)
                }
                ConstValue::Int(v) => (self.emit_fp16_const(v as f32), Vec::new(), false),
                ConstValue::UInt(v) => (self.emit_fp16_const(v as f32), Vec::new(), false),
                ConstValue::Invalid => {
                    return Err(Error::GraphOffload { reason: "ANE MIL does not support ConstValue::Invalid".into() });
                }
            },
            Op::Contiguous(ops::Contiguous { src, .. }) => self.emit_node(src)?,
            Op::Cast(ops::Cast { src, .. }) => {
                let (s_var, s_shape, s_bool) = self.emit_node(src)?;
                let dst_bool = node.dtype() == DType::Bool;
                self.emit_cast(&s_var, &s_shape, s_bool, dst_bool)
            }
            Op::Reshape(ops::Reshape { src, .. }) => {
                if let Some(ss) = match_strided_slice(node) {
                    let (mut s_var, s_shape, s_bool) = self.emit_node(&ss.src)?;
                    if s_shape.is_empty() {
                        let full_src = static_shape(&ss.src)?;
                        (s_var, _, _) = self.emit_fill(&s_var, &full_src, s_bool);
                    }
                    let beg_const = self.emit_i32_tensor_const(&ss.begin);
                    let end_const = self.emit_i32_tensor_const(&ss.end);
                    let str_const = self.emit_i32_tensor_const(&ss.stride);
                    let out_var = self.next_var("ssl");
                    let ty = format_elem_type(&ss.dst_shape, s_bool);
                    let _ = writeln!(
                        self.body,
                        "        {ty} {out_var} = slice_by_index(begin = {beg_const}, end = {end_const}, stride = {str_const}, x = {s_var})[name = string(\"{out_var}\")];"
                    );
                    (out_var, ss.dst_shape, s_bool)
                } else {
                    let (s_var, s_shape, s_bool) = self.emit_node(peel_reshapes(src))?;
                    let dst_shape = static_shape(node)?;
                    if s_shape.is_empty() {
                        // Scalar constant reshaped to `[1, ...]` stays scalar until needed.
                        (s_var, Vec::new(), s_bool)
                    } else {
                        self.emit_reshape(&s_var, &s_shape, &dst_shape, s_bool)
                    }
                }
            }
            Op::Expand(ops::Expand { src, .. }) => {
                let (s_var, s_shape, s_bool) = self.emit_node(src)?;
                let dst_shape = static_shape(node)?;
                if s_shape.is_empty() {
                    (s_var, Vec::new(), s_bool)
                } else {
                    self.emit_expand(&s_var, &s_shape, &dst_shape, s_bool)?
                }
            }
            Op::Flip(ops::Flip { src, axes }) => {
                let (mut s_var, s_shape, s_bool) = self.emit_node(src)?;
                let dst_shape = static_shape(node)?;
                if s_shape.is_empty() {
                    let src_shape = static_shape(src)?;
                    (s_var, _, _) = self.emit_fill(&s_var, &src_shape, s_bool);
                }
                let flip_axes: Vec<i32> = axes.iter().enumerate().filter_map(|(i, &f)| f.then_some(i as i32)).collect();
                if flip_axes.is_empty() {
                    (s_var, dst_shape, s_bool)
                } else {
                    let axes_const = self.emit_i32_tensor_const(&flip_axes);
                    let out_var = self.next_var("rev");
                    let ty = format_elem_type(&dst_shape, s_bool);
                    let _ = writeln!(
                        self.body,
                        "        {ty} {out_var} = reverse(axes = {axes_const}, x = {s_var})[name = string(\"{out_var}\")];"
                    );
                    (out_var, dst_shape, s_bool)
                }
            }
            Op::Permute(ops::Permute { src, axes }) => {
                let (mut s_var, s_shape, s_bool) = self.emit_node(src)?;
                let dst_shape = static_shape(node)?;
                if s_shape.is_empty() {
                    let src_shape = static_shape(src)?;
                    (s_var, _, _) = self.emit_fill(&s_var, &src_shape, s_bool);
                }
                let perm: Vec<i32> = axes.iter().map(|&a| a as i32).collect();
                let perm_const = self.emit_i32_tensor_const(&perm);
                let out_var = self.next_var("p");
                let ty = format_elem_type(&dst_shape, s_bool);
                let _ = writeln!(
                    self.body,
                    "        {ty} {out_var} = transpose(perm = {perm_const}, x = {s_var})[name = string(\"{out_var}\")];"
                );
                (out_var, dst_shape, s_bool)
            }
            Op::Shrink(ops::Shrink { src, offsets, sizes }) => {
                let begin = extract_i32_shape_vec(offsets)?;
                let lens = extract_i32_shape_vec(sizes)?;
                let dst_shape = static_shape(node)?;

                // Compile-time static slice of a baked weight (e.g. RoPE cos/sin tables).
                let baked_src_slot = {
                    let inner = match peel_cast(src).op() {
                        Op::Reshape(ops::Reshape { src: inner, .. }) => peel_cast(inner),
                        _ => peel_cast(src),
                    };
                    match inner.op() {
                        Op::Param(ops::Param { arg, .. })
                            if arg.addrspace.is_some()
                                && self.weight_slots.contains(&arg.slot)
                                && node.dtype() != DType::Bool =>
                        {
                            Some(arg.slot)
                        }
                        _ => None,
                    }
                };
                if let Some(slot) = baked_src_slot
                    && let Ok(src_shape) = static_shape(src)
                    && begin.len() == src_shape.len()
                    && lens.len() == src_shape.len()
                    && begin.iter().all(|&b| b >= 0)
                    && lens.iter().all(|&l| l > 0)
                {
                    let w_var = self.emit_sliced_baked_weight(slot, &src_shape, &begin, &lens)?;
                    (w_var, dst_shape, false)
                } else {
                    let (mut s_var, mut s_shape, s_bool) = self.emit_node(src)?;
                    if s_shape.is_empty() {
                        let full_src = static_shape(src)?;
                        (s_var, s_shape, _) = self.emit_fill(&s_var, &full_src, s_bool);
                    }
                    let end: Vec<i32> = begin.iter().zip(lens.iter()).map(|(&b, &l)| b + l).collect();
                    let is_noop =
                        begin.iter().all(|&b| b == 0) && end.iter().zip(s_shape.iter()).all(|(&e, &d)| e as usize == d);
                    if is_noop {
                        (s_var, dst_shape, s_bool)
                    } else {
                        let beg_const = self.emit_i32_tensor_const(&begin);
                        let end_const = self.emit_i32_tensor_const(&end);
                        let out_var = self.next_var("sl");
                        let ty = format_elem_type(&dst_shape, s_bool);
                        let _ = writeln!(
                            self.body,
                            "        {ty} {out_var} = slice_by_index(begin = {beg_const}, end = {end_const}, x = {s_var})[name = string(\"{out_var}\")];"
                        );
                        (out_var, dst_shape, s_bool)
                    }
                }
            }
            Op::Pad(ops::Pad { src, begin_pads, end_pads }) => {
                // Fuse nested `Pad(Pad(x, b1, e1), b2, e2)` into a single MIL `pad`
                // (avoids Apple `ANECompiler` RegAlloc failures on chained pads).
                let mut cur_src = Arc::clone(src);
                let mut begins = extract_i32_shape_vec(begin_pads)?;
                let mut ends = extract_i32_shape_vec(end_pads)?;
                while let Op::Pad(ops::Pad { src: inner, begin_pads: ib, end_pads: ie }) = cur_src.op() {
                    let ib_v = extract_i32_shape_vec(ib)?;
                    let ie_v = extract_i32_shape_vec(ie)?;
                    if ib_v.len() != begins.len() || ie_v.len() != ends.len() {
                        break;
                    }
                    for i in 0..begins.len() {
                        begins[i] += ib_v[i];
                        ends[i] += ie_v[i];
                    }
                    cur_src = Arc::clone(inner);
                }

                let (mut s_var, s_shape, s_bool) = self.emit_node(&cur_src)?;
                let dst_shape = static_shape(node)?;
                if s_shape.is_empty() {
                    let full_src = static_shape(&cur_src)?;
                    (s_var, _, _) = self.emit_fill(&s_var, &full_src, s_bool);
                }
                if begins.iter().all(|&b| b == 0) && ends.iter().all(|&e| e == 0) {
                    (s_var, dst_shape, s_bool)
                } else {
                    let mut pad_pairs = Vec::with_capacity(begins.len() * 2);
                    for (&b, &e) in begins.iter().zip(ends.iter()) {
                        pad_pairs.push(b);
                        pad_pairs.push(e);
                    }
                    let pad_const = self.emit_i32_tensor_const(&pad_pairs);
                    let mode_const = self.emit_string_const("constant");
                    let c0 = self.emit_fp16_const(0.0);
                    let out_var = self.next_var("pad");
                    let ty = format_type(&dst_shape);
                    let _ = writeln!(
                        self.body,
                        "        {ty} {out_var} = pad(constant_val = {c0}, mode = {mode_const}, pad = {pad_const}, x = {s_var})[name = string(\"{out_var}\")];"
                    );
                    (out_var, dst_shape, false)
                }
            }
            Op::Stack(ops::Stack { sources }) => {
                let dst_shape = static_shape(node)?;
                let elem_shape = &dst_shape[1..];
                let mut unsqueezed_shape = Vec::with_capacity(dst_shape.len());
                unsqueezed_shape.push(1);
                unsqueezed_shape.extend_from_slice(elem_shape);

                let mut vals = Vec::with_capacity(sources.len());
                for s in sources {
                    let (sv, ss, sb) = self.emit_node(s)?;
                    let (sv_f, ss_f, _) = self.emit_cast(&sv, &ss, sb, false);
                    let (sv_u, _, _) = self.emit_reshape(&sv_f, &ss_f, &unsqueezed_shape, false);
                    vals.push(sv_u);
                }
                let axis_const = self.emit_i32_const(0);
                let interleave_const = self.emit_bool_const(false);
                let out_var = self.next_var("stk");
                let ty = format_type(&dst_shape);
                let tuple = vals.join(", ");
                let _ = writeln!(
                    self.body,
                    "        {ty} {out_var} = concat(axis = {axis_const}, interleave = {interleave_const}, values = ({tuple}))[name = string(\"{out_var}\")];"
                );
                (out_var, dst_shape, false)
            }
            Op::Unary(UnaryOp::Exp2, src) if match_exp2_natural(src).is_some() => {
                let (x_node, negate) = match_exp2_natural(src).expect("checked");
                let (x_var, x_shape, _) = self.emit_node(&x_node)?;
                let numel: u64 = x_shape.iter().map(|&d| d as u64).product::<u64>().max(1);
                let ty = format_type(&x_shape);
                let exp_in = if negate {
                    let neg1 = self.emit_fp16_const(-1.0);
                    let neg_var = self.next_var("neg");
                    let _ = writeln!(
                        self.body,
                        "        {ty} {neg_var} = mul(x = {x_var}, y = {neg1})[name = string(\"{neg_var}\")];"
                    );
                    neg_var
                } else {
                    x_var
                };
                let out_var = self.next_var("u");
                let _ =
                    writeln!(self.body, "        {ty} {out_var} = exp(x = {exp_in})[name = string(\"{out_var}\")];");
                self.est_flops += numel;
                (out_var, x_shape, false)
            }
            Op::Unary(op, src) => {
                let (s_var, s_shape, _) = self.emit_node(src)?;
                let numel: u64 = s_shape.iter().map(|&d| d as u64).product::<u64>().max(1);
                let ty = format_type(&s_shape);
                let out_var = self.next_var("u");
                match op {
                    UnaryOp::Neg => {
                        let neg1 = self.emit_fp16_const(-1.0);
                        let _ = writeln!(
                            self.body,
                            "        {ty} {out_var} = mul(x = {s_var}, y = {neg1})[name = string(\"{out_var}\")];"
                        );
                    }
                    UnaryOp::Abs => {
                        let _ = writeln!(
                            self.body,
                            "        {ty} {out_var} = abs(x = {s_var})[name = string(\"{out_var}\")];"
                        );
                    }
                    UnaryOp::Exp => {
                        let _ = writeln!(
                            self.body,
                            "        {ty} {out_var} = exp(x = {s_var})[name = string(\"{out_var}\")];"
                        );
                    }
                    UnaryOp::Exp2 => {
                        let ln2 = self.emit_fp16_const(std::f32::consts::LN_2);
                        let scaled = self.next_var("sc");
                        let _ = writeln!(
                            self.body,
                            "        {ty} {scaled} = mul(x = {s_var}, y = {ln2})[name = string(\"{scaled}\")];"
                        );
                        let _ = writeln!(
                            self.body,
                            "        {ty} {out_var} = exp(x = {scaled})[name = string(\"{out_var}\")];"
                        );
                    }
                    UnaryOp::Log => {
                        let eps = self.emit_fp16_const(0.0);
                        let _ = writeln!(
                            self.body,
                            "        {ty} {out_var} = log(epsilon = {eps}, x = {s_var})[name = string(\"{out_var}\")];"
                        );
                    }
                    UnaryOp::Log2 => {
                        let eps = self.emit_fp16_const(0.0);
                        let inv_ln2 = self.emit_fp16_const(std::f32::consts::LOG2_E);
                        let logged = self.next_var("lg");
                        let _ = writeln!(
                            self.body,
                            "        {ty} {logged} = log(epsilon = {eps}, x = {s_var})[name = string(\"{logged}\")];"
                        );
                        let _ = writeln!(
                            self.body,
                            "        {ty} {out_var} = mul(x = {logged}, y = {inv_ln2})[name = string(\"{out_var}\")];"
                        );
                    }
                    UnaryOp::Sqrt => {
                        let _ = writeln!(
                            self.body,
                            "        {ty} {out_var} = sqrt(x = {s_var})[name = string(\"{out_var}\")];"
                        );
                    }
                    UnaryOp::Rsqrt => {
                        let eps = self.emit_fp16_const(0.0);
                        let _ = writeln!(
                            self.body,
                            "        {ty} {out_var} = rsqrt(epsilon = {eps}, x = {s_var})[name = string(\"{out_var}\")];"
                        );
                    }
                    UnaryOp::Reciprocal => {
                        let one = self.emit_fp16_const(1.0);
                        let _ = writeln!(
                            self.body,
                            "        {ty} {out_var} = real_div(x = {one}, y = {s_var})[name = string(\"{out_var}\")];"
                        );
                    }
                    UnaryOp::Square => {
                        let _ = writeln!(
                            self.body,
                            "        {ty} {out_var} = mul(x = {s_var}, y = {s_var})[name = string(\"{out_var}\")];"
                        );
                    }
                    UnaryOp::Round => {
                        // CoreML MIL `round` uses round-half-away-from-zero, whereas
                        // Svod / ONNX / IEEE-754 `UnaryOp::Round` is round-half-to-even.
                        // Decompose with ANE-native ops:
                        //   fl = floor(x); frac = x - fl;
                        //   is_odd = floor(fl * 0.5) != fl * 0.5;
                        //   inc = select(frac == 0.5, select(is_odd, 1, 0), select(frac > 0.5, 1, 0));
                        //   out = fl + inc
                        let bty = format_bool_type(&s_shape);
                        let half_c = self.emit_fp16_const(0.5);
                        let one_c = self.emit_fp16_const(1.0);
                        let zero_c = self.emit_fp16_const(0.0);
                        let fl_v = self.next_var("rnd_fl");
                        let frac_v = self.next_var("rnd_fr");
                        let hfl_v = self.next_var("rnd_hf");
                        let fhfl_v = self.next_var("rnd_fhf");
                        let odd_v = self.next_var("rnd_odd");
                        let gt_v = self.next_var("rnd_gt");
                        let eq_v = self.next_var("rnd_eq");
                        let tie_inc = self.next_var("rnd_ti");
                        let norm_inc = self.next_var("rnd_ni");
                        let inc_v = self.next_var("rnd_inc");
                        let _ =
                            writeln!(self.body, "        {ty} {fl_v} = floor(x = {s_var})[name = string(\"{fl_v}\")];");
                        let _ = writeln!(
                            self.body,
                            "        {ty} {frac_v} = sub(x = {s_var}, y = {fl_v})[name = string(\"{frac_v}\")];"
                        );
                        let _ = writeln!(
                            self.body,
                            "        {ty} {hfl_v} = mul(x = {fl_v}, y = {half_c})[name = string(\"{hfl_v}\")];"
                        );
                        let _ = writeln!(
                            self.body,
                            "        {ty} {fhfl_v} = floor(x = {hfl_v})[name = string(\"{fhfl_v}\")];"
                        );
                        let _ = writeln!(
                            self.body,
                            "        {bty} {odd_v} = not_equal(x = {fhfl_v}, y = {hfl_v})[name = string(\"{odd_v}\")];"
                        );
                        let _ = writeln!(
                            self.body,
                            "        {bty} {gt_v} = greater(x = {frac_v}, y = {half_c})[name = string(\"{gt_v}\")];"
                        );
                        let _ = writeln!(
                            self.body,
                            "        {bty} {eq_v} = equal(x = {frac_v}, y = {half_c})[name = string(\"{eq_v}\")];"
                        );
                        let _ = writeln!(
                            self.body,
                            "        {ty} {tie_inc} = select(a = {one_c}, b = {zero_c}, cond = {odd_v})[name = string(\"{tie_inc}\")];"
                        );
                        let _ = writeln!(
                            self.body,
                            "        {ty} {norm_inc} = select(a = {one_c}, b = {zero_c}, cond = {gt_v})[name = string(\"{norm_inc}\")];"
                        );
                        let _ = writeln!(
                            self.body,
                            "        {ty} {inc_v} = select(a = {tie_inc}, b = {norm_inc}, cond = {eq_v})[name = string(\"{inc_v}\")];"
                        );
                        let _ = writeln!(
                            self.body,
                            "        {ty} {out_var} = add(x = {fl_v}, y = {inc_v})[name = string(\"{out_var}\")];"
                        );
                    }
                    UnaryOp::Trunc => {
                        // CoreML MIL has no `trunc` operator; decompose as
                        // `select(x >= 0, floor(x), ceil(x))`.
                        let bty = format_bool_type(&s_shape);
                        let zero_c = self.emit_fp16_const(0.0);
                        let ge_v = self.next_var("tr_ge");
                        let fl_v = self.next_var("tr_fl");
                        let cl_v = self.next_var("tr_cl");
                        let _ = writeln!(
                            self.body,
                            "        {bty} {ge_v} = greater_equal(x = {s_var}, y = {zero_c})[name = string(\"{ge_v}\")];"
                        );
                        let _ =
                            writeln!(self.body, "        {ty} {fl_v} = floor(x = {s_var})[name = string(\"{fl_v}\")];");
                        let _ =
                            writeln!(self.body, "        {ty} {cl_v} = ceil(x = {s_var})[name = string(\"{cl_v}\")];");
                        let _ = writeln!(
                            self.body,
                            "        {ty} {out_var} = select(a = {fl_v}, b = {cl_v}, cond = {ge_v})[name = string(\"{out_var}\")];"
                        );
                    }
                    UnaryOp::Erf | UnaryOp::Sin | UnaryOp::Cos | UnaryOp::Floor | UnaryOp::Ceil | UnaryOp::Sign => {
                        let mil_op = match op {
                            UnaryOp::Erf => "erf",
                            UnaryOp::Sin => "sin",
                            UnaryOp::Cos => "cos",
                            UnaryOp::Floor => "floor",
                            UnaryOp::Ceil => "ceil",
                            UnaryOp::Sign => "sign",
                            _ => unreachable!(),
                        };
                        let _ = writeln!(
                            self.body,
                            "        {ty} {out_var} = {mil_op}(x = {s_var})[name = string(\"{out_var}\")];"
                        );
                    }
                    other => {
                        return Err(Error::GraphOffload {
                            reason: format!("ANE MIL emitter does not support unary op {other:?}"),
                        });
                    }
                }
                self.est_flops += numel;
                (out_var, s_shape, false)
            }
            Op::Binary(op, lhs, rhs) => {
                let expected_shape = static_shape(node)?;
                let (mut eff_lhs, mut eff_rhs) = (lhs, rhs);
                let l_s = static_shape(eff_lhs)?;
                let mut r_s = static_shape(eff_rhs)?;
                if let Some((cand, cand_s)) = try_peel_expand(eff_rhs)
                    && broadcast_shapes(&l_s, &cand_s) == expected_shape
                {
                    eff_rhs = cand;
                    r_s = cand_s;
                }
                if let Some((cand, cand_s)) = try_peel_expand(eff_lhs)
                    && broadcast_shapes(&cand_s, &r_s) == expected_shape
                {
                    eff_lhs = cand;
                }
                let (l_var, l_shape, l_bool) = self.emit_node(eff_lhs)?;
                let (r_var, r_shape, r_bool) = self.emit_node(eff_rhs)?;
                let out_shape = broadcast_shapes(&l_shape, &r_shape);
                let numel: u64 = out_shape.iter().map(|&d| d as u64).product::<u64>().max(1);
                let out_var = self.next_var("bin");
                let out_bool = match op {
                    BinaryOp::Add | BinaryOp::Sub | BinaryOp::Mul | BinaryOp::Fdiv | BinaryOp::Max | BinaryOp::Pow => {
                        let ty = format_type(&out_shape);
                        let mil_op = match op {
                            BinaryOp::Add => "add",
                            BinaryOp::Sub => "sub",
                            BinaryOp::Mul => "mul",
                            BinaryOp::Fdiv => "real_div",
                            BinaryOp::Max => "maximum",
                            BinaryOp::Pow => "pow",
                            _ => unreachable!(),
                        };
                        let _ = writeln!(
                            self.body,
                            "        {ty} {out_var} = {mil_op}(x = {l_var}, y = {r_var})[name = string(\"{out_var}\")];"
                        );
                        false
                    }
                    BinaryOp::And | BinaryOp::Or | BinaryOp::Ne | BinaryOp::Eq if l_bool && r_bool => {
                        let ty = format_bool_type(&out_shape);
                        match op {
                            BinaryOp::And => {
                                let _ = writeln!(
                                    self.body,
                                    "        {ty} {out_var} = logical_and(x = {l_var}, y = {r_var})[name = string(\"{out_var}\")];"
                                );
                            }
                            BinaryOp::Or => {
                                // ANE does not support `ios18.logical_or`; cast booleans
                                // to `fp16` (`0.0` / `1.0`) and compute `(lf + rf) > 0.0`.
                                let (lf, _, _) = self.emit_cast(&l_var, &l_shape, true, false);
                                let (rf, _, _) = self.emit_cast(&r_var, &r_shape, true, false);
                                let fty = format_type(&out_shape);
                                let sum_var = self.next_var("or_s");
                                let zero_c = self.emit_fp16_const(0.0);
                                let _ = writeln!(
                                    self.body,
                                    "        {fty} {sum_var} = add(x = {lf}, y = {rf})[name = string(\"{sum_var}\")];"
                                );
                                let _ = writeln!(
                                    self.body,
                                    "        {ty} {out_var} = greater(x = {sum_var}, y = {zero_c})[name = string(\"{out_var}\")];"
                                );
                            }
                            BinaryOp::Ne | BinaryOp::Eq => {
                                // ANE does not support `ios18.logical_xor`; cast booleans
                                // to `fp16` (`0.0` / `1.0`) and use ANE-native `not_equal` / `equal`.
                                let (lf, _, _) = self.emit_cast(&l_var, &l_shape, true, false);
                                let (rf, _, _) = self.emit_cast(&r_var, &r_shape, true, false);
                                let mil_op = if matches!(op, BinaryOp::Ne) { "not_equal" } else { "equal" };
                                let _ = writeln!(
                                    self.body,
                                    "        {ty} {out_var} = {mil_op}(x = {lf}, y = {rf})[name = string(\"{out_var}\")];"
                                );
                            }
                            _ => unreachable!(),
                        }
                        true
                    }
                    BinaryOp::Lt | BinaryOp::Le | BinaryOp::Eq | BinaryOp::Ne | BinaryOp::Gt | BinaryOp::Ge => {
                        let ty = format_bool_type(&out_shape);
                        let mil_op = match op {
                            BinaryOp::Lt => "less",
                            BinaryOp::Le => "less_equal",
                            BinaryOp::Eq => "equal",
                            BinaryOp::Ne => "not_equal",
                            BinaryOp::Gt => "greater",
                            BinaryOp::Ge => "greater_equal",
                            _ => unreachable!(),
                        };
                        let _ = writeln!(
                            self.body,
                            "        {ty} {out_var} = {mil_op}(x = {l_var}, y = {r_var})[name = string(\"{out_var}\")];"
                        );
                        true
                    }
                    other => {
                        return Err(Error::GraphOffload {
                            reason: format!("ANE MIL emitter does not support binary op {other:?}"),
                        });
                    }
                };
                self.est_flops += numel;
                if !out_shape.is_empty() && out_shape != expected_shape {
                    self.emit_expand(&out_var, &out_shape, &expected_shape, out_bool)?
                } else {
                    (out_var, out_shape, out_bool)
                }
            }
            Op::Ternary(TernaryOp::Where, cond, t, f) => {
                if let Some(relu_src) = match_relu_where(cond, t, f) {
                    let (x_var, x_shape, _) = self.emit_node(relu_src)?;
                    let numel: u64 = x_shape.iter().map(|&d| d as u64).product::<u64>().max(1);
                    let ty = format_type(&x_shape);
                    let out_var = self.next_var("sel");
                    let _ = writeln!(
                        self.body,
                        "        {ty} {out_var} = relu(x = {x_var})[name = string(\"{out_var}\")];"
                    );
                    self.est_flops += numel;
                    (out_var, x_shape, false)
                } else {
                    let expected_shape = static_shape(node)?;
                    let (mut eff_c, mut eff_t, mut eff_f) = (cond, t, f);
                    let mut c_s = static_shape(eff_c)?;
                    let mut t_s = static_shape(eff_t)?;
                    let f_s = static_shape(eff_f)?;
                    if let Some((cand, cand_s)) = try_peel_expand(eff_c)
                        && broadcast_shapes(&broadcast_shapes(&cand_s, &t_s), &f_s) == expected_shape
                    {
                        eff_c = cand;
                        c_s = cand_s;
                    }
                    if let Some((cand, cand_s)) = try_peel_expand(eff_t)
                        && broadcast_shapes(&broadcast_shapes(&c_s, &cand_s), &f_s) == expected_shape
                    {
                        eff_t = cand;
                        t_s = cand_s;
                    }
                    if let Some((cand, cand_s)) = try_peel_expand(eff_f)
                        && broadcast_shapes(&broadcast_shapes(&c_s, &t_s), &cand_s) == expected_shape
                    {
                        eff_f = cand;
                    }
                    let (c_var, c_shape, c_bool) = self.emit_node(eff_c)?;
                    let (c_var, c_shape, _) = self.emit_cast(&c_var, &c_shape, c_bool, true);
                    let (t_var, t_shape, _) = self.emit_node(eff_t)?;
                    let (f_var, f_shape, _) = self.emit_node(eff_f)?;
                    let out_shape = broadcast_shapes(&broadcast_shapes(&c_shape, &t_shape), &f_shape);
                    let numel: u64 = out_shape.iter().map(|&d| d as u64).product::<u64>().max(1);
                    let ty = format_type(&out_shape);
                    let out_var = self.next_var("sel");
                    let _ = writeln!(
                        self.body,
                        "        {ty} {out_var} = select(cond = {c_var}, a = {t_var}, b = {f_var})[name = string(\"{out_var}\")];"
                    );
                    self.est_flops += numel;
                    if !out_shape.is_empty() && out_shape != expected_shape {
                        self.emit_expand(&out_var, &out_shape, &expected_shape, false)?
                    } else {
                        (out_var, out_shape, false)
                    }
                }
            }
            Op::Reduce(ops::Reduce { src, ranges, reduce_op, num_axes }) if ranges.is_empty() && *num_axes > 0 => {
                // Fold `Reduce(Permute(inner, [red_axes..., kept_ascending...]))`
                // directly into `reduce_sum`/`reduce_max(axes = red_axes, x = inner)`
                // without emitting a full-tensor `transpose`.
                let (src_uop, axes_i32) = if let Some((inner, _, direct_axes)) = match_direct_axis_reduce(node) {
                    (inner, direct_axes)
                } else {
                    (Arc::clone(src), (0..*num_axes).map(|a| a as i32).collect())
                };
                let (mut s_var, mut s_shape, _) = self.emit_node(&src_uop)?;
                let full_src = static_shape(&src_uop)?;
                if s_shape != full_src {
                    (s_var, s_shape, _) = self.emit_expand(&s_var, &s_shape, &full_src, false)?;
                }
                let dst_shape = static_shape(node)?;
                let numel: u64 = s_shape.iter().map(|&d| d as u64).product();
                let axes_const = self.emit_i32_tensor_const(&axes_i32);
                let kd = self.emit_bool_const(false);
                let out_var = self.next_var("red");
                let ty = format_type(&dst_shape);
                let mil_op = match reduce_op {
                    ReduceOp::Add => "reduce_sum",
                    ReduceOp::Max => "reduce_max",
                    other => {
                        return Err(Error::GraphOffload {
                            reason: format!("ANE MIL emitter does not support reduce op {other:?}"),
                        });
                    }
                };
                let _ = writeln!(
                    self.body,
                    "        {ty} {out_var} = {mil_op}(axes = {axes_const}, keep_dims = {kd}, x = {s_var})[name = string(\"{out_var}\")];"
                );
                self.est_flops += numel;
                (out_var, dst_shape, false)
            }
            Op::ReduceAxis(ops::ReduceAxis { src, reduce_op, axes }) => {
                let (mut s_var, mut s_shape, _) = self.emit_node(src)?;
                let full_src = static_shape(src)?;
                if s_shape != full_src {
                    (s_var, s_shape, _) = self.emit_expand(&s_var, &s_shape, &full_src, false)?;
                }
                let dst_shape = static_shape(node)?;
                let numel: u64 = s_shape.iter().map(|&d| d as u64).product();
                let axes_i32: Vec<i32> = axes.iter().map(|&a| a as i32).collect();
                let axes_const = self.emit_i32_tensor_const(&axes_i32);
                let kd = self.emit_bool_const(true);
                let out_var = self.next_var("red");
                let ty = format_type(&dst_shape);
                let mil_op = match reduce_op {
                    ReduceOp::Add => "reduce_sum",
                    ReduceOp::Max => "reduce_max",
                    other => {
                        return Err(Error::GraphOffload {
                            reason: format!("ANE MIL emitter does not support reduce op {other:?}"),
                        });
                    }
                };
                let _ = writeln!(
                    self.body,
                    "        {ty} {out_var} = {mil_op}(axes = {axes_const}, keep_dims = {kd}, x = {s_var})[name = string(\"{out_var}\")];"
                );
                self.est_flops += numel;
                (out_var, dst_shape, false)
            }
            other => {
                return Err(Error::GraphOffload { reason: format!("ANE MIL emitter does not support UOp {other:?}") });
            }
        };

        self.emitted.insert(node.id, out.clone());
        Ok(out)
    }
}

/// Lower a `GraphCompileRequest` into CoreML MIL (`program(1.3)` / `ios18`)
/// text and a packed BlobFile v2 `weights.bin` buffer.
pub fn emit_mil(request: &GraphCompileRequest<'_>) -> Result<EmittedMil> {
    if request.output_slots.len() != 1 {
        return Err(Error::GraphOffload {
            reason: format!("ANE MIL compiler expects 1 output slot, got {}", request.output_slots.len()),
        });
    }
    let output_slot = request.output_slots[0];
    let out_buf = request
        .buffers
        .get(output_slot)
        .ok_or_else(|| Error::GraphOffload { reason: format!("output slot {output_slot} out of bounds") })?;

    let mut emitter = Emitter {
        buffers: request.buffers,
        weight_slots: request.weight_slots.iter().copied().collect(),
        weight_offsets: HashMap::new(),
        weights: WeightBlobBuilder::new(),
        inputs: Vec::new(),
        seen_inputs: HashMap::new(),
        emitted: HashMap::new(),
        reshape_origins: HashMap::new(),
        const_scalars: HashSet::new(),
        const_fp16: HashMap::new(),
        const_bool: HashMap::new(),
        const_i32: HashMap::new(),
        const_str: HashMap::new(),
        const_i32_vec: HashMap::new(),
        body: String::new(),
        seq: 0,
        est_flops: 0,
    };

    let (mut root_var, root_shape, root_bool) = emitter.emit_node(request.subgraph)?;
    if root_bool {
        (root_var, _, _) = emitter.emit_cast(&root_var, &root_shape, true, false);
    }
    let expected_out_shape = static_shape(request.subgraph)?;
    if root_shape.is_empty() && !expected_out_shape.is_empty() {
        let (v, _, _) = emitter.emit_fill(&root_var, &expected_out_shape, false);
        root_var = v;
    } else if root_shape != expected_out_shape {
        let (v, _, _) = emitter.emit_reshape(&root_var, &root_shape, &expected_out_shape, false);
        root_var = v;
    }

    // Bind final output to a stable port name `out_0` (identity reshape if needed
    // isn't required — MIL uses the SSA variable name as the output port name!).
    let out_port_name = root_var.clone();

    // Ensure deterministic parameter order sorted by slot index.
    emitter.inputs.sort_by_key(|p| p.slot);

    let params_sig: Vec<String> =
        emitter.inputs.iter().map(|p| format!("{} {}", format_type(&p.shape), p.name)).collect();

    let mut mil_text = String::new();
    mil_text.push_str(
        "program(1.3)\n\
         [buildInfo = dict<string, string>({{\"coremlc-component-MIL\", \"3510.2.1\"}, {\"coremlc-version\", \"3505.4.1\"}, {\"coremltools-component-milinternal\", \"\"}, {\"coremltools-version\", \"9.0\"}})]\n\
         {\n",
    );
    let _ = writeln!(mil_text, "    func main<ios18>({}) {{", params_sig.join(", "));
    mil_text.push_str(&emitter.body);
    let _ = writeln!(mil_text, "    }} -> ({out_port_name});");
    mil_text.push_str("}\n");

    let weights_blob = if emitter.weights.is_empty() { Vec::new() } else { emitter.weights.finish() };
    let output = MilPortSpec {
        slot: output_slot,
        name: out_port_name,
        shape: expected_out_shape,
        buffer_dtype: out_buf.dtype(),
    };

    Ok(EmittedMil { mil_text, weights_blob, inputs: emitter.inputs, output, est_flops: emitter.est_flops })
}
