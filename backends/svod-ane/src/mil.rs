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
    if unbiased < -24 {
        return sign; // underflow -> 0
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
            let mut out = Vec::with_capacity(bytes.len() / 2);
            for chunk in bytes.as_chunks::<4>().0 {
                let v = f32::from_le_bytes(*chunk);
                out.extend_from_slice(&f32_to_f16_bits(v).to_le_bytes());
            }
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
        hdr[8..12].copy_from_slice(&(data.len() as u32).to_le_bytes());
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
                Op::Reshape(ops::Reshape { src, .. })
                | Op::Expand(ops::Expand { src, .. })
                | Op::Cast(ops::Cast { src, .. })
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
        let name = self.next_var("c");
        let lit = format_f32_literal(val);
        let _ = writeln!(self.body, "        fp16 {name} = const()[name = string(\"{name}\"), val = fp16({lit})];");
        self.const_scalars.insert(name.clone());
        name
    }

    fn emit_bool_const(&mut self, val: bool) -> String {
        let name = self.next_var("b");
        let _ = writeln!(self.body, "        bool {name} = const()[name = string(\"{name}\"), val = bool({val})];");
        self.const_scalars.insert(name.clone());
        name
    }

    fn emit_i32_const(&mut self, val: i32) -> String {
        let name = self.next_var("is");
        let _ = writeln!(self.body, "        int32 {name} = const()[name = string(\"{name}\"), val = int32({val})];");
        name
    }

    fn emit_string_const(&mut self, val: &str) -> String {
        let name = self.next_var("s");
        let _ =
            writeln!(self.body, "        string {name} = const()[name = string(\"{name}\"), val = string(\"{val}\")];");
        name
    }

    fn emit_i32_tensor_const(&mut self, vals: &[i32]) -> String {
        let name = self.next_var("i");
        let len = vals.len();
        let arr = format_i32_array(vals);
        let _ = writeln!(
            self.body,
            "        tensor<int32, [{len}]> {name} = const()[name = string(\"{name}\"), val = tensor<int32, [{len}]>({arr})];"
        );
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
        } else {
            // CoreML MIL `fill(value = ...)` requires a `const` scalar; broadcast
            // computed rank-0 scalars via a constant-zero fill + identity op.
            let identity = if is_bool { self.emit_bool_const(false) } else { self.emit_fp16_const(0.0) };
            let base_var = self.next_var("f");
            let _ = writeln!(
                self.body,
                "        {ty} {base_var} = fill(shape = {shape_const}, value = {identity})[name = string(\"{base_var}\")];"
            );
            let out_var = self.next_var("fb");
            let op = if is_bool { "logical_or" } else { "add" };
            let _ = writeln!(
                self.body,
                "        {ty} {out_var} = {op}(x = {base_var}, y = {scalar_var})[name = string(\"{out_var}\")];"
            );
            (out_var, dst_shape.to_vec(), is_bool)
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
    ) -> (String, Vec<usize>, bool) {
        if src_shape == dst_shape {
            return (src_var.to_string(), dst_shape.to_vec(), is_bool);
        }
        if src_shape.is_empty() {
            return self.emit_fill(src_var, dst_shape, is_bool);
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
            return (aligned_var, dst_shape.to_vec(), is_bool);
        }
        let reps: Vec<i32> = aligned_shape
            .iter()
            .zip(dst_shape.iter())
            .map(|(&s, &d)| if s == d { 1 } else { (d / s.max(1)) as i32 })
            .collect();
        let reps_const = self.emit_i32_tensor_const(&reps);
        let out_var = self.next_var("t");
        let ty = format_elem_type(dst_shape, is_bool);
        let _ = writeln!(
            self.body,
            "        {ty} {out_var} = tile(reps = {reps_const}, x = {aligned_var})[name = string(\"{out_var}\")];"
        );
        (out_var, dst_shape.to_vec(), is_bool)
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
        let mut src_strides = vec![1usize; rank];
        for d in (0..rank.saturating_sub(1)).rev() {
            src_strides[d] = src_strides[d + 1] * src_shape[d + 1];
        }
        let dst_shape: Vec<usize> = sizes.iter().map(|&s| s as usize).collect();
        let dst_numel: usize = dst_shape.iter().product();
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
        let blob_offset = self.weight_blob_offset(slot)?;
        let w_var = self.next_var(&format!("w{slot}"));
        let ty = format_type(shape);
        let _ = writeln!(
            self.body,
            "        {ty} {w_var} = const()[name = string(\"{w_var}\"), val = {ty}(BLOBFILE(path = string(\"@model_path/weights/weight.bin\"), offset = uint64({blob_offset})))];"
        );
        Ok(w_var)
    }

    fn emit_node(&mut self, node: &Arc<UOp>) -> Result<(String, Vec<usize>, bool)> {
        if let Some(existing) = self.emitted.get(&node.id) {
            return Ok(existing.clone());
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
            let ax = usize::try_from(axis).ok().filter(|&a| a < x_shape.len()).ok_or_else(|| Error::GraphOffload {
                reason: format!("MIL rms_norm axis {axis} out of range for shape {x_shape:?}"),
            })?;
            let ty = format_type(&x_shape);
            let mut red_shape = x_shape.clone();
            red_shape[ax] = 1;
            let rty = format_type(&red_shape);

            let abs_v = self.next_var("rn_abs");
            let _ = writeln!(self.body, "        {ty} {abs_v} = abs(x = {x_var})[name = string(\"{abs_v}\")];");
            let axes_c = self.emit_i32_tensor_const(&[axis]);
            let kd_true = self.emit_bool_const(true);
            let max_v = self.next_var("rn_max");
            let _ = writeln!(
                self.body,
                "        {rty} {max_v} = reduce_max(axes = {axes_c}, keep_dims = {kd_true}, x = {abs_v})[name = string(\"{max_v}\")];"
            );
            // Clamp scale >= max(min_normal_fp16, sqrt(eps)) so `u = x / m`,
            // `sqrt(eps) / m`, and `(sqrt(eps) / m)^2` stay strictly <= 1.0 and
            // never overflow fp16 even for large `eps` with tiny `x`.
            let floor_val = 6.1035156e-5_f32.max(eps.sqrt());
            let min_norm = self.emit_fp16_const(floor_val);
            let m_safe = self.next_var("rn_ms");
            let _ = writeln!(
                self.body,
                "        {rty} {m_safe} = maximum(x = {max_v}, y = {min_norm})[name = string(\"{m_safe}\")];"
            );
            let u_v = self.next_var("rn_u");
            let _ = writeln!(
                self.body,
                "        {ty} {u_v} = real_div(x = {x_var}, y = {m_safe})[name = string(\"{u_v}\")];"
            );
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
                "        {rty} {eps_r} = real_div(x = {sqrt_eps}, y = {m_safe})[name = string(\"{eps_r}\")];"
            );
            let eps_sq = self.next_var("rn_esq");
            let _ = writeln!(
                self.body,
                "        {rty} {eps_sq} = mul(x = {eps_r}, y = {eps_r})[name = string(\"{eps_sq}\")];"
            );
            let den_v = self.next_var("rn_den");
            let _ = writeln!(
                self.body,
                "        {rty} {den_v} = add(x = {mean_v}, y = {eps_sq})[name = string(\"{den_v}\")];"
            );
            let zero_c = self.emit_fp16_const(0.0);
            let inv_v = self.next_var("rn_inv");
            let _ = writeln!(
                self.body,
                "        {rty} {inv_v} = rsqrt(epsilon = {zero_c}, x = {den_v})[name = string(\"{inv_v}\")];"
            );
            let out_var = self.next_var("rn_out");
            let _ = writeln!(
                self.body,
                "        {ty} {out_var} = mul(x = {u_v}, y = {inv_v})[name = string(\"{out_var}\")];"
            );
            let numel: u64 = x_shape.iter().map(|&d| d as u64).product::<u64>().max(1);
            self.est_flops += 6 * numel;
            let out = (out_var, x_shape, false);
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
                    self.emit_expand(&s_var, &s_shape, &dst_shape, s_bool)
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
                    BinaryOp::Add | BinaryOp::Sub | BinaryOp::Mul | BinaryOp::Fdiv | BinaryOp::Max => {
                        let ty = format_type(&out_shape);
                        let mil_op = match op {
                            BinaryOp::Add => "add",
                            BinaryOp::Sub => "sub",
                            BinaryOp::Mul => "mul",
                            BinaryOp::Fdiv => "real_div",
                            BinaryOp::Max => "maximum",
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
                                let _ = writeln!(
                                    self.body,
                                    "        {ty} {out_var} = logical_or(x = {l_var}, y = {r_var})[name = string(\"{out_var}\")];"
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
                    self.emit_expand(&out_var, &out_shape, &expected_shape, out_bool)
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
                        self.emit_expand(&out_var, &out_shape, &expected_shape, false)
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
                    (s_var, s_shape, _) = self.emit_expand(&s_var, &s_shape, &full_src, false);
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
                    (s_var, s_shape, _) = self.emit_expand(&s_var, &s_shape, &full_src, false);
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
