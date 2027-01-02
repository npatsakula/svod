//! Portable CPU SIMD outer-product contraction emitter ([`AtomEmit::CpuSimd`])
//! with native dot-product fast paths for ARM NEON (`sdot` / `bfdot`) and
//! x86_64 AVX-512 (`vdpbf16ps` / `vpdpbusd`).
//!
//! Uses `vec_lanes`-wide vector UOps (`UOp::try_mulacc`) by default so LLVM
//! lowers to native indexed/broadcast FMAs across NEON, AVX2, AVX-512, SVE,
//! and RVV, and streams `A`/`B` per K-slice so 16-register (AVX2) and
//! 32-register (NEON/AVX-512) files stay spill-free.

use std::fmt::Write;
use std::sync::Arc;

use smallvec::smallvec;
use svod_device::cpu_profile::CpuArchKind;
use svod_dtype::{AddrSpace, DType, ScalarDType};
use svod_ir::{ConstValue, UOp};

use crate::atoms::{CpuTargetInfo, MmaAtom, Target};
use crate::ir::{Place, ValId};
use crate::layouts::Issue;

use super::super::*;

/// Panel packing inner-K interleave factor (`k_step`) for `PanelPackKind::CpuSimd`.
/// Shared between `ops/pack/simd.rs` and `lower/emit/cpu/simd.rs` so producer
/// and consumer panel layouts can never drift.
pub(crate) fn simd_pack_k_step(target: &Target, dtype: ScalarDType) -> usize {
    let Some(info) = target.cpu_info() else { return 1 };
    match (info.arch, dtype) {
        (CpuArchKind::X86_64, ScalarDType::BFloat16) if info.simd_bytes == 64 && info.native_bf16 => 2,
        (CpuArchKind::AArch64, ScalarDType::BFloat16) if info.native_bf16 => 2,
        (CpuArchKind::X86_64, ScalarDType::Int8) if info.simd_bytes == 64 && info.dotprod_i8 => 4,
        (CpuArchKind::AArch64, ScalarDType::Int8) if info.dotprod_i8 => 4,
        _ => 1,
    }
}

/// Choose a register-resident `(rm_c, rn_c)` micro-tile fitting within
/// `max_tiles` atom tiles, keeping `(rm, rn)` in a single pass whenever it fits
/// and otherwise maximizing area (and minimizing perimeter on ties).
fn choose_simd_microtile(rm: u32, rn: u32, max_tiles: u32) -> (u32, u32) {
    if rm * rn <= max_tiles {
        return (rm, rn);
    }
    if rm == 1 {
        return (1, rn.min(max_tiles));
    }
    if rn == 1 {
        return (rm.min(max_tiles), 1);
    }
    let mut best = (1u32, 1u32);
    for rmc in 1..=rm.min(max_tiles) {
        let rnc = rn.min(max_tiles / rmc);
        if rnc == 0 {
            continue;
        }
        let area = rmc * rnc;
        let best_area = best.0 * best.1;
        if area > best_area || (area == best_area && (rmc + rnc) < (best.0 + best.1)) {
            best = (rmc, rnc);
        }
    }
    best
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PackedSimdOp {
    Dot(CpuDotKind),
    /// Native or widened f32 FMA (`Float32`, `Float16`, fallback `BFloat16`).
    FmaF32 {
        src: ScalarDType,
        lanes: u32,
    },
    /// Fallback widened `i8 -> i32` multiply-add when no hardware dotprod ISA exists.
    MulAddI32 {
        lanes: u32,
    },
}

impl PackedSimdOp {
    const fn k_step(self) -> u32 {
        match self {
            Self::Dot(k) => k.k_step(),
            Self::FmaF32 { .. } | Self::MulAddI32 { .. } => 1,
        }
    }

    const fn lanes(self) -> u32 {
        match self {
            Self::Dot(k) => k.dot_lanes(),
            Self::FmaF32 { lanes, .. } | Self::MulAddI32 { lanes } => lanes,
        }
    }

    const fn elem_bytes(self) -> u32 {
        match self {
            Self::Dot(k) => k.elem_bytes(),
            Self::FmaF32 { src, .. } => src.bytes() as u32,
            Self::MulAddI32 { .. } => 1,
        }
    }

    const fn c_elem_ty(self) -> &'static str {
        match self {
            Self::Dot(k) => k.c_elem_ty(),
            Self::FmaF32 { .. } => "float",
            Self::MulAddI32 { .. } => "i32",
        }
    }

    fn c_vec_ty(self) -> String {
        format!("<{} x {}>", self.lanes(), self.c_elem_ty())
    }

    fn header(self, cpu: Option<CpuTargetInfo>) -> String {
        match self {
            Self::Dot(k) => k.header().to_string(),
            Self::FmaF32 { src, lanes } => {
                let mut h = String::new();
                if let Some(c) = cpu
                    && c.arch == CpuArchKind::X86_64
                {
                    let f16c = if src == ScalarDType::Float16 { ",+f16c" } else { "" };
                    if c.simd_bytes == 64 {
                        let _ = writeln!(h, "; target_feature: +avx512f,+fma{f16c}");
                    } else if c.simd_bytes == 32 {
                        let _ = writeln!(h, "; target_feature: +avx2,+fma{f16c}");
                    }
                }
                let _ = writeln!(
                    h,
                    "declare <{lanes} x float> @llvm.fmuladd.v{lanes}f32(<{lanes} x float>, <{lanes} x float>, <{lanes} x float>)"
                );
                h
            }
            Self::MulAddI32 { .. } => {
                let mut h = String::new();
                if let Some(c) = cpu
                    && c.arch == CpuArchKind::X86_64
                {
                    if c.simd_bytes == 64 {
                        let _ = writeln!(h, "; target_feature: +avx512f,+avx512bw");
                    } else if c.simd_bytes == 32 {
                        let _ = writeln!(h, "; target_feature: +avx2");
                    }
                }
                h
            }
        }
    }
}

const AVX512_VNNI_SIGN_FLIP_I32: i32 = -2139062144; // 0x8080_8080_u32 as i32
const AVX512_VNNI_SIGN_FLIP_VEC: &str = "<i32 -2139062144, i32 -2139062144, i32 -2139062144, i32 -2139062144, \
     i32 -2139062144, i32 -2139062144, i32 -2139062144, i32 -2139062144, \
     i32 -2139062144, i32 -2139062144, i32 -2139062144, i32 -2139062144, \
     i32 -2139062144, i32 -2139062144, i32 -2139062144, i32 -2139062144>";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CpuDotKind {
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
    const fn dot_lanes(self) -> u32 {
        match self {
            Self::NeonSdot | Self::NeonBfdot => 4,
            Self::Avx512Vnni | Self::Avx512Bf16 => 16,
        }
    }

    const fn k_step(self) -> u32 {
        match self {
            Self::NeonSdot | Self::Avx512Vnni => 4,
            Self::NeonBfdot | Self::Avx512Bf16 => 2,
        }
    }

    const fn elem_bytes(self) -> u32 {
        match self {
            Self::NeonSdot | Self::Avx512Vnni => 1,
            Self::NeonBfdot | Self::Avx512Bf16 => 2,
        }
    }

    const fn header(self) -> &'static str {
        match self {
            Self::NeonSdot => {
                "; target_feature: +dotprod\n\
                 declare <4 x i32> @llvm.aarch64.neon.sdot.v4i32.v16i8(<4 x i32>, <16 x i8>, <16 x i8>)\n"
            }
            Self::NeonBfdot => {
                "; target_feature: +bf16\n\
                 declare <4 x float> @llvm.aarch64.neon.bfdot.v4f32.v8bf16(<4 x float>, <8 x bfloat>, <8 x bfloat>)\n"
            }
            Self::Avx512Vnni => {
                "; target_feature: +avx512f,+avx512vnni\n\
                 declare <16 x i32> @llvm.x86.avx512.vpdpbusd.512(<16 x i32>, <16 x i32>, <16 x i32>)\n"
            }
            Self::Avx512Bf16 => {
                "; target_feature: +avx512f,+avx512bf16\n\
                 declare <16 x float> @llvm.x86.avx512bf16.dpbf16ps.512(<16 x float>, <32 x bfloat>, <32 x bfloat>)\n"
            }
        }
    }

    const fn c_elem_ty(self) -> &'static str {
        match self {
            Self::NeonSdot | Self::Avx512Vnni => "i32",
            Self::NeonBfdot | Self::Avx512Bf16 => "float",
        }
    }

    const fn c_vec_ty(self) -> &'static str {
        match self {
            Self::NeonSdot => "<4 x i32>",
            Self::NeonBfdot => "<4 x float>",
            Self::Avx512Vnni => "<16 x i32>",
            Self::Avx512Bf16 => "<16 x float>",
        }
    }

    const fn op_vec_ty(self) -> &'static str {
        match self {
            Self::NeonSdot => "<16 x i8>",
            Self::NeonBfdot => "<8 x bfloat>",
            Self::Avx512Vnni => "<16 x i32>",
            Self::Avx512Bf16 => "<32 x bfloat>",
        }
    }

    const fn intrinsic(self) -> &'static str {
        match self {
            Self::NeonSdot => "@llvm.aarch64.neon.sdot.v4i32.v16i8",
            Self::NeonBfdot => "@llvm.aarch64.neon.bfdot.v4f32.v8bf16",
            Self::Avx512Vnni => "@llvm.x86.avx512.vpdpbusd.512",
            Self::Avx512Bf16 => "@llvm.x86.avx512bf16.dpbf16ps.512",
        }
    }
}

impl Emit<'_> {
    fn cpu_dot_kind(&self, a: ValId, b: ValId, dst: ValId, atom: &MmaAtom) -> Option<CpuDotKind> {
        let cpu = self.low.device.target.cpu_info()?;
        if self.value(a).place != Place::Reg || self.value(b).place != Place::Reg {
            return None;
        }
        let va_dtype = self.value(a).dtype;
        let vc_dtype = self.value(dst).dtype;
        match (cpu.arch, va_dtype, vc_dtype) {
            (CpuArchKind::AArch64, ScalarDType::Int8, ScalarDType::Int32)
                if cpu.dotprod_i8 && atom.n.is_multiple_of(4) && atom.k.is_multiple_of(4) =>
            {
                Some(CpuDotKind::NeonSdot)
            }
            (CpuArchKind::AArch64, ScalarDType::BFloat16, ScalarDType::Float32)
                if cpu.native_bf16 && atom.n.is_multiple_of(4) && atom.k.is_multiple_of(2) =>
            {
                Some(CpuDotKind::NeonBfdot)
            }
            (CpuArchKind::X86_64, ScalarDType::Int8, ScalarDType::Int32)
                if cpu.simd_bytes == 64 && cpu.dotprod_i8 && atom.n.is_multiple_of(16) && atom.k.is_multiple_of(4) =>
            {
                Some(CpuDotKind::Avx512Vnni)
            }
            (CpuArchKind::X86_64, ScalarDType::BFloat16, ScalarDType::Float32)
                if cpu.simd_bytes == 64 && cpu.native_bf16 && atom.n.is_multiple_of(16) && atom.k.is_multiple_of(2) =>
            {
                Some(CpuDotKind::Avx512Bf16)
            }
            _ => None,
        }
    }

    /// Emit a portable CPU SIMD outer-product contraction, dispatching to
    /// native hardware dot-product intrinsics (`sdot`, `bfdot`, `vdpbf16ps`,
    /// `vpdpbusd`) when the CPU profile advertises them.
    #[allow(clippy::too_many_arguments)]
    pub(in crate::lower::emit) fn cpu_simd_mma(
        &mut self,
        dst: ValId,
        acc: ValId,
        a: ValId,
        b: ValId,
        a_t: bool,
        b_t: bool,
        atom: &MmaAtom,
        issue: &Issue,
        rk: u32,
        vec_lanes: u32,
    ) {
        if !a_t
            && b_t
            && matches!(self.value(a).place, Place::Global { packed: true, .. })
            && matches!(self.value(b).place, Place::Global { packed: true, .. })
        {
            self.cpu_simd_packed_mma(dst, acc, a, b, atom, issue, vec_lanes);
            return;
        }
        if let Some(kind) = self.cpu_dot_kind(a, b, dst, atom) {
            self.cpu_simd_dot_mma(dst, acc, a, b, a_t, b_t, atom, issue, rk, kind);
            return;
        }

        let [rm, rn] = issue.c.reps;
        let (m, n, k) = (atom.m, atom.n, atom.k);
        let (ra, rb, rc) = (issue.a.frag_regs(), issue.b.frag_regs(), issue.c.frag_regs());
        let n_vecs = n / vec_lanes;
        let va_dtype = self.value(a).dtype;
        let vc_dtype = self.value(dst).dtype;
        let needs_cast = va_dtype != vc_dtype;
        let vc_scalar_dtype = DType::Scalar(vc_dtype);
        let block_a = |i: u32, kk: u32| if a_t { kk * rm + i } else { i * rk + kk };
        let block_b = |j: u32, kk: u32| if b_t { j * rk + kk } else { kk * rn + j };

        // Size micro-tiles so accumulators occupy up to 3/4 of the
        // architectural SIMD register file (24 regs on 32-reg AVX-512/NEON,
        // 12 regs on 16-reg AVX2), leaving headroom for streamed A/B loads
        // without spilling or splitting `[12, 32]` into two B passes.
        let simd_regs = u32::from(self.low.device.target.cpu_info().map_or(16, |c| c.simd_regs));
        let tile_vecs = (m * n_vecs).max(1);
        let max_tiles = ((simd_regs * 3 / 4).max(4) / tile_vecs).max(1);

        // For large tiles or deep K (e.g. FlashAttention `d = 64/128`), chunk
        // `(rm, rn)` into register-resident micro-tiles and roll `kk in 0..rk`.
        if rm * rn > max_tiles || rk > 4 {
            let a_buf = self.reg_buf(a);
            let b_buf = self.reg_buf(b);
            let acc_buf = self.reg_buf(acc);
            let dst_buf = self.reg_buf(dst);
            let (rm_c, rn_c) = choose_simd_microtile(rm, rn, max_tiles);
            // Dedicated micro-tile accumulator buffer indexed solely by
            // compile-time constants so LLVM SROA promotes every accumulator
            // vector into registers across `kk` even when `dst_buf` is
            // dynamically indexed elsewhere in the kernel.
            let c_tmp_elems = (rm_c * rn_c * m * n) as usize;
            let c_tmp = UOp::committed_buffer(self.reg_slot, c_tmp_elems, vc_scalar_dtype.clone(), AddrSpace::Reg);
            self.reg_slot += 1;
            let c_tmp = self.hoist(c_tmp);
            let mut i0 = 0u32;
            while i0 < rm {
                let rm_cur = (rm - i0).min(rm_c);
                let mut j0 = 0u32;
                while j0 < rn {
                    let rn_cur = (rn - j0).min(rn_c);
                    let mut tmp_off = 0i64;
                    for ii in 0..rm_cur {
                        for jj in 0..rn_cur {
                            let c_base = ((i0 + ii) * rn + (j0 + jj)) * rc;
                            for r in 0..m {
                                for v in 0..n_vecs {
                                    let off = c32((c_base + r * n + v * vec_lanes) as i64);
                                    let val = self.mem_load(&acc_buf, &off, vec_lanes, None);
                                    self.mem_store_wide(&c_tmp, &c32(tmp_off), vec_lanes, val);
                                    tmp_off += vec_lanes as i64;
                                }
                            }
                        }
                    }
                    let kk = self.open_range(c32(rk as i64));
                    let a_bases: Vec<Arc<UOp>> = (0..rm_cur)
                        .map(|ii| {
                            let i = i0 + ii;
                            let a_blk = if a_t {
                                add(&mul(&kk, &c32(rm as i64)), &c32(i as i64))
                            } else {
                                add(&c32((i * rk) as i64), &kk)
                            };
                            mul(&a_blk, &c32(ra as i64))
                        })
                        .collect();
                    let b_bases: Vec<Arc<UOp>> = (0..rn_cur)
                        .map(|jj| {
                            let j = j0 + jj;
                            let b_blk = if b_t {
                                add(&c32((j * rk) as i64), &kk)
                            } else {
                                add(&mul(&kk, &c32(rn as i64)), &c32(j as i64))
                            };
                            mul(&b_blk, &c32(rb as i64))
                        })
                        .collect();
                    let n_c = (rm_cur * rn_cur * m * n_vecs) as usize;
                    let mut c_vecs = Vec::with_capacity(n_c);
                    for idx in 0..n_c {
                        let off = c32((idx as u32 * vec_lanes) as i64);
                        c_vecs.push(self.mem_load(&c_tmp, &off, vec_lanes, None));
                    }
                    // Stream one K-slice `p` at a time: only `rn_cur * n_vecs` B
                    // vectors plus 1 broadcast A vector are live alongside `c_vecs`.
                    for p in 0..k {
                        let mut b_p = Vec::with_capacity((rn_cur * n_vecs) as usize);
                        for jj in 0..rn_cur {
                            let b_base = &b_bases[jj as usize];
                            for v in 0..n_vecs {
                                let bv = if vec_lanes == 1 {
                                    let off = add(b_base, &c32((v * k + p) as i64));
                                    self.mem_load(&b_buf, &off, 1, None)
                                } else {
                                    let lanes: smallvec::SmallVec<[Arc<UOp>; 16]> = (0..vec_lanes)
                                        .map(|l| {
                                            let off = add(b_base, &c32(((v * vec_lanes + l) * k + p) as i64));
                                            self.mem_load(&b_buf, &off, 1, None)
                                        })
                                        .collect();
                                    UOp::stack(lanes.into_iter().collect())
                                };
                                let bv = if needs_cast { bv.cast(vc_scalar_dtype.clone()) } else { bv };
                                b_p.push(bv);
                            }
                        }
                        for ii in 0..rm_cur {
                            let a_base = &a_bases[ii as usize];
                            for r in 0..m {
                                let a_off = add(a_base, &c32((r * k + p) as i64));
                                let a_elem = self.mem_load(&a_buf, &a_off, 1, None);
                                let a_elem = if needs_cast { a_elem.cast(vc_scalar_dtype.clone()) } else { a_elem };
                                let a_splat = self.splat_vec(a_elem, vec_lanes);
                                for jj in 0..rn_cur {
                                    for v in 0..n_vecs {
                                        let idx = (((ii * rn_cur + jj) * m + r) * n_vecs + v) as usize;
                                        let bv = &b_p[(jj * n_vecs + v) as usize];
                                        c_vecs[idx] = UOp::try_mulacc(a_splat.clone(), bv.clone(), c_vecs[idx].clone())
                                            .expect("cpu simd fma");
                                    }
                                }
                            }
                        }
                    }
                    for (idx, vec) in c_vecs.into_iter().enumerate() {
                        let off = c32((idx as u32 * vec_lanes) as i64);
                        self.mem_store_wide(&c_tmp, &off, vec_lanes, vec);
                    }
                    self.close_range(kk);
                    let mut tmp_off = 0i64;
                    for ii in 0..rm_cur {
                        for jj in 0..rn_cur {
                            let c_base = ((i0 + ii) * rn + (j0 + jj)) * rc;
                            for r in 0..m {
                                for v in 0..n_vecs {
                                    let off = c32((c_base + r * n + v * vec_lanes) as i64);
                                    let val = self.mem_load(&c_tmp, &c32(tmp_off), vec_lanes, None);
                                    self.mem_store_wide(&dst_buf, &off, vec_lanes, val);
                                    tmp_off += vec_lanes as i64;
                                }
                            }
                        }
                    }
                    j0 += rn_cur;
                }
                i0 += rm_cur;
            }
            self.slots.retain(|&(id, _), _| id != dst_buf.id);
            return;
        }

        // Load all accumulator vectors once before the reduction loop.
        let mut c_vecs = Vec::with_capacity((rm * rn * m * n_vecs) as usize);
        for i in 0..rm {
            for j in 0..rn {
                let c_base = (i * rn + j) * rc;
                for r in 0..m {
                    for v in 0..n_vecs {
                        let reg = c_base + r * n + v * vec_lanes;
                        c_vecs.push(self.reg_load_vec(acc, reg, vec_lanes));
                    }
                }
            }
        }

        let total_nv = (rn * n_vecs) as usize;
        for kk in 0..rk {
            // Stream one K-slice `p` at a time to keep live SIMD registers bounded.
            for p in 0..k {
                let mut b_p = Vec::with_capacity(total_nv);
                for j in 0..rn {
                    let b_base = block_b(j, kk) * rb;
                    for v in 0..n_vecs {
                        let bv = if vec_lanes == 1 {
                            self.reg_load(b, b_base + v * k + p)
                        } else {
                            let lanes: smallvec::SmallVec<[Arc<UOp>; 16]> = (0..vec_lanes)
                                .map(|l| self.reg_load(b, b_base + (v * vec_lanes + l) * k + p))
                                .collect();
                            UOp::stack(lanes.into_iter().collect())
                        };
                        let bv = if needs_cast { bv.cast(vc_scalar_dtype.clone()) } else { bv };
                        b_p.push(bv);
                    }
                }
                for i in 0..rm {
                    let a_base = block_a(i, kk) * ra;
                    for r in 0..m {
                        let a_elem = self.reg_load(a, a_base + r * k + p);
                        let a_elem = if needs_cast { a_elem.cast(vc_scalar_dtype.clone()) } else { a_elem };
                        let a_splat = self.splat_vec(a_elem, vec_lanes);
                        for j in 0..rn {
                            for v in 0..n_vecs {
                                let idx = (((i * rn + j) * m + r) * n_vecs + v) as usize;
                                let bv = &b_p[(j * n_vecs + v) as usize];
                                c_vecs[idx] = UOp::try_mulacc(a_splat.clone(), bv.clone(), c_vecs[idx].clone())
                                    .expect("cpu simd fma");
                            }
                        }
                    }
                }
            }
        }

        // Store all accumulator vectors back once.
        let mut idx = 0usize;
        for i in 0..rm {
            for j in 0..rn {
                let c_base = (i * rn + j) * rc;
                for r in 0..m {
                    for v in 0..n_vecs {
                        let reg = c_base + r * n + v * vec_lanes;
                        self.reg_store_vec(dst, reg, vec_lanes, c_vecs[idx].clone());
                        idx += 1;
                    }
                }
            }
        }
    }

    /// Native hardware dot-product contraction path for ARM NEON (`sdot` /
    /// `bfdot`) and x86_64 AVX-512 (`vdpbf16ps` / `vpdpbusd`).
    #[allow(clippy::too_many_arguments)]
    fn cpu_simd_dot_mma(
        &mut self,
        dst: ValId,
        acc: ValId,
        a: ValId,
        b: ValId,
        a_t: bool,
        b_t: bool,
        atom: &MmaAtom,
        issue: &Issue,
        rk: u32,
        kind: CpuDotKind,
    ) {
        let [rm, rn] = issue.c.reps;
        let (m, n, k) = (atom.m, atom.n, atom.k);
        let (ra, rb, rc) = (issue.a.frag_regs(), issue.b.frag_regs(), issue.c.frag_regs());
        let dot_lanes = kind.dot_lanes();
        let k_step = kind.k_step();
        let k_groups = k / k_step;
        let elem_bytes = kind.elem_bytes();
        let n_vecs = n / dot_lanes;
        let vc_scalar_dtype = DType::Scalar(self.value(dst).dtype);

        let simd_regs = u32::from(self.low.device.target.cpu_info().map_or(16, |c| c.simd_regs));
        let tile_vecs = (m * n_vecs).max(1);
        let max_tiles = ((simd_regs * 3 / 4).max(4) / tile_vecs).max(1);
        let (rm_c, rn_c) = choose_simd_microtile(rm, rn, max_tiles);

        let a_buf = self.reg_buf(a);
        let b_buf = self.reg_buf(b);
        let acc_buf = self.reg_buf(acc);
        let dst_buf = self.reg_buf(dst);

        let c_tmp_elems = (rm_c * rn_c * m * n) as usize;
        let c_tmp = UOp::committed_buffer(self.reg_slot, c_tmp_elems, vc_scalar_dtype, AddrSpace::Reg);
        self.reg_slot += 1;
        let c_tmp = self.hoist(c_tmp);

        let b_bias_tmp = (kind == CpuDotKind::Avx512Vnni).then(|| {
            let buf = UOp::committed_buffer(self.reg_slot, (rn_c * n) as usize, DType::Int32, AddrSpace::Reg);
            self.reg_slot += 1;
            self.hoist(buf)
        });

        let mut i0 = 0u32;
        while i0 < rm {
            let rm_cur = (rm - i0).min(rm_c);
            let mut j0 = 0u32;
            while j0 < rn {
                let rn_cur = (rn - j0).min(rn_c);
                let mut tmp_off = 0i64;
                for ii in 0..rm_cur {
                    for jj in 0..rn_cur {
                        let c_base = ((i0 + ii) * rn + (j0 + jj)) * rc;
                        for r in 0..m {
                            for v in 0..n_vecs {
                                let off = c32((c_base + r * n + v * dot_lanes) as i64);
                                let val = self.mem_load(&acc_buf, &off, dot_lanes, None);
                                self.mem_store_wide(&c_tmp, &c32(tmp_off), dot_lanes, val);
                                tmp_off += dot_lanes as i64;
                            }
                        }
                    }
                }

                if let Some(ref bias_buf) = b_bias_tmp {
                    let zero_v = self.splat_const(ScalarDType::Int32, ConstValue::Int(0), dot_lanes);
                    for bidx in 0..(rn_cur * n_vecs) {
                        self.mem_store_wide(bias_buf, &c32((bidx * dot_lanes) as i64), dot_lanes, zero_v.clone());
                    }
                }

                let kk_range = (rk > 1).then(|| self.open_range(c32(rk as i64)));
                let kk = kk_range.clone().unwrap_or_else(|| c32(0));

                let mut deps = smallvec::SmallVec::new();
                let c_dep = deps.len();
                deps.push(self.access(&c_tmp, &c32(0), 1));
                let bias_dep = b_bias_tmp.as_ref().map(|bias_buf| {
                    let idx = deps.len();
                    deps.push(self.access(bias_buf, &c32(0), 1));
                    idx
                });
                let mut a_deps = Vec::with_capacity(rm_cur as usize);
                for ii in 0..rm_cur {
                    let i = i0 + ii;
                    let a_blk = if a_t {
                        add(&mul(&kk, &c32(rm as i64)), &c32(i as i64))
                    } else {
                        add(&c32((i * rk) as i64), &kk)
                    };
                    let a_base = mul(&a_blk, &c32(ra as i64));
                    a_deps.push(deps.len());
                    deps.push(self.access(&a_buf, &a_base, 1));
                }
                let mut b_deps = Vec::with_capacity(rn_cur as usize);
                for jj in 0..rn_cur {
                    let j = j0 + jj;
                    let b_blk = if b_t {
                        add(&c32((j * rk) as i64), &kk)
                    } else {
                        add(&mul(&kk, &c32(rn as i64)), &c32(j as i64))
                    };
                    let b_base = mul(&b_blk, &c32(rb as i64));
                    b_deps.push(deps.len());
                    deps.push(self.access(&b_buf, &b_base, 1));
                }

                let t = self.next_tag();
                let c_elem_ty = kind.c_elem_ty();
                let c_vec_ty = kind.c_vec_ty();
                let op_vec_ty = kind.op_vec_ty();
                let intr = kind.intrinsic();
                let n_c = (rm_cur * rn_cur * m * n_vecs) as usize;
                let n_b = (rn_cur * n_vecs) as usize;
                let mut code = String::from(kind.header());

                // Load accumulators into SSA registers.
                for idx in 0..n_c {
                    let off = idx as u32 * dot_lanes;
                    let _ = writeln!(
                        code,
                        "%cp{t}_{idx} = getelementptr inbounds {c_elem_ty}, ptr {{{c_dep}}}, i64 {off}\n\
                         %c{t}_{idx}_0 = load {c_vec_ty}, ptr %cp{t}_{idx}, align 4"
                    );
                }
                if let Some(bd) = bias_dep {
                    for bidx in 0..n_b {
                        let off = bidx as u32 * dot_lanes;
                        let _ = writeln!(
                            code,
                            "%bsp{t}_{bidx} = getelementptr inbounds i32, ptr {{{bd}}}, i64 {off}\n\
                             %bs{t}_{bidx}_0 = load <16 x i32>, ptr %bsp{t}_{bidx}, align 4"
                        );
                    }
                }

                // For bf16 `k == 4`, load the two contiguous 32-bit word vectors
                // per `(jj, v)` once and deinterleave even/odd pairs (`uzp1`/`uzp2`
                // on NEON, `vpermi2d` on AVX-512) for `g = 0, 1`.
                let bf16_k4_uzp = matches!(kind, CpuDotKind::NeonBfdot | CpuDotKind::Avx512Bf16) && k == 4;
                if bf16_k4_uzp {
                    let half_bytes = dot_lanes * 4;
                    for jj in 0..rn_cur {
                        let bd = b_deps[jj as usize];
                        for v in 0..n_vecs {
                            let bidx = (jj * n_vecs + v) as usize;
                            let byte_off0 = v * dot_lanes * k * elem_bytes;
                            let byte_off1 = byte_off0 + half_bytes;
                            let _ = writeln!(
                                code,
                                "%blp0_{t}_{bidx} = getelementptr inbounds i8, ptr {{{bd}}}, i64 {byte_off0}\n\
                                 %bl0_{t}_{bidx} = load <{dot_lanes} x i32>, ptr %blp0_{t}_{bidx}, align 2\n\
                                 %blp1_{t}_{bidx} = getelementptr inbounds i8, ptr {{{bd}}}, i64 {byte_off1}\n\
                                 %bl1_{t}_{bidx} = load <{dot_lanes} x i32>, ptr %blp1_{t}_{bidx}, align 2"
                            );
                        }
                    }
                }

                for g in 0..k_groups {
                    let next = g + 1;
                    // Materialize B vectors for this K-group.
                    for jj in 0..rn_cur {
                        let bd = b_deps[jj as usize];
                        for v in 0..n_vecs {
                            let bidx = (jj * n_vecs + v) as usize;
                            if bf16_k4_uzp {
                                let mask = match (dot_lanes, g) {
                                    (4, 0) => "<i32 0, i32 2, i32 4, i32 6>",
                                    (4, 1) => "<i32 1, i32 3, i32 5, i32 7>",
                                    (16, 0) => {
                                        "<i32 0, i32 2, i32 4, i32 6, i32 8, i32 10, i32 12, i32 14, \
                                         i32 16, i32 18, i32 20, i32 22, i32 24, i32 26, i32 28, i32 30>"
                                    }
                                    (16, 1) => {
                                        "<i32 1, i32 3, i32 5, i32 7, i32 9, i32 11, i32 13, i32 15, \
                                         i32 17, i32 19, i32 21, i32 23, i32 25, i32 27, i32 29, i32 31>"
                                    }
                                    _ => unreachable!(),
                                };
                                let _ = writeln!(
                                    code,
                                    "%bw{t}_{bidx}_{g} = shufflevector <{dot_lanes} x i32> %bl0_{t}_{bidx}, <{dot_lanes} x i32> %bl1_{t}_{bidx}, <{dot_lanes} x i32> {mask}\n\
                                     %bv{t}_{bidx}_{g} = bitcast <{dot_lanes} x i32> %bw{t}_{bidx}_{g} to {op_vec_ty}"
                                );
                            } else if k == k_step {
                                let byte_off = v * dot_lanes * k * elem_bytes;
                                let _ = writeln!(
                                    code,
                                    "%bvp{t}_{bidx}_{g} = getelementptr inbounds i8, ptr {{{bd}}}, i64 {byte_off}\n\
                                     %bv{t}_{bidx}_{g} = load {op_vec_ty}, ptr %bvp{t}_{bidx}_{g}, align {elem_bytes}"
                                );
                            } else {
                                // General strided gather of `dot_lanes` 32-bit K-slices.
                                for l in 0..dot_lanes {
                                    let byte_off = ((v * dot_lanes + l) * k + g * k_step) * elem_bytes;
                                    let prev_vec = if l == 0 {
                                        "poison".to_string()
                                    } else {
                                        format!("%bg{t}_{bidx}_{g}_{}", l - 1)
                                    };
                                    let _ = writeln!(
                                        code,
                                        "%bgp{t}_{bidx}_{g}_{l} = getelementptr inbounds i8, ptr {{{bd}}}, i64 {byte_off}\n\
                                         %bge{t}_{bidx}_{g}_{l} = load i32, ptr %bgp{t}_{bidx}_{g}_{l}, align {elem_bytes}\n\
                                         %bg{t}_{bidx}_{g}_{l} = insertelement <{dot_lanes} x i32> {prev_vec}, i32 %bge{t}_{bidx}_{g}_{l}, i32 {l}"
                                    );
                                }
                                let packed = format!("%bg{t}_{bidx}_{g}_{}", dot_lanes - 1);
                                if kind == CpuDotKind::Avx512Vnni {
                                    let _ =
                                        writeln!(code, "%bv{t}_{bidx}_{g} = add <16 x i32> {packed}, zeroinitializer");
                                } else {
                                    let _ = writeln!(
                                        code,
                                        "%bv{t}_{bidx}_{g} = bitcast <{dot_lanes} x i32> {packed} to {op_vec_ty}"
                                    );
                                }
                            }
                            if kind == CpuDotKind::Avx512Vnni {
                                let _ = writeln!(
                                    code,
                                    "%bs{t}_{bidx}_{next} = call <16 x i32> {intr}(<16 x i32> %bs{t}_{bidx}_{g}, <16 x i32> {AVX512_VNNI_SIGN_FLIP_VEC}, <16 x i32> %bv{t}_{bidx}_{g})"
                                );
                            }
                        }
                    }

                    // Stream A rows one 32-bit K-slice at a time and accumulate.
                    for ii in 0..rm_cur {
                        let ad = a_deps[ii as usize];
                        for r in 0..m {
                            let byte_off = (r * k + g * k_step) * elem_bytes;
                            let _ = writeln!(
                                code,
                                "%ap{t}_{ii}_{r}_{g} = getelementptr inbounds i8, ptr {{{ad}}}, i64 {byte_off}\n\
                                 %aw{t}_{ii}_{r}_{g} = load i32, ptr %ap{t}_{ii}_{r}_{g}, align {elem_bytes}"
                            );
                            let word_val = if kind == CpuDotKind::Avx512Vnni {
                                let _ = writeln!(
                                    code,
                                    "%awu{t}_{ii}_{r}_{g} = xor i32 %aw{t}_{ii}_{r}_{g}, {AVX512_VNNI_SIGN_FLIP_I32}"
                                );
                                format!("%awu{t}_{ii}_{r}_{g}")
                            } else {
                                format!("%aw{t}_{ii}_{r}_{g}")
                            };
                            let _ = writeln!(
                                code,
                                "%ai{t}_{ii}_{r}_{g} = insertelement <{dot_lanes} x i32> poison, i32 {word_val}, i32 0\n\
                                 %as{t}_{ii}_{r}_{g} = shufflevector <{dot_lanes} x i32> %ai{t}_{ii}_{r}_{g}, <{dot_lanes} x i32> poison, <{dot_lanes} x i32> zeroinitializer"
                            );
                            let a_op = if kind == CpuDotKind::Avx512Vnni {
                                format!("%as{t}_{ii}_{r}_{g}")
                            } else {
                                let _ = writeln!(
                                    code,
                                    "%av{t}_{ii}_{r}_{g} = bitcast <{dot_lanes} x i32> %as{t}_{ii}_{r}_{g} to {op_vec_ty}"
                                );
                                format!("%av{t}_{ii}_{r}_{g}")
                            };
                            for jj in 0..rn_cur {
                                for v in 0..n_vecs {
                                    let idx = (((ii * rn_cur + jj) * m + r) * n_vecs + v) as usize;
                                    let bidx = (jj * n_vecs + v) as usize;
                                    let _ = writeln!(
                                        code,
                                        "%c{t}_{idx}_{next} = call {c_vec_ty} {intr}({c_vec_ty} %c{t}_{idx}_{g}, {op_vec_ty} {a_op}, {op_vec_ty} %bv{t}_{bidx}_{g})"
                                    );
                                }
                            }
                        }
                    }
                }

                // Store updated accumulators (and VNNI bias) back to stack temporaries.
                for idx in 0..n_c {
                    let _ = writeln!(code, "store {c_vec_ty} %c{t}_{idx}_{k_groups}, ptr %cp{t}_{idx}, align 4");
                }
                if bias_dep.is_some() {
                    for bidx in 0..n_b {
                        let _ =
                            writeln!(code, "store <16 x i32> %bs{t}_{bidx}_{k_groups}, ptr %bsp{t}_{bidx}, align 4");
                    }
                }

                self.push(UOp::custom(deps, code, DType::Void).rtag(Some(smallvec![t as usize])));
                if let Some(kk_range) = kk_range {
                    self.close_range(kk_range);
                }

                let b_biases: Vec<Arc<UOp>> = match b_bias_tmp {
                    Some(ref bias_buf) => (0..(rn_cur * n_vecs))
                        .map(|bidx| self.mem_load(bias_buf, &c32((bidx * dot_lanes) as i64), dot_lanes, None))
                        .collect(),
                    None => Vec::new(),
                };
                let mut tmp_off = 0i64;
                for ii in 0..rm_cur {
                    for jj in 0..rn_cur {
                        let c_base = ((i0 + ii) * rn + (j0 + jj)) * rc;
                        for r in 0..m {
                            for v in 0..n_vecs {
                                let off = c32((c_base + r * n + v * dot_lanes) as i64);
                                let mut val = self.mem_load(&c_tmp, &c32(tmp_off), dot_lanes, None);
                                if !b_biases.is_empty() {
                                    let bidx = (jj * n_vecs + v) as usize;
                                    val = self.vec_sub(&val, &b_biases[bidx], ScalarDType::Int32, dot_lanes);
                                }
                                self.mem_store_wide(&dst_buf, &off, dot_lanes, val);
                                tmp_off += dot_lanes as i64;
                            }
                        }
                    }
                }
                j0 += rn_cur;
            }
            i0 += rm_cur;
        }
        self.slots.retain(|&(id, _), _| id != dst_buf.id);
    }

    fn packed_simd_op(&self, a: ValId, dst: ValId, atom: &MmaAtom, vec_lanes: u32) -> PackedSimdOp {
        let va_dtype = self.value(a).dtype;
        let vc_dtype = self.value(dst).dtype;
        if let Some(cpu) = self.low.device.target.cpu_info() {
            match (cpu.arch, va_dtype, vc_dtype) {
                (CpuArchKind::AArch64, ScalarDType::Int8, ScalarDType::Int32)
                    if cpu.dotprod_i8 && atom.n.is_multiple_of(4) && atom.k.is_multiple_of(4) =>
                {
                    return PackedSimdOp::Dot(CpuDotKind::NeonSdot);
                }
                (CpuArchKind::AArch64, ScalarDType::BFloat16, ScalarDType::Float32)
                    if cpu.native_bf16 && atom.n.is_multiple_of(4) && atom.k.is_multiple_of(2) =>
                {
                    return PackedSimdOp::Dot(CpuDotKind::NeonBfdot);
                }
                (CpuArchKind::X86_64, ScalarDType::Int8, ScalarDType::Int32)
                    if cpu.simd_bytes == 64
                        && cpu.dotprod_i8
                        && atom.n.is_multiple_of(16)
                        && atom.k.is_multiple_of(4) =>
                {
                    return PackedSimdOp::Dot(CpuDotKind::Avx512Vnni);
                }
                (CpuArchKind::X86_64, ScalarDType::BFloat16, ScalarDType::Float32)
                    if cpu.simd_bytes == 64
                        && cpu.native_bf16
                        && atom.n.is_multiple_of(16)
                        && atom.k.is_multiple_of(2) =>
                {
                    return PackedSimdOp::Dot(CpuDotKind::Avx512Bf16);
                }
                _ => {}
            }
        }
        match vc_dtype {
            ScalarDType::Int32 => PackedSimdOp::MulAddI32 { lanes: vec_lanes },
            _ => PackedSimdOp::FmaF32 { src: va_dtype, lanes: vec_lanes },
        }
    }

    /// High-throughput direct-packed CPU SIMD contraction over pre-packed
    /// `A_pack [gm, bm, k]` and `B_pack [halves * gn, k / k_step, bn, k_step]`.
    ///
    /// Emits a pure-SSA 4×-unrolled inner K-loop where every accumulator vector
    /// stays in an SSA `phi` register for the entire `0..k_steps` reduction —
    /// zero stack spills, zero operand shuffles, zero `Smem` staging.
    #[allow(clippy::too_many_arguments)]
    fn cpu_simd_packed_mma(
        &mut self,
        dst: ValId,
        acc: ValId,
        a: ValId,
        b: ValId,
        atom: &MmaAtom,
        issue: &Issue,
        vec_lanes: u32,
    ) {
        let op = self.packed_simd_op(a, dst, atom, vec_lanes);
        let va_dtype = self.value(a).dtype;
        debug_assert_eq!(
            op.k_step() as usize,
            simd_pack_k_step(&self.low.device.target, va_dtype),
            "packed SIMD emitter k_step must match simd_pack_k_step"
        );

        let (Place::Global { param: pa, offset: a_off, .. }, Place::Global { param: pb, offset: b_off, .. }) =
            (self.value(a).place.clone(), self.value(b).place.clone())
        else {
            unreachable!("packed SIMD operands are global views");
        };
        let a_buf = self.params[pa.index()].clone();
        let b_buf = self.params[pb.index()].clone();
        let a_base = self.sc(a_off);
        let b_base = self.sc(b_off);

        let is_zero_acc = self.zero_tiles.contains(&acc);
        let acc_buf = (!is_zero_acc).then(|| self.reg_buf(acc));
        let dst_buf = self.reg_buf(dst);

        let [rm, rn] = issue.c.reps;
        let (am, an, rc) = (atom.m, atom.n, issue.c.frag_regs());
        let bm = rm * am;
        let bn = rn * an;
        let k = self.value(a).shape.cols as u32;
        let k_step = op.k_step();
        let k_steps = k / k_step;
        let lanes = op.lanes();
        let elem_bytes = op.elem_bytes();
        let n_vecs_total = bn / lanes;

        let cpu = self.low.device.target.cpu_info();
        let simd_regs = u32::from(cpu.map_or(16, |c| c.simd_regs));
        let max_acc_vecs = (simd_regs * 3 / 4).max(4);
        let unroll = if simd_regs >= 32 {
            4u32
        } else if n_vecs_total >= 2 {
            2u32
        } else {
            1u32
        };
        let k_main = (k_steps / unroll) * unroll;
        let k_rem = k_steps - k_main;
        let is_vnni = matches!(op, PackedSimdOp::Dot(CpuDotKind::Avx512Vnni));

        // Choose micro-tile `(bm_c, nv_c)` in output rows × N-vectors so every
        // accumulator fits in architectural SIMD registers in ONE pass whenever
        // possible (e.g. `12 × 2 = 24` ZMMs on AVX-512, `12 × 2 = 24` Q-regs on
        // NEON, `12 × 1 = 12` YMMs on AVX2).
        let (bm_c, nv_c) = if bm * n_vecs_total <= max_acc_vecs {
            (bm, n_vecs_total)
        } else {
            let nv_c = n_vecs_total.min((max_acc_vecs / 4).max(1));
            let bm_c = bm.min((max_acc_vecs / nv_c).max(1));
            (bm_c, nv_c)
        };

        let c_elem_ty = op.c_elem_ty();
        let c_vec_ty = op.c_vec_ty();
        let header = op.header(cpu);
        let a_row_bytes = u64::from(k) * u64::from(elem_bytes);
        let b_step_bytes = u64::from(bn) * u64::from(k_step) * u64::from(elem_bytes);
        let a_step_bytes = u64::from(k_step) * u64::from(elem_bytes);
        let b_align = (lanes * k_step * elem_bytes).min(64);
        let a_align = (k_step * elem_bytes).min(4);

        let tiled_c_off = |row: u32, col: u32| -> u32 {
            let rep_m = row / am;
            let local_r = row % am;
            let rep_n = col / an;
            let local_c = col % an;
            (rep_m * rn + rep_n) * rc + local_r * an + local_c
        };

        let mut r0 = 0u32;
        while r0 < bm {
            let bm_cur = (bm - r0).min(bm_c);
            let mut v0 = 0u32;
            while v0 < n_vecs_total {
                let nv_cur = (n_vecs_total - v0).min(nv_c);
                let n_c = (bm_cur * nv_cur) as usize;

                let a_off_tile = add(&a_base, &c32((r0 * k) as i64));
                let b_off_tile = add(&b_base, &c32((v0 * lanes * k_step) as i64));
                let a_ptr = self.ro_ptr(&a_buf, &a_off_tile);
                let b_ptr = self.ro_ptr(&b_buf, &b_off_tile);
                let dst_ptr = self.access(&dst_buf, &c32(0), 1);

                let mut deps = smallvec![a_ptr, b_ptr, dst_ptr];
                if let Some(ref acc_buf) = acc_buf {
                    deps.push(self.access(acc_buf, &c32(0), 1));
                }

                let t = self.next_tag();
                let mut code = header.clone();
                let _ = writeln!(code, "br label %pk_entry_{t}\npk_entry_{t}:");

                // Load initial accumulators (or bind zeroinitializer directly when `acc` is elided Fill(0)).
                if acc_buf.is_some() {
                    for rr in 0..bm_cur {
                        for vv in 0..nv_cur {
                            let idx = (rr * nv_cur + vv) as usize;
                            let off = tiled_c_off(r0 + rr, (v0 + vv) * lanes);
                            let _ = writeln!(
                                code,
                                "%ap_init_{t}_{idx} = getelementptr inbounds {c_elem_ty}, ptr {{3}}, i64 {off}\n\
                                 %cinit_{t}_{idx} = load {c_vec_ty}, ptr %ap_init_{t}_{idx}, align 4"
                            );
                        }
                    }
                }

                let (final_c_sfx, final_bs_sfx, tail_ap, tail_bp) = if k_main > 0 {
                    let _ = writeln!(
                        code,
                        "br label %pk_loop_{t}\n\
                         pk_loop_{t}:\n\
                         %ks_{t} = phi i64 [ 0, %pk_entry_{t} ], [ %ks_next_{t}, %pk_loop_{t} ]\n\
                         %ap_{t} = phi ptr [ {{0}}, %pk_entry_{t} ], [ %ap_next_{t}, %pk_loop_{t} ]\n\
                         %bp_{t} = phi ptr [ {{1}}, %pk_entry_{t} ], [ %bp_next_{t}, %pk_loop_{t} ]"
                    );
                    for idx in 0..n_c {
                        let init =
                            if acc_buf.is_some() { format!("%cinit_{t}_{idx}") } else { "zeroinitializer".to_string() };
                        let _ = writeln!(
                            code,
                            "%c_{t}_{idx}_0 = phi {c_vec_ty} [ {init}, %pk_entry_{t} ], [ %c_{t}_{idx}_{unroll}, %pk_loop_{t} ]"
                        );
                    }
                    if is_vnni {
                        for vv in 0..nv_cur {
                            let _ = writeln!(
                                code,
                                "%bs_{t}_{vv}_0 = phi <16 x i32> [ zeroinitializer, %pk_entry_{t} ], [ %bs_{t}_{vv}_{unroll}, %pk_loop_{t} ]"
                            );
                        }
                    }
                    for u in 0..unroll {
                        emit_packed_simd_step(
                            &mut code,
                            op,
                            t,
                            &format!("m{u}"),
                            &format!("{u}"),
                            &format!("{}", u + 1),
                            &format!("%ap_{t}"),
                            &format!("%bp_{t}"),
                            u64::from(u) * a_step_bytes,
                            u64::from(u) * b_step_bytes,
                            bm_cur,
                            nv_cur,
                            a_row_bytes,
                            b_align,
                            a_align,
                        );
                    }
                    let _ = writeln!(
                        code,
                        "%ks_next_{t} = add nuw nsw i64 %ks_{t}, {unroll}\n\
                         %ap_next_{t} = getelementptr inbounds i8, ptr %ap_{t}, i64 {}\n\
                         %bp_next_{t} = getelementptr inbounds i8, ptr %bp_{t}, i64 {}\n\
                         %cond_{t} = icmp slt i64 %ks_next_{t}, {k_main}\n\
                         br i1 %cond_{t}, label %pk_loop_{t}, label %pk_exit_{t}\n\
                         pk_exit_{t}:",
                        u64::from(unroll) * a_step_bytes,
                        u64::from(unroll) * b_step_bytes,
                    );
                    (unroll.to_string(), unroll.to_string(), format!("%ap_next_{t}"), format!("%bp_next_{t}"))
                } else {
                    // `k_steps < 4`: straight-line unrolled remainder from initial values.
                    for idx in 0..n_c {
                        let init =
                            if acc_buf.is_some() { format!("%cinit_{t}_{idx}") } else { "zeroinitializer".to_string() };
                        let _ = writeln!(
                            code,
                            "%c_{t}_{idx}_0 = select i1 true, {c_vec_ty} {init}, {c_vec_ty} zeroinitializer"
                        );
                    }
                    if is_vnni {
                        for vv in 0..nv_cur {
                            let _ = writeln!(
                                code,
                                "%bs_{t}_{vv}_0 = select i1 true, <16 x i32> zeroinitializer, <16 x i32> zeroinitializer"
                            );
                        }
                    }
                    ("0".to_string(), "0".to_string(), "{0}".to_string(), "{1}".to_string())
                };

                let (mut cur_c_sfx, mut cur_bs_sfx) = (final_c_sfx, final_bs_sfx);
                for u in 0..k_rem {
                    let next_sfx = format!("r{}", u + 1);
                    emit_packed_simd_step(
                        &mut code,
                        op,
                        t,
                        &format!("r{u}"),
                        &cur_c_sfx,
                        &next_sfx,
                        &tail_ap,
                        &tail_bp,
                        u64::from(u) * a_step_bytes,
                        u64::from(u) * b_step_bytes,
                        bm_cur,
                        nv_cur,
                        a_row_bytes,
                        b_align,
                        a_align,
                    );
                    cur_c_sfx = next_sfx.clone();
                    cur_bs_sfx = next_sfx;
                }

                // Store final accumulators (with one-shot VNNI bias subtraction) to `dst_buf`.
                for rr in 0..bm_cur {
                    for vv in 0..nv_cur {
                        let idx = (rr * nv_cur + vv) as usize;
                        let off = tiled_c_off(r0 + rr, (v0 + vv) * lanes);
                        let val_name = if is_vnni {
                            let _ = writeln!(
                                code,
                                "%cf_{t}_{idx} = sub <16 x i32> %c_{t}_{idx}_{cur_c_sfx}, %bs_{t}_{vv}_{cur_bs_sfx}"
                            );
                            format!("%cf_{t}_{idx}")
                        } else {
                            format!("%c_{t}_{idx}_{cur_c_sfx}")
                        };
                        let _ = writeln!(
                            code,
                            "%dp_{t}_{idx} = getelementptr inbounds {c_elem_ty}, ptr {{2}}, i64 {off}\n\
                             store {c_vec_ty} {val_name}, ptr %dp_{t}_{idx}, align 4"
                        );
                    }
                }

                self.push(UOp::custom(deps, code, DType::Void).rtag(Some(smallvec![t as usize])));
                v0 += nv_cur;
            }
            r0 += bm_cur;
        }
        self.slots.retain(|&(id, _), _| id != dst_buf.id);
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_packed_simd_step(
    code: &mut String,
    op: PackedSimdOp,
    t: u64,
    step: &str,
    prev: &str,
    next: &str,
    ap_ptr: &str,
    bp_ptr: &str,
    a_step_byte_off: u64,
    b_step_byte_off: u64,
    bm_cur: u32,
    nv_cur: u32,
    a_row_bytes: u64,
    b_align: u32,
    a_align: u32,
) {
    let lanes = op.lanes();
    let k_step = op.k_step();
    let elem_bytes = op.elem_bytes();
    let vec_bytes = u64::from(lanes) * u64::from(k_step) * u64::from(elem_bytes);

    // 1. Load linear pre-packed B vectors (zero shuffles, zero gathers).
    for vv in 0..nv_cur {
        let b_off = b_step_byte_off + u64::from(vv) * vec_bytes;
        let _ = writeln!(code, "%bp_{t}_{step}_{vv} = getelementptr inbounds i8, ptr {bp_ptr}, i64 {b_off}");
        match op {
            PackedSimdOp::Dot(kind) => match kind {
                CpuDotKind::Avx512Vnni => {
                    let _ = writeln!(
                        code,
                        "%bv_{t}_{step}_{vv} = load <16 x i32>, ptr %bp_{t}_{step}_{vv}, align {b_align}\n\
                         %bs_{t}_{vv}_{next} = call <16 x i32> @llvm.x86.avx512.vpdpbusd.512(<16 x i32> %bs_{t}_{vv}_{prev}, <16 x i32> {AVX512_VNNI_SIGN_FLIP_VEC}, <16 x i32> %bv_{t}_{step}_{vv})"
                    );
                }
                CpuDotKind::Avx512Bf16 | CpuDotKind::NeonBfdot | CpuDotKind::NeonSdot => {
                    let op_vec_ty = kind.op_vec_ty();
                    let _ = writeln!(
                        code,
                        "%bw_{t}_{step}_{vv} = load <{lanes} x i32>, ptr %bp_{t}_{step}_{vv}, align {b_align}\n\
                         %bv_{t}_{step}_{vv} = bitcast <{lanes} x i32> %bw_{t}_{step}_{vv} to {op_vec_ty}"
                    );
                }
            },
            PackedSimdOp::FmaF32 { src, lanes } => match src {
                ScalarDType::Float32 => {
                    let _ = writeln!(
                        code,
                        "%bv_{t}_{step}_{vv} = load <{lanes} x float>, ptr %bp_{t}_{step}_{vv}, align {b_align}"
                    );
                }
                ScalarDType::Float16 => {
                    let _ = writeln!(
                        code,
                        "%br_{t}_{step}_{vv} = load <{lanes} x half>, ptr %bp_{t}_{step}_{vv}, align {b_align}\n\
                         %bv_{t}_{step}_{vv} = fpext <{lanes} x half> %br_{t}_{step}_{vv} to <{lanes} x float>"
                    );
                }
                ScalarDType::BFloat16 => {
                    let _ = writeln!(
                        code,
                        "%br_{t}_{step}_{vv} = load <{lanes} x bfloat>, ptr %bp_{t}_{step}_{vv}, align {b_align}\n\
                         %bv_{t}_{step}_{vv} = fpext <{lanes} x bfloat> %br_{t}_{step}_{vv} to <{lanes} x float>"
                    );
                }
                other => unreachable!("unsupported FmaF32 src dtype {other:?}"),
            },
            PackedSimdOp::MulAddI32 { lanes } => {
                let _ = writeln!(
                    code,
                    "%br_{t}_{step}_{vv} = load <{lanes} x i8>, ptr %bp_{t}_{step}_{vv}, align {b_align}\n\
                     %bv_{t}_{step}_{vv} = sext <{lanes} x i8> %br_{t}_{step}_{vv} to <{lanes} x i32>"
                );
            }
        }
    }

    // 2. Broadcast each A row's K-unit and issue outer-product accumulations.
    for rr in 0..bm_cur {
        let a_off = u64::from(rr) * a_row_bytes + a_step_byte_off;
        let _ = writeln!(code, "%ap_{t}_{step}_{rr} = getelementptr inbounds i8, ptr {ap_ptr}, i64 {a_off}");
        match op {
            PackedSimdOp::Dot(kind) => {
                let c_vec_ty = kind.c_vec_ty();
                let op_vec_ty = kind.op_vec_ty();
                let intr = kind.intrinsic();
                let _ = writeln!(code, "%aw_{t}_{step}_{rr} = load i32, ptr %ap_{t}_{step}_{rr}, align {a_align}");
                let word_val = if kind == CpuDotKind::Avx512Vnni {
                    let _ = writeln!(
                        code,
                        "%awu_{t}_{step}_{rr} = xor i32 %aw_{t}_{step}_{rr}, {AVX512_VNNI_SIGN_FLIP_I32}"
                    );
                    format!("%awu_{t}_{step}_{rr}")
                } else {
                    format!("%aw_{t}_{step}_{rr}")
                };
                let _ = writeln!(
                    code,
                    "%ai_{t}_{step}_{rr} = insertelement <{lanes} x i32> poison, i32 {word_val}, i32 0\n\
                     %as_{t}_{step}_{rr} = shufflevector <{lanes} x i32> %ai_{t}_{step}_{rr}, <{lanes} x i32> poison, <{lanes} x i32> zeroinitializer"
                );
                let a_op = if kind == CpuDotKind::Avx512Vnni {
                    format!("%as_{t}_{step}_{rr}")
                } else {
                    let _ = writeln!(
                        code,
                        "%av_{t}_{step}_{rr} = bitcast <{lanes} x i32> %as_{t}_{step}_{rr} to {op_vec_ty}"
                    );
                    format!("%av_{t}_{step}_{rr}")
                };
                for vv in 0..nv_cur {
                    let idx = (rr * nv_cur + vv) as usize;
                    let _ = writeln!(
                        code,
                        "%c_{t}_{idx}_{next} = call {c_vec_ty} {intr}({c_vec_ty} %c_{t}_{idx}_{prev}, {op_vec_ty} {a_op}, {op_vec_ty} %bv_{t}_{step}_{vv})"
                    );
                }
            }
            PackedSimdOp::FmaF32 { src, lanes } => {
                match src {
                    ScalarDType::Float32 => {
                        let _ = writeln!(code, "%af_{t}_{step}_{rr} = load float, ptr %ap_{t}_{step}_{rr}, align 4");
                    }
                    ScalarDType::Float16 => {
                        let _ = writeln!(
                            code,
                            "%ah_{t}_{step}_{rr} = load half, ptr %ap_{t}_{step}_{rr}, align 2\n\
                             %af_{t}_{step}_{rr} = fpext half %ah_{t}_{step}_{rr} to float"
                        );
                    }
                    ScalarDType::BFloat16 => {
                        let _ = writeln!(
                            code,
                            "%ah_{t}_{step}_{rr} = load bfloat, ptr %ap_{t}_{step}_{rr}, align 2\n\
                             %af_{t}_{step}_{rr} = fpext bfloat %ah_{t}_{step}_{rr} to float"
                        );
                    }
                    other => unreachable!("unsupported FmaF32 src dtype {other:?}"),
                }
                let _ = writeln!(
                    code,
                    "%ai_{t}_{step}_{rr} = insertelement <{lanes} x float> poison, float %af_{t}_{step}_{rr}, i32 0\n\
                     %av_{t}_{step}_{rr} = shufflevector <{lanes} x float> %ai_{t}_{step}_{rr}, <{lanes} x float> poison, <{lanes} x i32> zeroinitializer"
                );
                for vv in 0..nv_cur {
                    let idx = (rr * nv_cur + vv) as usize;
                    let _ = writeln!(
                        code,
                        "%c_{t}_{idx}_{next} = call <{lanes} x float> @llvm.fmuladd.v{lanes}f32(<{lanes} x float> %bv_{t}_{step}_{vv}, <{lanes} x float> %av_{t}_{step}_{rr}, <{lanes} x float> %c_{t}_{idx}_{prev})"
                    );
                }
            }
            PackedSimdOp::MulAddI32 { lanes } => {
                let _ = writeln!(
                    code,
                    "%ab_{t}_{step}_{rr} = load i8, ptr %ap_{t}_{step}_{rr}, align 1\n\
                     %ax_{t}_{step}_{rr} = sext i8 %ab_{t}_{step}_{rr} to i32\n\
                     %ai_{t}_{step}_{rr} = insertelement <{lanes} x i32> poison, i32 %ax_{t}_{step}_{rr}, i32 0\n\
                     %av_{t}_{step}_{rr} = shufflevector <{lanes} x i32> %ai_{t}_{step}_{rr}, <{lanes} x i32> poison, <{lanes} x i32> zeroinitializer"
                );
                for vv in 0..nv_cur {
                    let idx = (rr * nv_cur + vv) as usize;
                    let _ = writeln!(
                        code,
                        "%pm_{t}_{step}_{idx} = mul <{lanes} x i32> %av_{t}_{step}_{rr}, %bv_{t}_{step}_{vv}\n\
                         %c_{t}_{idx}_{next} = add <{lanes} x i32> %c_{t}_{idx}_{prev}, %pm_{t}_{step}_{idx}"
                    );
                }
            }
        }
    }
}
