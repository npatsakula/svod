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

use crate::atoms::MmaAtom;
use crate::ir::{Place, ValId};
use crate::layouts::Issue;

use super::super::*;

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

        // Size micro-tiles so accumulators occupy at most half the architectural
        // SIMD register file, leaving headroom for streamed A/B loads without
        // spilling on both 16-reg (AVX2) and 32-reg (NEON/AVX-512) CPUs.
        let simd_regs = u32::from(self.low.device.target.cpu_info().map_or(16, |c| c.simd_regs));
        let tile_vecs = (m * n_vecs).max(1);
        let max_tiles = ((simd_regs / 2).max(4) / tile_vecs).max(1);

        // For large tiles or deep K (e.g. FlashAttention `d = 64/128`), chunk
        // `(rm, rn)` into register-resident micro-tiles and roll `kk in 0..rk`.
        if rm * rn > max_tiles || rk > 4 {
            let a_buf = self.reg_buf(a);
            let b_buf = self.reg_buf(b);
            let acc_buf = self.reg_buf(acc);
            let dst_buf = self.reg_buf(dst);
            let (rm_c, rn_c) = if rm == 1 {
                (1, rn.min(max_tiles))
            } else if rn == 1 {
                (rm.min(max_tiles), 1)
            } else {
                let rm_c = rm.min(2);
                let rn_c = rn.min((max_tiles / rm_c).max(1));
                (rm_c, rn_c)
            };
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
        let max_tiles = ((simd_regs / 2).max(4) / tile_vecs).max(1);
        let (rm_c, rn_c) = if rm == 1 {
            (1, rn.min(max_tiles))
        } else if rn == 1 {
            (rm.min(max_tiles), 1)
        } else {
            let rm_c = rm.min(2);
            let rn_c = rn.min((max_tiles / rm_c).max(1));
            (rm_c, rn_c)
        };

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
}
