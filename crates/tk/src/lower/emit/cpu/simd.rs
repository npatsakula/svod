//! Portable CPU SIMD outer-product contraction emitter ([`AtomEmit::CpuSimd`])
//! with native `Op::Wmma` dot-product fast paths for ARM NEON (`sdot` / `bfdot`)
//! and x86_64 AVX-512 (`vdpbf16ps` / `vpdpbusd`).
//!
//! Pre-packed linear panels, unpacked hardware dotprod, and unpacked portable
//! FMA/mul-add share one unified micro-tile emitter over isolated 1-vector
//! `AddrSpace::Reg` accumulators (`alloc_vec_acc`) promoted to SSA `phi`s by
//! LLVM `mem2reg`.

use std::sync::Arc;

use smallvec::SmallVec;
use svod_cpu::isa::simd_dot::{self, AVX512_VNNI_SIGN_FLIP_I32, CpuDotKind};
use svod_device::cpu_profile::CpuArchKind;
use svod_dtype::{DType, ScalarDType};
use svod_ir::{ConstValue, UOp};

use crate::atoms::{CpuTargetInfo, MmaAtom, Target};
use crate::ir::{Place, ValId};
use crate::layouts::Issue;

use super::super::*;

/// Panel packing inner-K interleave factor (`k_step`) for `PanelPackKind::CpuSimd`.
/// Shared between `ops/pack/simd.rs` and `lower/emit/cpu/simd.rs`.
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
/// `max_tiles` atom tiles, maximizing area (minimizing perimeter on ties).
fn choose_simd_microtile(rm: u32, rn: u32, max_tiles: u32) -> (u32, u32) {
    if rm * rn <= max_tiles {
        return (rm, rn);
    }
    let mut best = (1u32, 1u32);
    for rmc in 1..=rm.min(max_tiles) {
        let rnc = rn.min(max_tiles / rmc);
        let (area, best_area) = (rmc * rnc, best.0 * best.1);
        if rnc > 0 && (area > best_area || (area == best_area && (rmc + rnc) < (best.0 + best.1))) {
            best = (rmc, rnc);
        }
    }
    best
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SimdOp {
    Dot(CpuDotKind),
    MulAdd { a: ScalarDType, b: ScalarDType, c: ScalarDType, lanes: u32 },
}

impl SimdOp {
    /// Returns `(lanes, k_step, acc_dtype)`.
    const fn params(self) -> (u32, u32, ScalarDType) {
        match self {
            Self::Dot(k) => (k.lanes(), k.k_step(), k.out_dtype()),
            Self::MulAdd { c, lanes, .. } => (lanes, 1, c),
        }
    }

    fn x86_feature_hint(self, cpu: Option<CpuTargetInfo>) -> Option<&'static str> {
        let c = cpu.filter(|c| c.arch == CpuArchKind::X86_64)?;
        match self {
            Self::Dot(_) => None, // `Op::Wmma` hoists its own target-features in `CpuTargetHooks`.
            Self::MulAdd { a: ScalarDType::Int8, c: ScalarDType::Int32, .. } => match c.simd_bytes {
                64 => Some("+avx512f,+avx512bw"),
                32 => Some("+avx2"),
                _ => None,
            },
            Self::MulAdd { a, .. } => match (c.simd_bytes, a == ScalarDType::Float16) {
                (64, true) => Some("+avx512f,+fma,+f16c"),
                (64, false) => Some("+avx512f,+fma"),
                (32, true) => Some("+avx2,+fma,+f16c"),
                (32, false) => Some("+avx2,+fma"),
                _ => None,
            },
        }
    }

    fn accum(self, a: Arc<UOp>, b: Arc<UOp>, c: Arc<UOp>) -> Arc<UOp> {
        match self {
            Self::Dot(dot) => dot.wmma(a, b, c),
            Self::MulAdd { .. } => UOp::try_mulacc(a, b, c).expect("simd mulacc"),
        }
    }
}

fn tiled_c_off(row: u32, col: u32, am: u32, an: u32, rn: u32, rc: u32) -> u32 {
    ((row / am) * rn + (col / an)) * rc + (row % am) * an + (col % an)
}

/// Base element offset for an unpacked `Place::Reg` operand tile.
/// TK's fragment layout is always `[am, ak]` for A and `[an, ak]` for B regardless
/// of `a_t`/`b_t`; only the outer tile index swaps `kk * reps + tile` vs `tile * rk + kk`.
fn reg_tile_base(tile: u32, kk: &Arc<UOp>, reps: u32, rk: u32, stride: u32, kk_major: bool) -> Arc<UOp> {
    let idx = if kk_major {
        add(&mul(kk, &c32(i64::from(reps))), &c32(i64::from(tile)))
    } else {
        add(&mul(&c32(i64::from(tile)), &c32(i64::from(rk))), kk)
    };
    mul(&idx, &c32(i64::from(stride)))
}

enum SimdMode {
    PackedGlobal { a_base: Arc<UOp>, b_base: Arc<UOp>, k: u32, bn: u32 },
    UnpackedReg { n_chunks: u32 },
}

impl Emit<'_> {
    fn cpu_dot_kind(&self, a: ValId, b: ValId, dst: ValId, atom: &MmaAtom) -> Option<CpuDotKind> {
        let info = self.low.device.target.cpu_info()?;
        let (va, vb, vd) = (self.value(a), self.value(b), self.value(dst));
        if va.dtype != vb.dtype {
            return None;
        }
        let k = if matches!(va.place, Place::Global { packed: true, .. }) { va.shape.cols as u32 } else { atom.k };
        let (n_div, k_div, kind) = match (info.arch, va.dtype, vd.dtype) {
            (CpuArchKind::AArch64, ScalarDType::Int8, ScalarDType::Int32) if info.dotprod_i8 => {
                (4, 4, CpuDotKind::NeonSdot)
            }
            (CpuArchKind::AArch64, ScalarDType::BFloat16, ScalarDType::Float32) if info.native_bf16 => {
                (4, 2, CpuDotKind::NeonBfdot)
            }
            (CpuArchKind::X86_64, ScalarDType::Int8, ScalarDType::Int32)
                if info.simd_bytes == 64 && info.dotprod_i8 =>
            {
                (16, 4, CpuDotKind::Avx512Vnni)
            }
            (CpuArchKind::X86_64, ScalarDType::BFloat16, ScalarDType::Float32)
                if info.simd_bytes == 64 && info.native_bf16 =>
            {
                (16, 2, CpuDotKind::Avx512Bf16)
            }
            _ => return None,
        };
        (atom.n.is_multiple_of(n_div) && k.is_multiple_of(k_div)).then_some(kind)
    }

    fn alloc_init_accs(&mut self, dtype: ScalarDType, lanes: u32, init: Vec<Arc<UOp>>) -> Vec<Arc<UOp>> {
        init.into_iter()
            .map(|val| {
                let buf = self.alloc_vec_acc(dtype, lanes);
                self.mem_store_wide(&buf, &c32(0), lanes, val);
                buf
            })
            .collect()
    }

    fn load_accs(&mut self, accs: &[Arc<UOp>], lanes: u32) -> Vec<Arc<UOp>> {
        accs.iter().map(|buf| self.mem_load(buf, &c32(0), lanes, None)).collect()
    }

    fn store_accs(&mut self, accs: &[Arc<UOp>], vals: Vec<Arc<UOp>>, lanes: u32) {
        for (buf, val) in accs.iter().zip(vals) {
            self.mem_store_wide(buf, &c32(0), lanes, val);
        }
    }

    fn load_unpacked_b(
        &mut self,
        b_buf: &Arc<UOp>,
        base: &Arc<UOp>,
        op: SimdOp,
        nc: u32,
        ak: u32,
        kg: u32,
    ) -> Arc<UOp> {
        let (lanes, k_step, _) = op.params();
        if matches!(op, SimdOp::Dot(_)) && ak == k_step {
            let off = add(base, &c32(i64::from(nc * lanes * ak + kg * k_step)));
            return self.mem_load(b_buf, &off, lanes * k_step, None);
        }
        if lanes == 1 && k_step == 1 {
            return self.mem_load(b_buf, &add(base, &c32(i64::from(nc * ak + kg))), 1, None);
        }
        let mut flat: SmallVec<[Arc<UOp>; 4]> = SmallVec::with_capacity((lanes * k_step) as usize);
        for l in 0..lanes {
            let off = add(base, &c32(i64::from((nc * lanes + l) * ak + kg * k_step)));
            let chunk = self.mem_load(b_buf, &off, k_step, None);
            if k_step == 1 {
                flat.push(chunk);
            } else {
                for s in 0..k_step as usize {
                    flat.push(elem(&chunk, s, k_step as usize));
                }
            }
        }
        UOp::stack(flat)
    }

    /// Emit a portable CPU SIMD contraction (`AtomEmit::CpuSimd`): unifies
    /// pre-packed linear panels, unpacked hardware dotprod, and unpacked
    /// portable FMA/mul-add into one micro-tile accumulator & K-loop emitter.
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
        let cpu = self.low.device.target.cpu_info();
        let simd_regs = u32::from(cpu.map_or(16, |c| c.simd_regs));
        let max_acc_vecs = (simd_regs * 3 / 4).max(4);
        let ([rm, rn], am, an, ak) = (issue.c.reps, atom.m, atom.n, atom.k);
        let (ra, rb, rc) = (issue.a.frag_regs(), issue.b.frag_regs(), issue.c.frag_regs());
        let (va_dt, vb_dt, vd_dt) = (self.value(a).dtype, self.value(b).dtype, self.value(dst).dtype);
        let dot = self.cpu_dot_kind(a, b, dst, atom);

        let packed = !a_t
            && b_t
            && matches!(self.value(a).place, Place::Global { packed: true, .. })
            && matches!(self.value(b).place, Place::Global { packed: true, .. });

        let (op, a_buf, b_buf, mode, grid, k_cfg) = if packed {
            let op = dot.map(SimdOp::Dot).unwrap_or_else(|| {
                let c = if va_dt == ScalarDType::Int8 && vd_dt == ScalarDType::Int32 {
                    ScalarDType::Int32
                } else {
                    ScalarDType::Float32
                };
                SimdOp::MulAdd { a: va_dt, b: vb_dt, c, lanes: vec_lanes.max(1) }
            });
            let (lanes, k_step, _) = op.params();
            debug_assert_eq!(k_step as usize, simd_pack_k_step(&self.low.device.target, va_dt));
            if let Some(feats) = op.x86_feature_hint(cpu) {
                let tag = self.next_tag();
                self.push(simd_dot::feature_hint(feats, tag));
            }
            let (Place::Global { param: pa, offset: a_off, .. }, Place::Global { param: pb, offset: b_off, .. }) =
                (self.value(a).place.clone(), self.value(b).place.clone())
            else {
                unreachable!("packed SIMD operands are global views");
            };
            let (bm, bn, k) = (rm * am, rn * an, self.value(a).shape.cols as u32);
            let n_vecs = bn / lanes;
            let is_aarch64 = cpu.is_some_and(|c| c.arch == CpuArchKind::AArch64);
            // AArch64 `ld1r` lacks immediate-offset addressing, so 1x rolled (`open_range`)
            // keeps 24 C + 2 B + 1 A = 27 Q-regs cleanly spill-free.
            let unroll = match (is_aarch64, simd_regs >= 32, n_vecs >= 2) {
                (true, _, _) => 1,
                (false, true, _) => 4,
                (false, false, true) => 2,
                (false, false, false) => 1,
            };
            let k_steps = k / k_step;
            let k_main = (k_steps / unroll) * unroll;
            let (bm_c, nv_c) = if bm * n_vecs <= max_acc_vecs {
                (bm, n_vecs)
            } else {
                let nv_c = n_vecs.min((max_acc_vecs / 4).max(1));
                (bm.min((max_acc_vecs / nv_c).max(1)), nv_c)
            };
            let mode = SimdMode::PackedGlobal { a_base: self.sc(a_off), b_base: self.sc(b_off), k, bn };
            let (ab, bb) = (self.params[pa.index()].clone(), self.params[pb.index()].clone());
            (op, ab, bb, mode, (bm, n_vecs, bm_c, nv_c, 1, 1, true), (k_main, k_steps - k_main, unroll, !is_aarch64))
        } else {
            debug_assert_eq!(self.value(a).place, Place::Reg, "unpacked CpuSimd A is Place::Reg");
            debug_assert_eq!(self.value(b).place, Place::Reg, "unpacked CpuSimd B is Place::Reg");
            let op = dot.map(SimdOp::Dot).unwrap_or(SimdOp::MulAdd {
                a: va_dt,
                b: vb_dt,
                c: vd_dt,
                lanes: vec_lanes.min(an).max(1),
            });
            let n_chunks = an / op.params().0;
            let max_tiles = (max_acc_vecs / (am * n_chunks).max(1)).max(1);
            let (rm_c, rn_c) = choose_simd_microtile(rm, rn, max_tiles);
            let rolled = rk > 1 && (matches!(op, SimdOp::Dot(_)) || rk > 4 || rm * rn > max_tiles);
            let (ab, bb) = (self.reg_buf(a), self.reg_buf(b));
            let k_cfg = if rolled { (rk, 0, 1, false) } else { (0, rk, 1, false) };
            (op, ab, bb, SimdMode::UnpackedReg { n_chunks }, (rm, rn, rm_c, rn_c, am, n_chunks, false), k_cfg)
        };

        let (outer_m, outer_n, tile_m, tile_n, scale_m, scale_n, honor_zero_acc) = grid;
        let (k_main, k_rem, unroll, unrollable) = k_cfg;
        let (lanes, k_step, c_dtype) = op.params();
        let is_vnni = matches!(op, SimdOp::Dot(CpuDotKind::Avx512Vnni));
        let k_groups = match mode {
            SimdMode::PackedGlobal { .. } => 1,
            SimdMode::UnpackedReg { .. } => ak / k_step,
        };
        let zero_c = honor_zero_acc.then(|| {
            let z = if c_dtype.is_float() { ConstValue::Float(0.0) } else { ConstValue::Int(0) };
            self.splat_const(c_dtype, z, lanes)
        });
        let zero_bs = is_vnni.then(|| self.splat_const(ScalarDType::Int32, ConstValue::Int(0), 16));
        let sign_flip = is_vnni
            .then(|| self.splat_const(ScalarDType::Int32, ConstValue::Int(i64::from(AVX512_VNNI_SIGN_FLIP_I32)), 16));

        self.emit_cpu_microtiles(
            acc,
            dst,
            outer_m,
            outer_n,
            tile_m,
            tile_n,
            honor_zero_acc,
            |this, i0, m_cur, j0, n_cur, acc_buf, dst_buf| {
                let (r0, bm_cur) = (i0 * scale_m, m_cur * scale_m);
                let (v0, nv_cur) = (j0 * scale_n, n_cur * scale_n);

                let mut init_c = Vec::with_capacity((bm_cur * nv_cur) as usize);
                for rr in 0..bm_cur {
                    for vv in 0..nv_cur {
                        init_c.push(match acc_buf {
                            Some(ab) => {
                                let off = tiled_c_off(r0 + rr, (v0 + vv) * lanes, am, an, rn, rc);
                                this.mem_load(ab, &c32(i64::from(off)), lanes, None)
                            }
                            None => zero_c.as_ref().expect("zero_c").clone(),
                        });
                    }
                }
                let init_bs = zero_bs.as_ref().map_or_else(Vec::new, |zb| vec![zb.clone(); nv_cur as usize]);

                let step = |this: &mut Self, c: &mut [Arc<UOp>], bs: &mut [Arc<UOp>], k_idx: &Arc<UOp>| {
                    for kg in 0..k_groups {
                        let mut b_vecs: SmallVec<[Arc<UOp>; 4]> = SmallVec::with_capacity(nv_cur as usize);
                        for vv in 0..nv_cur {
                            let bv = match &mode {
                                SimdMode::PackedGlobal { b_base, bn, .. } => {
                                    let b_ks = add(
                                        &add(b_base, &c32(i64::from(v0 * lanes * k_step))),
                                        &mul(k_idx, &c32(i64::from(bn * k_step))),
                                    );
                                    let b_off = add(&b_ks, &c32(i64::from(vv * lanes * k_step)));
                                    this.mem_load(&b_buf, &b_off, lanes * k_step, None)
                                }
                                SimdMode::UnpackedReg { n_chunks } => {
                                    let v = v0 + vv;
                                    let base = reg_tile_base(v / n_chunks, k_idx, rn, rk, rb, !b_t);
                                    this.load_unpacked_b(&b_buf, &base, op, v % n_chunks, ak, kg)
                                }
                            };
                            let bv = match op {
                                SimdOp::MulAdd { b, c, .. } if b != c => bv.cast(DType::Scalar(c)),
                                _ => bv,
                            };
                            if let Some(ref sf) = sign_flip {
                                let bi = vv as usize;
                                bs[bi] = this.push(CpuDotKind::Avx512Vnni.wmma(sf.clone(), bv.clone(), bs[bi].clone()));
                            }
                            b_vecs.push(bv);
                        }
                        for rr in 0..bm_cur {
                            let a_off = match &mode {
                                SimdMode::PackedGlobal { a_base, k, .. } => {
                                    let a_ks = add(
                                        &add(a_base, &c32(i64::from(r0 * k))),
                                        &mul(k_idx, &c32(i64::from(k_step))),
                                    );
                                    add(&a_ks, &c32(i64::from(rr * k)))
                                }
                                SimdMode::UnpackedReg { .. } => {
                                    let r = r0 + rr;
                                    let base = reg_tile_base(r / am, k_idx, rm, rk, ra, a_t);
                                    add(&base, &c32(i64::from((r % am) * ak + kg * k_step)))
                                }
                            };
                            let av = match op {
                                SimdOp::Dot(dot) => this.mem_load(&a_buf, &a_off, dot.k_step(), None),
                                SimdOp::MulAdd { a, c, lanes, .. } => {
                                    let s = this.mem_load(&a_buf, &a_off, 1, None);
                                    this.splat_vec(if a == c { s } else { s.cast(DType::Scalar(c)) }, lanes)
                                }
                            };
                            for vv in 0..nv_cur {
                                let idx = (rr * nv_cur + vv) as usize;
                                c[idx] = this.push(op.accum(av.clone(), b_vecs[vv as usize].clone(), c[idx].clone()));
                            }
                        }
                    }
                };

                let (mut c_final, mut bs_final) = if k_main > 0 {
                    let c_accs = this.alloc_init_accs(c_dtype, lanes, init_c);
                    let bs_accs = this.alloc_init_accs(ScalarDType::Int32, 16, init_bs);
                    let trips = c32(i64::from(k_main / unroll));
                    let k_loop = if unrollable { this.open_unrollable_range(trips) } else { this.open_range(trips) };
                    let ks_base = if unroll == 1 { k_loop.clone() } else { mul(&k_loop, &c32(i64::from(unroll))) };
                    let mut c_cur = this.load_accs(&c_accs, lanes);
                    let mut bs_cur = this.load_accs(&bs_accs, 16);
                    for u in 0..unroll {
                        let ks = if u == 0 { ks_base.clone() } else { add(&ks_base, &c32(i64::from(u))) };
                        step(this, &mut c_cur, &mut bs_cur, &ks);
                    }
                    this.store_accs(&c_accs, c_cur, lanes);
                    this.store_accs(&bs_accs, bs_cur, 16);
                    this.close_range(k_loop);
                    (this.load_accs(&c_accs, lanes), this.load_accs(&bs_accs, 16))
                } else {
                    (init_c, init_bs)
                };

                for u in 0..k_rem {
                    step(this, &mut c_final, &mut bs_final, &c32(i64::from(k_main + u)));
                }

                for rr in 0..bm_cur {
                    for vv in 0..nv_cur {
                        let mut val = c_final[(rr * nv_cur + vv) as usize].clone();
                        if is_vnni {
                            val = this.vec_sub(&val, &bs_final[vv as usize], ScalarDType::Int32, 16);
                        }
                        let off = tiled_c_off(r0 + rr, (v0 + vv) * lanes, am, an, rn, rc);
                        this.mem_store_wide(dst_buf, &c32(i64::from(off)), lanes, val);
                    }
                }
            },
        );
    }
}
