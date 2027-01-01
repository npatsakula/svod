//! Portable CPU SIMD outer-product contraction emitter ([`AtomEmit::CpuSimd`])
//! with native `Op::Wmma` dot-product fast paths for ARM NEON (`sdot` / `bfdot`)
//! and x86_64 AVX-512 (`vdpbf16ps` / `vpdpbusd`).
//!
//! All three paths (pre-packed linear panels, unpacked hardware dotprod, and
//! unpacked portable FMA/mul-add) emit pure UOp graphs over isolated 1-vector
//! `AddrSpace::Reg` accumulators (`alloc_vec_acc`) promoted to SSA `phi`s by
//! LLVM `mem2reg` — zero hand-written LLVM IR loop templates.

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
enum SimdOp {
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

impl SimdOp {
    const fn k_step(self) -> u32 {
        match self {
            Self::Dot(k) => k.k_step(),
            Self::FmaF32 { .. } | Self::MulAddI32 { .. } => 1,
        }
    }

    const fn lanes(self) -> u32 {
        match self {
            Self::Dot(k) => k.lanes(),
            Self::FmaF32 { lanes, .. } | Self::MulAddI32 { lanes } => lanes,
        }
    }

    const fn c_dtype(self) -> ScalarDType {
        match self {
            Self::Dot(k) => k.out_dtype(),
            Self::FmaF32 { .. } => ScalarDType::Float32,
            Self::MulAddI32 { .. } => ScalarDType::Int32,
        }
    }

    const fn is_vnni(self) -> bool {
        matches!(self, Self::Dot(CpuDotKind::Avx512Vnni))
    }

    fn x86_feature_hint(self, cpu: Option<CpuTargetInfo>) -> Option<&'static str> {
        let c = cpu?;
        if c.arch != CpuArchKind::X86_64 {
            return None;
        }
        match self {
            // `Op::Wmma` hoists its own target-features in `CpuTargetHooks`.
            Self::Dot(_) => None,
            Self::FmaF32 { src, .. } => match (c.simd_bytes, src == ScalarDType::Float16) {
                (64, true) => Some("+avx512f,+fma,+f16c"),
                (64, false) => Some("+avx512f,+fma"),
                (32, true) => Some("+avx2,+fma,+f16c"),
                (32, false) => Some("+avx2,+fma"),
                _ => None,
            },
            Self::MulAddI32 { .. } => match c.simd_bytes {
                64 => Some("+avx512f,+avx512bw"),
                32 => Some("+avx2"),
                _ => None,
            },
        }
    }
}

/// Emit `c + op(a, b)` for one vector accumulator lane group.
fn simd_accum(op: SimdOp, a: Arc<UOp>, b: Arc<UOp>, c: Arc<UOp>) -> Arc<UOp> {
    match op {
        SimdOp::Dot(dot) => dot.wmma(a, b, c),
        SimdOp::FmaF32 { .. } | SimdOp::MulAddI32 { .. } => UOp::try_mulacc(a, b, c).expect("simd mulacc"),
    }
}

/// Compute element offset inside TK's tiled `Place::Reg` accumulator buffer.
fn tiled_c_off(row: u32, col: u32, am: u32, an: u32, rn: u32, rc: u32) -> u32 {
    let rep_m = row / am;
    let local_r = row % am;
    let rep_n = col / an;
    let local_c = col % an;
    (rep_m * rn + rep_n) * rc + local_r * an + local_c
}

impl Emit<'_> {
    fn cpu_dot_kind(&self, a: ValId, b: ValId, dst: ValId, atom: &MmaAtom) -> Option<CpuDotKind> {
        let info = self.low.device.target.cpu_info()?;
        let va = self.value(a);
        let vb = self.value(b);
        let vd = self.value(dst);
        if va.dtype != vb.dtype {
            return None;
        }
        let k = if matches!(va.place, Place::Global { packed: true, .. }) { va.shape.cols as u32 } else { atom.k };
        match (info.arch, va.dtype, vd.dtype) {
            (CpuArchKind::AArch64, ScalarDType::Int8, ScalarDType::Int32)
                if info.dotprod_i8 && atom.n.is_multiple_of(4) && k.is_multiple_of(4) =>
            {
                Some(CpuDotKind::NeonSdot)
            }
            (CpuArchKind::AArch64, ScalarDType::BFloat16, ScalarDType::Float32)
                if info.native_bf16 && atom.n.is_multiple_of(4) && k.is_multiple_of(2) =>
            {
                Some(CpuDotKind::NeonBfdot)
            }
            (CpuArchKind::X86_64, ScalarDType::Int8, ScalarDType::Int32)
                if info.simd_bytes == 64 && info.dotprod_i8 && atom.n.is_multiple_of(16) && k.is_multiple_of(4) =>
            {
                Some(CpuDotKind::Avx512Vnni)
            }
            (CpuArchKind::X86_64, ScalarDType::BFloat16, ScalarDType::Float32)
                if info.simd_bytes == 64 && info.native_bf16 && atom.n.is_multiple_of(16) && k.is_multiple_of(2) =>
            {
                Some(CpuDotKind::Avx512Bf16)
            }
            _ => None,
        }
    }

    fn packed_simd_op(&self, a: ValId, b: ValId, dst: ValId, atom: &MmaAtom, vec_lanes: u32) -> SimdOp {
        if let Some(dot) = self.cpu_dot_kind(a, b, dst, atom) {
            return SimdOp::Dot(dot);
        }
        let va = self.value(a).dtype;
        let vd = self.value(dst).dtype;
        let lanes = vec_lanes.max(1);
        if va == ScalarDType::Int8 && vd == ScalarDType::Int32 {
            SimdOp::MulAddI32 { lanes }
        } else {
            SimdOp::FmaF32 { src: va, lanes }
        }
    }

    /// Emit a portable CPU SIMD contraction (`AtomEmit::CpuSimd`): dispatches
    /// pre-packed linear panels, unpacked hardware dotprod (`sdot`/`bfdot`/
    /// `vpdpbusd`/`vdpbf16ps`), and unpacked portable FMA/mul-add.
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
        if let Some(dot) = self.cpu_dot_kind(a, b, dst, atom) {
            self.cpu_simd_dot_mma(dst, acc, a, b, a_t, b_t, atom, issue, rk, dot);
            return;
        }
        self.cpu_simd_unpacked_fma(dst, acc, a, b, a_t, b_t, atom, issue, rk, vec_lanes);
    }

    /// Load a 32-bit K-group (`<2 x bfloat>` or `<4 x i8>`) from `buf` at `off`.
    /// `CpuTargetHooks::render_uop` applies scalar GPR `0x8080_8080` sign-flip
    /// (for `Avx512Vnni`) and broadcasts across `dot.lanes()` at the `Op::Wmma` site.
    fn load_dot_a_group(&mut self, buf: &Arc<UOp>, off: &Arc<UOp>, dot: CpuDotKind) -> Arc<UOp> {
        self.mem_load(buf, off, dot.k_step(), None)
    }

    /// Load a packed/unpacked `SimdOp` scalar-or-K-group operand from `a_buf`
    /// at element offset `a_off`.
    fn load_packed_a_vec(&mut self, a_buf: &Arc<UOp>, a_off: &Arc<UOp>, op: SimdOp) -> Arc<UOp> {
        match op {
            SimdOp::Dot(dot) => self.load_dot_a_group(a_buf, a_off, dot),
            SimdOp::FmaF32 { src, lanes } => {
                let s = self.mem_load(a_buf, a_off, 1, None);
                let s = if src == ScalarDType::Float32 { s } else { s.cast(DType::Float32) };
                self.splat_vec(s, lanes)
            }
            SimdOp::MulAddI32 { lanes } => {
                let s = self.mem_load(a_buf, a_off, 1, None).cast(DType::Int32);
                self.splat_vec(s, lanes)
            }
        }
    }

    /// Load a contiguous vector of `B` for `op` at element offset `b_off`.
    fn load_packed_b_vec(&mut self, b_buf: &Arc<UOp>, b_off: &Arc<UOp>, op: SimdOp) -> Arc<UOp> {
        match op {
            SimdOp::Dot(dot) => self.mem_load(b_buf, b_off, dot.lanes() * dot.k_step(), None),
            SimdOp::FmaF32 { src, lanes } => {
                let v = self.mem_load(b_buf, b_off, lanes, None);
                if src == ScalarDType::Float32 { v } else { v.cast(DType::Float32) }
            }
            SimdOp::MulAddI32 { lanes } => self.mem_load(b_buf, b_off, lanes, None).cast(DType::Int32),
        }
    }

    /// Pre-packed linear BLIS/VNNI SIMD microkernel (`PanelPackKind::CpuSimd`).
    ///
    /// Keeps every accumulator vector in an isolated 1-vector `AddrSpace::Reg`
    /// buffer promoted to pure SSA `phi`s by LLVM `mem2reg`, with 4× unrolling
    /// on 32-register ISAs (AVX-512 / NEON) and 2×/1× on 16-register AVX2.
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
        let op = self.packed_simd_op(a, b, dst, atom, vec_lanes);
        debug_assert_eq!(
            op.k_step() as usize,
            simd_pack_k_step(&self.low.device.target, self.value(a).dtype),
            "packed SIMD emitter k_step must match simd_pack_k_step"
        );
        let cpu = self.low.device.target.cpu_info();
        if let Some(feats) = op.x86_feature_hint(cpu) {
            let tag = self.next_tag();
            self.push(simd_dot::feature_hint(feats, tag));
        }

        let (Place::Global { param: pa, offset: a_off, .. }, Place::Global { param: pb, offset: b_off, .. }) =
            (self.value(a).place.clone(), self.value(b).place.clone())
        else {
            unreachable!("packed SIMD operands are global views");
        };
        let a_buf = self.params[pa.index()].clone();
        let b_buf = self.params[pb.index()].clone();
        let a_base = self.sc(a_off);
        let b_base = self.sc(b_off);

        let [rm, rn] = issue.c.reps;
        let (am, an, rc) = (atom.m, atom.n, issue.c.frag_regs());
        let bm = rm * am;
        let bn = rn * an;
        let k = self.value(a).shape.cols as u32;
        let k_step = op.k_step();
        let k_steps = k / k_step;
        let lanes = op.lanes();
        let c_dtype = op.c_dtype();
        let n_vecs_total = bn / lanes;
        let is_vnni = op.is_vnni();

        let simd_regs = u32::from(cpu.map_or(16, |c| c.simd_regs));
        let max_acc_vecs = (simd_regs * 3 / 4).max(4);
        let is_aarch64 = cpu.is_some_and(|c| c.arch == CpuArchKind::AArch64);
        let unroll = if is_aarch64 {
            // AArch64 `ld1r` lacks immediate-offset addressing, so multi-step
            // unrolling tempts LLVM's machine scheduler to hoist and spill `ld1r`
            // results across K-steps; 1x rolled (`open_range`) keeps 24 C + 2 B +
            // 1 A = 27 Q-regs cleanly spill-free while issuing 24 `bfdot`/`sdot`
            // per loop branch.
            1u32
        } else if simd_regs >= 32 {
            4u32
        } else if n_vecs_total >= 2 {
            2u32
        } else {
            1u32
        };
        let k_main = (k_steps / unroll) * unroll;
        let k_rem = k_steps - k_main;

        let (bm_c, nv_c) = if bm * n_vecs_total <= max_acc_vecs {
            (bm, n_vecs_total)
        } else {
            let nv_c = n_vecs_total.min((max_acc_vecs / 4).max(1));
            let bm_c = bm.min((max_acc_vecs / nv_c).max(1));
            (bm_c, nv_c)
        };

        let zero_c = self.splat_const(
            c_dtype,
            if c_dtype.is_float() { ConstValue::Float(0.0) } else { ConstValue::Int(0) },
            lanes,
        );
        let zero_bs = is_vnni.then(|| self.splat_const(ScalarDType::Int32, ConstValue::Int(0), 16));
        let sign_flip_vec = is_vnni
            .then(|| self.splat_const(ScalarDType::Int32, ConstValue::Int(i64::from(AVX512_VNNI_SIGN_FLIP_I32)), 16));

        self.emit_cpu_microtiles(
            acc,
            dst,
            bm,
            n_vecs_total,
            bm_c,
            nv_c,
            true,
            |this, r0, bm_cur, v0, nv_cur, acc_buf, dst_buf| {
                let n_c = (bm_cur * nv_cur) as usize;
                let a_tile_base = add(&a_base, &c32(i64::from(r0 * k)));
                let b_tile_base = add(&b_base, &c32(i64::from(v0 * lanes * k_step)));

                let mut init_c: Vec<Arc<UOp>> = Vec::with_capacity(n_c);
                for rr in 0..bm_cur {
                    for vv in 0..nv_cur {
                        let v = match acc_buf {
                            Some(ab) => {
                                let off = tiled_c_off(r0 + rr, (v0 + vv) * lanes, am, an, rn, rc);
                                this.mem_load(ab, &c32(i64::from(off)), lanes, None)
                            }
                            None => zero_c.clone(),
                        };
                        init_c.push(v);
                    }
                }
                let init_bs: Vec<Arc<UOp>> =
                    if let Some(ref zb) = zero_bs { vec![zb.clone(); nv_cur as usize] } else { Vec::new() };

                let step = |this: &mut Self, c: &mut [Arc<UOp>], bs: &mut [Arc<UOp>], ks: &Arc<UOp>| {
                    let b_ks = add(&b_tile_base, &mul(ks, &c32(i64::from(bn * k_step))));
                    let mut b_vecs: SmallVec<[Arc<UOp>; 4]> = SmallVec::with_capacity(nv_cur as usize);
                    for vv in 0..nv_cur {
                        let b_off = add(&b_ks, &c32(i64::from(vv * lanes * k_step)));
                        let bv = this.load_packed_b_vec(&b_buf, &b_off, op);
                        if let Some(ref sf) = sign_flip_vec {
                            let v_idx = vv as usize;
                            bs[v_idx] =
                                this.push(CpuDotKind::Avx512Vnni.wmma(sf.clone(), bv.clone(), bs[v_idx].clone()));
                        }
                        b_vecs.push(bv);
                    }
                    let a_ks = add(&a_tile_base, &mul(ks, &c32(i64::from(k_step))));
                    for rr in 0..bm_cur {
                        let a_off = add(&a_ks, &c32(i64::from(rr * k)));
                        let av = this.load_packed_a_vec(&a_buf, &a_off, op);
                        for vv in 0..nv_cur {
                            let idx = (rr * nv_cur + vv) as usize;
                            c[idx] = this.push(simd_accum(op, av.clone(), b_vecs[vv as usize].clone(), c[idx].clone()));
                        }
                    }
                };

                let (mut c_final, mut bs_final) = if k_main > 0 {
                    let c_accs: Vec<Arc<UOp>> = (0..n_c).map(|_| this.alloc_vec_acc(c_dtype, lanes)).collect();
                    for (buf, val) in c_accs.iter().zip(init_c) {
                        this.mem_store_wide(buf, &c32(0), lanes, val);
                    }
                    let bs_accs: Vec<Arc<UOp>> = if is_vnni {
                        let bufs: Vec<Arc<UOp>> =
                            (0..nv_cur).map(|_| this.alloc_vec_acc(ScalarDType::Int32, 16)).collect();
                        for (buf, val) in bufs.iter().zip(init_bs) {
                            this.mem_store_wide(buf, &c32(0), 16, val);
                        }
                        bufs
                    } else {
                        Vec::new()
                    };

                    let k_loop = if is_aarch64 {
                        this.open_range(c32(i64::from(k_main / unroll)))
                    } else {
                        this.open_unrollable_range(c32(i64::from(k_main / unroll)))
                    };
                    let ks_base = mul(&k_loop, &c32(i64::from(unroll)));
                    let mut c_cur: Vec<Arc<UOp>> =
                        c_accs.iter().map(|buf| this.mem_load(buf, &c32(0), lanes, None)).collect();
                    let mut bs_cur: Vec<Arc<UOp>> =
                        bs_accs.iter().map(|buf| this.mem_load(buf, &c32(0), 16, None)).collect();
                    for u in 0..unroll {
                        let ks = if u == 0 { ks_base.clone() } else { add(&ks_base, &c32(i64::from(u))) };
                        step(this, &mut c_cur, &mut bs_cur, &ks);
                    }
                    for (buf, val) in c_accs.iter().zip(c_cur) {
                        this.mem_store_wide(buf, &c32(0), lanes, val);
                    }
                    for (buf, val) in bs_accs.iter().zip(bs_cur) {
                        this.mem_store_wide(buf, &c32(0), 16, val);
                    }
                    this.close_range(k_loop);

                    let c_out: Vec<Arc<UOp>> =
                        c_accs.iter().map(|buf| this.mem_load(buf, &c32(0), lanes, None)).collect();
                    let bs_out: Vec<Arc<UOp>> =
                        bs_accs.iter().map(|buf| this.mem_load(buf, &c32(0), 16, None)).collect();
                    (c_out, bs_out)
                } else {
                    (init_c, init_bs)
                };

                for u in 0..k_rem {
                    let ks = c32(i64::from(k_main + u));
                    step(this, &mut c_final, &mut bs_final, &ks);
                }

                for rr in 0..bm_cur {
                    for vv in 0..nv_cur {
                        let idx = (rr * nv_cur + vv) as usize;
                        let mut val = c_final[idx].clone();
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

    /// Unpacked hardware dot-product SIMD contraction (`NeonSdot`, `NeonBfdot`,
    /// `Avx512Vnni`, `Avx512Bf16`) over `Smem` or `Reg` operands via pure UOp + `Op::Wmma`.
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
        dot: CpuDotKind,
    ) {
        let [rm, rn] = issue.c.reps;
        let (am, an, ak) = (atom.m, atom.n, atom.k);
        let (ra, rb, rc) = (issue.a.frag_regs(), issue.b.frag_regs(), issue.c.frag_regs());
        debug_assert_eq!(self.value(a).place, Place::Reg, "unpacked CpuSimd A is Place::Reg");
        debug_assert_eq!(self.value(b).place, Place::Reg, "unpacked CpuSimd B is Place::Reg");
        let a_buf = self.reg_buf(a);
        let b_buf = self.reg_buf(b);

        let lanes = dot.lanes();
        let k_step = dot.k_step();
        let k_groups = ak / k_step;
        let n_chunks = an / lanes;
        let c_dtype = dot.out_dtype();
        let is_vnni = dot == CpuDotKind::Avx512Vnni;

        let simd_regs = u32::from(self.low.device.target.cpu_info().map_or(16, |c| c.simd_regs));
        let max_acc_vecs = (simd_regs * 3 / 4).max(4);
        let vecs_per_tile = (am * n_chunks).max(1);
        let max_tiles = (max_acc_vecs / vecs_per_tile).max(1);
        let (rm_c, rn_c) = choose_simd_microtile(rm, rn, max_tiles);

        let zero_bs = is_vnni.then(|| self.splat_const(ScalarDType::Int32, ConstValue::Int(0), 16));
        let sign_flip_vec = is_vnni
            .then(|| self.splat_const(ScalarDType::Int32, ConstValue::Int(i64::from(AVX512_VNNI_SIGN_FLIP_I32)), 16));

        self.emit_cpu_microtiles(
            acc,
            dst,
            rm,
            rn,
            rm_c,
            rn_c,
            false,
            |this, i0, rm_cur, j0, rn_cur, acc_buf, dst_buf| {
                let acc_buf = acc_buf.expect("unpacked dot preserves acc");
                let total_vecs = (rm_cur * rn_cur * am * n_chunks) as usize;
                let c_accs: Vec<Arc<UOp>> = (0..total_vecs).map(|_| this.alloc_vec_acc(c_dtype, lanes)).collect();
                for ii in 0..rm_cur {
                    for jj in 0..rn_cur {
                        let g_tile = (i0 + ii) * rn + (j0 + jj);
                        for mr in 0..am {
                            for nc in 0..n_chunks {
                                let idx = (((ii * rn_cur + jj) * am + mr) * n_chunks + nc) as usize;
                                let off = g_tile * rc + mr * an + nc * lanes;
                                let v = this.mem_load(acc_buf, &c32(i64::from(off)), lanes, None);
                                this.mem_store_wide(&c_accs[idx], &c32(0), lanes, v);
                            }
                        }
                    }
                }
                let bs_accs: Vec<Arc<UOp>> = if let Some(ref zb) = zero_bs {
                    let bufs: Vec<Arc<UOp>> =
                        (0..(rn_cur * n_chunks)).map(|_| this.alloc_vec_acc(ScalarDType::Int32, 16)).collect();
                    for buf in &bufs {
                        this.mem_store_wide(buf, &c32(0), 16, zb.clone());
                    }
                    bufs
                } else {
                    Vec::new()
                };

                let kk_loop = if rk > 1 { Some(this.open_range(c32(i64::from(rk)))) } else { None };
                let kk_u = kk_loop.clone().unwrap_or_else(|| c32(0));
                let mut c_cur: Vec<Arc<UOp>> =
                    c_accs.iter().map(|buf| this.mem_load(buf, &c32(0), lanes, None)).collect();
                let mut bs_cur: Vec<Arc<UOp>> =
                    bs_accs.iter().map(|buf| this.mem_load(buf, &c32(0), 16, None)).collect();

                for kg in 0..k_groups {
                    // TK's `Place::Reg` fragment layout is always `[am, ak]` for A
                    // and `[an, ak]` for B regardless of `a_t`/`b_t`; only the outer
                    // tile index swaps `(tile * rk + kk)` vs `(kk * reps + tile)`.
                    let mut b_vecs: Vec<Arc<UOp>> = Vec::with_capacity((rn_cur * n_chunks) as usize);
                    for jj in 0..rn_cur {
                        let j_tile = j0 + jj;
                        let tile_idx = if b_t {
                            add(&mul(&c32(i64::from(j_tile)), &c32(i64::from(rk))), &kk_u)
                        } else {
                            add(&mul(&kk_u, &c32(i64::from(rn))), &c32(i64::from(j_tile)))
                        };
                        let base_tile = mul(&tile_idx, &c32(i64::from(rb)));
                        for nc in 0..n_chunks {
                            let bv = if ak == k_step {
                                let off = add(&base_tile, &c32(i64::from(nc * lanes * ak + kg * k_step)));
                                this.mem_load(&b_buf, &off, lanes * k_step, None)
                            } else {
                                let mut flat: SmallVec<[Arc<UOp>; 4]> =
                                    SmallVec::with_capacity((lanes * k_step) as usize);
                                for l in 0..lanes {
                                    let off = add(&base_tile, &c32(i64::from((nc * lanes + l) * ak + kg * k_step)));
                                    let chunk = this.mem_load(&b_buf, &off, k_step, None);
                                    for s in 0..k_step as usize {
                                        flat.push(elem(&chunk, s, k_step as usize));
                                    }
                                }
                                UOp::stack(flat)
                            };
                            if let Some(ref sf) = sign_flip_vec {
                                let bi = (jj * n_chunks + nc) as usize;
                                bs_cur[bi] =
                                    this.push(CpuDotKind::Avx512Vnni.wmma(sf.clone(), bv.clone(), bs_cur[bi].clone()));
                            }
                            b_vecs.push(bv);
                        }
                    }

                    for ii in 0..rm_cur {
                        let i_tile = i0 + ii;
                        let tile_idx = if a_t {
                            add(&mul(&kk_u, &c32(i64::from(rm))), &c32(i64::from(i_tile)))
                        } else {
                            add(&mul(&c32(i64::from(i_tile)), &c32(i64::from(rk))), &kk_u)
                        };
                        let base_tile = mul(&tile_idx, &c32(i64::from(ra)));
                        for mr in 0..am {
                            let off = add(&base_tile, &c32(i64::from(mr * ak + kg * k_step)));
                            let av = this.load_dot_a_group(&a_buf, &off, dot);
                            for jj in 0..rn_cur {
                                for nc in 0..n_chunks {
                                    let bi = (jj * n_chunks + nc) as usize;
                                    let ci = (((ii * rn_cur + jj) * am + mr) * n_chunks + nc) as usize;
                                    c_cur[ci] = this.push(dot.wmma(av.clone(), b_vecs[bi].clone(), c_cur[ci].clone()));
                                }
                            }
                        }
                    }
                }

                if let Some(kk_loop) = kk_loop {
                    for (buf, val) in c_accs.iter().zip(c_cur) {
                        this.mem_store_wide(buf, &c32(0), lanes, val);
                    }
                    for (buf, val) in bs_accs.iter().zip(bs_cur) {
                        this.mem_store_wide(buf, &c32(0), 16, val);
                    }
                    this.close_range(kk_loop);
                    c_cur = c_accs.iter().map(|buf| this.mem_load(buf, &c32(0), lanes, None)).collect();
                    bs_cur = bs_accs.iter().map(|buf| this.mem_load(buf, &c32(0), 16, None)).collect();
                }

                for ii in 0..rm_cur {
                    for jj in 0..rn_cur {
                        let g_tile = (i0 + ii) * rn + (j0 + jj);
                        for mr in 0..am {
                            for nc in 0..n_chunks {
                                let ci = (((ii * rn_cur + jj) * am + mr) * n_chunks + nc) as usize;
                                let mut val = c_cur[ci].clone();
                                if is_vnni {
                                    let bi = (jj * n_chunks + nc) as usize;
                                    val = this.vec_sub(&val, &bs_cur[bi], ScalarDType::Int32, 16);
                                }
                                let off = g_tile * rc + mr * an + nc * lanes;
                                this.mem_store_wide(dst_buf, &c32(i64::from(off)), lanes, val);
                            }
                        }
                    }
                }
            },
        );
    }

    /// Portable unpacked SIMD FMA / mul-add contraction (`Float32`, `Float16`,
    /// fallback `BFloat16`/`Int8`) over `Smem`/`Reg` operands using isolated
    /// 1-vector `AddrSpace::Reg` accumulators.
    #[allow(clippy::too_many_arguments)]
    fn cpu_simd_unpacked_fma(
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
        let [rm, rn] = issue.c.reps;
        let (am, an, ak) = (atom.m, atom.n, atom.k);
        let (ra, rb, rc) = (issue.a.frag_regs(), issue.b.frag_regs(), issue.c.frag_regs());
        let va_dtype = self.value(a).dtype;
        let vb_dtype = self.value(b).dtype;
        let vd_dtype = self.value(dst).dtype;
        let lanes = vec_lanes.min(an).max(1);
        let n_chunks = an / lanes;

        let simd_regs = u32::from(self.low.device.target.cpu_info().map_or(16, |c| c.simd_regs));
        let max_acc_vecs = (simd_regs * 3 / 4).max(4);
        let vecs_per_tile = (am * n_chunks).max(1);
        let max_tiles = (max_acc_vecs / vecs_per_tile).max(1);
        let (rm_c, rn_c) = choose_simd_microtile(rm, rn, max_tiles);

        debug_assert_eq!(self.value(a).place, Place::Reg, "unpacked CpuSimd A is Place::Reg");
        debug_assert_eq!(self.value(b).place, Place::Reg, "unpacked CpuSimd B is Place::Reg");
        let a_buf = self.reg_buf(a);
        let b_buf = self.reg_buf(b);
        let c_dt = DType::Scalar(vd_dtype);

        self.emit_cpu_microtiles(
            acc,
            dst,
            rm,
            rn,
            rm_c,
            rn_c,
            false,
            |this, i0, rm_cur, j0, rn_cur, acc_buf, dst_buf| {
                let acc_buf = acc_buf.expect("unpacked fma preserves acc");
                let total_vecs = (rm_cur * rn_cur * am * n_chunks) as usize;
                let mut c_cur: Vec<Arc<UOp>> = Vec::with_capacity(total_vecs);
                for ii in 0..rm_cur {
                    for jj in 0..rn_cur {
                        let g_tile = (i0 + ii) * rn + (j0 + jj);
                        for mr in 0..am {
                            for nc in 0..n_chunks {
                                let off = g_tile * rc + mr * an + nc * lanes;
                                c_cur.push(this.mem_load(acc_buf, &c32(i64::from(off)), lanes, None));
                            }
                        }
                    }
                }

                let rolled = rk > 4 || rm * rn > max_tiles;
                let (c_accs, kk_loop) = if rolled && rk > 1 {
                    let bufs: Vec<Arc<UOp>> = (0..total_vecs).map(|_| this.alloc_vec_acc(vd_dtype, lanes)).collect();
                    for (buf, val) in bufs.iter().zip(c_cur) {
                        this.mem_store_wide(buf, &c32(0), lanes, val);
                    }
                    let loop_r = this.open_range(c32(i64::from(rk)));
                    c_cur = bufs.iter().map(|buf| this.mem_load(buf, &c32(0), lanes, None)).collect();
                    (Some(bufs), Some(loop_r))
                } else {
                    (None, None)
                };

                let trips = if kk_loop.is_some() { 1 } else { rk };
                for kk_static in 0..trips {
                    let kk_u = kk_loop.clone().unwrap_or_else(|| c32(i64::from(kk_static)));
                    for k_inner in 0..ak {
                        let mut b_vecs: Vec<Arc<UOp>> = Vec::with_capacity((rn_cur * n_chunks) as usize);
                        for jj in 0..rn_cur {
                            let j_tile = j0 + jj;
                            let tile_idx = if b_t {
                                add(&mul(&c32(i64::from(j_tile)), &c32(i64::from(rk))), &kk_u)
                            } else {
                                add(&mul(&kk_u, &c32(i64::from(rn))), &c32(i64::from(j_tile)))
                            };
                            let base = mul(&tile_idx, &c32(i64::from(rb)));
                            for nc in 0..n_chunks {
                                let bv = if lanes == 1 {
                                    let off = add(&base, &c32(i64::from(nc * ak + k_inner)));
                                    this.mem_load(&b_buf, &off, 1, None)
                                } else {
                                    let elems: SmallVec<[Arc<UOp>; 4]> = (0..lanes)
                                        .map(|l| {
                                            let off = add(&base, &c32(i64::from((nc * lanes + l) * ak + k_inner)));
                                            this.mem_load(&b_buf, &off, 1, None)
                                        })
                                        .collect();
                                    UOp::stack(elems)
                                };
                                let bv = if vb_dtype != vd_dtype { bv.cast(c_dt.clone()) } else { bv };
                                b_vecs.push(bv);
                            }
                        }

                        for ii in 0..rm_cur {
                            let i_tile = i0 + ii;
                            let tile_idx = if a_t {
                                add(&mul(&kk_u, &c32(i64::from(rm))), &c32(i64::from(i_tile)))
                            } else {
                                add(&mul(&c32(i64::from(i_tile)), &c32(i64::from(rk))), &kk_u)
                            };
                            let base = mul(&tile_idx, &c32(i64::from(ra)));
                            for mr in 0..am {
                                let a_off_elem = add(&base, &c32(i64::from(mr * ak + k_inner)));
                                let a_s = this.mem_load(&a_buf, &a_off_elem, 1, None);
                                let a_s = if va_dtype != vd_dtype { a_s.cast(c_dt.clone()) } else { a_s };
                                let a_vec = this.splat_vec(a_s, lanes);
                                for jj in 0..rn_cur {
                                    for nc in 0..n_chunks {
                                        let bi = (jj * n_chunks + nc) as usize;
                                        let ci = (((ii * rn_cur + jj) * am + mr) * n_chunks + nc) as usize;
                                        c_cur[ci] =
                                            UOp::try_mulacc(a_vec.clone(), b_vecs[bi].clone(), c_cur[ci].clone())
                                                .expect("simd fma");
                                    }
                                }
                            }
                        }
                    }
                }

                if let (Some(bufs), Some(loop_r)) = (c_accs, kk_loop) {
                    for (buf, val) in bufs.iter().zip(c_cur) {
                        this.mem_store_wide(buf, &c32(0), lanes, val);
                    }
                    this.close_range(loop_r);
                    c_cur = bufs.iter().map(|buf| this.mem_load(buf, &c32(0), lanes, None)).collect();
                }

                for ii in 0..rm_cur {
                    for jj in 0..rn_cur {
                        let g_tile = (i0 + ii) * rn + (j0 + jj);
                        for mr in 0..am {
                            for nc in 0..n_chunks {
                                let ci = (((ii * rn_cur + jj) * am + mr) * n_chunks + nc) as usize;
                                let off = g_tile * rc + mr * an + nc * lanes;
                                this.mem_store_wide(dst_buf, &c32(i64::from(off)), lanes, c_cur[ci].clone());
                            }
                        }
                    }
                }
            },
        );
    }
}
