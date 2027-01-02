//! Portable CPU SIMD outer-product contraction emitter ([`AtomEmit::CpuSimd`]).
//!
//! Uses `vec_lanes`-wide f32 vector UOps (`UOp::try_mulacc`) so LLVM lowers to
//! native indexed/broadcast FMAs across NEON, AVX2, AVX-512, SVE, and RVV with
//! zero architecture-specific intrinsics.

use std::sync::Arc;

use svod_dtype::DType;
use svod_ir::UOp;

use crate::atoms::MmaAtom;
use crate::ir::ValId;
use crate::layouts::Issue;

use super::super::*;

impl Emit<'_> {
    /// Emit a portable CPU SIMD outer-product contraction using `vec_lanes`-wide
    /// f32 Svod vector UOps (`UOp::try_mulacc`).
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
        // SIMD register file, leaving headroom for A/B loads without spilling.
        let simd_regs = u32::from(self.low.device.target.cpu_info().map_or(16, |c| c.simd_regs));
        let tile_vecs = (m * n_vecs).max(1);
        let max_tiles = ((simd_regs / 2).max(4) / tile_vecs).max(1);

        // For large tiles or deep K (e.g. FlashAttention `d = 64/128`), chunk
        // `(rm, rn)` into register-resident micro-tiles and roll `kk in 0..rk`
        // to avoid multi-thousand-instruction unrolled basic blocks and spills.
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
                    let mut a_rows = Vec::with_capacity((rm_cur * m) as usize);
                    for ii in 0..rm_cur {
                        let i = i0 + ii;
                        let a_blk = if a_t {
                            add(&mul(&kk, &c32(rm as i64)), &c32(i as i64))
                        } else {
                            add(&c32((i * rk) as i64), &kk)
                        };
                        let a_base = mul(&a_blk, &c32(ra as i64));
                        for r in 0..m {
                            let off = add(&a_base, &c32((r * k) as i64));
                            let row = self.mem_load(&a_buf, &off, k, None);
                            let row = if needs_cast { row.cast(vc_scalar_dtype.clone()) } else { row };
                            a_rows.push(row);
                        }
                    }
                    let mut b_rows = Vec::with_capacity((rn_cur * n) as usize);
                    for jj in 0..rn_cur {
                        let j = j0 + jj;
                        let b_blk = if b_t {
                            add(&c32((j * rk) as i64), &kk)
                        } else {
                            add(&mul(&kk, &c32(rn as i64)), &c32(j as i64))
                        };
                        let b_base = mul(&b_blk, &c32(rb as i64));
                        for col in 0..n {
                            let off = add(&b_base, &c32((col * k) as i64));
                            let row = self.mem_load(&b_buf, &off, k, None);
                            let row = if needs_cast { row.cast(vc_scalar_dtype.clone()) } else { row };
                            b_rows.push(row);
                        }
                    }
                    let n_c = (rm_cur * rn_cur * m * n_vecs) as usize;
                    let mut c_vecs = Vec::with_capacity(n_c);
                    for idx in 0..n_c {
                        let off = c32((idx as u32 * vec_lanes) as i64);
                        c_vecs.push(self.mem_load(&c_tmp, &off, vec_lanes, None));
                    }
                    for p in 0..k {
                        let mut b_p = Vec::with_capacity((rn_cur * n_vecs) as usize);
                        for jj in 0..rn_cur {
                            for v in 0..n_vecs {
                                let bv = if vec_lanes == 1 {
                                    elem(&b_rows[(jj * n + v) as usize], p as usize, k as usize)
                                } else {
                                    let lanes: smallvec::SmallVec<[Arc<UOp>; 16]> = (0..vec_lanes)
                                        .map(|l| {
                                            elem(&b_rows[(jj * n + v * vec_lanes + l) as usize], p as usize, k as usize)
                                        })
                                        .collect();
                                    UOp::stack(lanes.into_iter().collect())
                                };
                                b_p.push(bv);
                            }
                        }
                        for ii in 0..rm_cur {
                            for r in 0..m {
                                let a_elem = elem(&a_rows[(ii * m + r) as usize], p as usize, k as usize);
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

        let total_m = (rm * m) as usize;
        let total_n = (rn * n) as usize;
        let total_nv = (rn * n_vecs) as usize;
        for kk in 0..rk {
            let mut a_rows = Vec::with_capacity(total_m);
            for i in 0..rm {
                let a_base = block_a(i, kk) * ra;
                for r in 0..m {
                    let row = self.stacked(a, a_base + r * k, k);
                    let row = if needs_cast { row.cast(vc_scalar_dtype.clone()) } else { row };
                    a_rows.push(row);
                }
            }
            let mut b_rows = Vec::with_capacity(total_n);
            for j in 0..rn {
                let b_base = block_b(j, kk) * rb;
                for col in 0..n {
                    let row = self.stacked(b, b_base + col * k, k);
                    let row = if needs_cast { row.cast(vc_scalar_dtype.clone()) } else { row };
                    b_rows.push(row);
                }
            }

            for p in 0..k {
                let mut b_p = Vec::with_capacity(total_nv);
                for j in 0..rn {
                    for v in 0..n_vecs {
                        let bv = if vec_lanes == 1 {
                            elem(&b_rows[(j * n + v) as usize], p as usize, k as usize)
                        } else {
                            let lanes: smallvec::SmallVec<[Arc<UOp>; 16]> = (0..vec_lanes)
                                .map(|l| elem(&b_rows[(j * n + v * vec_lanes + l) as usize], p as usize, k as usize))
                                .collect();
                            UOp::stack(lanes.into_iter().collect())
                        };
                        b_p.push(bv);
                    }
                }
                for i in 0..rm {
                    for r in 0..m {
                        let a_elem = elem(&a_rows[(i * m + r) as usize], p as usize, k as usize);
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
}
