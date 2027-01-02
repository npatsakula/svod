//! CPU target emitters: rolled single-lane SIMD vector lowering plus modular
//! ISA-specific contraction emitters (`simd`, `arm_sme`, `apple_amx`,
//! `intel_amx`).
//!
//! Each ISA module is self-contained: any LLVM target attributes, target
//! features, or intrinsic declarations it requires are hoisted through
//! `Op::Custom` directives rather than hardcoded in `svod-codegen`.

mod apple_amx;
pub(crate) mod arm_sme;
mod chunked;
mod intel_amx;
mod pack;
pub(crate) mod simd;

use std::sync::Arc;

use svod_dtype::{AddrSpace, DType, ScalarDType};
use svod_ir::{ConstValue, Op, UOp, ops as ir_ops};

use crate::atoms::{AtomEmit, MmaAtom, PanelPackKind};
use crate::ir::{Const, CopyMode, Laid, Place, Stmt, TileOp, ValId};
use crate::layouts::Issue;
use crate::lower::Result;

use super::*;

impl Emit<'_> {
    /// Whether this program executes any `Mma` lowered to the given CPU matrix emitter.
    fn uses_cpu_mma_matching(&self, pred: impl Fn(&AtomEmit) -> bool) -> bool {
        self.prog.walk().any(|(_, s)| {
            if let Stmt::Let { dst, op: TileOp::Mma { a, .. } } = s {
                self.low
                    .device
                    .target
                    .mma_on(self.low.core, self.value(*a).dtype, self.value(*dst).dtype)
                    .is_some_and(|atom| pred(&atom.emit))
            } else {
                false
            }
        })
    }

    /// Execute `prog.body` over the program's 3D grid on a single-lane CPU
    /// target: partition the flattened grid tiles contiguously across
    /// `target.sms` threads using the runtime `core_id` parameter, binding
    /// `self.blocks[0..3]` inside the outer tile loop while `alloca` buffers
    /// stay at level 0.
    pub(super) fn cpu_grid_body(&mut self) -> Result<()> {
        let apple_amx = self.uses_cpu_mma_matching(|e| matches!(e, AtomEmit::CpuAppleAmx { .. }))
            || self.prog.walk().any(|(_, s)| {
                if let Stmt::Copy { src, mode: CopyMode::Pack(_), .. } = s {
                    let dt = self.value(*src).dtype;
                    let acc = if dt == ScalarDType::Int8 { ScalarDType::Int32 } else { ScalarDType::Float32 };
                    self.low
                        .device
                        .target
                        .mma_on(self.low.core, dt, acc)
                        .is_some_and(|a| matches!(a.emit, AtomEmit::CpuAppleAmx { .. }))
                } else {
                    false
                }
            });
        if apple_amx {
            self.emit_apple_amx_prologue();
        }
        let ends: [Arc<UOp>; 3] = [
            self.sc(self.prog.grid[0]).cast(DType::Int32),
            self.sc(self.prog.grid[1]).cast(DType::Int32),
            self.sc(self.prog.grid[2]).cast(DType::Int32),
        ]
        .map(|e| self.hoist_value(e));
        let is_one = |u: &Arc<UOp>| matches!(u.op(), Op::Const(c) if c.0 == ConstValue::Int(1));
        let outer_pack = self.prog.walk().any(|(_, s)| {
            if let Stmt::Copy { src, mode: CopyMode::Pack(_), .. } = s {
                let dt = self.value(*src).dtype;
                let acc = if dt == ScalarDType::Int8 { ScalarDType::Int32 } else { ScalarDType::Float32 };
                matches!(self.low.device.target.panel_pack(self.low.core, dt, acc), Some(PanelPackKind::Outer { .. }))
            } else {
                false
            }
        });
        let threads = if outer_pack {
            self.low.device.target.cpu_info().map_or_else(
                || self.low.device.target.sms.unwrap_or(1).max(1) as i64,
                |i| i.matrix_concurrency() as i64,
            )
        } else {
            self.low.device.target.sms.unwrap_or(1).max(1) as i64
        };
        let one_per_core = is_one(&ends[1])
            && is_one(&ends[2])
            && matches!(ends[0].op(), Op::Const(c) if c.0 == ConstValue::Int(threads));
        if one_per_core {
            let bx = if threads > 1 {
                let slot = self.params.len() + self.prog.vars.len();
                self.hoist(UOp::scalar_param(slot, Some("core_id".to_string()), DType::Int32, 0, threads - 1))
            } else {
                c32(0)
            };
            self.blocks = [Some(bx), Some(c32(0)), Some(c32(0))];
            self.block(&self.prog.body)?;
        } else {
            let (plane, total) = if is_one(&ends[1]) && is_one(&ends[2]) {
                (ends[0].clone(), ends[0].clone())
            } else {
                let plane = self.hoist_value(mul(&ends[0], &ends[1]));
                let total = self.hoist_value(mul(&plane, &ends[2]));
                (plane, total)
            };
            let (range, linear) = if threads > 1 {
                let slot = self.params.len() + self.prog.vars.len();
                let core_id =
                    self.hoist(UOp::scalar_param(slot, Some("core_id".to_string()), DType::Int32, 0, threads - 1));
                let t_const = c32(threads);
                let base = self.hoist_value(total.try_cdiv(&t_const).expect("base"));
                let rem = self.hoist_value(total.try_cmod(&t_const).expect("rem"));
                let extra = self.hoist_value(minimum(&core_id, &rem).expect("extra"));
                let start = self.hoist_value(add(&mul(&core_id, &base), &extra));
                let has_extra = self.hoist_value(core_id.try_cmplt(&rem).expect("has_extra").cast(DType::Int32));
                let count = self.hoist_value(add(&base, &has_extra));
                let range = self.open_range(count);
                let tile_level = self.level();
                let linear = self.hoist_at(add(&start, &range), tile_level);
                (range, linear)
            } else {
                let range = self.open_range(total);
                let linear = range.clone();
                (range, linear)
            };
            let tile_level = self.level();
            let hoist_tile = |e: &mut Self, u: Arc<UOp>| {
                if matches!(u.op(), Op::Const(..) | Op::VConst(..)) { u } else { e.hoist_at(u, tile_level) }
            };
            let (bx, by, bz) = if is_one(&ends[1]) && is_one(&ends[2]) {
                (linear, c32(0), c32(0))
            } else {
                let bx = hoist_tile(self, linear.try_cmod(&ends[0]).expect("bx"));
                let by = hoist_tile(self, linear.try_cdiv(&ends[0]).expect("row").try_cmod(&ends[1]).expect("by"));
                let bz = hoist_tile(self, linear.try_cdiv(&plane).expect("bz"));
                (bx, by, bz)
            };
            self.blocks = [Some(bx), Some(by), Some(bz)];
            self.block(&self.prog.body)?;
            self.close_range(range);
        }
        if apple_amx {
            self.emit_apple_amx_epilogue();
        }
        Ok(())
    }

    /// Whether this program is a hybrid vector+SME kernel (e.g. FlashAttention
    /// with online `Exp2` softmax alongside unpacked `ArmSme` contractions) that
    /// should keep its outer function in non-streaming 128-bit NEON and outline
    /// only the SME contractions into `noinline` streaming helpers.
    pub(super) fn uses_outlined_sme(&self) -> bool {
        let has_unpacked_sme = self.prog.walk().any(|(_, s)| {
            if let Stmt::Let { dst, op: TileOp::Mma { a, b, .. } } = s {
                let packed = matches!(self.value(*a).place, Place::Global { packed: true, .. })
                    && matches!(self.value(*b).place, Place::Global { packed: true, .. });
                !packed
                    && self
                        .low
                        .device
                        .target
                        .mma_on(self.low.core, self.value(*a).dtype, self.value(*dst).dtype)
                        .is_some_and(|atom| matches!(atom.emit, AtomEmit::CpuArmSme { .. }))
            } else {
                false
            }
        });
        has_unpacked_sme
            && self.prog.walk().any(|(_, s)| matches!(s, Stmt::Let { op: TileOp::Unary { f: UnaryOp::Exp2, .. }, .. }))
    }

    /// Effective SIMD vector width in bytes for this program on CPU: uses the
    /// streaming vector width when the program runs whole-function streaming SME,
    /// else the node's architectural SIMD width.
    pub(super) fn cpu_vec_bytes(&self) -> u32 {
        let target = &self.low.device.target;
        if self.has_mma
            && !self.uses_outlined_sme()
            && let Some(bytes) = target.cpu_streaming_vec_bytes_on(self.low.core)
        {
            return bytes;
        }
        target.cpu_info().map_or(16, |c| u32::from(c.simd_bytes))
    }

    /// Largest power-of-two SIMD vector width (derived from `simd_bytes / dtype.bytes()`,
    /// clamped to `1..=64`) that divides `count`, or `1` for `Bool` (avoiding
    /// LLVM's bit-packed `<w x i1>` memory representation).
    pub(super) fn cpu_vec_width(&self, dtype: ScalarDType, count: u32) -> u32 {
        if dtype == ScalarDType::Bool || count == 0 {
            return 1;
        }
        let elem_bytes = (dtype.bytes() as u32).max(1);
        let raw = (self.cpu_vec_bytes() / elem_bytes).clamp(1, 64);
        let mut w = 1u32 << raw.ilog2();
        while w > 1 && !count.is_multiple_of(w) {
            w /= 2;
        }
        w
    }

    /// Splat a runtime scalar value to a `w`-wide vector (identity when `w == 1`).
    pub(super) fn splat_vec(&self, val: Arc<UOp>, w: u32) -> Arc<UOp> {
        if w == 1 { val } else { UOp::stack(std::iter::repeat_n(val, w as usize).collect()) }
    }

    /// Hoisted `w`-wide constant vector of `dtype` (bare scalar constant when `w == 1`).
    pub(super) fn splat_const(&mut self, dtype: ScalarDType, val: ConstValue, w: u32) -> Arc<UOp> {
        let c = UOp::const_(DType::Scalar(dtype), val);
        if w == 1 { c } else { self.hoist_zero(UOp::stack(std::iter::repeat_n(c, w as usize).collect())) }
    }

    /// Negate a `w`-wide vector or scalar of `dtype`.
    pub(super) fn vec_neg(&mut self, x: &Arc<UOp>, dtype: ScalarDType, w: u32) -> Arc<UOp> {
        if w == 1 {
            x.neg()
        } else {
            let c = if dtype.is_float() { ConstValue::Float(-1.0) } else { ConstValue::Int(-1) };
            let neg_one = self.splat_const(dtype, c, w);
            x.try_mul(&neg_one).expect("vec neg")
        }
    }

    /// Subtract two `w`-wide vectors or scalars of `dtype`.
    pub(super) fn vec_sub(&mut self, x: &Arc<UOp>, y: &Arc<UOp>, dtype: ScalarDType, w: u32) -> Arc<UOp> {
        if w == 1 {
            x.try_sub(y).expect("sub")
        } else {
            let ny = self.vec_neg(y, dtype, w);
            x.try_add(&ny).expect("vec sub")
        }
    }

    /// Elementwise minimum of two `w`-wide vectors or scalars of `dtype`:
    /// NaN-ignoring IEEE `minnum` (`-maxnum(-x, -y)`) for floating-point types
    /// (matching GPU `minimum`), and `cmplt + where` for integers (exact even at `MIN`).
    pub(super) fn vec_min(&mut self, x: &Arc<UOp>, y: &Arc<UOp>, dtype: ScalarDType, w: u32) -> Arc<UOp> {
        if dtype.is_float() {
            let nx = self.vec_neg(x, dtype, w);
            let ny = self.vec_neg(y, dtype, w);
            let mx = nx.try_max(&ny).expect("vec fmin maxnum");
            self.vec_neg(&mx, dtype, w)
        } else {
            x.try_cmplt(y).and_then(|lt| UOp::try_where(lt, x.clone(), y.clone())).expect("vec imin")
        }
    }

    /// Dispatch a CPU `MmaAtom` contraction to its ISA-specific emitter.
    #[allow(clippy::too_many_arguments)]
    pub(in crate::lower::emit) fn emit_cpu_mma(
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
    ) -> Result<()> {
        match &atom.emit {
            AtomEmit::CpuSimd { vec_lanes } => {
                self.cpu_simd_mma(dst, acc, a, b, a_t, b_t, atom, issue, rk, *vec_lanes);
                Ok(())
            }
            AtomEmit::CpuArmSme { svl_bytes, .. } => {
                self.cpu_arm_sme_mma(dst, acc, a, b, a_t, b_t, atom, issue, *svl_bytes)
            }
            AtomEmit::CpuAppleAmx { version } => {
                self.cpu_apple_amx_mma(dst, acc, a, b, a_t, b_t, atom, issue, *version)
            }
            AtomEmit::CpuIntelAmx => self.cpu_intel_amx_mma(dst, acc, a, b, a_t, b_t, atom, issue),
            AtomEmit::Wmma(_) => unreachable!("GPU Wmma handled in emit/compute.rs"),
        }
    }

    /// Allocate or reuse a 64-byte-aligned level-0 L1d (`AddrSpace::Local`)
    /// scratch buffer of at least `words` 32-bit `Float32` slots, keyed by
    /// `slot_key` so `A` and `B` packing buffers never alias each other.
    pub(super) fn matrix_pack_buf(&mut self, slot_key: u8, words: usize) -> Arc<UOp> {
        let key = (slot_key, words);
        if let Some(buf) = self.matrix_scratch.get(&key) {
            return buf.clone();
        }
        let buf = UOp::committed_buffer(self.local_slot, words, DType::Float32, AddrSpace::Local);
        self.local_slot += 1;
        let buf = self.hoist(buf);
        self.matrix_scratch.insert(key, buf.clone());
        buf
    }

    /// Resolve the base buffer and starting element offset of an operand tile
    /// (`Place::Smem` or `Place::Reg`) for CPU 2D matrix atoms.
    pub(super) fn matrix_operand_buf(&mut self, v: ValId) -> (Arc<UOp>, Arc<UOp>) {
        let val = self.value(v).clone();
        match &val.place {
            Place::Smem { alloc, offset } => (self.smem_as(alloc.index(), val.dtype), self.sc(*offset)),
            Place::Reg => (self.reg_buf(v), c32(0)),
            Place::Global { .. } => unreachable!("matrix operand is materialized to Smem or Reg"),
        }
    }

    /// Allocate an isolated 1-vector `AddrSpace::Reg` accumulator buffer
    /// (`[lanes x dtype]`) indexed solely at constant offset 0 so LLVM `mem2reg`
    /// promotes it deterministically into a pure SSA `phi` across K-loops.
    pub(super) fn alloc_vec_acc(&mut self, dtype: ScalarDType, lanes: u32) -> Arc<UOp> {
        let buf = UOp::committed_buffer(self.reg_slot, lanes as usize, DType::Scalar(dtype), AddrSpace::Reg);
        self.reg_slot += 1;
        self.hoist(buf)
    }

    /// Execute a 2D CPU MMA micro-tile loop over `(0..rm, 0..rn)` in blocks of
    /// `(rm_c, rn_c)`, resolving `acc_buf` (respecting `zero_tiles` when
    /// `honor_zero_acc` is true), `dst_buf`, and trailing `slots` invalidation.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn emit_cpu_microtiles(
        &mut self,
        acc: ValId,
        dst: ValId,
        rm: u32,
        rn: u32,
        rm_c: u32,
        rn_c: u32,
        honor_zero_acc: bool,
        mut body: impl FnMut(&mut Self, u32, u32, u32, u32, Option<&Arc<UOp>>, &Arc<UOp>),
    ) {
        let acc_buf = (!(honor_zero_acc && self.zero_tiles.contains(&acc))).then(|| self.reg_buf(acc));
        let dst_buf = self.reg_buf(dst);
        let mut i0 = 0u32;
        while i0 < rm {
            let rm_cur = (rm - i0).min(rm_c);
            let mut j0 = 0u32;
            while j0 < rn {
                let rn_cur = (rn - j0).min(rn_c);
                body(self, i0, rm_cur, j0, rn_cur, acc_buf.as_ref(), &dst_buf);
                j0 += rn_cur;
            }
            i0 += rm_cur;
        }
        self.slots.retain(|&(id, _), _| id != dst_buf.id);
    }

    /// Emit a read-only pointer into `buf` at element offset `off` using
    /// `Op::Shrink` (never `Op::Index`, so `read_modify_writes` keeps read-only
    /// global `Param` buffers classified as inputs).
    pub(super) fn ro_ptr(&mut self, buf: &Arc<UOp>, off: &Arc<UOp>) -> Arc<UOp> {
        let dtype = DType::Scalar(buf.dtype().base());
        let shrink = ir_ops::Shrink { src: buf.clone(), offsets: off.clone(), sizes: c32(1) };
        self.hoist(UOp::new(Op::Shrink(shrink), dtype))
    }

    /// Block-level peepholes for CPU contractions:
    /// 1. Skip dead `Fill(0.0)` whose only consumer is an ARM SME `Mma` (which
    ///    issues `zero {za}` directly) or a pre-packed `CpuSimd` `Mma` (which
    ///    initializes its SSA accumulator phis directly from `zeroinitializer`).
    /// 2. Fuse pre-packed ARM SME `Mma -> [identity f32 Cast] -> global Copy`
    ///    into a direct hardware tile store into global `C`.
    ///
    /// Returns `Ok(Some(consumed_stmts))` when a peephole handled `stmts[i..]`.
    pub(super) fn try_cpu_block_peephole(&mut self, stmts: &[Stmt<Laid>], i: usize) -> Result<Option<usize>> {
        if !self.low.device.target.is_cpu() {
            return Ok(None);
        }
        if let (
            Stmt::Let { dst: z, op: TileOp::Fill(c) },
            Some(Stmt::Let { dst: mma_dst, op: TileOp::Mma { acc, a, b, .. } }),
        ) = (&stmts[i], stmts.get(i + 1))
            && (matches!(c, Const::Int(0)) || matches!(c, Const::Float(v) if *v == 0.0))
            && acc == z
            && !self.phis.contains(&self.root(*z))
            && self.uses.get(z) == Some(&1)
        {
            let a_packed = matches!(self.value(*a).place, Place::Global { packed: true, .. });
            let b_packed = matches!(self.value(*b).place, Place::Global { packed: true, .. });
            let elides_zero = self
                .low
                .device
                .target
                .mma_on(self.low.core, self.value(*a).dtype, self.value(*mma_dst).dtype)
                .is_some_and(|atom| {
                    matches!(atom.emit, AtomEmit::CpuArmSme { .. } | AtomEmit::CpuAppleAmx { .. })
                        || (a_packed && b_packed && matches!(atom.emit, AtomEmit::CpuSimd { .. }))
                });
            if elides_zero {
                self.zero_tiles.insert(*z);
                return Ok(Some(1));
            }
        }

        if !self.low.device.target.has_cpu_matrix() {
            return Ok(None);
        }

        if let Stmt::Let { dst: mma_dst, op: TileOp::Mma { acc, a, b, a_t, b_t, orient } } = &stmts[i] {
            let fused = match (stmts.get(i + 1), stmts.get(i + 2)) {
                (Some(Stmt::Copy { dst: c_dst, src, .. }), _)
                    if src == mma_dst
                        && !self.phis.contains(&self.root(*mma_dst))
                        && self.uses.get(mma_dst) == Some(&1) =>
                {
                    Some((*c_dst, 2usize))
                }
                (
                    Some(Stmt::Let { dst: out, op: TileOp::Cast { src: c_src, to: ScalarDType::Float32, .. } }),
                    Some(Stmt::Copy { dst: c_dst, src: copy_src, .. }),
                ) if c_src == mma_dst
                    && copy_src == out
                    && !self.phis.contains(&self.root(*mma_dst))
                    && !self.phis.contains(&self.root(*out))
                    && self.uses.get(mma_dst) == Some(&1)
                    && self.uses.get(out) == Some(&1) =>
                {
                    Some((*c_dst, 3usize))
                }
                _ => None,
            };
            if let Some((c_dst, step)) = fused
                && (self.try_cpu_arm_sme_mma_to_global(c_dst, *acc, *a, *b, *a_t, *b_t, *orient, *mma_dst)?
                    || self.try_cpu_apple_amx_mma_to_global(c_dst, *acc, *a, *b, *a_t, *b_t, *orient, *mma_dst)?)
            {
                self.advance(c_dst);
                self.list.within(&self.prog.name)?;
                return Ok(Some(step));
            }
        }
        Ok(None)
    }

    /// Move carried register tile `src -> dst` via a rolled SIMD loop on large
    /// single-lane register tiles. Returns `true` when handled.
    pub(super) fn try_cpu_move_carried(&mut self, dst: ValId, src: ValId) -> bool {
        let regs = self.layout(dst).regs();
        if !self.low.device.target.is_single_lane() || regs < 32 {
            return false;
        }
        let w = self.cpu_vec_width(self.value(dst).dtype, regs);
        let chunks = (regs / w) as i64;
        let src_buf = self.reg_buf(src);
        let dst_buf = self.reg_buf(dst);
        let i = self.open_range(c32(chunks));
        let off = if w == 1 { i.clone() } else { mul(&i, &c32(w as i64)) };
        let v = self.mem_load(&src_buf, &off, w, None);
        self.mem_store_wide(&dst_buf, &off, w, v);
        self.close_range(i);
        self.slots.retain(|&(id, _), _| id != dst_buf.id);
        true
    }

    /// Inline vector `2^x` (degree-5 Chebyshev minimax on `[0, 1]`, max rel
    /// err ~1e-7) so CPU SIMD and streaming SVE never emit scalar libm `exp2f`
    /// calls or streaming-mode exit/re-entry flushes.
    pub(super) fn cpu_exp2_wide(&mut self, x: &Arc<UOp>, w: usize) -> Arc<UOp> {
        let w = w as u32;
        let lo = self.splat_const(ScalarDType::Float32, ConstValue::Float(-127.0), w);
        let hi = self.splat_const(ScalarDType::Float32, ConstValue::Float(128.0), w);
        let x_lo = x.try_max(&lo).expect("exp2 lo");
        let below_hi = x_lo.try_cmplt(&hi).expect("exp2 cmp hi");
        let xc = UOp::try_where(below_hi, x_lo, hi).expect("exp2 hi");
        let n = UOp::floor(xc.clone());
        let neg_one = self.splat_const(ScalarDType::Float32, ConstValue::Float(-1.0), w);
        let f = UOp::try_mulacc(n.clone(), neg_one, xc).expect("exp2 frac");
        let c5 = self.splat_const(ScalarDType::Float32, ConstValue::Float(1.893_754_058e-3), w);
        let c4 = self.splat_const(ScalarDType::Float32, ConstValue::Float(8.949_590_423e-3), w);
        let c3 = self.splat_const(ScalarDType::Float32, ConstValue::Float(5.586_033_708e-2), w);
        let c2 = self.splat_const(ScalarDType::Float32, ConstValue::Float(2.401_418_182e-1), w);
        let c1 = self.splat_const(ScalarDType::Float32, ConstValue::Float(6.931_544_897e-1), w);
        let c0 = self.splat_const(ScalarDType::Float32, ConstValue::Float(9.999_998_984e-1), w);
        let p = UOp::try_mulacc(c5, f.clone(), c4).expect("exp2 p4");
        let p = UOp::try_mulacc(p, f.clone(), c3).expect("exp2 p3");
        let p = UOp::try_mulacc(p, f.clone(), c2).expect("exp2 p2");
        let p = UOp::try_mulacc(p, f.clone(), c1).expect("exp2 p1");
        let p = UOp::try_mulacc(p, f, c0).expect("exp2 p0");
        let bias = self.splat_const(ScalarDType::Int32, ConstValue::Int(127), w);
        let shift23 = self.splat_const(ScalarDType::Int32, ConstValue::Int(23), w);
        let pow2n = n
            .cast(DType::Int32)
            .try_add(&bias)
            .expect("exp2 bias")
            .try_shl_op(&shift23)
            .expect("exp2 shl")
            .bitcast(DType::Float32);
        pow2n.try_mul(&p).expect("exp2 mul")
    }
}
