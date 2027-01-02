//! CPU panel-packing emitter for `Stmt::Copy { mode: CopyMode::Pack(role) }`.
//!
//! Lowers global-to-packed-global panel copies directly inside the TK emitter
//! for both ARM SME (`za` horizontal-load / vertical-store transpose) and
//! portable CPU SIMD (`@llvm.memcpy` / `@llvm.memset` row panels for A,
//! cache-line-tiled 4×4 `<4 x i32>` SIMD transpose + scalar-vector tail for B).

use std::fmt::Write;

use smallvec::smallvec;
use svod_cpu::isa::{apple_amx, arm_sme};
use svod_dtype::{DType, ScalarDType};
use svod_ir::UOp;

use crate::atoms::{AtomEmit, PanelPackKind};
use crate::ir::{PackRole, Place, ScalarId, ValId};
use crate::lower::{Result, UnsupportedSnafu};

use super::super::*;

const MEMCPY_DECL: &str =
    "declare void @llvm.memcpy.p0.p0.i64(ptr noalias writeonly, ptr noalias readonly, i64, i1 immarg)";
const MEMSET_DECL: &str = "declare void @llvm.memset.p0.i64(ptr writeonly, i8, i64, i1 immarg)";

impl Emit<'_> {
    /// Emit a target-native panel pack from global view `src` into pre-packed
    /// global view `dst` for operand `role`.
    pub(in crate::lower::emit) fn cpu_pack_panel(&mut self, dst: ValId, src: ValId, role: PackRole) -> Result<()> {
        let (d, s) = (self.view(dst), self.view(src));
        let Some(Place::Global { offset: d_off, packed: true, .. }) = d.place else {
            return UnsupportedSnafu { what: "CopyMode::Pack into non-packed destination" }.fail();
        };
        let Some(Place::Global { offset: s_off, stride: [s0, _], bounds, rows, .. }) = s.place else {
            return UnsupportedSnafu { what: "CopyMode::Pack from non-global source" }.fail();
        };
        let acc = if d.dtype == ScalarDType::Int8 { ScalarDType::Int32 } else { ScalarDType::Float32 };
        let Some(atom) = self.low.device.target.mma_on(self.low.core, d.dtype, acc).cloned() else {
            return UnsupportedSnafu {
                what: format!("CopyMode::Pack on {}", self.low.device.target.arch.target_name()),
            }
            .fail();
        };
        let Some(kind) = atom.emit.panel_pack(d.dtype) else {
            return UnsupportedSnafu {
                what: format!("CopyMode::Pack on {}", self.low.device.target.arch.target_name()),
            }
            .fail();
        };
        match (kind, atom.emit) {
            (PanelPackKind::Outer { row_bytes, .. }, AtomEmit::CpuArmSme { .. }) => {
                self.cpu_pack_arm_sme(&d, d_off, &s, bounds[0], rows.is_some(), row_bytes as usize)
            }
            (PanelPackKind::Outer { .. }, AtomEmit::CpuAppleAmx { .. }) => {
                self.cpu_pack_apple_amx(&d, d_off, &s, bounds[0], rows.is_some())
            }
            (PanelPackKind::Vnni { .. }, _) => match role {
                PackRole::A => self.cpu_pack_simd_a(&d, d_off, &s),
                PackRole::B => self.cpu_pack_simd_b(&d, d_off, &s, s_off, s0, bounds[0]),
            },
            _ => UnsupportedSnafu { what: format!("CopyMode::Pack on {}", self.low.device.target.arch.target_name()) }
                .fail(),
        }
    }

    fn cpu_pack_apple_amx(
        &mut self,
        d: &View,
        d_off: ScalarId,
        s: &View,
        row_bound: Option<ScalarId>,
        has_rows: bool,
    ) -> Result<()> {
        let elem_bytes = d.dtype.bytes() as i64;
        let tile = 16i64;
        let col_chunk = 64 / elem_bytes;
        let tpg = 4 / elem_bytes;
        let z_stride = elem_bytes;
        let (panel, cols) = (d.shape.rows as i64, d.shape.cols as i64);
        snafu::ensure!(
            panel % tile == 0 && cols % col_chunk == 0,
            UnsupportedSnafu { what: format!("Apple AMX panel pack of {panel}×{cols}") }
        );
        let (n_tiles, k_blocks) = (panel / tile, cols / col_chunk);
        let n_groups = (n_tiles + tpg - 1) / tpg;
        let d_base = self.sc(d_off);
        let scratch = (n_tiles % tpg != 0).then(|| self.matrix_pack_buf(0, 16));

        let kb_range = (k_blocks > 1).then(|| self.open_range(c32(k_blocks)));
        let (col_off, dst_kb_base) = match &kb_range {
            Some(kb) => {
                let col_off = self.hoist(mul(kb, &c32(col_chunk)));
                let dst_off = add(&d_base, &mul(kb, &c32(col_chunk * panel)));
                (col_off, self.hoist(dst_off))
            }
            None => (c32(0), d_base),
        };

        for g in 0..n_groups {
            let group_tiles = (n_tiles - g * tpg).min(tpg);
            if has_rows || row_bound.is_some() {
                let tz = self.next_tag();
                self.push(apple_amx::zero_z_all(tz));
            }
            for s_idx in 0..group_tiles {
                let ti = g * tpg + s_idx;
                let rows_end = if has_rows {
                    c32(tile)
                } else if let Some(b0) = row_bound {
                    let b0_i32 = self.sc(b0).cast(DType::Int32);
                    let rem = b0_i32.try_sub(&c32(ti * tile)).expect("rem").try_max(&c32(0)).expect("max0");
                    self.hoist(minimum(&rem, &c32(tile)).expect("valid"))
                } else {
                    c32(tile)
                };
                let r = self.open_range(rows_end);
                let row = self.hoist(self.widened(add(&c32(ti * tile), &r)));
                let (src_off, gate) = self.address(s, &Coord::plain(row, col_off.clone()));
                let gate = has_rows.then_some(gate).flatten();
                let safe_off = match &gate {
                    Some(g_cond) => self.hoist(
                        UOp::try_where(g_cond.clone(), src_off.clone(), src_off.const_like(0)).expect("safe_off"),
                    ),
                    None => src_off,
                };
                let src_ptr = self.ro_ptr(&s.buf, &safe_off);
                let z_row = mul(&add(&c32(s_idx * tile), &r), &c32(z_stride));
                let t = self.next_tag();
                let load = apple_amx::ldz(src_ptr, z_row, t);
                match gate {
                    Some(g_cond) => {
                        let tag = self.next_tag();
                        let if_ = self.push(UOp::if_(g_cond, smallvec![]).rtag(Some(smallvec![tag as usize])));
                        self.push(load);
                        self.push(UOp::endif(if_));
                    }
                    None => {
                        self.push(load);
                    }
                }
                self.close_range(r);
            }

            let c = self.open_range(c32(col_chunk));
            let t_ex = self.next_tag();
            self.push(apple_amx::extrv_col_to_y(elem_bytes, c.clone(), 0, t_ex));
            let dst_off = add(&dst_kb_base, &add(&mul(&c, &c32(panel)), &c32(g * tpg * tile)));
            let dst_ptr = self.access(&d.buf, &dst_off, 1);
            if group_tiles == tpg {
                let t_st = self.next_tag();
                self.push(apple_amx::sty(dst_ptr, 0, t_st));
            } else {
                let sc_buf = scratch.as_ref().expect("partial group scratch");
                let sc_ptr = self.access(sc_buf, &c32(0), 1);
                let t_st = self.next_tag();
                self.push(apple_amx::sty(sc_ptr.clone(), 0, t_st));
                let t_cp = self.next_tag();
                self.push(apple_amx::memcpy_row(dst_ptr, sc_ptr, (group_tiles * tile * elem_bytes) as usize, t_cp));
            }
            self.close_range(c);
        }

        if let Some(kb) = kb_range {
            self.close_range(kb);
        }
        Ok(())
    }

    fn cpu_pack_arm_sme(
        &mut self,
        d: &View,
        d_off: ScalarId,
        s: &View,
        row_bound: Option<ScalarId>,
        has_rows: bool,
        svl_bytes: usize,
    ) -> Result<()> {
        let tile = svl_bytes / 4;
        let k_per_step = 4 / d.dtype.bytes();
        let (panel, cols) = (d.shape.rows, d.shape.cols);
        snafu::ensure!(
            panel.is_multiple_of(tile) && cols.is_multiple_of(tile * k_per_step),
            UnsupportedSnafu { what: format!("ARM SME panel pack of {panel}×{cols}") }
        );
        let (n_tiles, k_blocks) = (panel / tile, cols / (tile * k_per_step));
        let header = arm_sme::fn_header(svl_bytes);
        let d_base = self.sc(d_off);

        let kb_range = (k_blocks > 1).then(|| self.open_range(c32(k_blocks as i64)));
        let (col_off, dst_kb_base) = match &kb_range {
            Some(kb) => {
                let col_off = self.hoist(mul(kb, &c32((tile * k_per_step) as i64)));
                let dst_off = add(&d_base, &mul(kb, &c32((tile * panel * k_per_step) as i64)));
                (col_off, self.hoist(dst_off))
            }
            None => (c32(0), d_base),
        };

        for ti in 0..n_tiles {
            let rows_end = if has_rows {
                let tz = self.next_tag();
                self.push(arm_sme::zero_za(&header, tz));
                c32(tile as i64)
            } else if let Some(b0) = row_bound {
                let tz = self.next_tag();
                self.push(arm_sme::zero_za(&header, tz));
                let b0_i32 = self.sc(b0).cast(DType::Int32);
                let rem = b0_i32.try_sub(&c32((ti * tile) as i64)).expect("rem").try_max(&c32(0)).expect("max0");
                self.hoist(minimum(&rem, &c32(tile as i64)).expect("valid"))
            } else {
                c32(tile as i64)
            };
            let r = self.open_range(rows_end);
            let row = self.hoist(self.widened(add(&c32((ti * tile) as i64), &r)));
            let (src_off, gate) = self.address(s, &Coord::plain(row, col_off.clone()));
            let gate = has_rows.then_some(gate).flatten();
            let safe_off = match &gate {
                Some(g) => {
                    self.hoist(UOp::try_where(g.clone(), src_off.clone(), src_off.const_like(0)).expect("safe_off"))
                }
                None => src_off,
            };
            let src_ptr = self.ro_ptr(&s.buf, &safe_off);
            let t = self.next_tag();
            let load = arm_sme::ld1w_horiz_single(&header, src_ptr, r.clone(), t);
            match gate {
                Some(g) => {
                    let tag = self.next_tag();
                    let if_ = self.push(UOp::if_(g, smallvec![]).rtag(Some(smallvec![tag as usize])));
                    self.push(load);
                    self.push(UOp::endif(if_));
                }
                None => {
                    self.push(load);
                }
            }
            self.close_range(r);

            let s_iv = self.open_range(c32(tile as i64));
            let dst_off = add(
                &dst_kb_base,
                &mul(&add(&mul(&s_iv, &c32(panel as i64)), &c32((ti * tile) as i64)), &c32(k_per_step as i64)),
            );
            let dst_ptr = self.access(&d.buf, &dst_off, 1);
            let t = self.next_tag();
            self.push(arm_sme::st1w_vert_single(dst_ptr, s_iv.clone(), t));
            self.close_range(s_iv);
        }

        if let Some(kb) = kb_range {
            self.close_range(kb);
        }
        Ok(())
    }

    fn cpu_pack_simd_a(&mut self, d: &View, d_off: ScalarId, s: &View) -> Result<()> {
        let (bm, kk, eb) = (d.shape.rows, d.shape.cols, d.dtype.bytes());
        let row_bytes = kk * eb;
        let align = (1usize << row_bytes.trailing_zeros()).min(64);
        let d_base = self.sc(d_off);
        let r = self.open_range(c32(bm as i64));
        let r_idx = self.hoist(self.widened(r.clone()));
        let dst_off = add(&d_base, &mul(&r_idx, &c32(kk as i64)));
        let dst_ptr = self.access(&d.buf, &dst_off, 1);
        let (src_off, gate) = self.address(s, &Coord::plain(r_idx, c32(0)));
        let t = self.next_tag();
        let memcpy = format!(
            "call void @llvm.memcpy.p0.p0.i64(ptr align {align} {{0}}, ptr align {eb} {{1}}, i64 {row_bytes}, i1 false)"
        );
        let (deps, code) = match gate {
            Some(g) => {
                let safe_off =
                    self.hoist(UOp::try_where(g.clone(), src_off.clone(), src_off.const_like(0)).expect("safe_off"));
                let src_ptr = self.ro_ptr(&s.buf, &safe_off);
                let ir = format!(
                    "{MEMCPY_DECL}\n{MEMSET_DECL}\n\
                     br i1 {{2}}, label %pa_cp_{t}, label %pa_zr_{t}\npa_cp_{t}:\n{memcpy}\nbr label %pa_dn_{t}\n\
                     pa_zr_{t}:\ncall void @llvm.memset.p0.i64(ptr align {align} {{0}}, i8 0, i64 {row_bytes}, i1 false)\n\
                     br label %pa_dn_{t}\npa_dn_{t}:"
                );
                (smallvec![dst_ptr, src_ptr, g], ir)
            }
            None => (smallvec![dst_ptr, self.ro_ptr(&s.buf, &src_off)], format!("{MEMCPY_DECL}\n{memcpy}")),
        };
        self.push(UOp::custom(deps, code, DType::Void).rtag(Some(smallvec![t as usize])));
        self.close_range(r);
        Ok(())
    }

    fn cpu_pack_simd_b(
        &mut self,
        d: &View,
        d_off: ScalarId,
        s: &View,
        s_off: ScalarId,
        s0: ScalarId,
        row_bound: Option<ScalarId>,
    ) -> Result<()> {
        let (bn, cols, eb) = (d.shape.rows, d.shape.cols, d.dtype.bytes());
        let k_step = super::simd::simd_pack_k_step(&self.low.device.target, d.dtype);
        snafu::ensure!(
            cols.is_multiple_of(k_step),
            UnsupportedSnafu { what: format!("SIMD B panel pack cols={cols} not divisible by k_step={k_step}") }
        );
        let ks_blk = cols / k_step;
        let ub = k_step * eb;
        let unit_ty = match ub {
            4 => "i32",
            2 => "i16",
            1 => "i8",
            other => return UnsupportedSnafu { what: format!("SIMD B panel pack unit_bytes={other}") }.fail(),
        };
        let Some(src_ld) = self.constant(s0) else {
            return UnsupportedSnafu { what: "SIMD B panel pack with non-constant row stride" }.fail();
        };
        let (src_row_bytes, dst_step_bytes) = ((src_ld as usize * eb) as u64, (bn * ub) as u64);
        let fast_4x4 = ub == 4 && bn.is_multiple_of(4) && ks_blk.is_multiple_of(4);

        let (d_base, s_base) = (self.sc(d_off), self.sc(s_off));
        let mut deps = smallvec![self.access(&d.buf, &d_base, 1), self.ro_ptr(&s.buf, &s_base)];
        let ragged = row_bound.is_some();
        if let Some(b0) = row_bound {
            let b0_i32 = self.sc(b0).cast(DType::Int32);
            let valid = self.hoist(minimum(&b0_i32, &c32(bn as i64)).expect("valid").try_max(&c32(0)).expect("max0"));
            deps.push(valid);
        }

        let t = self.next_tag();
        let emit_store = |code: &mut String, pfx: &str, u: usize, val: &str, tag: &str| {
            let off = (u as u64) * dst_step_bytes;
            let addr = if off == 0 && tag.is_empty() && ks_blk == 1 {
                format!("%{pfx}_rb_{t}")
            } else {
                let _ = writeln!(code, "%{pfx}_{tag}do_{t}_{u} = add nuw nsw i64 %{pfx}_rb_{t}, {off}");
                format!("%{pfx}_{tag}do_{t}_{u}")
            };
            let _ = writeln!(
                code,
                "%{pfx}_{tag}dp_{t}_{u} = getelementptr inbounds i8, ptr {{0}}, i64 {addr}\n\
                 store {unit_ty} {val}, ptr %{pfx}_{tag}dp_{t}_{u}, align {ub}"
            );
        };
        let emit_row_loop = |code: &mut String, pfx: &str, is_ragged: bool| {
            let _ = writeln!(code, "{pfx}_hdr_{t}:");
            if is_ragged {
                let _ = writeln!(code, "%{pfx}_v64_{t} = sext i32 {{2}} to i64");
            }
            let _ = writeln!(
                code,
                "br label %{pfx}_loop_{t}\n{pfx}_loop_{t}:\n\
                 %{pfx}_r_{t} = phi i64 [ 0, %{pfx}_hdr_{t} ], [ %{pfx}_rn_{t}, %{pfx}_latch_{t} ]\n\
                 %{pfx}_rb_{t} = mul nuw nsw i64 %{pfx}_r_{t}, {ub}"
            );
            if is_ragged {
                let _ = writeln!(
                    code,
                    "%{pfx}_ok_{t} = icmp slt i64 %{pfx}_r_{t}, %{pfx}_v64_{t}\n\
                     br i1 %{pfx}_ok_{t}, label %{pfx}_cp_{t}, label %{pfx}_zr_{t}\n{pfx}_cp_{t}:"
                );
            }
            let _ = writeln!(
                code,
                "%{pfx}_so_{t} = mul nuw nsw i64 %{pfx}_r_{t}, {src_row_bytes}\n\
                 %{pfx}_sp_{t} = getelementptr inbounds i8, ptr {{1}}, i64 %{pfx}_so_{t}"
            );
            if ks_blk > 1 {
                let _ = writeln!(code, "%{pfx}_vec_{t} = load <{ks_blk} x {unit_ty}>, ptr %{pfx}_sp_{t}, align {eb}");
            } else {
                let _ = writeln!(code, "%{pfx}_el_{t}_0 = load {unit_ty}, ptr %{pfx}_sp_{t}, align {eb}");
            }
            for u in 0..ks_blk {
                if ks_blk > 1 {
                    let _ = writeln!(
                        code,
                        "%{pfx}_el_{t}_{u} = extractelement <{ks_blk} x {unit_ty}> %{pfx}_vec_{t}, i32 {u}"
                    );
                }
                emit_store(code, pfx, u, &format!("%{pfx}_el_{t}_{u}"), "");
            }
            if is_ragged {
                let _ = writeln!(code, "br label %{pfx}_latch_{t}\n{pfx}_zr_{t}:");
                for u in 0..ks_blk {
                    emit_store(code, pfx, u, "0", "z");
                }
            }
            let _ = writeln!(
                code,
                "br label %{pfx}_latch_{t}\n{pfx}_latch_{t}:\n\
                 %{pfx}_rn_{t} = add nuw nsw i64 %{pfx}_r_{t}, 1\n\
                 %{pfx}_cmp_{t} = icmp slt i64 %{pfx}_rn_{t}, {bn}\n\
                 br i1 %{pfx}_cmp_{t}, label %{pfx}_loop_{t}, label %pb_done_{t}"
            );
        };

        let mut code = String::new();
        if fast_4x4 {
            let _ = writeln!(code, "br label %pb_entry_{t}\npb_entry_{t}:");
            if ragged {
                let _ = writeln!(
                    code,
                    "%pb_full_{t} = icmp eq i32 {{2}}, {bn}\n\
                     br i1 %pb_full_{t}, label %pb_f_hdr_{t}, label %pb_rag_hdr_{t}"
                );
            } else {
                let _ = writeln!(code, "br label %pb_f_hdr_{t}");
            }
            let _ = writeln!(
                code,
                "pb_f_hdr_{t}:\nbr label %pb_f_loop_{t}\npb_f_loop_{t}:\n\
                 %r4_{t} = phi i64 [ 0, %pb_f_hdr_{t} ], [ %r4_next_{t}, %pb_f_loop_{t} ]"
            );
            for c4 in (0..ks_blk).step_by(4) {
                let c_byte = (c4 * 4) as u64;
                for q in 0..4usize {
                    let _ = writeln!(
                        code,
                        "%rq_{t}_{c4}_{q} = add nuw nsw i64 %r4_{t}, {q}\n\
                         %sro_{t}_{c4}_{q} = mul nuw nsw i64 %rq_{t}_{c4}_{q}, {src_row_bytes}\n\
                         %so_{t}_{c4}_{q} = add nuw nsw i64 %sro_{t}_{c4}_{q}, {c_byte}\n\
                         %sp_{t}_{c4}_{q} = getelementptr inbounds i8, ptr {{1}}, i64 %so_{t}_{c4}_{q}\n\
                         %v_{t}_{c4}_{q} = load <4 x i32>, ptr %sp_{t}_{c4}_{q}, align {eb}"
                    );
                }
                let _ = writeln!(
                    code,
                    "%lo01_{t}_{c4} = shufflevector <4 x i32> %v_{t}_{c4}_0, <4 x i32> %v_{t}_{c4}_1, <4 x i32> <i32 0, i32 4, i32 1, i32 5>\n\
                     %hi01_{t}_{c4} = shufflevector <4 x i32> %v_{t}_{c4}_0, <4 x i32> %v_{t}_{c4}_1, <4 x i32> <i32 2, i32 6, i32 3, i32 7>\n\
                     %lo23_{t}_{c4} = shufflevector <4 x i32> %v_{t}_{c4}_2, <4 x i32> %v_{t}_{c4}_3, <4 x i32> <i32 0, i32 4, i32 1, i32 5>\n\
                     %hi23_{t}_{c4} = shufflevector <4 x i32> %v_{t}_{c4}_2, <4 x i32> %v_{t}_{c4}_3, <4 x i32> <i32 2, i32 6, i32 3, i32 7>\n\
                     %tr0_{t}_{c4} = shufflevector <4 x i32> %lo01_{t}_{c4}, <4 x i32> %lo23_{t}_{c4}, <4 x i32> <i32 0, i32 1, i32 4, i32 5>\n\
                     %tr1_{t}_{c4} = shufflevector <4 x i32> %lo01_{t}_{c4}, <4 x i32> %lo23_{t}_{c4}, <4 x i32> <i32 2, i32 3, i32 6, i32 7>\n\
                     %tr2_{t}_{c4} = shufflevector <4 x i32> %hi01_{t}_{c4}, <4 x i32> %hi23_{t}_{c4}, <4 x i32> <i32 0, i32 1, i32 4, i32 5>\n\
                     %tr3_{t}_{c4} = shufflevector <4 x i32> %hi01_{t}_{c4}, <4 x i32> %hi23_{t}_{c4}, <4 x i32> <i32 2, i32 3, i32 6, i32 7>\n\
                     %r4b_{t}_{c4} = shl nuw nsw i64 %r4_{t}, 2"
                );
                for p_idx in 0..4usize {
                    let d_base = ((c4 + p_idx) as u64) * dst_step_bytes;
                    let _ = writeln!(
                        code,
                        "%do_{t}_{c4}_{p_idx} = add nuw nsw i64 %r4b_{t}_{c4}, {d_base}\n\
                         %dp_{t}_{c4}_{p_idx} = getelementptr inbounds i8, ptr {{0}}, i64 %do_{t}_{c4}_{p_idx}\n\
                         store <4 x i32> %tr{p_idx}_{t}_{c4}, ptr %dp_{t}_{c4}_{p_idx}, align 16"
                    );
                }
            }
            let _ = writeln!(
                code,
                "%r4_next_{t} = add nuw nsw i64 %r4_{t}, 4\n\
                 %r4_cmp_{t} = icmp slt i64 %r4_next_{t}, {bn}\n\
                 br i1 %r4_cmp_{t}, label %pb_f_loop_{t}, label %pb_done_{t}"
            );
            if ragged {
                emit_row_loop(&mut code, "pb_rag", true);
            }
        } else {
            let _ = writeln!(code, "br label %pb_gen_hdr_{t}");
            emit_row_loop(&mut code, "pb_gen", ragged);
        }
        let _ = writeln!(code, "pb_done_{t}:");

        self.push(UOp::custom(deps, code, DType::Void).rtag(Some(smallvec![t as usize])));
        Ok(())
    }
}
