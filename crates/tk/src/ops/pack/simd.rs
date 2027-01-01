//! Linear BLIS/VNNI panel pre-packer for portable CPU SIMD (`simd_pack_pair`).
//!
//! Packs `A [m, k]` into row-major panels `[gm, bm, k]` via `@llvm.memcpy` /
//! `@llvm.memset`, and `B [halves_b * n, k]` into `[halves_b * gn, k / k_step, bn, k_step]`
//! with a cache-line-tiled 4×4 `<4 x i32>` SIMD transpose on full 32-bit-unit panels.

use std::fmt::Write;
use std::sync::Arc;

use smallvec::smallvec;
use svod_ir::UOp;

use crate::index::{add, c32, mul};

use super::{LinearKernelBuilder, PackProblem, PackRowSpec, minimum, split_panel_task};

const MEMCPY_DECL: &str =
    "declare void @llvm.memcpy.p0.p0.i64(ptr noalias writeonly, ptr noalias readonly, i64, i1 immarg)";

pub(super) fn emit(
    b: &mut LinearKernelBuilder,
    p: &PackProblem,
    k_step: usize,
    [dst_a, dst_b, src_a, src_b]: [Arc<UOp>; 4],
    a_rows: &PackRowSpec,
    core_id: Option<&Arc<UOp>>,
) {
    debug_assert!(p.k.is_multiple_of(k_step), "packed SIMD k={} must be divisible by k_step={k_step}", p.k);

    // Pack A: row-major panels `[gm, bm, k]` with optional `LiveRows` gather and zero-padded tail.
    let (eb, row_bytes, k_c) = (p.dtype.bytes(), p.k * p.dtype.bytes(), c32(p.k as i64));
    let align = (1usize << row_bytes.trailing_zeros()).min(64);
    let (rows_u, total_rows_u, ragged_a) = a_rows.panel_bounds(p.bm, p.bm, 1);
    let (row_range, out_row) = b.partition_tasks(core_id, total_rows_u, p.threads);
    let (dst_ptr, t) = (b.dst_ptr(&dst_a, mul(&out_row, &k_c)), b.next_tag());
    let memcpy = format!(
        "call void @llvm.memcpy.p0.p0.i64(ptr align {align} {{0}}, ptr align {eb} {{1}}, i64 {row_bytes}, i1 false)"
    );
    let (deps_a, code_a) = if !ragged_a && a_rows.flat_gather.is_none() {
        (smallvec![dst_ptr, b.ro_ptr(&src_a, mul(&out_row, &k_c), p.dtype)], format!("{MEMCPY_DECL}\n{memcpy}"))
    } else {
        let in_bounds = out_row.try_cmplt(&rows_u).expect("in_bounds");
        let max_row = rows_u.try_sub(&c32(1)).expect("max_row").try_max(&c32(0)).expect("max0");
        let src_ptr = b.ro_ptr(&src_a, mul(&a_rows.gather_row(&minimum(&out_row, &max_row)), &k_c), p.dtype);
        b.emit_val(&in_bounds);
        let ir = format!(
            "{MEMCPY_DECL}\ndeclare void @llvm.memset.p0.i64(ptr writeonly, i8, i64, i1 immarg)\n\
             br i1 {{2}}, label %pa_cp_{t}, label %pa_zr_{t}\npa_cp_{t}:\n{memcpy}\nbr label %pa_dn_{t}\n\
             pa_zr_{t}:\ncall void @llvm.memset.p0.i64(ptr align {align} {{0}}, i8 0, i64 {row_bytes}, i1 false)\n\
             br label %pa_dn_{t}\npa_dn_{t}:"
        );
        (smallvec![dst_ptr, src_ptr, in_bounds], ir)
    };
    b.push_custom(deps_a, code_a, t);
    b.close_loop(row_range);

    // Pack B: linear VNNI/SIMD panels `[halves_b * gn, k / k_step, bn, k_step]`.
    let ub = k_step * eb;
    let unit_ty = match ub {
        4 => "i32",
        2 => "i16",
        1 => "i8",
        other => unreachable!("unit_bytes={other}"),
    };
    let (gn, k_steps, ragged_b) = (p.n.div_ceil(p.bn), p.k / k_step, !p.n.is_multiple_of(p.bn));
    let fast_4x4 = ub == 4 && p.bn.is_multiple_of(4) && k_steps.is_multiple_of(4);
    let ks_blk = (if fast_4x4 { [16, 8, 4] } else { [8, 4, 1] })
        .into_iter()
        .find(|&c| k_steps.is_multiple_of(c))
        .unwrap_or(if fast_4x4 { 4 } else { 1 });
    let k_blocks = k_steps / ks_blk;

    let (task_range, task) = b.partition_tasks(core_id, c32((p.halves_b * gn * k_blocks) as i64), p.threads);
    let [half, pb, kb, panel_idx] = split_panel_task(&task, gn, k_blocks, p.halves_b);
    let (row_base, ks_base) = (mul(&pb, &c32(p.bn as i64)), mul(&kb, &c32(ks_blk as i64)));
    let src_row0 = if p.halves_b > 1 { add(&mul(&half, &c32(p.n as i64)), &row_base) } else { row_base.clone() };
    let src_off = add(&mul(&src_row0, &k_c), &mul(&ks_base, &c32(k_step as i64)));
    let dst_off = mul(&add(&mul(&panel_idx, &c32(k_steps as i64)), &ks_base), &c32((p.bn * k_step) as i64));

    let mut deps_b = smallvec![b.dst_ptr(&dst_b, dst_off), b.ro_ptr(&src_b, src_off, p.dtype)];
    if ragged_b {
        let valid_rows = minimum(&c32(p.n as i64).try_sub(&row_base).expect("rem_rows"), &c32(p.bn as i64));
        b.emit_val(&valid_rows);
        deps_b.push(valid_rows);
    }

    let (t, bn, src_row_bytes, dst_step_bytes) = (b.next_tag(), p.bn, row_bytes as u64, (p.bn * ub) as u64);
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
    let emit_row_loop = |code: &mut String, pfx: &str, ragged: bool| {
        let _ = writeln!(code, "{pfx}_hdr_{t}:");
        if ragged {
            let _ = writeln!(code, "%{pfx}_v64_{t} = sext i32 {{2}} to i64");
        }
        let _ = writeln!(
            code,
            "br label %{pfx}_loop_{t}\n{pfx}_loop_{t}:\n\
             %{pfx}_r_{t} = phi i64 [ 0, %{pfx}_hdr_{t} ], [ %{pfx}_rn_{t}, %{pfx}_latch_{t} ]\n\
             %{pfx}_rb_{t} = mul nuw nsw i64 %{pfx}_r_{t}, {ub}"
        );
        if ragged {
            let _ = writeln!(
                code,
                "%{pfx}_ok_{t} = icmp slt i64 %{pfx}_r_{t}, %{pfx}_v64_{t}\nbr i1 %{pfx}_ok_{t}, label %{pfx}_cp_{t}, label %{pfx}_zr_{t}\n{pfx}_cp_{t}:"
            );
        }
        let _ = writeln!(
            code,
            "%{pfx}_so_{t} = mul nuw nsw i64 %{pfx}_r_{t}, {src_row_bytes}\n%{pfx}_sp_{t} = getelementptr inbounds i8, ptr {{1}}, i64 %{pfx}_so_{t}"
        );
        if ks_blk > 1 {
            let _ = writeln!(code, "%{pfx}_vec_{t} = load <{ks_blk} x {unit_ty}>, ptr %{pfx}_sp_{t}, align {eb}");
        } else {
            let _ = writeln!(code, "%{pfx}_el_{t}_0 = load {unit_ty}, ptr %{pfx}_sp_{t}, align {eb}");
        }
        for u in 0..ks_blk {
            if ks_blk > 1 {
                let _ =
                    writeln!(code, "%{pfx}_el_{t}_{u} = extractelement <{ks_blk} x {unit_ty}> %{pfx}_vec_{t}, i32 {u}");
            }
            emit_store(code, pfx, u, &format!("%{pfx}_el_{t}_{u}"), "");
        }
        if ragged {
            let _ = writeln!(code, "br label %{pfx}_latch_{t}\n{pfx}_zr_{t}:");
            for u in 0..ks_blk {
                emit_store(code, pfx, u, "0", "z");
            }
        }
        let _ = writeln!(
            code,
            "br label %{pfx}_latch_{t}\n{pfx}_latch_{t}:\n%{pfx}_rn_{t} = add nuw nsw i64 %{pfx}_r_{t}, 1\n%{pfx}_cmp_{t} = icmp slt i64 %{pfx}_rn_{t}, {bn}\nbr i1 %{pfx}_cmp_{t}, label %{pfx}_loop_{t}, label %pb_done_{t}"
        );
    };

    let mut code = String::new();
    if fast_4x4 {
        let _ = writeln!(code, "br label %pb_entry_{t}\npb_entry_{t}:");
        if ragged_b {
            let _ = writeln!(
                code,
                "%pb_full_{t} = icmp eq i32 {{2}}, {bn}\nbr i1 %pb_full_{t}, label %pb_f_hdr_{t}, label %pb_rag_hdr_{t}"
            );
        } else {
            let _ = writeln!(code, "br label %pb_f_hdr_{t}");
        }
        let _ = writeln!(
            code,
            "pb_f_hdr_{t}:\nbr label %pb_f_loop_{t}\npb_f_loop_{t}:\n%r4_{t} = phi i64 [ 0, %pb_f_hdr_{t} ], [ %r4_next_{t}, %pb_f_loop_{t} ]"
        );
        for c4 in (0..ks_blk).step_by(4) {
            let c_byte = (c4 * 4) as u64;
            for q in 0..4usize {
                let _ = writeln!(
                    code,
                    "%rq_{t}_{c4}_{q} = add nuw nsw i64 %r4_{t}, {q}\n%sro_{t}_{c4}_{q} = mul nuw nsw i64 %rq_{t}_{c4}_{q}, {src_row_bytes}\n%so_{t}_{c4}_{q} = add nuw nsw i64 %sro_{t}_{c4}_{q}, {c_byte}\n%sp_{t}_{c4}_{q} = getelementptr inbounds i8, ptr {{1}}, i64 %so_{t}_{c4}_{q}\n%v_{t}_{c4}_{q} = load <4 x i32>, ptr %sp_{t}_{c4}_{q}, align {eb}"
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
                    "%do_{t}_{c4}_{p_idx} = add nuw nsw i64 %r4b_{t}_{c4}, {d_base}\n%dp_{t}_{c4}_{p_idx} = getelementptr inbounds i8, ptr {{0}}, i64 %do_{t}_{c4}_{p_idx}\nstore <4 x i32> %tr{p_idx}_{t}_{c4}, ptr %dp_{t}_{c4}_{p_idx}, align 16"
                );
            }
        }
        let _ = writeln!(
            code,
            "%r4_next_{t} = add nuw nsw i64 %r4_{t}, 4\n%r4_cmp_{t} = icmp slt i64 %r4_next_{t}, {bn}\nbr i1 %r4_cmp_{t}, label %pb_f_loop_{t}, label %pb_done_{t}"
        );
        if ragged_b {
            emit_row_loop(&mut code, "pb_rag", true);
        }
    } else {
        let _ = writeln!(code, "br label %pb_gen_hdr_{t}");
        emit_row_loop(&mut code, "pb_gen", ragged_b);
    }
    let _ = writeln!(code, "pb_done_{t}:");

    b.push_custom(deps_b, code, t);
    b.close_loop(task_range);
}
