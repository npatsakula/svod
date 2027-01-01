//! Linear BLIS/VNNI panel pre-packer for portable CPU SIMD (`simd_pack_pair`).
//!
//! Packs `A [m, k]` (including dynamic `LiveRows` and multi-batch gathers) into
//! row-major panels `[gm, bm, k]` with padded rows zeroed via `@llvm.memcpy` /
//! `@llvm.memset`, and `B [halves_b * n, k]` into linear VNNI/SIMD panels
//! `[halves_b * gn, k / k_step, bn, k_step]` with a cache-line-tiled 4×4
//! `<4 x i32>` SIMD transpose on full 32-bit-unit panels.

use std::fmt::Write;
use std::sync::Arc;

use smallvec::smallvec;
use svod_dtype::{DType, ScalarDType};
use svod_ir::UOp;

use crate::atoms::{Device, PanelPackKind};
use crate::index::{add, c32, mul};
use crate::lower::emit::cpu::simd::simd_pack_k_step;

use super::{LinearKernelBuilder, PackProblem, PackRowSpec, PanelPacker, minimum};

pub(super) struct SimdPacker;

impl PanelPacker for SimdPacker {
    const NAME: &'static str = "simd_pack_pair";

    fn extra_key(device: &Device, dtype: ScalarDType, _kind: PanelPackKind) -> u64 {
        simd_pack_k_step(&device.target, dtype) as u64
    }

    fn threads(device: &Device) -> usize {
        device.target.sms.unwrap_or(1).max(1) as usize
    }

    fn emit(
        b: &mut LinearKernelBuilder,
        p: &PackProblem,
        k_step: u64,
        src_a: Arc<UOp>,
        dst_a: Arc<UOp>,
        src_b: Arc<UOp>,
        dst_b: Arc<UOp>,
        a_rows: &PackRowSpec,
        core_id: Option<&Arc<UOp>>,
    ) {
        let k_step = k_step as usize;
        debug_assert!(p.k.is_multiple_of(k_step), "packed SIMD k={} must be divisible by k_step={k_step}", p.k);
        emit_pack_simd_a(b, core_id, &src_a, &dst_a, p.dtype, a_rows, p.k, p.bm, p.threads);
        emit_pack_simd_b(b, core_id, &src_b, &dst_b, p.dtype, p.n, p.k, p.bn, p.halves_b, k_step, p.threads);
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_pack_simd_a(
    b: &mut LinearKernelBuilder,
    core_id: Option<&Arc<UOp>>,
    src_a: &Arc<UOp>,
    dst_a: &Arc<UOp>,
    dtype: ScalarDType,
    row_spec: &PackRowSpec,
    k: usize,
    bm: usize,
    threads: usize,
) {
    let elem_bytes = dtype.bytes();
    let row_bytes = k * elem_bytes;
    let row_align = (1usize << row_bytes.trailing_zeros()).min(64);
    let (bm_c, k_c) = (c32(bm as i64), c32(k as i64));

    let (rows_u, total_rows_u, ragged_rows) = match &row_spec.live_rows {
        Some(live_u) => {
            let panels_u = add(live_u, &c32(bm as i64 - 1)).try_cdiv(&bm_c).expect("panels");
            (live_u.clone(), mul(&panels_u, &bm_c), true)
        }
        None => {
            let rows = row_spec.static_rows;
            (c32(rows as i64), c32((rows.div_ceil(bm) * bm) as i64), !rows.is_multiple_of(bm))
        }
    };
    let gather_safe =
        row_spec.flat_gather.as_ref().map(|(pb, cap)| (pb.try_max(&c32(1)).expect("pb max 1"), c32(*cap as i64)));

    let (row_range, out_row) = b.partition_tasks(core_id, total_rows_u, threads);
    let dst_ptr = b.dst_ptr(dst_a, mul(&out_row, &k_c));
    let t = b.next_tag();

    if !ragged_rows && gather_safe.is_none() {
        let src_ptr = b.ro_ptr(src_a, mul(&out_row, &k_c), dtype);
        let code = format!(
            "declare void @llvm.memcpy.p0.p0.i64(ptr noalias writeonly, ptr noalias readonly, i64, i1 immarg)\n\
             call void @llvm.memcpy.p0.p0.i64(ptr align {row_align} {{0}}, ptr align {elem_bytes} {{1}}, i64 {row_bytes}, i1 false)"
        );
        b.push_stmt(UOp::custom(smallvec![dst_ptr, src_ptr], code, DType::Void).rtag(Some(smallvec![t as usize])));
    } else {
        let in_bounds = out_row.try_cmplt(&rows_u).expect("in_bounds");
        let max_row = rows_u.try_sub(&c32(1)).expect("max_row").try_max(&c32(0)).expect("max0");
        let safe_row = minimum(&out_row, &max_row);
        let phys_row = match &gather_safe {
            Some((pb_safe, cap_c)) => add(
                &mul(&safe_row.try_cdiv(pb_safe).expect("batch"), cap_c),
                &safe_row.try_cmod(pb_safe).expect("within"),
            ),
            None => safe_row,
        };
        let src_ptr = b.ro_ptr(src_a, mul(&phys_row, &k_c), dtype);
        b.emit_val(&in_bounds);
        let code = format!(
            "declare void @llvm.memcpy.p0.p0.i64(ptr noalias writeonly, ptr noalias readonly, i64, i1 immarg)\n\
             declare void @llvm.memset.p0.i64(ptr writeonly, i8, i64, i1 immarg)\n\
             br i1 {{2}}, label %pa_cp_{t}, label %pa_zr_{t}\n\
             pa_cp_{t}:\n\
             call void @llvm.memcpy.p0.p0.i64(ptr align {row_align} {{0}}, ptr align {elem_bytes} {{1}}, i64 {row_bytes}, i1 false)\n\
             br label %pa_dn_{t}\n\
             pa_zr_{t}:\n\
             call void @llvm.memset.p0.i64(ptr align {row_align} {{0}}, i8 0, i64 {row_bytes}, i1 false)\n\
             br label %pa_dn_{t}\n\
             pa_dn_{t}:"
        );
        b.push_stmt(
            UOp::custom(smallvec![dst_ptr, src_ptr, in_bounds], code, DType::Void).rtag(Some(smallvec![t as usize])),
        );
    }
    b.close_loop(row_range);
}

#[allow(clippy::too_many_arguments)]
fn emit_pack_simd_b(
    b: &mut LinearKernelBuilder,
    core_id: Option<&Arc<UOp>>,
    src_b: &Arc<UOp>,
    dst_b: &Arc<UOp>,
    dtype: ScalarDType,
    n: usize,
    k: usize,
    bn: usize,
    halves: usize,
    k_step: usize,
    threads: usize,
) {
    let elem_bytes = dtype.bytes();
    let unit_bytes = k_step * elem_bytes;
    let unit_ty = match unit_bytes {
        4 => "i32",
        2 => "i16",
        1 => "i8",
        other => unreachable!("unsupported SIMD pack unit_bytes={other}"),
    };
    let gn = n.div_ceil(bn);
    let k_steps = k / k_step;
    let ragged_b = !n.is_multiple_of(bn);
    let fast_4x4 = unit_bytes == 4 && bn.is_multiple_of(4) && k_steps.is_multiple_of(4);
    let ks_blk = if fast_4x4 {
        [16, 8, 4].into_iter().find(|&c| k_steps.is_multiple_of(c)).unwrap_or(4)
    } else {
        [8, 4, 1].into_iter().find(|&c| k_steps.is_multiple_of(c)).unwrap_or(1)
    };
    let k_blocks = k_steps / ks_blk;
    let (task_range, task) = b.partition_tasks(core_id, c32((halves * gn * k_blocks) as i64), threads);

    let (gkb_c, kb_c, gn_c) = (c32((gn * k_blocks) as i64), c32(k_blocks as i64), c32(gn as i64));
    let half = if halves > 1 { task.try_cdiv(&gkb_c).expect("half") } else { c32(0) };
    let rem = if halves > 1 { task.try_cmod(&gkb_c).expect("rem") } else { task.clone() };
    let pb = rem.try_cdiv(&kb_c).expect("pb");
    let kb = rem.try_cmod(&kb_c).expect("kb");
    let panel_idx = if halves > 1 { add(&mul(&half, &gn_c), &pb) } else { pb.clone() };
    let row_base = mul(&pb, &c32(bn as i64));
    let ks_base = mul(&kb, &c32(ks_blk as i64));
    let src_row0 = if halves > 1 { add(&mul(&half, &c32(n as i64)), &row_base) } else { row_base.clone() };
    let src_off = add(&mul(&src_row0, &c32(k as i64)), &mul(&ks_base, &c32(k_step as i64)));
    let dst_off = mul(&add(&mul(&panel_idx, &c32(k_steps as i64)), &ks_base), &c32((bn * k_step) as i64));

    let dst_ptr = b.dst_ptr(dst_b, dst_off);
    let src_ptr = b.ro_ptr(src_b, src_off, dtype);
    let mut deps = smallvec![dst_ptr, src_ptr];
    if ragged_b {
        let valid_rows = minimum(&c32(n as i64).try_sub(&row_base).expect("rem_rows"), &c32(bn as i64));
        b.emit_val(&valid_rows);
        deps.push(valid_rows);
    }

    let t = b.next_tag();
    let src_row_bytes = (k * elem_bytes) as u64;
    let dst_step_bytes = (bn * unit_bytes) as u64;
    let mut code = String::new();

    if fast_4x4 {
        let _ = writeln!(code, "br label %pb_entry_{t}\npb_entry_{t}:");
        if ragged_b {
            let _ = writeln!(
                code,
                "%pb_full_{t} = icmp eq i32 {{2}}, {bn}\n\
                 br i1 %pb_full_{t}, label %pb_f_hdr_{t}, label %pb_rag_hdr_{t}\n\
                 pb_f_hdr_{t}:"
            );
        } else {
            let _ = writeln!(code, "br label %pb_f_hdr_{t}\npb_f_hdr_{t}:");
        }
        let _ = writeln!(
            code,
            "br label %pb_f_loop_{t}\n\
             pb_f_loop_{t}:\n\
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
                     %v_{t}_{c4}_{q} = load <4 x i32>, ptr %sp_{t}_{c4}_{q}, align {elem_bytes}"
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
            for p in 0..4usize {
                let d_base = ((c4 + p) as u64) * dst_step_bytes;
                let _ = writeln!(
                    code,
                    "%do_{t}_{c4}_{p} = add nuw nsw i64 %r4b_{t}_{c4}, {d_base}\n\
                     %dp_{t}_{c4}_{p} = getelementptr inbounds i8, ptr {{0}}, i64 %do_{t}_{c4}_{p}\n\
                     store <4 x i32> %tr{p}_{t}_{c4}, ptr %dp_{t}_{c4}_{p}, align 16"
                );
            }
        }
        let _ = writeln!(
            code,
            "%r4_next_{t} = add nuw nsw i64 %r4_{t}, 4\n\
             %r4_cmp_{t} = icmp slt i64 %r4_next_{t}, {bn}\n\
             br i1 %r4_cmp_{t}, label %pb_f_loop_{t}, label %pb_done_{t}"
        );
        if ragged_b {
            emit_pack_b_row_loop(
                &mut code,
                t,
                "pb_rag",
                unit_ty,
                unit_bytes,
                elem_bytes,
                bn,
                ks_blk,
                src_row_bytes,
                dst_step_bytes,
                true,
            );
        }
        let _ = writeln!(code, "pb_done_{t}:");
    } else {
        let _ = writeln!(code, "br label %pb_gen_hdr_{t}");
        emit_pack_b_row_loop(
            &mut code,
            t,
            "pb_gen",
            unit_ty,
            unit_bytes,
            elem_bytes,
            bn,
            ks_blk,
            src_row_bytes,
            dst_step_bytes,
            ragged_b,
        );
        let _ = writeln!(code, "pb_done_{t}:");
    }

    b.push_stmt(UOp::custom(deps, code, DType::Void).rtag(Some(smallvec![t as usize])));
    b.close_loop(task_range);
}

#[allow(clippy::too_many_arguments)]
fn emit_pack_b_row_loop(
    code: &mut String,
    t: u64,
    pfx: &str,
    unit_ty: &str,
    unit_bytes: usize,
    elem_bytes: usize,
    bn: usize,
    ks_blk: usize,
    src_row_bytes: u64,
    dst_step_bytes: u64,
    ragged_b: bool,
) {
    let _ = writeln!(code, "{pfx}_hdr_{t}:");
    if ragged_b {
        let _ = writeln!(code, "%{pfx}_v64_{t} = sext i32 {{2}} to i64");
    }
    let _ = writeln!(
        code,
        "br label %{pfx}_loop_{t}\n\
         {pfx}_loop_{t}:\n\
         %{pfx}_r_{t} = phi i64 [ 0, %{pfx}_hdr_{t} ], [ %{pfx}_rn_{t}, %{pfx}_latch_{t} ]\n\
         %{pfx}_rb_{t} = mul nuw nsw i64 %{pfx}_r_{t}, {unit_bytes}"
    );
    if ragged_b {
        let _ = writeln!(
            code,
            "%{pfx}_ok_{t} = icmp slt i64 %{pfx}_r_{t}, %{pfx}_v64_{t}\n\
             br i1 %{pfx}_ok_{t}, label %{pfx}_cp_{t}, label %{pfx}_zr_{t}\n\
             {pfx}_cp_{t}:"
        );
    }
    let _ = writeln!(
        code,
        "%{pfx}_so_{t} = mul nuw nsw i64 %{pfx}_r_{t}, {src_row_bytes}\n\
         %{pfx}_sp_{t} = getelementptr inbounds i8, ptr {{1}}, i64 %{pfx}_so_{t}"
    );
    if ks_blk > 1 {
        let _ = writeln!(code, "%{pfx}_vec_{t} = load <{ks_blk} x {unit_ty}>, ptr %{pfx}_sp_{t}, align {elem_bytes}");
        for u in 0..ks_blk {
            let d_base = (u as u64) * dst_step_bytes;
            let _ = writeln!(
                code,
                "%{pfx}_el_{t}_{u} = extractelement <{ks_blk} x {unit_ty}> %{pfx}_vec_{t}, i32 {u}\n\
                 %{pfx}_do_{t}_{u} = add nuw nsw i64 %{pfx}_rb_{t}, {d_base}\n\
                 %{pfx}_dp_{t}_{u} = getelementptr inbounds i8, ptr {{0}}, i64 %{pfx}_do_{t}_{u}\n\
                 store {unit_ty} %{pfx}_el_{t}_{u}, ptr %{pfx}_dp_{t}_{u}, align {unit_bytes}"
            );
        }
    } else {
        let _ = writeln!(
            code,
            "%{pfx}_el_{t}_0 = load {unit_ty}, ptr %{pfx}_sp_{t}, align {elem_bytes}\n\
             %{pfx}_dp_{t}_0 = getelementptr inbounds i8, ptr {{0}}, i64 %{pfx}_rb_{t}\n\
             store {unit_ty} %{pfx}_el_{t}_0, ptr %{pfx}_dp_{t}_0, align {unit_bytes}"
        );
    }
    if ragged_b {
        let _ = writeln!(code, "br label %{pfx}_latch_{t}\n{pfx}_zr_{t}:");
        for u in 0..ks_blk {
            let d_base = (u as u64) * dst_step_bytes;
            let _ = writeln!(
                code,
                "%{pfx}_zdo_{t}_{u} = add nuw nsw i64 %{pfx}_rb_{t}, {d_base}\n\
                 %{pfx}_zdp_{t}_{u} = getelementptr inbounds i8, ptr {{0}}, i64 %{pfx}_zdo_{t}_{u}\n\
                 store {unit_ty} 0, ptr %{pfx}_zdp_{t}_{u}, align {unit_bytes}"
            );
        }
    }
    let _ = writeln!(
        code,
        "br label %{pfx}_latch_{t}\n\
         {pfx}_latch_{t}:\n\
         %{pfx}_rn_{t} = add nuw nsw i64 %{pfx}_r_{t}, 1\n\
         %{pfx}_cmp_{t} = icmp slt i64 %{pfx}_rn_{t}, {bn}\n\
         br i1 %{pfx}_cmp_{t}, label %{pfx}_loop_{t}, label %pb_done_{t}"
    );
}
