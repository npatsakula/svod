//! ARM SME hardware ZA-transpose panel packer (`sme_pack_pair`).
//!
//! Packs `A [m, k]` (with optional dynamic `LiveRows` / multi-batch gather) and
//! `B [halves_b * n, k]` into contiguous `[k_steps, panel, k_per_step]` buffers
//! using `svod_cpu::isa::arm_sme` horizontal-load / vertical-store ZA transpose.

use std::sync::Arc;

use svod_cpu::isa::arm_sme;
use svod_dtype::ScalarDType;
use svod_ir::UOp;

use crate::index::{add, c32, mul};

use super::{LinearKernelBuilder, PackProblem, PackRowSpec, minimum, split_panel_task};

pub(super) fn emit(
    b: &mut LinearKernelBuilder,
    p: &PackProblem,
    svl_bytes: usize,
    [dst_a, dst_b, src_a, src_b]: [Arc<UOp>; 4],
    a_rows: &PackRowSpec,
    core_id: Option<&Arc<UOp>>,
) {
    let tile = svl_bytes / 4;
    let header = arm_sme::fn_header(
        svl_bytes,
        matches!(p.dtype, ScalarDType::BFloat16),
        matches!(p.dtype, ScalarDType::Float16),
    );
    let b_rows = PackRowSpec { static_rows: p.n, live_rows: None, flat_gather: None };
    emit_sme_section(b, p, &header, core_id, (&src_a, &dst_a), a_rows, [p.bm, 1, tile]);
    emit_sme_section(b, p, &header, core_id, (&src_b, &dst_b), &b_rows, [p.bn, p.halves_b, tile]);
}

fn emit_sme_section(
    b: &mut LinearKernelBuilder,
    p: &PackProblem,
    header: &str,
    core_id: Option<&Arc<UOp>>,
    (src_p, dst_p): (&Arc<UOp>, &Arc<UOp>),
    row_spec: &PackRowSpec,
    [panel, halves, tile]: [usize; 3],
) {
    let (k_per_step, n_tiles) = (4 / p.dtype.bytes(), panel / tile);
    let (k_steps, k_blocks) = (p.k / k_per_step, (p.k / k_per_step) / tile);
    let (panel_c, tile_c, k_c, kps_c, k_steps_c) =
        (c32(panel as i64), c32(tile as i64), c32(p.k as i64), c32(k_per_step as i64), c32(k_steps as i64));

    let (rows_u, total_tasks_u, ragged_rows) = row_spec.panel_bounds(panel, k_blocks, halves);
    let (task_range, task) = b.partition_tasks(core_id, total_tasks_u, p.threads);
    let [half, pb, kb, panel_idx] = split_panel_task(&task, row_spec.static_rows.div_ceil(panel), k_blocks, halves);
    let (col_base, kb_tile, dst_panel_base) =
        (mul(&kb, &c32((tile * k_per_step) as i64)), mul(&kb, &tile_c), mul(&panel_idx, &k_steps_c));
    let half_row_off = (halves > 1).then(|| mul(&half, &rows_u));
    for v in [&pb, &kb, &col_base, &panel_idx, &kb_tile, &dst_panel_base] {
        b.emit_val(v);
    }
    if let Some(h) = &half_row_off {
        b.emit_val(&half);
        b.emit_val(h);
    }

    for ti in 0..n_tiles {
        let row_base = add(&mul(&pb, &panel_c), &c32((ti * tile) as i64));
        b.emit_val(&row_base);

        let r = if !ragged_rows {
            b.open_loop(tile_c.clone())
        } else {
            let valid = minimum(&rows_u.try_sub(&row_base).expect("rem").try_max(&c32(0)).expect("max0"), &tile_c);
            let tz = b.next_tag();
            b.push_stmt(arm_sme::zero_za(header, tz));
            b.open_loop(valid)
        };
        let local_row = add(&row_base, &r);
        let row = match (&half_row_off, row_spec.flat_gather.is_some()) {
            (_, true) => row_spec.gather_row(&local_row),
            (Some(h), false) => add(h, &local_row),
            (None, false) => local_row,
        };
        let src_ptr = b.ro_ptr(src_p, add(&mul(&row, &k_c), &col_base), p.dtype);
        let t = b.next_tag();
        b.push_stmt(arm_sme::ld1w_horiz_single(header, src_ptr, r.clone(), t));
        b.close_loop(r);

        let s = b.open_loop(tile_c.clone());
        let dst_step = add(&dst_panel_base, &add(&kb_tile, &s));
        let dst_ptr = b.dst_ptr(dst_p, mul(&add(&mul(&dst_step, &panel_c), &c32((ti * tile) as i64)), &kps_c));
        let t = b.next_tag();
        b.push_stmt(arm_sme::st1w_vert_single(dst_ptr, s.clone(), t));
        b.close_loop(s);
    }
    b.close_loop(task_range);
}
