//! ARM SME hardware ZA-transpose panel packer (`sme_pack_pair`).
//!
//! Packs `A [m, k]` (with optional dynamic `LiveRows` / multi-batch gather) and
//! `B [halves_b * n, k]` into contiguous `[k_steps, panel, k_per_step]` buffers
//! using `svod_cpu::isa::arm_sme` horizontal-load / vertical-store ZA transpose.

use std::sync::Arc;

use svod_cpu::isa::arm_sme;
use svod_dtype::ScalarDType;
use svod_ir::UOp;

use crate::atoms::{Device, PanelPackKind};
use crate::index::{add, c32, mul};

use super::{LinearKernelBuilder, PackProblem, PackRowSpec, PanelPacker, minimum};

pub(super) struct ArmSmePacker;

impl PanelPacker for ArmSmePacker {
    const NAME: &'static str = "sme_pack_pair";

    fn extra_key(_device: &Device, _dtype: ScalarDType, kind: PanelPackKind) -> u64 {
        match kind {
            PanelPackKind::ArmSme { svl_bytes } => u64::from(svl_bytes),
            other => unreachable!("ArmSmePacker called with {other:?}"),
        }
    }

    fn threads(device: &Device) -> usize {
        device
            .target
            .cpu_info()
            .map_or_else(|| device.target.sms.unwrap_or(1).max(1) as usize, |info| info.matrix_concurrency().max(1))
    }

    fn emit(
        b: &mut LinearKernelBuilder,
        p: &PackProblem,
        svl_bytes: u64,
        src_a: Arc<UOp>,
        dst_a: Arc<UOp>,
        src_b: Arc<UOp>,
        dst_b: Arc<UOp>,
        a_rows: &PackRowSpec,
        core_id: Option<&Arc<UOp>>,
    ) {
        let tile = (svl_bytes / 4) as usize;
        let header = arm_sme::fn_header(
            svl_bytes as usize,
            matches!(p.dtype, ScalarDType::BFloat16),
            matches!(p.dtype, ScalarDType::Float16),
        );
        emit_sme_section(b, &header, core_id, &src_a, &dst_a, p.dtype, a_rows, p.k, p.bm, 1, tile, p.threads);
        let b_rows = PackRowSpec { static_rows: p.n, live_rows: None, flat_gather: None };
        emit_sme_section(b, &header, core_id, &src_b, &dst_b, p.dtype, &b_rows, p.k, p.bn, p.halves_b, tile, p.threads);
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_sme_section(
    b: &mut LinearKernelBuilder,
    header: &str,
    core_id: Option<&Arc<UOp>>,
    src_p: &Arc<UOp>,
    dst_p: &Arc<UOp>,
    dtype: ScalarDType,
    row_spec: &PackRowSpec,
    k: usize,
    panel: usize,
    halves: usize,
    tile: usize,
    threads: usize,
) {
    let k_per_step = 4 / dtype.bytes();
    let n_tiles = panel / tile;
    let k_steps = k / k_per_step;
    let k_blocks = k_steps / tile;
    let (panel_c, kb_c, tile_c, k_c, kps_c, k_steps_c) = (
        c32(panel as i64),
        c32(k_blocks as i64),
        c32(tile as i64),
        c32(k as i64),
        c32(k_per_step as i64),
        c32(k_steps as i64),
    );

    let (rows_u, panels_u, total_tasks_u, ragged_rows) = match &row_spec.live_rows {
        Some(live_u) => {
            let panels_u = add(live_u, &c32(panel as i64 - 1)).try_cdiv(&panel_c).expect("panels");
            let total_u = mul(&mul(&c32(halves as i64), &panels_u), &kb_c);
            (live_u.clone(), panels_u, total_u, true)
        }
        None => {
            let rows = row_spec.static_rows;
            let panels = rows.div_ceil(panel);
            (
                c32(rows as i64),
                c32(panels as i64),
                c32((halves * panels * k_blocks) as i64),
                !rows.is_multiple_of(panel),
            )
        }
    };
    let gather_safe =
        row_spec.flat_gather.as_ref().map(|(pb, cap)| (pb.try_max(&c32(1)).expect("pb max 1"), c32(*cap as i64)));

    let (task_range, task) = b.partition_tasks(core_id, total_tasks_u, threads);
    let pkb = mul(&panels_u, &kb_c);
    let half = if halves > 1 { task.try_cdiv(&pkb).expect("half") } else { c32(0) };
    let rem = if halves > 1 { task.try_cmod(&pkb).expect("rem") } else { task.clone() };
    let pb = rem.try_cdiv(&kb_c).expect("pb");
    let kb = rem.try_cmod(&kb_c).expect("kb");
    let col_base = mul(&kb, &c32((tile * k_per_step) as i64));
    let panel_idx = if halves > 1 { add(&mul(&half, &panels_u), &pb) } else { pb.clone() };
    let half_row_off = (halves > 1).then(|| mul(&half, &rows_u));
    let kb_tile = mul(&kb, &tile_c);
    let dst_panel_base = mul(&panel_idx, &k_steps_c);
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
            let rem_rows = rows_u.try_sub(&row_base).expect("rem").try_max(&c32(0)).expect("max0");
            let valid = minimum(&rem_rows, &tile_c);
            let tz = b.next_tag();
            b.push_stmt(arm_sme::zero_za(header, tz));
            b.open_loop(valid)
        };
        let local_row = add(&row_base, &r);
        let row = match (&half_row_off, &gather_safe) {
            (_, Some((pb_safe, cap_c))) => add(
                &mul(&local_row.try_cdiv(pb_safe).expect("batch"), cap_c),
                &local_row.try_cmod(pb_safe).expect("within"),
            ),
            (Some(h), None) => add(h, &local_row),
            (None, None) => local_row,
        };
        let src_ptr = b.ro_ptr(src_p, add(&mul(&row, &k_c), &col_base), dtype);
        let t = b.next_tag();
        b.push_stmt(arm_sme::ld1w_horiz_single(header, src_ptr, r.clone(), t));
        b.close_loop(r);

        let s = b.open_loop(tile_c.clone());
        let dst_step = add(&dst_panel_base, &add(&kb_tile, &s));
        let dst_off = mul(&add(&mul(&dst_step, &panel_c), &c32((ti * tile) as i64)), &kps_c);
        let dst_ptr = b.dst_ptr(dst_p, dst_off);
        let t = b.next_tag();
        b.push_stmt(arm_sme::st1w_vert_single(dst_ptr, s.clone(), t));
        b.close_loop(s);
    }
    b.close_loop(task_range);
}
