//! ARM SME hardware ZA-transpose pre-packer for dense `(A, B)` panels.
//!
//! Packs `A [m, k]` (including dynamic [`LiveRows`] and multi-batch flattened
//! gathers) and `B [halves_b * n, k]` into contiguous `[k_steps, tile, k_per_step]`
//! panel buffers in a single parallel `core_id` kernel launch.

use std::collections::{HashMap, HashSet};
use std::sync::{Arc, LazyLock, Mutex};

use smallvec::smallvec;
use svod_dtype::{DType, DeviceSpec, ScalarDType};
use svod_ir::{AxisId, AxisType, CallInfo, KernelInfo, Op, UOp, ops as ir_ops};
use svod_tensor::Tensor;

use crate::atoms::Device;
use crate::index::{add, c32, mul};
use crate::ir::{Param, ParamKind, Var};
use crate::kernels::{LiveDim, LiveRows, PerBatch};
use crate::lower::emit::cpu::arm_sme::sme_fn_header;
use crate::tune::RawProgram;

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct PackSmePairKey {
    dtype: ScalarDType,
    m: usize,
    n: usize,
    k: usize,
    bm: usize,
    bn: usize,
    halves_b: usize,
    live_tag: String,
    svl_bytes: u32,
    threads: usize,
    device: DeviceSpec,
}

static PACK_SME_PAIR_MEMO: LazyLock<Mutex<HashMap<PackSmePairKey, Arc<UOp>>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));

fn minimum(a: &Arc<UOp>, b: &Arc<UOp>) -> Arc<UOp> {
    let lt = a.try_cmplt(b).expect("lt");
    UOp::try_where(lt, a.clone(), b.clone()).expect("min")
}

/// Pack both `a [m, k]` (optionally with runtime `LiveRows` / multi-batch
/// flattened gather) and `b [halves_b * n, k]` into SME panel order in a
/// single parallel `core_id` kernel launch.
#[allow(clippy::too_many_arguments)]
pub(super) fn pack_sme_pair(
    a: &Tensor,
    b: &Tensor,
    m: usize,
    n: usize,
    k: usize,
    bm: usize,
    bn: usize,
    halves_b: usize,
    live: Option<&LiveRows>,
    svl_bytes: u32,
    device: &Device,
) -> std::result::Result<(Tensor, Tensor), svod_tensor::error::Error> {
    let dtype = a.dtype().base();
    let tile = (svl_bytes / 4) as usize;
    let k_per_step = 4 / dtype.bytes();
    let k_steps = k / k_per_step;
    let out_a_elems = m.div_ceil(bm) * k_steps * bm * k_per_step;
    let out_b_elems = halves_b * n.div_ceil(bn) * k_steps * bn * k_per_step;
    let spec = a.device();
    let (out_a, out_b) = svod_dtype::default_device::with_default_device(spec, || {
        (Tensor::empty(&[out_a_elems], DType::Scalar(dtype)), Tensor::empty(&[out_b_elems], DType::Scalar(dtype)))
    });
    let threads = device
        .target
        .cpu_info()
        .map_or_else(|| device.target.sms.unwrap_or(1).max(1) as usize, |info| info.matrix_concurrency().max(1));
    let key = PackSmePairKey {
        dtype,
        m,
        n,
        k,
        bm,
        bn,
        halves_b,
        live_tag: format!("{live:?}"),
        svl_bytes,
        threads,
        device: spec,
    };
    let origin = svod_ir::origin::current();
    let info = CallInfo {
        name: Some("sme_pack_pair".to_string()),
        origin,
        origins: origin.into_iter().collect(),
        ..CallInfo::default()
    };
    let mut outs = out_a.custom_kernel_with(&[&out_b, a, b], info, |ph| {
        if let Some(cached) = PACK_SME_PAIR_MEMO.lock().expect("pack pair memo").get(&key) {
            return cached.clone();
        }
        let dst_a = ph[0].base().committed_shape();
        let dst_b = ph[1].base().committed_shape();
        let src_a = ph[2].base().committed_shape();
        let src_b = ph[3].base().committed_shape();
        let prog = build_pack_sme_pair_program(
            src_a, dst_a, src_b, dst_b, dtype, m, n, k, bm, bn, halves_b, live, tile, svl_bytes, threads, spec,
        );
        PACK_SME_PAIR_MEMO.lock().expect("pack pair memo").insert(key.clone(), prog.clone());
        prog
    })?;
    let b_pack = outs.remove(1);
    let a_pack = outs.remove(0);
    Ok((a_pack, b_pack))
}

/// Build a [`RawProgram`] for `pack_sme_pair` over standalone scratch buffer
/// placeholders so [`crate::tune`] can fingerprint, compile, and time
/// `[pack_sme_pair, gemm_packed]` directly against unpacked `gemm` and SIMD.
#[allow(clippy::too_many_arguments)]
pub(super) fn pack_sme_pair_raw(
    dtype: ScalarDType,
    m: usize,
    n: usize,
    k: usize,
    bm: usize,
    bn: usize,
    halves_b: usize,
    live: Option<&LiveRows>,
    svl_bytes: u32,
    device: &Device,
) -> RawProgram {
    let tile = (svl_bytes / 4) as usize;
    let k_per_step = 4 / dtype.bytes();
    let k_steps = k / k_per_step;
    let out_a_elems = m.div_ceil(bm) * k_steps * bm * k_per_step;
    let out_b_elems = halves_b * n.div_ceil(bn) * k_steps * bn * k_per_step;
    let a_elems = m * k;
    let b_elems = halves_b * n * k;
    let spec =
        device.target.cpu_info().map_or_else(DeviceSpec::cpu, |info| DeviceSpec::cpu_node(info.numa_node as usize));
    let threads = device
        .target
        .cpu_info()
        .map_or_else(|| device.target.sms.unwrap_or(1).max(1) as usize, |info| info.matrix_concurrency().max(1));
    let key = PackSmePairKey {
        dtype,
        m,
        n,
        k,
        bm,
        bn,
        halves_b,
        live_tag: format!("{live:?}"),
        svl_bytes,
        threads,
        device: spec,
    };
    let body = {
        let mut memo = PACK_SME_PAIR_MEMO.lock().expect("pack pair memo");
        if let Some(cached) = memo.get(&key) {
            cached.clone()
        } else {
            let elem_ty = DType::Scalar(dtype);
            let dst_a = UOp::param(0, out_a_elems, elem_ty.clone(), None).committed_shape();
            let dst_b = UOp::param(1, out_b_elems, elem_ty.clone(), None).committed_shape();
            let src_a = UOp::param(2, a_elems, elem_ty.clone(), None).committed_shape();
            let src_b = UOp::param(3, b_elems, elem_ty, None).committed_shape();
            let prog = build_pack_sme_pair_program(
                src_a, dst_a, src_b, dst_b, dtype, m, n, k, bm, bn, halves_b, live, tile, svl_bytes, threads, spec,
            );
            memo.insert(key, prog.clone());
            prog
        }
    };
    let mut vars: Vec<Var> = Vec::new();
    let mut push_var = |v: &Var| {
        if !vars.iter().any(|existing| existing.name == v.name) {
            vars.push(v.clone());
        }
    };
    match live {
        None => {}
        Some(LiveRows::PerBatch(ld)) => push_var(&ld.var),
        Some(LiveRows::Flat(flat)) => {
            if let PerBatch::Dim(ld) = &flat.batch {
                push_var(&ld.var);
            }
            if let PerBatch::Dim(ld) = &flat.per_batch {
                push_var(&ld.var);
            }
        }
    }
    RawProgram {
        name: "sme_pack_pair".to_string(),
        body,
        params: vec![
            Param { name: "dst_a".into(), dtype, kind: ParamKind::Out, elems: out_a_elems },
            Param { name: "dst_b".into(), dtype, kind: ParamKind::Out, elems: out_b_elems },
            Param { name: "src_a".into(), dtype, kind: ParamKind::In, elems: a_elems },
            Param { name: "src_b".into(), dtype, kind: ParamKind::In, elems: b_elems },
        ],
        vars,
        single_lane: device.target.is_single_lane(),
    }
}

struct PackRowSpec {
    /// Static row count when `live_rows` is `None`.
    static_rows: usize,
    /// Dynamic runtime row count (`b * t` or `t`), overriding `static_rows`.
    live_rows: Option<Arc<UOp>>,
    /// When `Some((per_batch, cap_per_batch))`, logical flattened row `r` reads
    /// physical row `(r / max(per_batch, 1)) * cap_per_batch + (r % max(per_batch, 1))`.
    flat_gather: Option<(Arc<UOp>, usize)>,
}

#[allow(clippy::too_many_arguments)]
fn build_pack_sme_pair_program(
    src_a: Arc<UOp>,
    dst_a: Arc<UOp>,
    src_b: Arc<UOp>,
    dst_b: Arc<UOp>,
    dtype: ScalarDType,
    m: usize,
    n: usize,
    k: usize,
    bm: usize,
    bn: usize,
    halves_b: usize,
    live: Option<&LiveRows>,
    tile: usize,
    svl_bytes: u32,
    threads: usize,
    device: DeviceSpec,
) -> Arc<UOp> {
    let mut prologue: Vec<Arc<UOp>> = vec![];
    let mut list: Vec<Arc<UOp>> = vec![];
    let mut seen: HashSet<u64> = HashSet::new();
    let mut next_range = 0usize;
    let mut next_tag = 1usize;
    let mut next_slot = 4usize;
    let mut bound_vars: HashMap<String, Arc<UOp>> = HashMap::new();
    let mut bind_dim = |ld: &LiveDim| -> Arc<UOp> {
        let base = if let Some(existing) = bound_vars.get(&ld.var.name) {
            existing.clone()
        } else {
            let p = UOp::scalar_param(next_slot, Some(ld.var.name.clone()), DType::Int32, ld.var.min, ld.var.max);
            next_slot += 1;
            seen.insert(p.id);
            prologue.push(p.clone());
            bound_vars.insert(ld.var.name.clone(), p.clone());
            p
        };
        if ld.scale.get() == 1 { base } else { mul(&base, &c32(ld.scale.get() as i64)) }
    };

    let a_rows = match live {
        None => PackRowSpec { static_rows: m, live_rows: None, flat_gather: None },
        Some(LiveRows::PerBatch(ld)) => {
            let live_u = bind_dim(ld);
            PackRowSpec { static_rows: m, live_rows: Some(live_u), flat_gather: None }
        }
        Some(LiveRows::Flat(flat)) => {
            let b_u = match &flat.batch {
                PerBatch::Static(v) => c32(*v as i64),
                PerBatch::Dim(ld) => bind_dim(ld),
            };
            let pb_u = match &flat.per_batch {
                PerBatch::Static(v) => c32(*v as i64),
                PerBatch::Dim(ld) => bind_dim(ld),
            };
            let live_u = mul(&b_u, &pb_u);
            let gather = if flat.unbroken() { None } else { Some((pb_u, flat.cap_per_batch)) };
            PackRowSpec { static_rows: m, live_rows: Some(live_u), flat_gather: gather }
        }
    };
    let b_rows = PackRowSpec { static_rows: n, live_rows: None, flat_gather: None };

    let core_id = if threads > 1 {
        let p = UOp::scalar_param(next_slot, Some("core_id".to_string()), DType::Int32, 0, threads as i64 - 1);
        seen.insert(p.id);
        prologue.push(p.clone());
        Some(p)
    } else {
        None
    };
    let header = sme_fn_header(
        svl_bytes as usize,
        matches!(dtype, ScalarDType::BFloat16),
        matches!(dtype, ScalarDType::Float16),
    );
    emit_pack_sme_section(
        &mut prologue,
        &mut list,
        &mut seen,
        &mut next_range,
        &mut next_tag,
        &header,
        core_id.as_ref(),
        src_a,
        dst_a,
        dtype,
        &a_rows,
        k,
        bm,
        1,
        tile,
        threads,
    );
    emit_pack_sme_section(
        &mut prologue,
        &mut list,
        &mut seen,
        &mut next_range,
        &mut next_tag,
        &header,
        core_id.as_ref(),
        src_b,
        dst_b,
        dtype,
        &b_rows,
        k,
        bn,
        halves_b,
        tile,
        threads,
    );
    prologue.extend(list);
    let info = KernelInfo { name: Some("sme_pack_pair".to_string()), ..Default::default() };
    UOp::listed_program(info, prologue, device).expect("valid pack_sme_pair program").0
}

fn is_loop_invariant(u: &Arc<UOp>) -> bool {
    match u.op() {
        Op::Range(..) | Op::Custom(..) | Op::CustomI(..) | Op::Load(..) | Op::Store(..) => false,
        Op::Const(..) | Op::VConst(..) | Op::Param(..) => true,
        _ => u.op().sources().iter().all(is_loop_invariant),
    }
}

fn emit_pack_val(prologue: &mut Vec<Arc<UOp>>, list: &mut Vec<Arc<UOp>>, seen: &mut HashSet<u64>, u: &Arc<UOp>) {
    if matches!(u.op(), Op::Const(..) | Op::VConst(..) | Op::Param(..)) || !seen.insert(u.id) {
        return;
    }
    for s in u.op().sources() {
        emit_pack_val(prologue, list, seen, &s);
    }
    if is_loop_invariant(u) {
        prologue.push(u.clone());
    } else {
        list.push(u.clone());
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_pack_sme_section(
    prologue: &mut Vec<Arc<UOp>>,
    list: &mut Vec<Arc<UOp>>,
    seen: &mut HashSet<u64>,
    next_range: &mut usize,
    next_tag: &mut usize,
    sme_header: &str,
    core_id: Option<&Arc<UOp>>,
    src_p: Arc<UOp>,
    dst_p: Arc<UOp>,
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
    let elem_ty = DType::Scalar(dtype);
    let panel_c = c32(panel as i64);
    let kb_c = c32(k_blocks as i64);
    let tile_c = c32(tile as i64);
    let k_c = c32(k as i64);
    let kps_c = c32(k_per_step as i64);
    let k_steps_c = c32(k_steps as i64);

    let (rows_u, panels_u, total_tasks_u, ragged_rows) = match &row_spec.live_rows {
        Some(live_u) => {
            let panels_u = add(live_u, &c32(panel as i64 - 1)).try_cdiv(&panel_c).expect("panels");
            let total_u = mul(&mul(&c32(halves as i64), &panels_u), &kb_c);
            (live_u.clone(), panels_u, total_u, true)
        }
        None => {
            let rows = row_spec.static_rows;
            let panels = rows.div_ceil(panel);
            let total = (halves * panels * k_blocks) as i64;
            (c32(rows as i64), c32(panels as i64), c32(total), !rows.is_multiple_of(panel))
        }
    };
    let gather_safe =
        row_spec.flat_gather.as_ref().map(|(pb, cap)| (pb.try_max(&c32(1)).expect("pb max 1"), c32(*cap as i64)));

    let open = |prologue: &mut Vec<Arc<UOp>>,
                list: &mut Vec<Arc<UOp>>,
                seen: &mut HashSet<u64>,
                next_range: &mut usize,
                end: Arc<UOp>|
     -> Arc<UOp> {
        emit_pack_val(prologue, list, seen, &end);
        let r = UOp::range_axis_dtype(end, AxisId::Renumbered(*next_range), AxisType::Loop, DType::Int32);
        *next_range += 1;
        seen.insert(r.id);
        list.push(r.clone());
        r
    };
    let close = |list: &mut Vec<Arc<UOp>>, seen: &mut HashSet<u64>, r: Arc<UOp>| {
        let last = list.last().expect("non-empty body").clone();
        let end = last.end(smallvec![r]);
        seen.insert(end.id);
        list.push(end);
    };

    let (task_range, task) = if let Some(core_id) = core_id {
        let t_const = c32(threads as i64);
        let base = total_tasks_u.try_cdiv(&t_const).expect("base");
        let rem = total_tasks_u.try_cmod(&t_const).expect("rem");
        let extra = minimum(core_id, &rem);
        let start = add(&mul(core_id, &base), &extra);
        let has_extra = core_id.try_cmplt(&rem).expect("has_extra").cast(DType::Int32);
        let count = add(&base, &has_extra);
        emit_pack_val(prologue, list, seen, &start);
        let r = open(prologue, list, seen, next_range, count);
        let lin = add(&start, &r);
        emit_pack_val(prologue, list, seen, &lin);
        (r, lin)
    } else {
        let r = open(prologue, list, seen, next_range, total_tasks_u);
        (r.clone(), r)
    };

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
        emit_pack_val(prologue, list, seen, v);
    }
    if let Some(h) = &half_row_off {
        emit_pack_val(prologue, list, seen, &half);
        emit_pack_val(prologue, list, seen, h);
    }

    for ti in 0..n_tiles {
        let row_base = add(&mul(&pb, &panel_c), &c32((ti * tile) as i64));
        emit_pack_val(prologue, list, seen, &row_base);

        let r = if !ragged_rows {
            open(prologue, list, seen, next_range, tile_c.clone())
        } else {
            let rem_rows = rows_u.try_sub(&row_base).expect("rem").try_max(&c32(0)).expect("max0");
            let valid = minimum(&rem_rows, &tile_c);
            let tz = *next_tag;
            *next_tag += 1;
            let zu = UOp::custom(
                smallvec![],
                format!(
                    "{sme_header}\
                     declare void @llvm.aarch64.sme.zero(i32)\n\
                     call void @llvm.aarch64.sme.zero(i32 255)"
                ),
                DType::Void,
            )
            .rtag(Some(smallvec![tz]));
            seen.insert(zu.id);
            list.push(zu);
            open(prologue, list, seen, next_range, valid)
        };
        let local_row = add(&row_base, &r);
        let row = match (&half_row_off, &gather_safe) {
            (_, Some((pb_safe, cap_c))) => {
                let batch_idx = local_row.try_cdiv(pb_safe).expect("batch");
                let within_idx = local_row.try_cmod(pb_safe).expect("within");
                add(&mul(&batch_idx, cap_c), &within_idx)
            }
            (Some(h), None) => add(h, &local_row),
            (None, None) => local_row,
        };
        let src_off = add(&mul(&row, &k_c), &col_base);
        let shrink = UOp::new(
            Op::Shrink(ir_ops::Shrink { src: src_p.clone(), offsets: src_off, sizes: c32(1) }),
            elem_ty.clone(),
        );
        emit_pack_val(prologue, list, seen, &shrink);
        let t = *next_tag;
        *next_tag += 1;
        let code = format!(
            "{sme_header}\
             declare <vscale x 4 x i1> @llvm.aarch64.sve.ptrue.nxv4i1(i32)\n\
             declare void @llvm.aarch64.sme.ld1w.horiz(<vscale x 4 x i1>, ptr, i32, i32)\n\
             %pg{t} = call <vscale x 4 x i1> @llvm.aarch64.sve.ptrue.nxv4i1(i32 31)\n\
             call void @llvm.aarch64.sme.ld1w.horiz(<vscale x 4 x i1> %pg{t}, ptr {{0}}, i32 0, i32 {{1}})"
        );
        let cu = UOp::custom(smallvec![shrink, r.clone()], code, DType::Void).rtag(Some(smallvec![t]));
        seen.insert(cu.id);
        list.push(cu);
        close(list, seen, r);

        let s = open(prologue, list, seen, next_range, tile_c.clone());
        let ks = add(&kb_tile, &s);
        let dst_step = add(&dst_panel_base, &ks);
        let dst_off = mul(&add(&mul(&dst_step, &panel_c), &c32((ti * tile) as i64)), &kps_c);
        let dst_ptr = UOp::index().buffer(dst_p.clone()).indices(vec![dst_off]).call().expect("pack dst index");
        emit_pack_val(prologue, list, seen, &dst_ptr);
        let t = *next_tag;
        *next_tag += 1;
        let code = format!(
            "{sme_header}\
             declare <vscale x 4 x i1> @llvm.aarch64.sve.ptrue.nxv4i1(i32)\n\
             declare void @llvm.aarch64.sme.st1w.vert(<vscale x 4 x i1>, ptr, i32, i32)\n\
             %pg{t} = call <vscale x 4 x i1> @llvm.aarch64.sve.ptrue.nxv4i1(i32 31)\n\
             call void @llvm.aarch64.sme.st1w.vert(<vscale x 4 x i1> %pg{t}, ptr {{0}}, i32 0, i32 {{1}})"
        );
        let cu = UOp::custom(smallvec![dst_ptr, s.clone()], code, DType::Void).rtag(Some(smallvec![t]));
        seen.insert(cu.id);
        list.push(cu);
        close(list, seen, s);
    }

    close(list, seen, task_range);
}
