//! Linear BLIS/VNNI panel pre-packer for portable CPU SIMD ([`PanelPackKind::CpuSimd`]).
//!
//! Packs `A [m, k]` (including dynamic [`LiveRows`] and multi-batch flattened
//! gathers) into row-major contiguous panels `[gm, bm, k]` with padded rows
//! zeroed, and `B [halves_b * n, k]` into linear VNNI/SIMD panels
//! `[halves_b * gn, k / k_step, bn, k_step]` in a single parallel `core_id`
//! kernel launch across all P-cores.

use std::collections::{HashMap, HashSet};
use std::fmt::Write;
use std::sync::{Arc, LazyLock, Mutex};

use smallvec::smallvec;
use svod_dtype::{DType, DeviceSpec, ScalarDType};
use svod_ir::{AxisId, AxisType, CallInfo, KernelInfo, Op, UOp, ops as ir_ops};
use svod_tensor::Tensor;

use crate::atoms::Device;
use crate::index::{add, c32, mul};
use crate::ir::{Param, ParamKind, Var};
use crate::kernels::{LiveDim, LiveRows, PerBatch};
use crate::lower::emit::cpu::simd::simd_pack_k_step;
use crate::tune::RawProgram;

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct PackSimdPairKey {
    dtype: ScalarDType,
    m: usize,
    n: usize,
    k: usize,
    bm: usize,
    bn: usize,
    halves_b: usize,
    k_step: usize,
    live_tag: String,
    threads: usize,
    device: DeviceSpec,
}

static PACK_SIMD_PAIR_MEMO: LazyLock<Mutex<HashMap<PackSimdPairKey, Arc<UOp>>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));

fn minimum(a: &Arc<UOp>, b: &Arc<UOp>) -> Arc<UOp> {
    let lt = a.try_cmplt(b).expect("lt");
    UOp::try_where(lt, a.clone(), b.clone()).expect("min")
}

/// Pack both `a [m, k]` (optionally with runtime `LiveRows` / multi-batch
/// flattened gather) and `b [halves_b * n, k]` into linear CPU SIMD/VNNI panel
/// buffers in a single parallel `core_id` kernel launch.
#[allow(clippy::too_many_arguments)]
pub(super) fn pack_simd_pair(
    a: &Tensor,
    b: &Tensor,
    m: usize,
    n: usize,
    k: usize,
    bm: usize,
    bn: usize,
    halves_b: usize,
    live: Option<&LiveRows>,
    device: &Device,
) -> std::result::Result<(Tensor, Tensor), svod_tensor::error::Error> {
    let dtype = a.dtype().base();
    let k_step = simd_pack_k_step(&device.target, dtype);
    debug_assert!(k.is_multiple_of(k_step), "packed SIMD k={k} must be divisible by k_step={k_step}");
    let out_a_elems = m.div_ceil(bm) * bm * k;
    let out_b_elems = halves_b * n.div_ceil(bn) * bn * k;
    let spec = a.device();
    let (out_a, out_b) = svod_dtype::default_device::with_default_device(spec, || {
        (Tensor::empty(&[out_a_elems], DType::Scalar(dtype)), Tensor::empty(&[out_b_elems], DType::Scalar(dtype)))
    });
    let threads = device.target.sms.unwrap_or(1).max(1) as usize;
    let key = PackSimdPairKey {
        dtype,
        m,
        n,
        k,
        bm,
        bn,
        halves_b,
        k_step,
        live_tag: format!("{live:?}"),
        threads,
        device: spec,
    };
    let origin = svod_ir::origin::current();
    let info = CallInfo {
        name: Some("simd_pack_pair".to_string()),
        origin,
        origins: origin.into_iter().collect(),
        ..CallInfo::default()
    };
    let mut outs = out_a.custom_kernel_with(&[&out_b, a, b], info, |ph| {
        if let Some(cached) = PACK_SIMD_PAIR_MEMO.lock().expect("pack simd memo").get(&key) {
            return cached.clone();
        }
        let dst_a = ph[0].base().committed_shape();
        let dst_b = ph[1].base().committed_shape();
        let src_a = ph[2].base().committed_shape();
        let src_b = ph[3].base().committed_shape();
        let prog = build_pack_simd_pair_program(
            src_a, dst_a, src_b, dst_b, dtype, m, n, k, bm, bn, halves_b, k_step, live, threads, spec,
        );
        PACK_SIMD_PAIR_MEMO.lock().expect("pack simd memo").insert(key.clone(), prog.clone());
        prog
    })?;
    let b_pack = outs.remove(1);
    let a_pack = outs.remove(0);
    Ok((a_pack, b_pack))
}

/// Build a [`RawProgram`] for `pack_simd_pair` over standalone scratch buffer
/// placeholders so [`crate::tune`] can fingerprint, compile, and time
/// `[simd_pack_pair, gemm_packed]` directly against unpacked `gemm`.
#[allow(clippy::too_many_arguments)]
pub(super) fn pack_simd_pair_raw(
    dtype: ScalarDType,
    m: usize,
    n: usize,
    k: usize,
    bm: usize,
    bn: usize,
    halves_b: usize,
    live: Option<&LiveRows>,
    device: &Device,
) -> RawProgram {
    let k_step = simd_pack_k_step(&device.target, dtype);
    debug_assert!(k.is_multiple_of(k_step), "packed SIMD k={k} must be divisible by k_step={k_step}");
    let out_a_elems = m.div_ceil(bm) * bm * k;
    let out_b_elems = halves_b * n.div_ceil(bn) * bn * k;
    let a_elems = m * k;
    let b_elems = halves_b * n * k;
    let spec =
        device.target.cpu_info().map_or_else(DeviceSpec::cpu, |info| DeviceSpec::cpu_node(info.numa_node as usize));
    let threads = device.target.sms.unwrap_or(1).max(1) as usize;
    let key = PackSimdPairKey {
        dtype,
        m,
        n,
        k,
        bm,
        bn,
        halves_b,
        k_step,
        live_tag: format!("{live:?}"),
        threads,
        device: spec,
    };
    let body = {
        let mut memo = PACK_SIMD_PAIR_MEMO.lock().expect("pack simd memo");
        if let Some(cached) = memo.get(&key) {
            cached.clone()
        } else {
            let elem_ty = DType::Scalar(dtype);
            let dst_a = UOp::param(0, out_a_elems, elem_ty.clone(), None).committed_shape();
            let dst_b = UOp::param(1, out_b_elems, elem_ty.clone(), None).committed_shape();
            let src_a = UOp::param(2, a_elems, elem_ty.clone(), None).committed_shape();
            let src_b = UOp::param(3, b_elems, elem_ty, None).committed_shape();
            let prog = build_pack_simd_pair_program(
                src_a, dst_a, src_b, dst_b, dtype, m, n, k, bm, bn, halves_b, k_step, live, threads, spec,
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
        name: "simd_pack_pair".to_string(),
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
    static_rows: usize,
    live_rows: Option<Arc<UOp>>,
    flat_gather: Option<(Arc<UOp>, usize)>,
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

fn open_loop(
    prologue: &mut Vec<Arc<UOp>>,
    list: &mut Vec<Arc<UOp>>,
    seen: &mut HashSet<u64>,
    next_range: &mut usize,
    end: Arc<UOp>,
) -> Arc<UOp> {
    emit_pack_val(prologue, list, seen, &end);
    let r = UOp::range_axis_dtype(end, AxisId::Renumbered(*next_range), AxisType::Loop, DType::Int32);
    *next_range += 1;
    seen.insert(r.id);
    list.push(r.clone());
    r
}

fn close_loop(list: &mut Vec<Arc<UOp>>, seen: &mut HashSet<u64>, r: Arc<UOp>) {
    let last = list.last().expect("non-empty body").clone();
    let end = last.end(smallvec![r]);
    seen.insert(end.id);
    list.push(end);
}

#[allow(clippy::too_many_arguments)]
fn partition_tasks(
    prologue: &mut Vec<Arc<UOp>>,
    list: &mut Vec<Arc<UOp>>,
    seen: &mut HashSet<u64>,
    next_range: &mut usize,
    core_id: Option<&Arc<UOp>>,
    total_tasks_u: Arc<UOp>,
    threads: usize,
) -> (Arc<UOp>, Arc<UOp>) {
    if let Some(core_id) = core_id {
        let t_const = c32(threads as i64);
        let base = total_tasks_u.try_cdiv(&t_const).expect("base");
        let rem = total_tasks_u.try_cmod(&t_const).expect("rem");
        let extra = minimum(core_id, &rem);
        let start = add(&mul(core_id, &base), &extra);
        let has_extra = core_id.try_cmplt(&rem).expect("has_extra").cast(DType::Int32);
        let count = add(&base, &has_extra);
        emit_pack_val(prologue, list, seen, &start);
        let r = open_loop(prologue, list, seen, next_range, count);
        let lin = add(&start, &r);
        emit_pack_val(prologue, list, seen, &lin);
        (r, lin)
    } else {
        let r = open_loop(prologue, list, seen, next_range, total_tasks_u);
        (r.clone(), r)
    }
}

#[allow(clippy::too_many_arguments)]
fn build_pack_simd_pair_program(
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
    k_step: usize,
    live: Option<&LiveRows>,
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

    let core_id = if threads > 1 {
        let p = UOp::scalar_param(next_slot, Some("core_id".to_string()), DType::Int32, 0, threads as i64 - 1);
        seen.insert(p.id);
        prologue.push(p.clone());
        Some(p)
    } else {
        None
    };

    emit_pack_simd_a(
        &mut prologue,
        &mut list,
        &mut seen,
        &mut next_range,
        &mut next_tag,
        core_id.as_ref(),
        src_a,
        dst_a,
        dtype,
        &a_rows,
        k,
        bm,
        threads,
    );
    emit_pack_simd_b(
        &mut prologue,
        &mut list,
        &mut seen,
        &mut next_range,
        &mut next_tag,
        core_id.as_ref(),
        src_b,
        dst_b,
        dtype,
        n,
        k,
        bn,
        halves_b,
        k_step,
        threads,
    );

    prologue.extend(list);
    let info = KernelInfo { name: Some("simd_pack_pair".to_string()), ..Default::default() };
    UOp::listed_program(info, prologue, device).expect("valid pack_simd_pair program").0
}

/// Pack `A [m, k]` into contiguous row-major panels `[gm, bm, k]` with any
/// padded rows zeroed. Work is partitioned row-by-row across all P-cores and
/// copied at full memory bandwidth via `@llvm.memcpy` / `@llvm.memset`.
#[allow(clippy::too_many_arguments)]
fn emit_pack_simd_a(
    prologue: &mut Vec<Arc<UOp>>,
    list: &mut Vec<Arc<UOp>>,
    seen: &mut HashSet<u64>,
    next_range: &mut usize,
    next_tag: &mut usize,
    core_id: Option<&Arc<UOp>>,
    src_a: Arc<UOp>,
    dst_a: Arc<UOp>,
    dtype: ScalarDType,
    row_spec: &PackRowSpec,
    k: usize,
    bm: usize,
    threads: usize,
) {
    let elem_bytes = dtype.bytes();
    let elem_ty = DType::Scalar(dtype);
    let row_bytes = k * elem_bytes;
    let row_align = (1usize << row_bytes.trailing_zeros()).min(64);
    let bm_c = c32(bm as i64);
    let k_c = c32(k as i64);

    let (rows_u, total_rows_u, ragged_rows) = match &row_spec.live_rows {
        Some(live_u) => {
            let panels_u = add(live_u, &c32(bm as i64 - 1)).try_cdiv(&bm_c).expect("panels");
            let total_u = mul(&panels_u, &bm_c);
            (live_u.clone(), total_u, true)
        }
        None => {
            let rows = row_spec.static_rows;
            let total = rows.div_ceil(bm) * bm;
            (c32(rows as i64), c32(total as i64), !rows.is_multiple_of(bm))
        }
    };
    let gather_safe =
        row_spec.flat_gather.as_ref().map(|(pb, cap)| (pb.try_max(&c32(1)).expect("pb max 1"), c32(*cap as i64)));

    let (row_range, out_row) = partition_tasks(prologue, list, seen, next_range, core_id, total_rows_u, threads);
    let dst_off = mul(&out_row, &k_c);
    let dst_ptr = UOp::index().buffer(dst_a).indices(vec![dst_off]).call().expect("pack a dst index");
    emit_pack_val(prologue, list, seen, &dst_ptr);

    let t = *next_tag;
    *next_tag += 1;

    if !ragged_rows && gather_safe.is_none() {
        let src_off = mul(&out_row, &k_c);
        let src_ptr = UOp::new(Op::Shrink(ir_ops::Shrink { src: src_a, offsets: src_off, sizes: c32(1) }), elem_ty);
        emit_pack_val(prologue, list, seen, &src_ptr);
        let code = format!(
            "declare void @llvm.memcpy.p0.p0.i64(ptr noalias writeonly, ptr noalias readonly, i64, i1 immarg)\n\
             call void @llvm.memcpy.p0.p0.i64(ptr align {row_align} {{0}}, ptr align {elem_bytes} {{1}}, i64 {row_bytes}, i1 false)"
        );
        let cu = UOp::custom(smallvec![dst_ptr, src_ptr], code, DType::Void).rtag(Some(smallvec![t]));
        seen.insert(cu.id);
        list.push(cu);
    } else {
        let in_bounds = out_row.try_cmplt(&rows_u).expect("in_bounds");
        let max_row = rows_u.try_sub(&c32(1)).expect("max_row").try_max(&c32(0)).expect("max0");
        let safe_row = minimum(&out_row, &max_row);
        let phys_row = match &gather_safe {
            Some((pb_safe, cap_c)) => {
                let batch_idx = safe_row.try_cdiv(pb_safe).expect("batch");
                let within_idx = safe_row.try_cmod(pb_safe).expect("within");
                add(&mul(&batch_idx, cap_c), &within_idx)
            }
            None => safe_row,
        };
        let src_off = mul(&phys_row, &k_c);
        let src_ptr = UOp::new(Op::Shrink(ir_ops::Shrink { src: src_a, offsets: src_off, sizes: c32(1) }), elem_ty);
        emit_pack_val(prologue, list, seen, &in_bounds);
        emit_pack_val(prologue, list, seen, &src_ptr);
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
        let cu = UOp::custom(smallvec![dst_ptr, src_ptr, in_bounds], code, DType::Void).rtag(Some(smallvec![t]));
        seen.insert(cu.id);
        list.push(cu);
    }

    close_loop(list, seen, row_range);
}

/// Pack `B [halves * n, k]` into linear VNNI/SIMD panels
/// `[halves * gn, k / k_step, bn, k_step]` with padded rows zeroed.
///
/// Each `(r, ks)` unit is `unit_bytes = k_step * elem_bytes` (4 bytes for
/// `f32`, AVX-512/NEON `bf16` VNNI-2, and AVX-512/NEON `i8` VNNI-4; 2 bytes
/// for `f16` / fallback `bf16`; 1 byte for fallback `i8`). When `unit_bytes == 4`
/// and both `bn` and `k_steps` are multiples of 4, full panels use a cache-line-tiled
/// 4×4 in-register SIMD transpose emitting contiguous `<4 x i32>` loads and stores.
#[allow(clippy::too_many_arguments)]
fn emit_pack_simd_b(
    prologue: &mut Vec<Arc<UOp>>,
    list: &mut Vec<Arc<UOp>>,
    seen: &mut HashSet<u64>,
    next_range: &mut usize,
    next_tag: &mut usize,
    core_id: Option<&Arc<UOp>>,
    src_b: Arc<UOp>,
    dst_b: Arc<UOp>,
    dtype: ScalarDType,
    n: usize,
    k: usize,
    bn: usize,
    halves: usize,
    k_step: usize,
    threads: usize,
) {
    let elem_bytes = dtype.bytes();
    let elem_ty = DType::Scalar(dtype);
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
        if k_steps.is_multiple_of(16) {
            16
        } else if k_steps.is_multiple_of(8) {
            8
        } else {
            4
        }
    } else if k_steps.is_multiple_of(8) {
        8
    } else if k_steps.is_multiple_of(4) {
        4
    } else {
        1
    };
    let k_blocks = k_steps / ks_blk;
    let total_tasks = halves * gn * k_blocks;
    let (task_range, task) =
        partition_tasks(prologue, list, seen, next_range, core_id, c32(total_tasks as i64), threads);

    let gkb_c = c32((gn * k_blocks) as i64);
    let kb_c = c32(k_blocks as i64);
    let gn_c = c32(gn as i64);
    let half = if halves > 1 { task.try_cdiv(&gkb_c).expect("half") } else { c32(0) };
    let rem = if halves > 1 { task.try_cmod(&gkb_c).expect("rem") } else { task.clone() };
    let pb = rem.try_cdiv(&kb_c).expect("pb");
    let kb = rem.try_cmod(&kb_c).expect("kb");
    let panel_idx = if halves > 1 { add(&mul(&half, &gn_c), &pb) } else { pb.clone() };
    let row_base = mul(&pb, &c32(bn as i64));
    let ks_base = mul(&kb, &c32(ks_blk as i64));
    let src_row0 = if halves > 1 { add(&mul(&half, &c32(n as i64)), &row_base) } else { row_base.clone() };
    let src_off = add(&mul(&src_row0, &c32(k as i64)), &mul(&ks_base, &c32(k_step as i64)));
    let dst_step = add(&mul(&panel_idx, &c32(k_steps as i64)), &ks_base);
    let dst_off = mul(&dst_step, &c32((bn * k_step) as i64));

    let dst_ptr = UOp::index().buffer(dst_b).indices(vec![dst_off]).call().expect("pack b dst index");
    let src_ptr = UOp::new(Op::Shrink(ir_ops::Shrink { src: src_b, offsets: src_off, sizes: c32(1) }), elem_ty);
    emit_pack_val(prologue, list, seen, &dst_ptr);
    emit_pack_val(prologue, list, seen, &src_ptr);

    let mut deps = smallvec![dst_ptr, src_ptr];
    if ragged_b {
        let rem_rows = c32(n as i64).try_sub(&row_base).expect("rem_rows");
        let valid_rows = minimum(&rem_rows, &c32(bn as i64));
        emit_pack_val(prologue, list, seen, &valid_rows);
        deps.push(valid_rows);
    }

    let t = *next_tag;
    *next_tag += 1;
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
        // Fast 4×4 in-register i32 transpose over all `bn` rows in steps of 4.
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
                 %tr3_{t}_{c4} = shufflevector <4 x i32> %hi01_{t}_{c4}, <4 x i32> %hi23_{t}_{c4}, <4 x i32> <i32 2, i32 3, i32 6, i32 7>"
            );
            let _ = writeln!(code, "%r4b_{t}_{c4} = shl nuw nsw i64 %r4_{t}, 2");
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

    let cu = UOp::custom(deps, code, DType::Void).rtag(Some(smallvec![t]));
    seen.insert(cu.id);
    list.push(cu);
    close_loop(list, seen, task_range);
}

#[allow(clippy::too_many_arguments)]
fn emit_pack_b_row_loop(
    code: &mut String,
    t: usize,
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
        let _ = writeln!(code, "br label %{pfx}_latch_{t}");
    } else {
        let _ = writeln!(code, "br label %{pfx}_latch_{t}");
    }
    let _ = writeln!(
        code,
        "{pfx}_latch_{t}:\n\
         %{pfx}_rn_{t} = add nuw nsw i64 %{pfx}_r_{t}, 1\n\
         %{pfx}_cmp_{t} = icmp slt i64 %{pfx}_rn_{t}, {bn}\n\
         br i1 %{pfx}_cmp_{t}, label %{pfx}_loop_{t}, label %pb_done_{t}"
    );
}
