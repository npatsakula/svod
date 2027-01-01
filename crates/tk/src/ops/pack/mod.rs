//! Pre-packed tile-panel preparation for dense linear contractions.
//!
//! Targets whose matrix units achieve higher throughput from pre-transposed or
//! pre-interleaved `(A, B)` panels advertise a [`PanelPackKind`] through
//! [`Target::panel_pack`](crate::atoms::Target::panel_pack). Shared parallel
//! kernel scaffolding (`LinearKernelBuilder`, `LiveRows` dynamic gather,
//! memoization, `Tensor` launch, and `RawProgram` benching) lives here so each
//! target packer only defines its tile-packing body.

mod arm_sme;
mod simd;

use std::collections::{HashMap, HashSet};
use std::sync::{Arc, LazyLock, Mutex};

use smallvec::smallvec;
use svod_dtype::{DType, DeviceSpec, ScalarDType};
use svod_ir::{AxisId, AxisType, CallInfo, KernelInfo, Op, UOp, ops as ir_ops};
use svod_tensor::Tensor;

use crate::atoms::{Core, Device, PanelPackKind};
use crate::index::{add, c32, mul};
use crate::ir::{Param, ParamKind, Var};
use crate::kernels::gemm::GemmSpec;
use crate::kernels::{Admitted, LiveDim, LiveRows, PerBatch};
use crate::tune::RawProgram;

/// Static geometry and launch parameters for a `(A, B)` panel-pack kernel.
pub(super) struct PackProblem {
    pub dtype: ScalarDType,
    pub m: usize,
    pub n: usize,
    pub k: usize,
    pub bm: usize,
    pub bn: usize,
    pub halves_b: usize,
    pub threads: usize,
    pub device: DeviceSpec,
}

/// Dynamic row count and optional multi-batch gather stride for `A`.
pub(super) struct PackRowSpec {
    pub static_rows: usize,
    pub live_rows: Option<Arc<UOp>>,
    /// When `Some((per_batch, cap_per_batch))`, logical row `r` reads physical
    /// row `(r / max(per_batch, 1)) * cap_per_batch + (r % max(per_batch, 1))`.
    pub flat_gather: Option<(Arc<UOp>, usize)>,
}

/// Target-specific panel-packing implementation plugged into [`pack_pair`] /
/// [`pack_pair_raw`].
pub(super) trait PanelPacker {
    const NAME: &'static str;
    fn extra_key(device: &Device, dtype: ScalarDType, kind: PanelPackKind) -> u64;
    fn threads(device: &Device) -> usize;
    #[allow(clippy::too_many_arguments)]
    fn emit(
        b: &mut LinearKernelBuilder,
        p: &PackProblem,
        extra: u64,
        src_a: Arc<UOp>,
        dst_a: Arc<UOp>,
        src_b: Arc<UOp>,
        dst_b: Arc<UOp>,
        a_rows: &PackRowSpec,
        core_id: Option<&Arc<UOp>>,
    );
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct PackPairKey {
    name: &'static str,
    extra: u64,
    dtype: ScalarDType,
    m: usize,
    n: usize,
    k: usize,
    bm: usize,
    bn: usize,
    halves_b: usize,
    live_tag: String,
    threads: usize,
    device: DeviceSpec,
}

static PACK_PAIR_MEMO: LazyLock<Mutex<HashMap<PackPairKey, Arc<UOp>>>> = LazyLock::new(|| Mutex::new(HashMap::new()));

pub(super) fn minimum(a: &Arc<UOp>, b: &Arc<UOp>) -> Arc<UOp> {
    let lt = a.try_cmplt(b).expect("lt");
    UOp::try_where(lt, a.clone(), b.clone()).expect("min")
}

/// Reusable linear `UOp` list builder for parallel CPU custom kernels.
///
/// Automatically hoists loop-invariant values into `prologue`, tracks loop
/// nesting, binds `LiveRows` dynamic-gather variables and `core_id`, and
/// partitions 1D task ranges evenly across worker threads.
pub(super) struct LinearKernelBuilder {
    prologue: Vec<Arc<UOp>>,
    list: Vec<Arc<UOp>>,
    seen: HashSet<u64>,
    next_range: usize,
    next_tag: u64,
    next_slot: usize,
    bound_vars: HashMap<String, Arc<UOp>>,
}

impl LinearKernelBuilder {
    pub(super) fn new(first_scalar_slot: usize) -> Self {
        Self {
            prologue: Vec::new(),
            list: Vec::new(),
            seen: HashSet::new(),
            next_range: 0,
            next_tag: 1,
            next_slot: first_scalar_slot,
            bound_vars: HashMap::new(),
        }
    }

    pub(super) fn next_tag(&mut self) -> u64 {
        let t = self.next_tag;
        self.next_tag += 1;
        t
    }

    pub(super) fn emit_val(&mut self, u: &Arc<UOp>) {
        if matches!(u.op(), Op::Const(..) | Op::VConst(..) | Op::Param(..)) || !self.seen.insert(u.id) {
            return;
        }
        for s in u.op().sources() {
            self.emit_val(&s);
        }
        if is_loop_invariant(u) {
            self.prologue.push(u.clone());
        } else {
            self.list.push(u.clone());
        }
    }

    pub(super) fn push_stmt(&mut self, u: Arc<UOp>) {
        self.seen.insert(u.id);
        self.list.push(u);
    }

    pub(super) fn open_loop(&mut self, end: Arc<UOp>) -> Arc<UOp> {
        self.emit_val(&end);
        let r = UOp::range_axis_dtype(end, AxisId::Renumbered(self.next_range), AxisType::Loop, DType::Int32);
        self.next_range += 1;
        self.seen.insert(r.id);
        self.list.push(r.clone());
        r
    }

    pub(super) fn close_loop(&mut self, r: Arc<UOp>) {
        let last = self.list.last().expect("non-empty loop body").clone();
        let end = last.end(smallvec![r]);
        self.seen.insert(end.id);
        self.list.push(end);
    }

    pub(super) fn partition_tasks(
        &mut self,
        core_id: Option<&Arc<UOp>>,
        total_tasks: Arc<UOp>,
        threads: usize,
    ) -> (Arc<UOp>, Arc<UOp>) {
        if let Some(core_id) = core_id {
            let t_const = c32(threads as i64);
            let base = total_tasks.try_cdiv(&t_const).expect("base");
            let rem = total_tasks.try_cmod(&t_const).expect("rem");
            let extra = minimum(core_id, &rem);
            let start = add(&mul(core_id, &base), &extra);
            let has_extra = core_id.try_cmplt(&rem).expect("has_extra").cast(DType::Int32);
            let count = add(&base, &has_extra);
            self.emit_val(&start);
            let r = self.open_loop(count);
            let lin = add(&start, &r);
            self.emit_val(&lin);
            (r, lin)
        } else {
            let r = self.open_loop(total_tasks);
            (r.clone(), r)
        }
    }

    pub(super) fn ro_ptr(&mut self, src: &Arc<UOp>, off: Arc<UOp>, dtype: ScalarDType) -> Arc<UOp> {
        let ptr = UOp::new(
            Op::Shrink(ir_ops::Shrink { src: src.clone(), offsets: off, sizes: c32(1) }),
            DType::Scalar(dtype),
        );
        self.emit_val(&ptr);
        ptr
    }

    pub(super) fn dst_ptr(&mut self, dst: &Arc<UOp>, off: Arc<UOp>) -> Arc<UOp> {
        let ptr = UOp::index().buffer(dst.clone()).indices(vec![off]).call().expect("pack dst index");
        self.emit_val(&ptr);
        ptr
    }

    fn bind_dim(&mut self, ld: &LiveDim) -> Arc<UOp> {
        let base = if let Some(existing) = self.bound_vars.get(&ld.var.name) {
            existing.clone()
        } else {
            let p = UOp::scalar_param(self.next_slot, Some(ld.var.name.clone()), DType::Int32, ld.var.min, ld.var.max);
            self.next_slot += 1;
            self.seen.insert(p.id);
            self.prologue.push(p.clone());
            self.bound_vars.insert(ld.var.name.clone(), p.clone());
            p
        };
        if ld.scale.get() == 1 { base } else { mul(&base, &c32(ld.scale.get() as i64)) }
    }

    pub(super) fn bind_live_rows(&mut self, m: usize, live: Option<&LiveRows>) -> PackRowSpec {
        match live {
            None => PackRowSpec { static_rows: m, live_rows: None, flat_gather: None },
            Some(LiveRows::PerBatch(ld)) => {
                let live_u = self.bind_dim(ld);
                PackRowSpec { static_rows: m, live_rows: Some(live_u), flat_gather: None }
            }
            Some(LiveRows::Flat(flat)) => {
                let b_u = match &flat.batch {
                    PerBatch::Static(v) => c32(*v as i64),
                    PerBatch::Dim(ld) => self.bind_dim(ld),
                };
                let pb_u = match &flat.per_batch {
                    PerBatch::Static(v) => c32(*v as i64),
                    PerBatch::Dim(ld) => self.bind_dim(ld),
                };
                let live_u = mul(&b_u, &pb_u);
                let gather = if flat.unbroken() { None } else { Some((pb_u, flat.cap_per_batch)) };
                PackRowSpec { static_rows: m, live_rows: Some(live_u), flat_gather: gather }
            }
        }
    }

    pub(super) fn bind_core_id(&mut self, threads: usize) -> Option<Arc<UOp>> {
        if threads > 1 {
            let p = UOp::scalar_param(self.next_slot, Some("core_id".to_string()), DType::Int32, 0, threads as i64 - 1);
            self.next_slot += 1;
            self.seen.insert(p.id);
            self.prologue.push(p.clone());
            Some(p)
        } else {
            None
        }
    }

    pub(super) fn finish(mut self, name: &str, device: DeviceSpec) -> Arc<UOp> {
        self.prologue.extend(self.list);
        let info = KernelInfo { name: Some(name.to_string()), ..Default::default() };
        UOp::listed_program(info, self.prologue, device).expect("valid panel pack program").0
    }
}

fn is_loop_invariant(u: &Arc<UOp>) -> bool {
    match u.op() {
        Op::Range(..) | Op::Custom(..) | Op::CustomI(..) | Op::Load(..) | Op::Store(..) => false,
        Op::Const(..) | Op::VConst(..) | Op::Param(..) => true,
        _ => u.op().sources().iter().all(is_loop_invariant),
    }
}

fn collect_live_vars(live: Option<&LiveRows>) -> Vec<Var> {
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
    vars
}

#[allow(clippy::too_many_arguments)]
fn build_or_cached<P: PanelPacker>(
    p: &PackProblem,
    extra: u64,
    live: Option<&LiveRows>,
    make_params: impl FnOnce() -> (Arc<UOp>, Arc<UOp>, Arc<UOp>, Arc<UOp>),
) -> Arc<UOp> {
    let key = PackPairKey {
        name: P::NAME,
        extra,
        dtype: p.dtype,
        m: p.m,
        n: p.n,
        k: p.k,
        bm: p.bm,
        bn: p.bn,
        halves_b: p.halves_b,
        live_tag: format!("{live:?}"),
        threads: p.threads,
        device: p.device,
    };
    if let Some(cached) = PACK_PAIR_MEMO.lock().expect("pack pair memo").get(&key) {
        return cached.clone();
    }
    let (dst_a, dst_b, src_a, src_b) = make_params();
    let mut b = LinearKernelBuilder::new(4);
    let a_rows = b.bind_live_rows(p.m, live);
    let core_id = b.bind_core_id(p.threads);
    P::emit(&mut b, p, extra, src_a, dst_a, src_b, dst_b, &a_rows, core_id.as_ref());
    let prog = b.finish(P::NAME, p.device);
    PACK_PAIR_MEMO.lock().expect("pack pair memo").insert(key, prog.clone());
    prog
}

#[allow(clippy::too_many_arguments)]
fn pack_pair<P: PanelPacker>(
    a: &Tensor,
    b: &Tensor,
    m: usize,
    n: usize,
    k: usize,
    bm: usize,
    bn: usize,
    halves_b: usize,
    live: Option<&LiveRows>,
    kind: PanelPackKind,
    device: &Device,
) -> std::result::Result<(Tensor, Tensor), svod_tensor::error::Error> {
    let dtype = a.dtype().base();
    let out_a_elems = m.div_ceil(bm) * bm * k;
    let out_b_elems = halves_b * n.div_ceil(bn) * bn * k;
    let spec = a.device();
    let (out_a, out_b) = svod_dtype::default_device::with_default_device(spec, || {
        (Tensor::empty(&[out_a_elems], DType::Scalar(dtype)), Tensor::empty(&[out_b_elems], DType::Scalar(dtype)))
    });
    let problem = PackProblem { dtype, m, n, k, bm, bn, halves_b, threads: P::threads(device), device: spec };
    let extra = P::extra_key(device, dtype, kind);
    let origin = svod_ir::origin::current();
    let info = CallInfo {
        name: Some(P::NAME.to_string()),
        origin,
        origins: origin.into_iter().collect(),
        ..CallInfo::default()
    };
    let mut outs = out_a.custom_kernel_with(&[&out_b, a, b], info, |ph| {
        build_or_cached::<P>(&problem, extra, live, || {
            (
                ph[0].base().committed_shape(),
                ph[1].base().committed_shape(),
                ph[2].base().committed_shape(),
                ph[3].base().committed_shape(),
            )
        })
    })?;
    let b_pack = outs.remove(1);
    let a_pack = outs.remove(0);
    Ok((a_pack, b_pack))
}

#[allow(clippy::too_many_arguments)]
fn pack_pair_raw<P: PanelPacker>(
    dtype: ScalarDType,
    m: usize,
    n: usize,
    k: usize,
    bm: usize,
    bn: usize,
    halves_b: usize,
    live: Option<&LiveRows>,
    kind: PanelPackKind,
    device: &Device,
) -> RawProgram {
    let out_a_elems = m.div_ceil(bm) * bm * k;
    let out_b_elems = halves_b * n.div_ceil(bn) * bn * k;
    let a_elems = m * k;
    let b_elems = halves_b * n * k;
    let spec =
        device.target.cpu_info().map_or_else(DeviceSpec::cpu, |info| DeviceSpec::cpu_node(info.numa_node as usize));
    let problem = PackProblem { dtype, m, n, k, bm, bn, halves_b, threads: P::threads(device), device: spec };
    let extra = P::extra_key(device, dtype, kind);
    let body = build_or_cached::<P>(&problem, extra, live, || {
        let elem_ty = DType::Scalar(dtype);
        (
            UOp::param(0, out_a_elems, elem_ty.clone(), None).committed_shape(),
            UOp::param(1, out_b_elems, elem_ty.clone(), None).committed_shape(),
            UOp::param(2, a_elems, elem_ty.clone(), None).committed_shape(),
            UOp::param(3, b_elems, elem_ty, None).committed_shape(),
        )
    });
    RawProgram {
        name: P::NAME.to_string(),
        body,
        params: vec![
            Param { name: "dst_a".into(), dtype, kind: ParamKind::Out, elems: out_a_elems },
            Param { name: "dst_b".into(), dtype, kind: ParamKind::Out, elems: out_b_elems },
            Param { name: "src_a".into(), dtype, kind: ParamKind::In, elems: a_elems },
            Param { name: "src_b".into(), dtype, kind: ParamKind::In, elems: b_elems },
        ],
        vars: collect_live_vars(live),
        single_lane: device.target.is_single_lane(),
    }
}

/// Pre-pack `(a, b)` into target-native panel buffers for a `packed: true`
/// [`GemmCfg`](crate::kernels::gemm::GemmCfg) on `device`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn pack_dense_pair(
    core: Core,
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
    let acc_dtype = if dtype == ScalarDType::Int8 { ScalarDType::Int32 } else { ScalarDType::Float32 };
    let kind =
        device.target.panel_pack(core, dtype, acc_dtype).expect("packed GemmCfg requires a panel-packing target");
    match kind {
        PanelPackKind::ArmSme { .. } => {
            pack_pair::<arm_sme::ArmSmePacker>(a, b, m, n, k, bm, bn, halves_b, live, kind, device)
        }
        PanelPackKind::CpuSimd { .. } => {
            pack_pair::<simd::SimdPacker>(a, b, m, n, k, bm, bn, halves_b, live, kind, device)
        }
    }
}

/// Build a scratch-benchable [`RawProgram`] for pre-packing `(A, B)` panels of
/// `spec` so the tuner measures `[pack, gemm_packed]` head-to-head against
/// unpacked `gemm` and SIMD candidates.
pub(crate) fn pack_dense_pair_raw(
    spec: &Admitted<GemmSpec>,
    dtype: ScalarDType,
    device: &Device,
) -> Option<RawProgram> {
    let cfg = spec.cfg();
    let acc_dtype = if dtype == ScalarDType::Int8 { ScalarDType::Int32 } else { ScalarDType::Float32 };
    let kind = device.target.panel_pack(cfg.core, dtype, acc_dtype)?;
    let [bm, bn, _] = cfg.tile;
    let halves_b = if spec.epilogue.gated { 2 } else { 1 };
    Some(match kind {
        PanelPackKind::ArmSme { .. } => pack_pair_raw::<arm_sme::ArmSmePacker>(
            dtype,
            spec.m,
            spec.n,
            spec.k,
            bm,
            bn,
            halves_b,
            spec.live.as_ref(),
            kind,
            device,
        ),
        PanelPackKind::CpuSimd { .. } => pack_pair_raw::<simd::SimdPacker>(
            dtype,
            spec.m,
            spec.n,
            spec.k,
            bm,
            bn,
            halves_b,
            spec.live.as_ref(),
            kind,
            device,
        ),
    })
}
