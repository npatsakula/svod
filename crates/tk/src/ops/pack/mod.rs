//! Pre-packed tile-panel preparation for dense linear contractions.
//!
//! Shared parallel kernel scaffolding (`LinearKernelBuilder`, `LiveRows` dynamic
//! gather, memoization, `Tensor` launch, and `RawProgram` benching) lives here
//! so each target packer (`arm_sme`, `simd`) only defines its tile-packing body.

mod arm_sme;
mod simd;

use std::collections::{HashMap, HashSet};
use std::sync::{Arc, LazyLock, Mutex};

use smallvec::{SmallVec, smallvec};
use svod_dtype::{DType, DeviceSpec, ScalarDType};
use svod_ir::{AxisId, AxisType, CallInfo, KernelInfo, Op, UOp, ops as ir_ops};
use svod_tensor::Tensor;

use crate::atoms::{Core, Device, PanelPackKind};
use crate::index::{add, c32, mul};
use crate::ir::{Param, ParamKind, Var};
use crate::kernels::gemm::GemmSpec;
use crate::kernels::{Admitted, LiveDim, LiveRows, PerBatch};
use crate::lower::emit::cpu::simd::simd_pack_k_step;
use crate::tune::RawProgram;

/// Static geometry and launch parameters for a `(A, B)` panel-pack kernel.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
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

/// Dynamic row count and optional multi-batch gather `(max(per_batch, 1), cap_per_batch)` for `A`.
pub(super) struct PackRowSpec {
    pub static_rows: usize,
    pub live_rows: Option<Arc<UOp>>,
    pub flat_gather: Option<(Arc<UOp>, Arc<UOp>)>,
}

impl PackRowSpec {
    /// Returns `(rows_u, total_tasks_u, ragged)` for `halves * ceil(rows / panel) * per_panel`.
    pub(super) fn panel_bounds(&self, panel: usize, per_panel: usize, halves: usize) -> (Arc<UOp>, Arc<UOp>, bool) {
        let Some(live) = &self.live_rows else {
            let r = self.static_rows;
            return (c32(r as i64), c32((halves * r.div_ceil(panel) * per_panel) as i64), !r.is_multiple_of(panel));
        };
        let panels = add(live, &c32(panel as i64 - 1)).try_cdiv(&c32(panel as i64)).expect("panels");
        let scaled = if halves > 1 { mul(&c32(halves as i64), &panels) } else { panels };
        (live.clone(), mul(&scaled, &c32(per_panel as i64)), true)
    }

    pub(super) fn gather_row(&self, row: &Arc<UOp>) -> Arc<UOp> {
        match &self.flat_gather {
            Some((pb, cap)) => add(&mul(&row.try_cdiv(pb).expect("batch"), cap), &row.try_cmod(pb).expect("within")),
            None => row.clone(),
        }
    }
}

/// Decodes a flat panel task into `(half, panel, k_block, panel_idx)`.
pub(super) fn split_panel_task(task: &Arc<UOp>, panels: usize, k_blocks: usize, halves: usize) -> [Arc<UOp>; 4] {
    let kb_c = c32(k_blocks as i64);
    let (half, rem) = if halves > 1 {
        let pkb = c32((panels * k_blocks) as i64);
        (task.try_cdiv(&pkb).expect("half"), task.try_cmod(&pkb).expect("rem"))
    } else {
        (c32(0), task.clone())
    };
    let (pb, kb) = (rem.try_cdiv(&kb_c).expect("pb"), rem.try_cmod(&kb_c).expect("kb"));
    let panel_idx = if halves > 1 { add(&mul(&half, &c32(panels as i64)), &pb) } else { pb.clone() };
    [half, pb, kb, panel_idx]
}

type PackPairKey = (&'static str, u64, PackProblem, String);
static PACK_PAIR_MEMO: LazyLock<Mutex<HashMap<PackPairKey, Arc<UOp>>>> = LazyLock::new(|| Mutex::new(HashMap::new()));

pub(super) fn minimum(a: &Arc<UOp>, b: &Arc<UOp>) -> Arc<UOp> {
    UOp::try_where(a.try_cmplt(b).expect("lt"), a.clone(), b.clone()).expect("min")
}

/// Linear `UOp` list builder for parallel CPU custom kernels with invariant hoisting.
#[derive(Default)]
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
    pub(super) fn next_tag(&mut self) -> u64 {
        self.next_tag += 1;
        self.next_tag
    }

    pub(super) fn emit_val(&mut self, u: &Arc<UOp>) {
        if matches!(u.op(), Op::Const(..) | Op::VConst(..) | Op::Param(..)) || !self.seen.insert(u.id) {
            return;
        }
        for s in u.op().sources() {
            self.emit_val(&s);
        }
        (if is_loop_invariant(u) { &mut self.prologue } else { &mut self.list }).push(u.clone());
    }

    pub(super) fn push_stmt(&mut self, u: Arc<UOp>) {
        self.seen.insert(u.id);
        self.list.push(u);
    }

    pub(super) fn push_custom(&mut self, deps: SmallVec<[Arc<UOp>; 4]>, code: String, tag: u64) {
        self.push_stmt(UOp::custom(deps, code, DType::Void).rtag(Some(smallvec![tag as usize])));
    }

    pub(super) fn open_loop(&mut self, end: Arc<UOp>) -> Arc<UOp> {
        self.emit_val(&end);
        let r = UOp::range_axis_dtype(end, AxisId::Renumbered(self.next_range), AxisType::Loop, DType::Int32);
        self.next_range += 1;
        self.push_stmt(r.clone());
        r
    }

    pub(super) fn close_loop(&mut self, r: Arc<UOp>) {
        let end = self.list.last().expect("non-empty loop body").clone().end(smallvec![r]);
        self.push_stmt(end);
    }

    pub(super) fn partition_tasks(
        &mut self,
        core_id: Option<&Arc<UOp>>,
        total: Arc<UOp>,
        threads: usize,
    ) -> (Arc<UOp>, Arc<UOp>) {
        let Some(core_id) = core_id else {
            let r = self.open_loop(total);
            return (r.clone(), r);
        };
        let t_c = c32(threads as i64);
        let (base, rem) = (total.try_cdiv(&t_c).expect("base"), total.try_cmod(&t_c).expect("rem"));
        let start = add(&mul(core_id, &base), &minimum(core_id, &rem));
        let count = add(&base, &core_id.try_cmplt(&rem).expect("has_extra").cast(DType::Int32));
        self.emit_val(&start);
        let r = self.open_loop(count);
        let lin = add(&start, &r);
        self.emit_val(&lin);
        (r, lin)
    }

    pub(super) fn ro_ptr(&mut self, src: &Arc<UOp>, off: Arc<UOp>, dtype: ScalarDType) -> Arc<UOp> {
        let shrink = Op::Shrink(ir_ops::Shrink { src: src.clone(), offsets: off, sizes: c32(1) });
        let ptr = UOp::new(shrink, DType::Scalar(dtype));
        self.emit_val(&ptr);
        ptr
    }

    pub(super) fn dst_ptr(&mut self, dst: &Arc<UOp>, off: Arc<UOp>) -> Arc<UOp> {
        let ptr = UOp::index().buffer(dst.clone()).indices(vec![off]).call().expect("pack dst index");
        self.emit_val(&ptr);
        ptr
    }

    fn scalar_param(&mut self, name: &str, min: i64, max: i64) -> Arc<UOp> {
        let p = UOp::scalar_param(self.next_slot, Some(name.to_string()), DType::Int32, min, max);
        self.next_slot += 1;
        self.seen.insert(p.id);
        self.prologue.push(p.clone());
        p
    }

    fn bind_dim(&mut self, ld: &LiveDim) -> Arc<UOp> {
        let base = self.bound_vars.get(&ld.var.name).cloned().unwrap_or_else(|| {
            let p = self.scalar_param(&ld.var.name, ld.var.min, ld.var.max);
            self.bound_vars.insert(ld.var.name.clone(), p.clone());
            p
        });
        if ld.scale.get() == 1 { base } else { mul(&base, &c32(ld.scale.get() as i64)) }
    }

    fn bind_live_rows(&mut self, m: usize, live: Option<&LiveRows>) -> PackRowSpec {
        match live {
            None => PackRowSpec { static_rows: m, live_rows: None, flat_gather: None },
            Some(LiveRows::PerBatch(ld)) => {
                PackRowSpec { static_rows: m, live_rows: Some(self.bind_dim(ld)), flat_gather: None }
            }
            Some(LiveRows::Flat(flat)) => {
                let mut dim = |pb: &PerBatch| match pb {
                    PerBatch::Static(v) => c32(*v as i64),
                    PerBatch::Dim(ld) => self.bind_dim(ld),
                };
                let (b_u, pb_u) = (dim(&flat.batch), dim(&flat.per_batch));
                let flat_gather = (!flat.unbroken())
                    .then(|| (pb_u.try_max(&c32(1)).expect("pb max 1"), c32(flat.cap_per_batch as i64)));
                PackRowSpec { static_rows: m, live_rows: Some(mul(&b_u, &pb_u)), flat_gather }
            }
        }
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
    let mut push = |ld: &LiveDim| {
        if vars.iter().all(|e| e.name != ld.var.name) {
            vars.push(ld.var.clone());
        }
    };
    match live {
        None => {}
        Some(LiveRows::PerBatch(ld)) => push(ld),
        Some(LiveRows::Flat(f)) => [&f.batch, &f.per_batch].into_iter().for_each(|p| {
            if let PerBatch::Dim(ld) = p {
                push(ld);
            }
        }),
    }
    vars
}

struct PackPlan {
    kind: PanelPackKind,
    name: &'static str,
    extra: u64,
    problem: PackProblem,
    out_elems: [usize; 2],
}

impl PackPlan {
    fn new(
        core: Core,
        dtype: ScalarDType,
        [m, n, k, bm, bn, halves_b]: [usize; 6],
        device: &Device,
        dev: DeviceSpec,
    ) -> Option<Self> {
        let acc = if dtype == ScalarDType::Int8 { ScalarDType::Int32 } else { ScalarDType::Float32 };
        let kind = device.target.panel_pack(core, dtype, acc)?;
        let sms = || device.target.sms.unwrap_or(1).max(1) as usize;
        let (name, extra, threads) = match kind {
            PanelPackKind::ArmSme { svl_bytes } => (
                "sme_pack_pair",
                u64::from(svl_bytes),
                device.target.cpu_info().map_or_else(sms, |i| i.matrix_concurrency().max(1)),
            ),
            PanelPackKind::CpuSimd { .. } => ("simd_pack_pair", simd_pack_k_step(&device.target, dtype) as u64, sms()),
        };
        Some(Self {
            kind,
            name,
            extra,
            problem: PackProblem { dtype, m, n, k, bm, bn, halves_b, threads, device: dev },
            out_elems: [m.div_ceil(bm) * bm * k, halves_b * n.div_ceil(bn) * bn * k],
        })
    }

    fn build_or_cached(&self, live: Option<&LiveRows>, make_params: impl FnOnce() -> [Arc<UOp>; 4]) -> Arc<UOp> {
        let p = &self.problem;
        let key = (self.name, self.extra, p.clone(), format!("{live:?}"));
        if let Some(cached) = PACK_PAIR_MEMO.lock().expect("pack pair memo").get(&key) {
            return cached.clone();
        }
        let mut b = LinearKernelBuilder { next_slot: 4, ..Default::default() };
        let a_rows = b.bind_live_rows(p.m, live);
        let core_id = (p.threads > 1).then(|| b.scalar_param("core_id", 0, p.threads as i64 - 1));
        let params = make_params();
        match self.kind {
            PanelPackKind::ArmSme { svl_bytes } => {
                arm_sme::emit(&mut b, p, svl_bytes as usize, params, &a_rows, core_id.as_ref())
            }
            PanelPackKind::CpuSimd { .. } => {
                simd::emit(&mut b, p, self.extra as usize, params, &a_rows, core_id.as_ref())
            }
        }
        b.prologue.extend(b.list);
        let info = KernelInfo { name: Some(self.name.to_string()), ..Default::default() };
        let prog = UOp::listed_program(info, b.prologue, p.device).expect("valid panel pack program").0;
        PACK_PAIR_MEMO.lock().expect("pack pair memo").insert(key, prog.clone());
        prog
    }
}

/// Pre-pack `(a, b)` into target-native panel buffers for a `packed: true` [`GemmCfg`](crate::kernels::gemm::GemmCfg).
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
    let plan = PackPlan::new(core, dtype, [m, n, k, bm, bn, halves_b], device, a.device())
        .expect("packed GemmCfg requires a panel-packing target");
    let [out_a, out_b] = svod_dtype::default_device::with_default_device(a.device(), || {
        plan.out_elems.map(|n| Tensor::empty(&[n], DType::Scalar(dtype)))
    });
    let origin = svod_ir::origin::current();
    let info = CallInfo {
        name: Some(plan.name.to_string()),
        origin,
        origins: origin.into_iter().collect(),
        ..CallInfo::default()
    };
    let mut outs = out_a.custom_kernel_with(&[&out_b, a, b], info, |ph| {
        plan.build_or_cached(live, || [0, 1, 2, 3].map(|i| ph[i].base().committed_shape()))
    })?;
    let b_pack = outs.remove(1);
    Ok((outs.remove(0), b_pack))
}

/// Build a scratch-benchable [`RawProgram`] for pre-packing `(A, B)` panels of `spec`.
pub(crate) fn pack_dense_pair_raw(
    spec: &Admitted<GemmSpec>,
    dtype: ScalarDType,
    device: &Device,
) -> Option<RawProgram> {
    let ([bm, bn, _], halves_b) = (spec.cfg().tile, if spec.epilogue.gated { 2 } else { 1 });
    let dev = device.target.cpu_info().map_or_else(DeviceSpec::cpu, |i| DeviceSpec::cpu_node(i.numa_node as usize));
    let plan = PackPlan::new(spec.cfg().core, dtype, [spec.m, spec.n, spec.k, bm, bn, halves_b], device, dev)?;
    let elems = [plan.out_elems[0], plan.out_elems[1], spec.m * spec.k, halves_b * spec.n * spec.k];
    let body = plan.build_or_cached(spec.live.as_ref(), || {
        [0, 1, 2, 3].map(|i| UOp::param(i, elems[i], DType::Scalar(dtype), None).committed_shape())
    });
    let specs =
        [("dst_a", ParamKind::Out), ("dst_b", ParamKind::Out), ("src_a", ParamKind::In), ("src_b", ParamKind::In)];
    let params =
        specs.into_iter().zip(elems).map(|((n, kind), elems)| Param { name: n.into(), dtype, kind, elems }).collect();
    Some(RawProgram {
        name: plan.name.to_string(),
        body,
        params,
        vars: collect_live_vars(spec.live.as_ref()),
        single_lane: device.target.is_single_lane(),
    })
}
