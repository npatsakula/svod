//! End-to-end tests for composable `Device` capabilities (`kernel: None`),
//! pre-rangeify `GraphPlanner` (transactional decline/accept, convexity/cycle
//! rejection, `SCHEDULE_CACHE` `planner_id` keying), `GraphCompiler` +
//! `GraphCompileSession`, and `PreparedOp::CompiledGraph` execution & profiling.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use smallvec::smallvec;
use svod_device::device::Device;
use svod_device::registry::DeviceRegistry;
use svod_device::testing::MockHandleAllocator;
use svod_device::{
    Allocator, Buffer, CompiledGraph, GraphCompileRequest, GraphCompileSession, GraphCompiler, GraphPlanContext,
    GraphPlanner, GraphReplayState,
};
use svod_dtype::{DType, DeviceSpec};
use svod_ir::{BinaryOp, CallInfo, Op, OpaqueGraphInfo, UOp, ops};
use test_case::test_case;

use crate::{DeviceResolver, PrepareConfig, Tensor};

// ---------------------------------------------------------------------------
// Minimal graph-only mock accelerator (handle-only storage, kernel: None)
// ---------------------------------------------------------------------------

fn mock_npu_alloc(spec: DeviceSpec) -> Arc<dyn Allocator> {
    Arc::new(MockHandleAllocator::new(spec).with_name("MockNpu"))
}

struct FnPlanner<F> {
    id: &'static str,
    f: F,
}

impl<F> GraphPlanner for FnPlanner<F>
where
    F: Fn(Arc<UOp>, &GraphPlanContext) -> svod_device::Result<Arc<UOp>> + Send + Sync,
{
    fn planner_id(&self) -> &str {
        self.id
    }
    fn plan(&self, sink: Arc<UOp>, ctx: &GraphPlanContext) -> svod_device::Result<Arc<UOp>> {
        (self.f)(sink, ctx)
    }
}

fn fn_planner(
    id: &'static str,
    f: impl Fn(Arc<UOp>, &GraphPlanContext) -> svod_device::Result<Arc<UOp>> + Send + Sync + 'static,
) -> Arc<dyn GraphPlanner> {
    Arc::new(FnPlanner { id, f })
}

/// Evaluates `out = a + b` over f32 handle-only buffers, verifying `finish()`
/// ran before any execution occurs.
struct AddCompiledGraph {
    name: String,
    session_finished: Arc<AtomicBool>,
    executions: Arc<AtomicUsize>,
}

impl CompiledGraph for AddCompiledGraph {
    fn name(&self) -> &str {
        &self.name
    }

    fn est_flops(&self) -> Option<u64> {
        Some(128)
    }

    fn execute(
        &self,
        buffers: &[&Buffer],
        _vals: &[i64],
        _state: &mut dyn GraphReplayState,
    ) -> svod_device::Result<()> {
        assert!(self.session_finished.load(Ordering::SeqCst), "GraphCompileSession::finish must run before execute()");
        self.executions.fetch_add(1, Ordering::SeqCst);
        let mut lhs = vec![0u8; buffers[1].size()];
        let mut rhs = vec![0u8; buffers[2].size()];
        buffers[1].copyout(&mut lhs)?;
        buffers[2].copyout(&mut rhs)?;
        let out: Vec<u8> = lhs
            .as_chunks::<4>()
            .0
            .iter()
            .zip(rhs.as_chunks::<4>().0.iter())
            .flat_map(|(a, b)| (f32::from_le_bytes(*a) + f32::from_le_bytes(*b)).to_le_bytes())
            .collect();
        let mut dst = buffers[0].clone();
        dst.copyin(&out)
    }

    fn execute_timed(
        &self,
        buffers: &[&Buffer],
        vals: &[i64],
        state: &mut dyn GraphReplayState,
    ) -> svod_device::Result<Option<std::time::Duration>> {
        self.execute(buffers, vals, state)?;
        Ok(Some(std::time::Duration::from_micros(321)))
    }
}

struct MockGraphCompiler {
    compiles: Arc<AtomicUsize>,
    finishes: Arc<AtomicUsize>,
    executions: Arc<AtomicUsize>,
}

struct MockGraphSession {
    compiles: Arc<AtomicUsize>,
    finishes: Arc<AtomicUsize>,
    executions: Arc<AtomicUsize>,
    finished_flag: Arc<AtomicBool>,
}

impl GraphCompileSession for MockGraphSession {
    fn compile(&mut self, request: &GraphCompileRequest<'_>) -> svod_device::Result<Arc<dyn CompiledGraph>> {
        self.compiles.fetch_add(1, Ordering::SeqCst);
        // Verify handle-only buffers arrived with disjoint slot metadata.
        assert_eq!(request.output_slots, &[0]);
        assert_eq!(request.input_slots, &[1]);
        assert_eq!(request.weight_slots, &[2]);
        Ok(Arc::new(AddCompiledGraph {
            name: format!("mock_add_{}", request.planner_id),
            session_finished: Arc::clone(&self.finished_flag),
            executions: Arc::clone(&self.executions),
        }))
    }

    fn finish(self: Box<Self>) -> svod_device::Result<()> {
        self.finished_flag.store(true, Ordering::SeqCst);
        self.finishes.fetch_add(1, Ordering::SeqCst);
        Ok(())
    }
}

impl GraphCompiler for MockGraphCompiler {
    fn begin_session(&self) -> svod_device::Result<Box<dyn GraphCompileSession>> {
        Ok(Box::new(MockGraphSession {
            compiles: Arc::clone(&self.compiles),
            finishes: Arc::clone(&self.finishes),
            executions: Arc::clone(&self.executions),
            finished_flag: Arc::new(AtomicBool::new(false)),
        }))
    }
}

/// Planner that claims a top-level `Contiguous(Add(lhs, rhs))` into an
/// `Op::Call(Op::OpaqueGraph)` with `lhs` as input slot 1 and `rhs` as baked
/// weight slot 2. Declines everything else cleanly.
struct AddClaimPlanner {
    id: String,
    decline: bool,
    calls: Arc<AtomicUsize>,
}

impl GraphPlanner for AddClaimPlanner {
    fn planner_id(&self) -> &str {
        &self.id
    }

    fn plan(&self, sink: Arc<UOp>, ctx: &GraphPlanContext) -> svod_device::Result<Arc<UOp>> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        if self.decline {
            return Ok(sink);
        }
        let Op::Sink(ops::Sink { sources, info }) = sink.op() else { return Ok(sink) };
        if sources.len() != 1 {
            return Ok(sink);
        }
        let root = &sources[0];
        let inner = match root.op() {
            Op::Contiguous(ops::Contiguous { src, .. }) => src,
            _ => root,
        };
        let Op::Binary(BinaryOp::Add, lhs, rhs) = inner.op() else {
            return Ok(sink);
        };
        let shape = inner
            .shape()
            .ok()
            .flatten()
            .and_then(svod_ir::shape::to_static)
            .map(|s| s.to_vec())
            .unwrap_or_else(|| vec![1]);
        let out_buf = ctx.new_output_buffer(ctx.device, &shape, inner.dtype());
        let p_in = UOp::placeholder_like(lhs, 1, svod_dtype::AddrSpace::Global).unwrap();
        let p_w = UOp::placeholder_like(rhs, 2, svod_dtype::AddrSpace::Global).unwrap();
        let subgraph = p_in.try_add(&p_w).unwrap().without_origins();
        let body = UOp::opaque_graph(
            subgraph,
            OpaqueGraphInfo {
                target: ctx.device,
                planner_id: self.id.clone(),
                input_slots: vec![1],
                weight_slots: vec![2],
                output_slots: vec![0],
                metadata: b"add-v1".to_vec(),
            },
        );
        let origin = inner.origin().or_else(|| root.origin());
        let call = body.call(
            smallvec![out_buf.clone(), lhs.contiguous(), rhs.contiguous()],
            CallInfo {
                name: Some("mock_npu_add".into()),
                origin,
                origins: origin.into_iter().collect(),
                ..Default::default()
            },
        );
        let replaced = ctx.wrap_output(out_buf, call, &shape);
        Ok(match info {
            Some(ki) => UOp::sink_with_info(vec![replaced], (**ki).clone()),
            None => UOp::sink(vec![replaced]),
        })
    }
}

struct GraphOnlyResolver {
    spec: DeviceSpec,
    device: Arc<Device>,
    planner: Arc<dyn GraphPlanner>,
}

impl DeviceResolver for GraphOnlyResolver {
    fn resolve(&self, spec: &DeviceSpec, registry: &DeviceRegistry) -> crate::Result<Arc<Device>> {
        if *spec == self.spec {
            Ok(Arc::clone(&self.device))
        } else {
            PrepareConfig::for_cpu_backend(svod_cpu::CpuBackend::Clang).resolve_device(spec, registry)
        }
    }

    fn graph_planner(&self, spec: &DeviceSpec) -> Option<Arc<dyn GraphPlanner>> {
        (*spec == self.spec).then(|| Arc::clone(&self.planner))
    }
}

fn mock_npu_tensor(alloc: &Arc<dyn Allocator>, values: &[f32]) -> Tensor {
    let device = alloc.device_spec();
    let buffer_uop = UOp::new_buffer(device, values.len(), DType::Float32);
    let mut buf = Buffer::new(Arc::clone(alloc), DType::Float32, vec![values.len()], Default::default());
    let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    buf.copyin(&bytes).unwrap();
    crate::tensor_registry::first_bind(&buffer_uop, Arc::new(buf));
    Tensor::with_entry(crate::tensor_registry::register_tensor(buffer_uop))
}

#[test]
fn device_without_kernel_rejects_kernel_access_loudly() {
    let spec = DeviceSpec::indexed("MOCKNPU", 0);
    let alloc = mock_npu_alloc(spec);
    let dev = Device::without_kernel(spec, alloc);
    assert!(dev.kernel().is_none());
    let err = match dev.require_kernel() {
        Ok(_) => panic!("graph-only device must reject require_kernel"),
        Err(err) => err,
    };
    assert!(matches!(err, svod_device::Error::UnsupportedKernelBackend { device } if device == spec));
}

#[test]
fn graph_planner_transactional_decline_falls_through_to_normal_kernels() {
    let calls = Arc::new(AtomicUsize::new(0));
    let planner: Arc<dyn GraphPlanner> =
        Arc::new(AddClaimPlanner { id: "decline-test-v1".into(), decline: true, calls: Arc::clone(&calls) });
    let cpu_device = PrepareConfig::for_cpu_backend(svod_cpu::CpuBackend::Clang)
        .resolve_device(&DeviceSpec::cpu(), svod_device::registry::registry())
        .unwrap();

    let mut config = PrepareConfig::for_cpu_backend(svod_cpu::CpuBackend::Clang)
        .with_resolver(Arc::new(GraphOnlyResolver { spec: DeviceSpec::cpu(), device: cpu_device, planner }));
    config.disable_schedule_cache = true;

    let a = Tensor::from_slice_with().source([1.0f32, 2.0, 3.0, 4.0]).device(DeviceSpec::cpu()).call();
    let b = Tensor::from_slice_with().source([10.0f32, 20.0, 30.0, 40.0]).device(DeviceSpec::cpu()).call();
    let c = (&a + &b).unwrap();
    let plan = c.prepare_with(&config).expect("declining planner must fall through to normal rangeify");
    assert!(calls.load(Ordering::SeqCst) >= 1, "planner must have been consulted");
    assert!(plan.prepared_graphs().is_empty());
    assert!(!plan.prepared_kernels().is_empty());
    plan.execute().unwrap();
    assert_eq!(c.as_vec::<f32>().unwrap(), vec![11.0, 22.0, 33.0, 44.0]);
}

#[test]
fn graph_planner_accept_offloads_to_graph_only_device_end_to_end() {
    let _capture = svod_ir::origin::capture_for_thread(true);
    let spec = DeviceSpec::indexed("MOCKNPU", 1);
    let alloc = mock_npu_alloc(spec);
    let planner_calls = Arc::new(AtomicUsize::new(0));
    let compiles = Arc::new(AtomicUsize::new(0));
    let finishes = Arc::new(AtomicUsize::new(0));
    let executions = Arc::new(AtomicUsize::new(0));

    let planner: Arc<dyn GraphPlanner> =
        Arc::new(AddClaimPlanner { id: "mock-npu-add-v1".into(), decline: false, calls: Arc::clone(&planner_calls) });
    let compiler: Arc<dyn GraphCompiler> = Arc::new(MockGraphCompiler {
        compiles: Arc::clone(&compiles),
        finishes: Arc::clone(&finishes),
        executions: Arc::clone(&executions),
    });
    let device = Arc::new(
        Device::without_kernel(spec, Arc::clone(&alloc))
            .with_graph_planner(Arc::clone(&planner))
            .with_graph_compiler(compiler),
    );
    let mut config = PrepareConfig::default().with_resolver(Arc::new(GraphOnlyResolver {
        spec,
        device,
        planner: Arc::clone(&planner),
    }));
    config.disable_schedule_cache = true;

    let x = mock_npu_tensor(&alloc, &[1.0, 2.0, 3.0, 4.0]);
    let w = mock_npu_tensor(&alloc, &[10.0, 20.0, 30.0, 40.0]);
    let y = {
        let _scope = svod_ir::origin::OriginScope::module("mock_npu_layer");
        (&x + &w).unwrap()
    };

    let plan = y.prepare_with(&config).expect("graph-only device must prepare without KernelBackend");
    assert_eq!(compiles.load(Ordering::SeqCst), 1);
    assert_eq!(finishes.load(Ordering::SeqCst), 1);
    assert_eq!(plan.prepared_graphs().len(), 1);
    assert!(plan.prepared_kernels().is_empty());

    // Baked weight `w` must be sealed immutable after prepare.
    let mut w_buf = w.buffer().expect("w buffer");
    let err = w_buf.copyin(&[0u8; 16]).expect_err("baked weight must be sealed immutable");
    assert!(matches!(err, svod_device::Error::ImmutableBuffer { .. }), "{err:?}");

    // Execute and verify numerical output from handle-only storage.
    plan.execute().unwrap();
    assert_eq!(executions.load(Ordering::SeqCst), 1);
    assert_eq!(y.as_vec::<f32>().unwrap(), vec![11.0, 22.0, 33.0, 44.0]);

    // Profile and verify origin attribution & timing.
    let report =
        plan.profile(&svod_runtime::ProfileOptions { iters: 1, static_analysis: true, ..Default::default() }).unwrap();
    assert_eq!(report.stages[0].kernels.len(), 1);
    assert_eq!(report.stages[0].kernels[0].kernel.entry_point, "mock_add_mock-npu-add-v1");
    assert_eq!(report.stages[0].kernels[0].gpu_or_wall(), std::time::Duration::from_micros(321));
    assert!(report.render_table().contains("mock_npu_layer"));

    // Replicate plan (handle-only storage + fresh replay state) and run replica.
    let replica = plan.replicate().expect("replicate graph-only plan");
    replica.execute().unwrap();
    let mut out_bytes = vec![0u8; 16];
    replica.output_buffer().unwrap().copyout(&mut out_bytes).unwrap();
    let replica_vals: Vec<f32> = out_bytes.as_chunks::<4>().0.iter().copied().map(f32::from_le_bytes).collect();
    assert_eq!(replica_vals, vec![11.0, 22.0, 33.0, 44.0]);
}

#[test]
fn graph_planner_schedule_cache_keys_on_planner_id_without_probing_resolve() {
    struct PlannerOnlyResolver {
        planner: Arc<dyn GraphPlanner>,
    }
    impl DeviceResolver for PlannerOnlyResolver {
        fn resolve(&self, spec: &DeviceSpec, _registry: &DeviceRegistry) -> crate::Result<Arc<Device>> {
            panic!("schedule cache keying must not call DeviceResolver::resolve for {spec}");
        }
        fn graph_planner(&self, _spec: &DeviceSpec) -> Option<Arc<dyn GraphPlanner>> {
            Some(Arc::clone(&self.planner))
        }
    }

    let p1 = Arc::new(AddClaimPlanner { id: "planner-v1".into(), decline: true, calls: Arc::new(AtomicUsize::new(0)) });
    let p2 = Arc::new(AddClaimPlanner { id: "planner-v2".into(), decline: true, calls: Arc::new(AtomicUsize::new(0)) });
    let cfg1 = PrepareConfig::default().with_resolver(Arc::new(PlannerOnlyResolver { planner: p1 }));
    let cfg2 = PrepareConfig::default().with_resolver(Arc::new(PlannerOnlyResolver { planner: p2 }));

    let t = (&Tensor::from_slice_with().source([1.0f32, 2.0]).device(DeviceSpec::cpu()).call()
        + &Tensor::from_slice_with().source([3.0f32, 4.0]).device(DeviceSpec::cpu()).call())
        .unwrap();
    let k1 = crate::schedule_cache::cache_key_for(&t, &cfg1).unwrap();
    let k2 = crate::schedule_cache::cache_key_for(&t, &cfg2).unwrap();
    assert_eq!(k1.0, k2.0, "same normalized graph hash");
    assert_ne!(k1.1, k2.1, "different planner_id must produce distinct SCHEDULE_CACHE keys");
    assert!(k1.1.iter().any(|s| s.contains("#planner=planner-v1")));
    assert!(k2.1.iter().any(|s| s.contains("#planner=planner-v2")));
}

#[test_case("non_convex", "non-convex"; "non-convex single call cycle")]
#[test_case("mutual_cycle", "cycle"; "mutual cycle between two opaque graphs")]
#[test_case("alias", "aliases"; "output input alias")]
#[test_case("wrong_dtype", "dtype"; "output dtype mismatch")]
fn graph_planner_rejects_structural_violations(case: &'static str, expected_substr: &str) {
    let info = |id: &str, device: DeviceSpec| OpaqueGraphInfo {
        target: device,
        planner_id: id.into(),
        input_slots: vec![1],
        weight_slots: vec![],
        output_slots: vec![0],
        metadata: vec![],
    };

    let planner = fn_planner(case, move |_sink, ctx| match case {
        "non_convex" => {
            let out_buf = ctx.new_output_buffer(ctx.device, &[4], DType::Float32);
            let unclaimed_mid = out_buf.try_add(&out_buf).unwrap();
            let call = UOp::opaque_graph(UOp::sink(vec![]), info(case, ctx.device))
                .call(smallvec![out_buf.clone(), unclaimed_mid], CallInfo::default());
            Ok(UOp::sink(vec![out_buf.after(smallvec![call])]))
        }
        "mutual_cycle" => {
            let out1 = ctx.new_output_buffer(ctx.device, &[4], DType::Float32);
            let out2 = ctx.new_output_buffer(ctx.device, &[4], DType::Float32);
            let c1 = UOp::opaque_graph(UOp::sink(vec![]), info(case, ctx.device))
                .call(smallvec![out1.clone(), out2.clone()], CallInfo::default());
            let c2 = UOp::opaque_graph(UOp::sink(vec![]), info(case, ctx.device))
                .call(smallvec![out2.clone(), out1.clone()], CallInfo::default());
            Ok(UOp::sink(vec![out1.after(smallvec![c1, c2])]))
        }
        "alias" => {
            let buf = ctx.new_output_buffer(ctx.device, &[4], DType::Float32);
            let call = UOp::opaque_graph(UOp::sink(vec![]), info(case, ctx.device))
                .call(smallvec![buf.clone(), buf.clone()], CallInfo::default());
            Ok(UOp::sink(vec![buf.after(smallvec![call])]))
        }
        "wrong_dtype" => Ok(UOp::sink(vec![ctx.new_output_buffer(ctx.device, &[4], DType::Int32)])),
        _ => unreachable!(),
    });

    let a = UOp::new_buffer(DeviceSpec::cpu(), 4, DType::Float32);
    let b = UOp::new_buffer(DeviceSpec::cpu(), 4, DType::Float32);
    let sink = UOp::sink(vec![a.try_add(&b).unwrap().contiguous()]);
    let err = svod_schedule::rangeify_with_planners(sink, &[(DeviceSpec::cpu(), planner)], DeviceSpec::cpu())
        .err()
        .expect("structural violation must be rejected loudly");
    assert!(
        matches!(err, svod_ir::Error::GraphPlanViolation { ref reason, .. } if reason.contains(expected_substr)),
        "case {case}: expected '{expected_substr}' in {err:?}"
    );
}

fn ensure_graph_only_test_class() -> DeviceSpec {
    static REGISTERED: std::sync::Once = std::sync::Once::new();
    let spec = DeviceSpec::indexed("MOCKGONPU", 0);
    REGISTERED.call_once(|| {
        svod_device::register_device_class(svod_device::DeviceClass {
            name: "MOCKGONPU",
            aliases: &[],
            max_buffers: None,
            parse_instance: None,
            create_allocator: Arc::new(|s| Ok(mock_npu_alloc(*s))),
            use_buffer_pool: false,
            has_kernel_backend: false,
            supported_storage_dtypes: None,
            preferred_compute_dtype: None,
        });
    });
    spec
}

#[test]
fn graph_only_device_routes_unclaimed_ops_and_size1_copy_to_companion_automatically() {
    svod_dtype::default_device::with_default_device(DeviceSpec::cpu(), || {
        let spec = ensure_graph_only_test_class();
        let alloc = svod_device::registry::registry().get(&spec).unwrap();
        let device = Arc::new(Device::without_kernel(spec, Arc::clone(&alloc)));
        // Declining planner: core scheduler must still route unclaimed ops on a
        // `has_kernel_backend: false` device to companion CPU without require_kernel().
        let declining: Arc<dyn GraphPlanner> = Arc::new(AddClaimPlanner {
            id: "gonpu-decline".into(),
            decline: true,
            calls: Arc::new(AtomicUsize::new(0)),
        });
        let mut config = PrepareConfig::for_cpu_backend(svod_cpu::CpuBackend::Clang)
            .with_resolver(Arc::new(GraphOnlyResolver { spec, device, planner: declining }));
        config.disable_schedule_cache = true;

        // 1. Copy CPU -> graph-only device (`Contiguous(Copy)` folding, zero kernels on MOCKGONPU).
        let src_cpu = Tensor::from_slice_with().source([3.0f32, 4.0, 5.0, 6.0]).device(DeviceSpec::cpu()).call();
        let on_npu = src_cpu.to(spec);
        let copy_plan = on_npu.prepare_with(&config).expect("v.to(graph_only) must prepare as a pure BufferCopy");
        assert!(copy_plan.prepared_kernels().is_empty(), "must not emit a kernel for direct Copy");
        copy_plan.execute().unwrap();
        assert_eq!(on_npu.as_vec::<f32>().unwrap(), vec![3.0, 4.0, 5.0, 6.0]);

        // 2. Unclaimed op (`mul`) on graph-only device automatically runs on companion CPU and copies back.
        let doubled = (&on_npu * 2.0f32).unwrap();
        let mul_plan =
            doubled.prepare_with(&config).expect("unclaimed op on graph-only device must route to companion");
        mul_plan.execute().unwrap();
        assert_eq!(doubled.as_vec::<f32>().unwrap(), vec![6.0, 8.0, 10.0, 12.0]);

        // 3. Size-1 `[1]` tensor on graph-only device expanded into a comparison with bufferless `arange`
        //    (regression test for `buffer_folding` erasing Stage around size-1 `Op::Copy`).
        let len_npu = Tensor::from_slice_with().source([3i32]).device(DeviceSpec::cpu()).call().to(spec);
        len_npu.prepare_with(&config).unwrap().execute().unwrap();
        let arange = Tensor::arange(0, Some(6), Some(1)).unwrap();
        let expanded_len = len_npu.try_reshape([1]).unwrap().try_expand([6]).unwrap();
        let mask = arange.try_lt(&expanded_len).unwrap().cast(DType::Float32);
        let mask_plan = mask.prepare_with(&config).expect("size-1 cross-device Copy must not fuse into CPU kernel");
        mask_plan.execute().unwrap();
        assert_eq!(mask.as_vec::<f32>().unwrap(), vec![1.0, 1.0, 1.0, 0.0, 0.0, 0.0]);
    });
}

#[test]
fn graph_only_default_device_realize_batch_bufferless_preserves_output_count() {
    let spec = ensure_graph_only_test_class();
    let alloc = svod_device::registry::registry().get(&spec).unwrap();
    let device = Arc::new(Device::without_kernel(spec, Arc::clone(&alloc)));
    let declining: Arc<dyn GraphPlanner> =
        Arc::new(AddClaimPlanner { id: "gonpu-batch".into(), decline: true, calls: Arc::new(AtomicUsize::new(0)) });
    let mut config = PrepareConfig::for_cpu_backend(svod_cpu::CpuBackend::Clang)
        .with_resolver(Arc::new(GraphOnlyResolver { spec, device, planner: declining }));
    config.disable_schedule_cache = true;

    svod_dtype::default_device::with_default_device(spec, || {
        let a = Tensor::arange(0, Some(4), Some(1)).unwrap().cast(DType::Float32);
        let b = (&a + 10.0f32).unwrap();
        let plan = Tensor::prepare_batch_with([&a, &b], &config)
            .expect("bufferless batch realize under graph-only default device must not duplicate output tags");
        plan.execute().unwrap();
        assert_eq!(a.as_vec::<f32>().unwrap(), vec![0.0, 1.0, 2.0, 3.0]);
        assert_eq!(b.as_vec::<f32>().unwrap(), vec![10.0, 11.0, 12.0, 13.0]);
    });
}

#[test]
fn opaque_graph_subgraph_is_tag_free_and_schedule_cache_keys_on_companion_device() {
    let spec = ensure_graph_only_test_class();
    let alloc = svod_device::registry::registry().get(&spec).unwrap();
    let planner: Arc<dyn GraphPlanner> =
        Arc::new(AddClaimPlanner { id: "tag-free-check".into(), decline: false, calls: Arc::new(AtomicUsize::new(0)) });

    // 1. Verify OpaqueGraph::subgraph contains zero sequential `add_tags` tags.
    let a = UOp::new_buffer(spec, 4, DType::Float32);
    let b = UOp::new_buffer(spec, 4, DType::Float32);
    let sink = UOp::sink(vec![a.try_add(&b).unwrap().contiguous()]);
    let res = svod_schedule::rangeify_with_planners(sink, &[(spec, planner)], DeviceSpec::cpu()).unwrap();
    let mut saw_opaque = false;
    for node in res.sink.toposort() {
        if let Op::OpaqueGraph(ops::OpaqueGraph { subgraph, .. }) = node.op() {
            saw_opaque = true;
            for sub_node in subgraph.toposort() {
                assert!(
                    sub_node.tag().is_none(),
                    "OpaqueGraph subgraph must stay tag-free to avoid cache forking, found {:?} on {:?}",
                    sub_node.tag(),
                    sub_node.op().as_ref()
                );
            }
        }
    }
    assert!(saw_opaque, "expected claimed OpaqueGraph in rangeify output");

    // 2. Verify SCHEDULE_CACHE key changes when companion device changes for a graph-only device.
    let x = mock_npu_tensor(&alloc, &[1.0, 2.0, 3.0, 4.0]);
    let y = (&x * 2.0f32).unwrap();
    let cfg = PrepareConfig::for_cpu_backend(svod_cpu::CpuBackend::Clang);
    let key_cpu_companion = svod_dtype::default_device::with_default_device(DeviceSpec::cpu(), || {
        crate::schedule_cache::cache_key_for(&y, &cfg).unwrap()
    });
    let key_metal_companion = svod_dtype::default_device::with_default_device(DeviceSpec::metal(0), || {
        crate::schedule_cache::cache_key_for(&y, &cfg).unwrap()
    });
    assert_eq!(key_cpu_companion.0, key_metal_companion.0);
    assert_ne!(
        key_cpu_companion.1, key_metal_companion.1,
        "graph-only SCHEDULE_CACHE key must distinguish companion device"
    );
}

#[test]
fn graph_stream_executor_batches_contiguous_ops_tracks_liveness_and_isolates_replicas() {
    use svod_device::{GraphBatchItem, GraphStreamExecutor};

    #[derive(Debug)]
    struct RecordingStreamExecutor {
        batch_sizes: Arc<std::sync::Mutex<Vec<usize>>>,
        liveness_flags: Arc<std::sync::Mutex<Vec<Vec<bool>>>>,
    }

    impl GraphStreamExecutor for RecordingStreamExecutor {
        fn execute_batch(&mut self, items: &mut [GraphBatchItem<'_>]) -> svod_device::Result<()> {
            self.batch_sizes.lock().unwrap().push(items.len());
            self.liveness_flags.lock().unwrap().push(items.iter().map(|it| it.output_observed_outside_batch).collect());
            for item in items {
                item.graph.execute(item.buffers, item.vals, item.state)?;
            }
            Ok(())
        }
    }

    struct StreamMockCompiler {
        inner: MockGraphCompiler,
        executors_created: Arc<AtomicUsize>,
        batch_sizes: Arc<std::sync::Mutex<Vec<usize>>>,
        liveness_flags: Arc<std::sync::Mutex<Vec<Vec<bool>>>>,
    }

    impl GraphCompiler for StreamMockCompiler {
        fn begin_session(&self) -> svod_device::Result<Box<dyn GraphCompileSession>> {
            self.inner.begin_session()
        }

        fn new_stream_executor(&self) -> svod_device::Result<Option<Box<dyn GraphStreamExecutor>>> {
            self.executors_created.fetch_add(1, Ordering::SeqCst);
            Ok(Some(Box::new(RecordingStreamExecutor {
                batch_sizes: Arc::clone(&self.batch_sizes),
                liveness_flags: Arc::clone(&self.liveness_flags),
            })))
        }
    }

    struct ChainedAddPlanner;
    impl GraphPlanner for ChainedAddPlanner {
        fn planner_id(&self) -> &str {
            "chained-add-stream"
        }

        fn plan(&self, sink: Arc<UOp>, ctx: &GraphPlanContext) -> svod_device::Result<Arc<UOp>> {
            use svod_dtype::AddrSpace;
            let Op::Sink(ops::Sink { sources, .. }) = sink.op() else {
                return Ok(sink);
            };
            // Match `Contiguous(Add(Add(x, w1), w2))` and emit two chained OpaqueGraphs.
            let root = match sources[0].op() {
                Op::Contiguous(ops::Contiguous { src, .. }) => src,
                _ => &sources[0],
            };
            let Op::Binary(svod_ir::BinaryOp::Add, inner_add, w2) = root.op() else {
                return Ok(sink);
            };
            let Op::Binary(svod_ir::BinaryOp::Add, x, w1) = inner_add.op() else {
                return Ok(sink);
            };
            let shape = vec![4usize];
            let mid_buf = ctx.new_output_buffer(ctx.device, &shape, DType::Float32);
            let p1 = UOp::placeholder_like(x, 1, AddrSpace::Global).unwrap();
            let p2 = UOp::placeholder_like(w1, 2, AddrSpace::Global).unwrap();
            let sub1 = p1.try_add(&p2).unwrap();
            let call1 = UOp::call(
                &UOp::opaque_graph(
                    sub1,
                    svod_ir::OpaqueGraphInfo {
                        target: ctx.device,
                        planner_id: self.planner_id().into(),
                        input_slots: vec![1],
                        weight_slots: vec![2],
                        output_slots: vec![0],
                        metadata: Vec::new(),
                    },
                ),
                smallvec![mid_buf.clone(), Arc::clone(x), Arc::clone(w1)],
                svod_ir::CallInfo::default(),
            );
            let after1 = mid_buf.after(smallvec![call1]);

            let out_buf = ctx.new_output_buffer(ctx.device, &shape, DType::Float32);
            let p1b = UOp::placeholder_like(&after1, 1, AddrSpace::Global).unwrap();
            let p2b = UOp::placeholder_like(w2, 2, AddrSpace::Global).unwrap();
            let sub2 = p1b.try_add(&p2b).unwrap();
            let call2 = UOp::call(
                &UOp::opaque_graph(
                    sub2,
                    svod_ir::OpaqueGraphInfo {
                        target: ctx.device,
                        planner_id: self.planner_id().into(),
                        input_slots: vec![1],
                        weight_slots: vec![2],
                        output_slots: vec![0],
                        metadata: Vec::new(),
                    },
                ),
                smallvec![out_buf.clone(), after1, Arc::clone(w2)],
                svod_ir::CallInfo::default(),
            );
            let after2 = out_buf.after(smallvec![call2]);
            Ok(UOp::sink(vec![after2.contiguous()]))
        }
    }

    let spec = ensure_graph_only_test_class();
    let alloc = svod_device::registry::registry().get(&spec).unwrap();
    let executors_created = Arc::new(AtomicUsize::new(0));
    let batch_sizes = Arc::new(std::sync::Mutex::new(Vec::new()));
    let liveness_flags = Arc::new(std::sync::Mutex::new(Vec::new()));
    let executions = Arc::new(AtomicUsize::new(0));

    let compiler: Arc<dyn GraphCompiler> = Arc::new(StreamMockCompiler {
        inner: MockGraphCompiler {
            compiles: Arc::new(AtomicUsize::new(0)),
            finishes: Arc::new(AtomicUsize::new(0)),
            executions: Arc::clone(&executions),
        },
        executors_created: Arc::clone(&executors_created),
        batch_sizes: Arc::clone(&batch_sizes),
        liveness_flags: Arc::clone(&liveness_flags),
    });
    let device = Arc::new(Device::without_kernel(spec, Arc::clone(&alloc)).with_graph_compiler(compiler));
    let planner: Arc<dyn GraphPlanner> = Arc::new(ChainedAddPlanner);
    let mut config = PrepareConfig::for_cpu_backend(svod_cpu::CpuBackend::Clang)
        .with_resolver(Arc::new(GraphOnlyResolver { spec, device, planner }));
    config.disable_schedule_cache = true;

    let x = mock_npu_tensor(&alloc, &[1.0, 2.0, 3.0, 4.0]);
    let w1 = mock_npu_tensor(&alloc, &[10.0, 20.0, 30.0, 40.0]);
    let w2 = mock_npu_tensor(&alloc, &[100.0, 200.0, 300.0, 400.0]);
    let y = (&(&x + &w1).unwrap() + &w2).unwrap();

    let plan = y.prepare_with(&config).expect("prepare chained OpaqueGraphs");
    assert_eq!(plan.prepared_graphs().len(), 2);
    assert_eq!(executors_created.load(Ordering::SeqCst), 0, "stream executor is minted lazily on first execute");

    plan.execute().unwrap();
    assert_eq!(executors_created.load(Ordering::SeqCst), 1);
    assert_eq!(*batch_sizes.lock().unwrap(), vec![2]);
    assert_eq!(*liveness_flags.lock().unwrap(), vec![vec![false, true]]);
    assert_eq!(y.as_vec::<f32>().unwrap(), vec![111.0, 222.0, 333.0, 444.0]);

    // Replicating the plan must mint an independent stream executor for the replica.
    let replica = plan.replicate().expect("replicate batched graph plan");
    replica.execute().unwrap();
    assert_eq!(executors_created.load(Ordering::SeqCst), 2, "replica must mint its own GraphStreamExecutor");
    assert_eq!(*batch_sizes.lock().unwrap(), vec![2, 2]);
    let mut rep_bytes = vec![0u8; 16];
    replica.output_buffer().unwrap().copyout(&mut rep_bytes).unwrap();
    let rep_vals: Vec<f32> = rep_bytes.as_chunks::<4>().0.iter().map(|&c| f32::from_le_bytes(c)).collect();
    assert_eq!(rep_vals, vec![111.0, 222.0, 333.0, 444.0]);
}

#[test]
fn opaque_graph_nd_output_feeds_unclaimed_cpu_avg_pool() {
    svod_dtype::default_device::with_default_device(DeviceSpec::cpu(), || {
        let spec = ensure_graph_only_test_class();
        let alloc = svod_device::registry::registry().get(&spec).unwrap();
        let executions = Arc::new(AtomicUsize::new(0));
        let compiler: Arc<dyn GraphCompiler> = Arc::new(MockGraphCompiler {
            compiles: Arc::new(AtomicUsize::new(0)),
            finishes: Arc::new(AtomicUsize::new(0)),
            executions: Arc::clone(&executions),
        });
        let device = Arc::new(Device::without_kernel(spec, Arc::clone(&alloc)).with_graph_compiler(compiler));

        // Planner claims any 4D `Add(lhs, rhs)` into an OpaqueGraph whose 1D output
        // buffer is wrapped with `ctx.wrap_output(..., &[1, 4, 4, 4])`, then leaves
        // the downstream `avg_pool2d` unclaimed so it routes to companion CPU.
        let planner = fn_planner("nd-add-before-pool", |sink, ctx| {
            let mut memo: std::collections::HashMap<svod_ir::UOpKey, Arc<UOp>> = Default::default();
            let mut claimed = false;
            for node in sink.toposort_call_aware(false) {
                let key = svod_ir::UOpKey(Arc::clone(&node));
                if let Op::Binary(BinaryOp::Add, lhs, rhs) = node.op()
                    && let Ok(Some(shape)) = node.shape()
                    && let Some(static_shape) = svod_ir::shape::to_static(shape)
                    && static_shape.as_slice() == [1, 4, 4, 4]
                {
                    let out_buf = ctx.new_output_buffer(ctx.device, &static_shape, node.dtype());
                    let p_in = UOp::placeholder_like(lhs, 1, svod_dtype::AddrSpace::Global).unwrap();
                    let p_w = UOp::placeholder_like(rhs, 2, svod_dtype::AddrSpace::Global).unwrap();
                    let body = UOp::opaque_graph(
                        p_in.try_add(&p_w).unwrap(),
                        OpaqueGraphInfo {
                            target: ctx.device,
                            planner_id: "nd-add-before-pool".into(),
                            input_slots: vec![1],
                            weight_slots: vec![2],
                            output_slots: vec![0],
                            metadata: vec![],
                        },
                    );
                    let call =
                        body.call(smallvec![out_buf.clone(), lhs.contiguous(), rhs.contiguous()], CallInfo::default());
                    memo.insert(key, ctx.wrap_output(out_buf, call, &static_shape));
                    claimed = true;
                    continue;
                }
                let srcs = node.op().sources();
                if !srcs.is_empty() {
                    let mapped: Vec<Arc<UOp>> = srcs
                        .iter()
                        .map(|s| memo.get(&svod_ir::UOpKey(Arc::clone(s))).cloned().unwrap_or_else(|| Arc::clone(s)))
                        .collect();
                    if mapped.iter().zip(srcs.iter()).any(|(n, o)| !Arc::ptr_eq(n, o)) {
                        memo.insert(key, node.with_sources(mapped));
                    }
                }
            }
            Ok(if claimed { memo.get(&svod_ir::UOpKey(Arc::clone(&sink))).cloned().unwrap_or(sink) } else { sink })
        });

        let mut config = PrepareConfig::for_cpu_backend(svod_cpu::CpuBackend::Clang)
            .with_resolver(Arc::new(GraphOnlyResolver { spec, device, planner }));
        config.disable_schedule_cache = true;

        let x_vals: Vec<f32> = (0..64).map(|i| i as f32).collect();
        let w_vals: Vec<f32> = vec![10.0; 64];
        let x = mock_npu_tensor(&alloc, &x_vals).try_reshape([1, 4, 4, 4]).unwrap();
        let w = mock_npu_tensor(&alloc, &w_vals).try_reshape([1, 4, 4, 4]).unwrap();
        let added = (&x + &w).unwrap();
        let pooled = added.avg_pool2d().kernel_size(&[2, 2]).call().unwrap();

        let plan =
            pooled.prepare_with(&config).expect("ND OpaqueGraph output feeding unclaimed CPU avg_pool2d must prepare");
        assert_eq!(plan.prepared_graphs().len(), 1);
        plan.execute().unwrap();
        assert_eq!(executions.load(Ordering::SeqCst), 1);

        let got = pooled.as_vec::<f32>().unwrap();
        let mut expected = Vec::with_capacity(16);
        for c in 0..4 {
            for oh in 0..2 {
                for ow in 0..2 {
                    let mut sum = 0.0f32;
                    for kh in 0..2 {
                        for kw in 0..2 {
                            let idx = c * 16 + (oh * 2 + kh) * 4 + (ow * 2 + kw);
                            sum += x_vals[idx] + 10.0;
                        }
                    }
                    expected.push(sum / 4.0);
                }
            }
        }
        assert_eq!(got, expected);
    });
}

#[test]
fn semantic_named_functions_carry_attrs_reach_planner_and_realize_cleanly() {
    use crate::nn::{Layer, Linear, RmsNorm};

    fn expect_named_function(t: &Tensor, expected_name: &str) -> svod_ir::CallInfo {
        let uop = t.uop();
        let Op::GetTuple(ops::GetTuple { src, index: 0 }) = uop.op() else {
            panic!("expected GetTuple(0) for {expected_name}, got {:?}", uop.op());
        };
        let Op::Function(ops::Function { info, .. }) = src.op() else {
            panic!("expected Function under GetTuple for {expected_name}, got {:?}", src.op());
        };
        assert_eq!(info.name.as_deref(), Some(expected_name));
        (**info).clone()
    }

    let x = Tensor::from_slice([0.5f32, -0.5, 1.0, -1.0]).try_reshape([1, 4]).unwrap();

    // Activations + nested tanh/gelu/silu
    expect_named_function(&x.sigmoid().unwrap(), "svod.sigmoid");
    expect_named_function(&x.tanh().unwrap(), "svod.tanh");
    expect_named_function(&x.silu().unwrap(), "svod.silu");
    let gelu_info = expect_named_function(&x.gelu().unwrap(), "svod.gelu");
    assert_eq!(gelu_info.attr_bool("approximate"), Some(true));
    let gelu_exact_info = expect_named_function(&x.gelu_exact().unwrap(), "svod.gelu");
    assert_eq!(gelu_exact_info.attr_bool("approximate"), Some(false));
    let sm_info = expect_named_function(&x.softmax(-1).unwrap(), "svod.softmax");
    assert_eq!(sm_info.attr_int("axis"), Some(1));

    // Norms
    let w_norm = Tensor::from_slice([1.0f32; 4]);
    let b_norm = Tensor::from_slice([0.1f32; 4]);
    let ln_info = expect_named_function(
        &x.layernorm_with().axis(-1).eps(1e-5).weight(&w_norm).bias(&b_norm).call().unwrap(),
        "svod.layernorm",
    );
    assert_eq!(ln_info.attr_int("axis"), Some(1));
    assert_eq!(ln_info.attr_f64("eps"), Some(1e-5));
    assert_eq!(ln_info.attr_bool("has_weight"), Some(true));
    assert_eq!(ln_info.attr_bool("has_bias"), Some(true));

    let rms = RmsNorm::new(w_norm.clone(), 1e-6);
    let rms_info = expect_named_function(&rms.forward(&x).unwrap(), "svod.rmsnorm");
    assert_eq!(rms_info.attr_int("axis"), Some(1));
    assert_eq!(rms_info.attr_f64("eps"), Some(1e-6));
    assert_eq!(rms_info.attr_bool("has_weight"), Some(true));

    // Conv1d & Conv2d
    let x1d = Tensor::from_slice([1.0f32, 2.0, 3.0, 4.0]).try_reshape([1, 1, 4]).unwrap();
    let w1d = Tensor::from_slice([1.0f32, 1.0]).try_reshape([1, 1, 2]).unwrap();
    let c1d_info = expect_named_function(&x1d.conv1d().weight(&w1d).padding((1, 0)).call().unwrap(), "svod.conv");
    assert_eq!(c1d_info.attr_ints("strides"), Some(&[1][..]));
    assert_eq!(c1d_info.attr_ints("dilations"), Some(&[1][..]));
    assert_eq!(c1d_info.attr_ints("padding"), Some(&[1, 0][..]));
    assert_eq!(c1d_info.attr_int("groups"), Some(1));
    assert_eq!(c1d_info.attr_bool("has_bias"), Some(false));

    let x2d = Tensor::from_slice([1.0f32; 9]).try_reshape([1, 1, 3, 3]).unwrap();
    let w2d = Tensor::from_slice([1.0f32; 9]).try_reshape([1, 1, 3, 3]).unwrap();
    let b2d = Tensor::from_slice([2.0f32]);
    let c2d_info = expect_named_function(
        &x2d.conv2d().weight(&w2d).bias(&b2d).padding(&[(1, 1), (0, 2)]).call().unwrap(),
        "svod.conv",
    );
    assert_eq!(c2d_info.attr_ints("padding"), Some(&[1, 1, 0, 2][..]));
    assert_eq!(c2d_info.attr_bool("has_bias"), Some(true));

    // Linear
    let w_lin = Tensor::from_slice([1.0f32; 8]).try_reshape([2, 4]).unwrap();
    let b_lin = Tensor::from_slice([0.5f32, -0.5]);
    let lin = Linear::new(w_lin, Some(b_lin));
    let lin_info = expect_named_function(&lin.forward(&x).unwrap(), "svod.linear");
    assert_eq!(lin_info.attr_bool("has_bias"), Some(true));

    // Scaled dot-product attention
    let q = Tensor::from_slice([0.1f32; 8]).try_reshape([1, 1, 2, 4]).unwrap();
    let k = Tensor::from_slice([0.2f32; 8]).try_reshape([1, 1, 2, 4]).unwrap();
    let v = Tensor::from_slice([0.3f32; 8]).try_reshape([1, 1, 2, 4]).unwrap();
    let sdpa = q.scaled_dot_product_attention().key(&k).value(&v).is_causal(true).scale(0.5).call().unwrap();
    let sdpa_info = expect_named_function(&sdpa, "svod.sdpa");
    assert_eq!(sdpa_info.attr_bool("is_causal"), Some(true));
    assert_eq!(sdpa_info.attr_bool("has_attn_mask"), Some(false));
    assert_eq!(sdpa_info.attr_f64("scale"), Some(0.5));

    // End-to-end realization on CPU (nested Functions resolve cleanly).
    let y = x.gelu().unwrap();
    let vals = y.to_vec::<f32>().unwrap();
    assert_eq!(vals.len(), 4);
    assert!((vals[0] - 0.3457).abs() < 1e-3);
}

#[test]
fn mark_immutable_propagates_to_graph_plan_context_and_splits_schedule_cache() {
    struct RecordingImmutablePlanner {
        seen_immutables: Arc<std::sync::Mutex<Vec<(usize, bool)>>>,
    }

    impl GraphPlanner for RecordingImmutablePlanner {
        fn planner_id(&self) -> &str {
            "record_immutable_v1"
        }

        fn plan(&self, sink: Arc<UOp>, ctx: &GraphPlanContext) -> svod_device::Result<Arc<UOp>> {
            let mut recorded = Vec::new();
            for node in sink.toposort() {
                if let Op::Param(ops::Param { arg, .. }) = node.op()
                    && node
                        .tag()
                        .as_ref()
                        .is_some_and(|tags| tags.contains(&svod_ir::uop::canonical::TAG_SCHEDULE_CACHE_PARAM))
                {
                    recorded.push((arg.slot, ctx.is_immutable_buffer(node.id)));
                }
            }
            recorded.sort_unstable();
            *self.seen_immutables.lock().unwrap() = recorded;
            Ok(sink)
        }
    }

    let x = Tensor::from_slice([1.0f32, 2.0, 3.0, 4.0]);
    let w = Tensor::from_slice([10.0f32, 20.0, 30.0, 40.0]);
    let y_mut = (&x + &w).unwrap();
    let cfg = PrepareConfig::for_cpu_backend(svod_cpu::CpuBackend::Clang);
    let key_before = crate::schedule_cache::cache_key_for(&y_mut, &cfg).unwrap();

    w.mark_immutable().expect("realized tensor can be marked immutable");
    assert!(w.buffer().unwrap().is_immutable());

    let y_imm = (&x + &w).unwrap();
    let key_after = crate::schedule_cache::cache_key_for(&y_imm, &cfg).unwrap();
    assert_ne!(key_before, key_after, "marking a weight immutable must split the schedule cache key");

    // Verify GraphPlanContext reports `w` as immutable and `x` as mutable.
    let seen = Arc::new(std::sync::Mutex::new(Vec::new()));
    let planner: Arc<dyn GraphPlanner> = Arc::new(RecordingImmutablePlanner { seen_immutables: Arc::clone(&seen) });
    let mut plan_cfg = PrepareConfig::for_cpu_backend(svod_cpu::CpuBackend::Clang);
    plan_cfg.disable_schedule_cache = true;
    // Inject planner via a custom resolver wrapping CPU device.
    struct CpuPlannerResolver {
        planner: Arc<dyn GraphPlanner>,
    }
    impl crate::DeviceResolver for CpuPlannerResolver {
        fn resolve(&self, spec: &DeviceSpec, registry: &DeviceRegistry) -> crate::Result<Arc<Device>> {
            PrepareConfig::for_cpu_backend(svod_cpu::CpuBackend::Clang).resolve_device(spec, registry)
        }
        fn graph_planner(&self, spec: &DeviceSpec) -> Option<Arc<dyn GraphPlanner>> {
            spec.is_cpu().then(|| Arc::clone(&self.planner))
        }
    }
    let plan_cfg = plan_cfg.with_resolver(Arc::new(CpuPlannerResolver { planner }));
    y_imm.realize_with(&plan_cfg).unwrap();
    assert_eq!(y_imm.as_vec::<f32>().unwrap(), vec![11.0, 22.0, 33.0, 44.0]);

    let recorded = seen.lock().unwrap();
    assert_eq!(recorded.len(), 2, "expected 2 normalized buffer params");
    assert_eq!(recorded.iter().filter(|&&(_, imm)| imm).count(), 1, "exactly w must be marked immutable");
    assert_eq!(recorded.iter().filter(|&&(_, imm)| !imm).count(), 1, "x must remain mutable");
}

#[test]
fn semantic_wrap_falls_back_on_detached_sharded_param_axis() {
    let mut arg = svod_ir::ParamArg::buffer(0, DType::Float32, svod_dtype::AddrSpace::Global, Some(DeviceSpec::cpu()));
    arg.axis = Some(0);
    let shape = svod_ir::shape::shape_to_uop(&smallvec![svod_ir::SInt::from(4)]);
    let sharded = UOp::new(Op::Param(ops::Param { shape, arg: arg.into() }), DType::Float32);
    let detached = Tensor::from_lazy(sharded.detach());
    let sig = detached.sigmoid().unwrap();
    assert!(
        !matches!(sig.uop().op(), Op::GetTuple(ops::GetTuple { src, .. }) if matches!(src.op(), Op::Function(..))),
        "Detach(Param(axis=Some(0))).sigmoid() must fall back instead of wrapping in Op::Function"
    );
}

#[test]
fn graph_only_device_relocates_sliced_store_buffers_for_rnn_scan() {
    let spec = ensure_graph_only_test_class();
    let alloc = svod_device::registry::registry().get(&spec).unwrap();
    let compiler: Arc<dyn GraphCompiler> = Arc::new(MockGraphCompiler {
        compiles: Arc::new(AtomicUsize::new(0)),
        finishes: Arc::new(AtomicUsize::new(0)),
        executions: Arc::new(AtomicUsize::new(0)),
    });
    let device = Arc::new(Device::without_kernel(spec, Arc::clone(&alloc)).with_graph_compiler(compiler));
    let planner = fn_planner("decline-all", |sink, _ctx| Ok(sink));
    let mut config = PrepareConfig::for_cpu_backend(svod_cpu::CpuBackend::Clang)
        .with_resolver(Arc::new(GraphOnlyResolver { spec, device, planner }));
    config.disable_schedule_cache = true;

    svod_dtype::default_device::with_default_device(spec, || {
        let x = mock_npu_tensor(&alloc, &[1.0f32, 2.0, 3.0, 4.0]).try_reshape([2, 1, 2]).unwrap();
        let w = mock_npu_tensor(&alloc, &[0.5f32; 4]).try_reshape([1, 2, 2]).unwrap();
        let r = mock_npu_tensor(&alloc, &[0.25f32; 4]).try_reshape([1, 2, 2]).unwrap();
        let out = x.rnn().w(&w).r(&r).hidden_size(2).call().unwrap();
        out.y
            .realize_with(&config)
            .expect("RNN scan on graph-only device must relocate sliced history stores to companion CPU");
        let vals = out.y.as_vec::<f32>().unwrap();
        assert_eq!(vals.len(), 4);
        assert!(vals.iter().all(|v| v.is_finite()));
    });
}

#[test]
fn graph_only_device_partial_in_place_assign_preserves_untouched_elements_and_storage_id() {
    let spec = ensure_graph_only_test_class();
    let alloc = svod_device::registry::registry().get(&spec).unwrap();
    let compiler: Arc<dyn GraphCompiler> = Arc::new(MockGraphCompiler {
        compiles: Arc::new(AtomicUsize::new(0)),
        finishes: Arc::new(AtomicUsize::new(0)),
        executions: Arc::new(AtomicUsize::new(0)),
    });
    let device = Arc::new(Device::without_kernel(spec, Arc::clone(&alloc)).with_graph_compiler(compiler));
    let planner = fn_planner("decline-all-partial-assign", |sink, _ctx| Ok(sink));
    let mut config = PrepareConfig::for_cpu_backend(svod_cpu::CpuBackend::Clang)
        .with_resolver(Arc::new(GraphOnlyResolver { spec, device, planner }));
    config.disable_schedule_cache = true;

    svod_dtype::default_device::with_default_device(spec, || {
        let x = mock_npu_tensor(&alloc, &[10.0f32, 20.0, 30.0, 40.0]);
        let orig_storage_id = x.buffer().expect("x buffer").storage_id();
        let val = mock_npu_tensor(&alloc, &[99.0f32, 88.0]);

        x.narrow(0, 0usize, 2usize).unwrap().try_assign(&val).unwrap();
        x.realize_with(&config).expect("partial in-place assign on graph-only device must succeed");

        assert_eq!(
            x.buffer().expect("x buffer after assign").storage_id(),
            orig_storage_id,
            "partial in-place assign must preserve original storage_id"
        );
        assert_eq!(
            x.as_vec::<f32>().unwrap(),
            vec![99.0, 88.0, 30.0, 40.0],
            "partial in-place assign must update sliced elements and preserve untouched elements"
        );
    });
}

#[test]
fn graph_only_device_same_device_whole_buffer_assign_lowers_via_copy() {
    let spec = ensure_graph_only_test_class();
    let alloc = svod_device::registry::registry().get(&spec).unwrap();
    let compiler: Arc<dyn GraphCompiler> = Arc::new(MockGraphCompiler {
        compiles: Arc::new(AtomicUsize::new(0)),
        finishes: Arc::new(AtomicUsize::new(0)),
        executions: Arc::new(AtomicUsize::new(0)),
    });
    let device = Arc::new(Device::without_kernel(spec, Arc::clone(&alloc)).with_graph_compiler(compiler));
    let planner = fn_planner("decline-all-whole-assign", |sink, _ctx| Ok(sink));
    let mut config = PrepareConfig::for_cpu_backend(svod_cpu::CpuBackend::Clang)
        .with_resolver(Arc::new(GraphOnlyResolver { spec, device, planner }));
    config.disable_schedule_cache = true;

    svod_dtype::default_device::with_default_device(spec, || {
        let x = mock_npu_tensor(&alloc, &[1.0f32, 2.0, 3.0, 4.0]);
        let y = mock_npu_tensor(&alloc, &[5.0f32, 6.0, 7.0, 8.0]);
        let orig_storage_id = x.buffer().expect("x buffer").storage_id();

        x.try_assign(&y).unwrap();
        x.realize_with(&config).expect("same-device whole-buffer assign on graph-only device must succeed");

        assert_eq!(x.buffer().expect("x buffer after assign").storage_id(), orig_storage_id);
        assert_eq!(x.as_vec::<f32>().unwrap(), vec![5.0, 6.0, 7.0, 8.0]);
    });
}
