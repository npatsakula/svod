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
            PrepareConfig::for_cpu_backend(svod_runtime::CpuBackend::Clang).resolve_device(spec, registry)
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
    let cpu_device = PrepareConfig::for_cpu_backend(svod_runtime::CpuBackend::Clang)
        .resolve_device(&DeviceSpec::cpu(), svod_device::registry::registry())
        .unwrap();

    let mut config = PrepareConfig::for_cpu_backend(svod_runtime::CpuBackend::Clang)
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
        let mut config = PrepareConfig::for_cpu_backend(svod_runtime::CpuBackend::Clang)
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
    let mut config = PrepareConfig::for_cpu_backend(svod_runtime::CpuBackend::Clang)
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
    let cfg = PrepareConfig::for_cpu_backend(svod_runtime::CpuBackend::Clang);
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
    let mut config = PrepareConfig::for_cpu_backend(svod_runtime::CpuBackend::Clang)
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

        let mut config = PrepareConfig::for_cpu_backend(svod_runtime::CpuBackend::Clang)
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
