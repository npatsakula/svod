//! Live AMD GPU and `clang --target=amdgcn` integration tests.
//!
//! Built only when `--features hw-tests` is passed (`required-features = ["hw-tests"]`).
//! Every test registers the AMD backend via [`svod_amd::register`] and panics
//! loudly if AMD hardware or the AMDGPU clang target is unavailable — zero
//! silent skips.

use std::collections::HashSet;
use std::sync::Arc;
use std::time::{Duration, Instant};

use smallvec::smallvec;
use svod_codegen::Renderer as _;
use svod_device::allocator::{AllocSpec, Allocator, BufferSpec};
use svod_device::device::{AbiParamDescriptor, AbiParamKind, Graph, GraphKernel, Program};
use svod_device::sync::TimelineSignal;
use svod_dtype::{AddrSpace, AmdArch, DType, DeviceSpec, ScalarDType};
use svod_ir::{AxisId, AxisType, BinaryOp, ConstValue, RendererDevice, UOp, WmmaMetadata, WmmaUpcastAxes};
use svod_tensor::{PrepareConfig, Tensor};
use test_case::test_case;

use svod_amd::allocator::{AmdAllocation, AmdAllocator, AmdStorage};
use svod_amd::codegen::{amd_extra_matcher, amd_renderer, tr};
use svod_amd::compile::{compile_ir_to_amd_asm, compile_ir_to_amd_object, has_amdgpu_target, validate_amd_object};
use svod_amd::connector::SubmissionFinalizer;
use svod_amd::device::AmdDeviceCore;
use svod_amd::graph::AmdGraph;
use svod_amd::program::{AmdProgram, parse_kernel};
use svod_amd::queue::AmdCopyQueue;
use svod_amd::signal::SignalPool;

// ------------------------------------------------------------------ helpers

fn require_amdgpu_clang() {
    svod_cpu::register();
    svod_amd::register();
    assert!(has_amdgpu_target(), "hw-tests requires clang built with the AMDGPU target (--target=amdgcn-amd-amdhsa)");
}

fn require_amd_alloc() -> AmdAllocator {
    svod_cpu::register();
    svod_amd::register();
    assert!(svod_amd::has_devices(), "hw-tests requires a supported AMD GPU (/dev/kfd + KFD topology)");
    AmdAllocator::new(0).expect("open AMD:0 allocator")
}

fn ensure_hw_signal_pool(alloc: &AmdAllocator) {
    if alloc.dev.core().signal_pool().is_none() {
        alloc.dev.core().install_signal_pool(SignalPool::new(alloc, 64).expect("signal pool"));
    }
}

fn global_f32_buffer_abi() -> [AbiParamDescriptor; 1] {
    [AbiParamDescriptor { slot: 0, kind: AbiParamKind::Storage(AddrSpace::Global), dtype: DType::Float32, name: None }]
}

fn compile_amdgcn_elf(ir: &str, arch: AmdArch) -> Vec<u8> {
    require_amdgpu_clang();
    let bytes = compile_ir_to_amd_object(ir, arch).expect("clang amdgcn compile");
    assert_eq!(&bytes[..4], b"\x7fELF", "AMDGPU code objects are ELF");
    bytes
}

fn render_amd_linearized(root: &Arc<UOp>, arch: AmdArch, name: &str) -> svod_codegen::RenderedKernel {
    let code_renderer = amd_renderer(arch);
    let optimizer_renderer = svod_schedule::OptimizerRenderer::for_amd_arch(arch).with_rewrite_capabilities(
        svod_ir::RendererOps::all(),
        code_renderer.decompositor(),
        Some(amd_extra_matcher()),
    );
    let lowered = svod_schedule::apply_post_optimization_with_renderer(root.clone(), &optimizer_renderer)
        .expect("post optimization");
    let linear = UOp::linear(svod_schedule::linearize_with_cfg(lowered).into());
    code_renderer.render(&linear, Some(name)).expect("AMD render")
}

fn assert_amd_ir_compiles(ir: &str, arch: AmdArch) {
    let _ = compile_amdgcn_elf(ir, arch);
}

// --------------------------------------------------- clang amdgcn toolchain

const STORE_ZERO_IR: &str = r#"target triple = "amdgcn-amd-amdhsa"
declare i32 @llvm.amdgcn.workitem.id.x()
define amdgpu_kernel void @store_zero(ptr noalias %buf0) #0 {
  %tid = tail call i32 @llvm.amdgcn.workitem.id.x()
  %tid_ext = zext i32 %tid to i64
  %p = getelementptr inbounds float, ptr %buf0, i64 %tid_ext
  store float 0.0, ptr %p
  ret void
}
attributes #0 = { alwaysinline nounwind "amdgpu-flat-work-group-size"="1,64" }
"#;

const RAW_SET_IR: &str = r#"target triple = "amdgcn-amd-amdhsa"
define amdgpu_kernel void @k_set(ptr noalias %buf0) #0 {
  store float 5.0, ptr %buf0
  ret void
}
attributes #0 = { alwaysinline nounwind "amdgpu-flat-work-group-size"="1,64" }
"#;

const RAW_INC_IR: &str = r#"target triple = "amdgcn-amd-amdhsa"
define amdgpu_kernel void @k_inc(ptr noalias %buf0) #0 {
  %v = load float, ptr %buf0
  %r = fadd float %v, 1.0
  store float %r, ptr %buf0
  ret void
}
attributes #0 = { alwaysinline nounwind "amdgpu-flat-work-group-size"="1,64" }
"#;

const SLEEPY_IR: &str = r#"target triple = "amdgcn-amd-amdhsa"
declare void @llvm.amdgcn.s.sleep(i32)
define amdgpu_kernel void @sleepy(ptr noalias %buf0) #0 {
entry:
  %count_ptr = getelementptr inbounds i32, ptr %buf0, i64 1
  %count = load volatile i32, ptr %count_ptr
  br label %loop
loop:
  %i = phi i32 [ 0, %entry ], [ %next, %body ]
  %more = icmp ult i32 %i, %count
  br i1 %more, label %body, label %exit
body:
  call void @llvm.amdgcn.s.sleep(i32 127)
  %next = add i32 %i, 1
  br label %loop
exit:
  store float 0.0, ptr %buf0
  ret void
}
attributes #0 = { nounwind "amdgpu-flat-work-group-size"="1,1" }
"#;

#[test]
fn compile_smoke_gfx1100() {
    require_amdgpu_clang();
    let ir = r#"; ModuleID = 'amd_smoke'
source_filename = "amd_smoke"
target triple = "amdgcn-amd-amdhsa"

declare i32 @llvm.amdgcn.workitem.id.x()
declare float @llvm.exp2.f32(float)

define amdgpu_kernel void @amd_smoke(ptr noalias %buf0) #0 {
entry:
  %tid = tail call i32 @llvm.amdgcn.workitem.id.x()
  %tid_ext = zext i32 %tid to i64
  %p = getelementptr inbounds float, ptr %buf0, i64 %tid_ext
  %v = load float, ptr %p
  %e = call float @llvm.exp2.f32(float %v)
  store float %e, ptr %p
  ret void
}

attributes #0 = { alwaysinline nounwind "no-builtins" "amdgpu-flat-work-group-size"="1,256" "no-trapping-math"="true" }
"#;
    let obj = compile_ir_to_amd_object(ir, AmdArch::Gfx1100).expect("amdgcn compile");
    assert_eq!(&obj[..4], b"\x7fELF", "AMDGPU code objects are ELF");
    validate_amd_object(&obj, AmdArch::Gfx1100, "amd_smoke").expect("valid gfx1100 object");
    assert!(validate_amd_object(&obj, AmdArch::Gfx1101, "amd_smoke").is_err(), "wrong target arch must fail");
    assert!(validate_amd_object(&obj, AmdArch::Gfx1100, "other_kernel").is_err(), "wrong kernel must fail");
}

#[test_case(AmdArch::Gfx1151, "<16 x i16>", "v16i16"; "gfx1151")]
#[test_case(AmdArch::Gfx1201, "<8 x i16>", "v8i16"; "gfx1201")]
fn a_matrix_product_stays_outside_a_divergent_store(arch: AmdArch, operand: &str, suffix: &str) {
    require_amdgpu_clang();
    let wmma = format!("@llvm.amdgcn.wmma.f32.16x16x16.bf16.v8f32.{suffix}");
    let ir = format!(
        r#"target triple = "amdgcn-amd-amdhsa"

declare <8 x float> {wmma}({operand}, {operand}, <8 x float>)
declare i32 @llvm.amdgcn.workitem.id.x()

define amdgpu_kernel void @gated(ptr addrspace(1) %a, ptr addrspace(1) %b, ptr addrspace(1) %o) {{
entry:
  %tid = call i32 @llvm.amdgcn.workitem.id.x()
  %pa = getelementptr {operand}, ptr addrspace(1) %a, i32 %tid
  %pb = getelementptr {operand}, ptr addrspace(1) %b, i32 %tid
  %va = load {operand}, ptr addrspace(1) %pa
  %vb = load {operand}, ptr addrspace(1) %pb
  %d = call <8 x float> {wmma}({operand} %va, {operand} %vb, <8 x float> zeroinitializer)
  %inside = icmp ult i32 %tid, 16
  br i1 %inside, label %store, label %end
store:
  %po = getelementptr <8 x float>, ptr addrspace(1) %o, i32 %tid
  store <8 x float> %d, ptr addrspace(1) %po
  br label %end
end:
  ret void
}}
"#
    );
    let asm = String::from_utf8(compile_ir_to_amd_asm(&ir, arch).expect("amdgcn compile")).unwrap();
    let branch = asm.find("s_cbranch_execz").expect("the store's branch");
    assert!(asm[..branch].contains("v_wmma"), "the product sinks into the store's branch:\n{asm}");
}

#[test]
fn parse_kernel_descriptor_from_compiled_elf() {
    let bytes = compile_amdgcn_elf(STORE_ZERO_IR, AmdArch::Gfx1100);
    let parsed = parse_kernel(&bytes, "store_zero").expect("parse");
    let kernarg_size = parsed.kd.kernarg_size;
    assert!(kernarg_size >= 8, "kernarg_size {kernarg_size} must hold at least one pointer");
    assert!((parsed.kd_offset as usize) < parsed.image.len(), "the descriptor must lie inside the image");
}

#[test]
fn a_module_globals_pc_relative_address_is_relocated() {
    const GLOBAL_IR: &str = r#"target triple = "amdgcn-amd-amdhsa"
@table = internal unnamed_addr addrspace(1) constant [4 x i32] [i32 1515870810, i32 2, i32 3, i32 4], align 16
declare i32 @llvm.amdgcn.workitem.id.x()
define amdgpu_kernel void @read_table(ptr addrspace(1) noalias %buf0) #0 {
  %tid = tail call i32 @llvm.amdgcn.workitem.id.x()
  %i = and i32 %tid, 3
  %p = getelementptr inbounds [4 x i32], ptr addrspace(1) @table, i32 0, i32 %i
  %v = load i32, ptr addrspace(1) %p
  %q = getelementptr inbounds i32, ptr addrspace(1) %buf0, i32 %tid
  store i32 %v, ptr addrspace(1) %q
  ret void
}
attributes #0 = { nounwind "amdgpu-flat-work-group-size"="1,64" }
"#;
    let bytes = compile_amdgcn_elf(GLOBAL_IR, AmdArch::Gfx1201);
    let parsed = parse_kernel(&bytes, "read_table").expect("a PC-relative global address relocates");
    let table: Vec<u8> = [1515870810u32, 2, 3, 4].iter().flat_map(|v| v.to_le_bytes()).collect();
    assert!(parsed.image.windows(16).any(|w| w == table), "the global's bytes are in the image");
}

#[test_case(ScalarDType::BFloat16, false; "bf16")]
#[test_case(ScalarDType::Float16, false; "f16")]
#[test_case(ScalarDType::BFloat16, true; "bf16 gated")]
fn transposing_loads_compile_for_gfx1201(elem: ScalarDType, gated: bool) {
    let l = UOp::special(UOp::native_const(32i32), "lidx0".to_string());
    let global_at = |slot, index| {
        UOp::index().buffer(UOp::param(slot, 256, DType::Scalar(elem), None)).indices(vec![index]).call().unwrap()
    };
    let row = UOp::alu(BinaryOp::CMod, l.clone(), UOp::native_const(16i32));
    let half = UOp::alu(BinaryOp::CDiv, l.clone(), UOp::native_const(16i32));
    let at = UOp::alu(BinaryOp::Mul, row, UOp::native_const(16i32))
        .try_add(&UOp::alu(BinaryOp::Mul, half, UOp::native_const(8i32)))
        .unwrap();
    let at = global_at(0, at);
    let elems = if gated {
        tr::global_load_tr_b128_or_zeros(&at, &l.try_cmplt(&UOp::native_const(24i32)).unwrap(), elem)
    } else {
        tr::global_load_tr_b128(&at, elem)
    };
    let stores = elems
        .iter()
        .enumerate()
        .map(|(i, e)| {
            let out = UOp::alu(BinaryOp::Mul, l.clone(), UOp::native_const(8i32))
                .try_add(&UOp::native_const(i as i32))
                .unwrap();
            global_at(1, out).store(e.clone())
        })
        .collect();
    let rendered = render_amd_linearized(&UOp::sink(stores), AmdArch::Gfx1201, "amd_tr");
    assert_amd_ir_compiles(&rendered.code, AmdArch::Gfx1201);
}

#[test_case(AmdArch::Gfx1151, 16, DType::Float16, 16, DType::Float32, 8, 8; "rdna3 f16")]
#[test_case(AmdArch::Gfx1201, 16, DType::Float16, 8, DType::Float32, 8, 8; "rdna4 f16")]
#[test_case(AmdArch::Gfx942, 32, DType::FP8E4M3, 8, DType::Float32, 4, 4; "cdna3 fp8")]
#[test_case(AmdArch::Gfx950, 32, DType::BFloat16, 8, DType::Float32, 4, 4; "cdna4 bf16 k32")]
#[test_case(AmdArch::Gfx950, 128, DType::FP8E5M2, 32, DType::Float32, 4, 4; "cdna4 scaled fp8")]
fn amd_wmma_ir_compiles_with_clang(
    arch: AmdArch,
    k: usize,
    in_dt: DType,
    ab_lanes: usize,
    out_dt: DType,
    c_lanes: usize,
    c_count: usize,
) {
    let axes = |count| vec![(AxisId::Renumbered(2), count)];
    let meta = WmmaMetadata {
        name: "WMMA_test".to_string(),
        dims: (16, 16, k),
        dtype_in: in_dt.clone(),
        dtype_out: out_dt.clone(),
        device: RendererDevice::AmdRdna3,
        threads: 32,
        upcast_axes: Some(WmmaUpcastAxes { a: axes(16), b: axes(16), c: axes(c_count) }),
        reduce_axes: vec![],
    };
    let load = |slot, dt: DType| {
        let p = UOp::param(slot, 1, dt, None);
        let idx = UOp::index().buffer(p).indices(vec![UOp::const_(DType::Int32, ConstValue::Int(0))]).call().unwrap();
        UOp::load().index(idx).call()
    };
    let sink = UOp::sink(vec![UOp::wmma(
        load(0, in_dt.clone()).broadcast(ab_lanes),
        load(1, in_dt).broadcast(ab_lanes),
        load(2, out_dt).broadcast(c_lanes),
        meta,
    )]);
    let rendered = render_amd_linearized(&sink, arch, "amd_wmma");
    assert_amd_ir_compiles(&rendered.code, arch);
}

#[test]
fn amd_loop_hint_ir_compiles_with_clang() {
    let bound = UOp::const_(DType::Int32, ConstValue::Int(24));
    let outer = UOp::range_axis_dtype(bound.clone(), AxisId::Renumbered(0), AxisType::Loop, DType::Int32);
    let inner = UOp::range_axis_dtype(bound, AxisId::Renumbered(1), AxisType::Loop, DType::Int32);
    let out = UOp::index().buffer(UOp::param(0, 24, DType::Float32, None)).indices(vec![inner.clone()]).call().unwrap();
    let store = out.store(UOp::const_(DType::Float32, ConstValue::Float(1.0)));
    let sink = UOp::sink(vec![store.end(smallvec![inner]).end(smallvec![outer])]);
    let linear = UOp::linear(svod_schedule::linearize_with_cfg(sink).into());
    let ir = amd_renderer(AmdArch::Gfx1201).render(&linear, Some("amd_loops")).expect("AMD render").code;
    assert_amd_ir_compiles(&ir, AmdArch::Gfx1201);
}

// ------------------------------------------------ live KFD / allocator / queue

#[test]
fn alloc_free_roundtrip_hw() {
    let alloc = require_amd_alloc();
    let opts = BufferSpec { cpu_access: true, ..Default::default() };
    let buf = alloc.alloc(&AllocSpec::bytes(4096, opts), true).expect("alloc 4 KiB");
    assert_eq!(buf.size(), 4096);
    assert!(buf.host_mapped().is_some());
    alloc.free(buf, 4096, &opts);
}

#[test]
fn queue_leases_are_exclusive_and_reused() {
    let alloc = require_amd_alloc();
    ensure_hw_signal_pool(&alloc);
    let core = alloc.dev.core();
    let n = core.hw_queues();
    assert!(n >= 1, "hw_queues must be >= 1");
    let mut leases: Vec<_> = (0..n).map(|_| core.lease_queue(&alloc).expect("lease")).collect();
    let distinct: HashSet<_> = leases.iter().map(|lease| lease.queue_ptr()).collect();
    assert_eq!(distinct.len(), n, "simultaneous leases must own distinct queues");
    let released = leases.pop().unwrap().queue_ptr();
    let reused = core.lease_queue(&alloc).expect("reuse released lane");
    assert_eq!(reused.queue_ptr(), released, "a released lane is reused without creating another queue");
}

#[test]
fn signal_pool_slots_are_distinct_and_reset_before_reuse() {
    let alloc = require_amd_alloc();
    let pool = SignalPool::new(&alloc, 64).expect("create pool");
    let first = pool.acquire().expect("acquire");
    let second = pool.acquire().expect("acquire");
    assert_ne!(first.value_addr(), second.value_addr());
    assert_eq!(first.value(), 0);
    first.set(7);
    assert_eq!(first.value(), 7);

    let slot = first.slot();
    drop(first);
    let reused = pool.acquire().expect("reacquire");
    assert_eq!(reused.slot(), slot);
    assert_eq!(reused.value(), 0, "a reused slot must not carry the old value");
}

#[test]
fn signal_slot_releases_once_after_last_finalizer_clone_drops() {
    let alloc = require_amd_alloc();
    let pool = SignalPool::new(&alloc, 64).expect("create pool");
    let free = pool.free();
    let signal = Arc::new(pool.acquire().expect("acquire"));
    signal.reset(0);
    let finalizer = SubmissionFinalizer::timeline(signal, 1, None);
    let clone = Arc::clone(&finalizer);
    assert_eq!(pool.free(), free - 1);
    drop(finalizer);
    assert_eq!(pool.free(), free - 1, "a retained finalizer must keep its completion slot");
    drop(clone);
    assert_eq!(pool.free(), free, "the finalizer's last drop releases exactly once");
}

#[test]
fn sdma_device_local_roundtrip() {
    let alloc = require_amd_alloc();
    let core = alloc.dev.core();
    ensure_hw_signal_pool(&alloc);
    if core.copy_queue().is_none() {
        core.install_copy_queue(AmdCopyQueue::create(&alloc).expect("copy queue"));
        core.set_has_sdma_queue(true);
    }

    let spec = BufferSpec { cpu_access: false, ..Default::default() };
    let n = 5 * 1024 * 1024usize;
    let buf = alloc._alloc(&AllocSpec::bytes(n, spec), false).expect("device-local alloc");
    assert!(
        buf.as_any().downcast_ref::<AmdStorage>().is_some_and(|amd| amd.host_ptr().is_none()),
        "buffer must be device-only"
    );

    let src: Vec<u8> = (0..n).map(|i| (i.wrapping_mul(2654435761) >> 13) as u8).collect();
    alloc._copyin(buf.as_ref(), 0, &src).expect("copyin");
    let mut out = vec![0u8; n];
    alloc._copyout(&mut out, buf.as_ref(), 0).expect("copyout");
    assert_eq!(src, out, "SDMA host↔device roundtrip must preserve bytes");

    let buf2 = alloc._alloc(&AllocSpec::bytes(n, spec), false).expect("device-local alloc 2");
    alloc._transfer(buf2.as_ref(), 0, buf.as_ref(), 0, n).expect("transfer");
    let mut out2 = vec![0u8; n];
    alloc._copyout(&mut out2, buf2.as_ref(), 0).expect("copyout 2");
    assert_eq!(src, out2, "SDMA device→device transfer must preserve bytes");

    drop(buf);
    drop(buf2);
}

// --------------------------------------------------- live dispatch & graph HW

static PM4_GRAPH_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

struct Pm4GraphOverride<'a> {
    core: &'a AmdDeviceCore,
    prev: bool,
}

impl<'a> Pm4GraphOverride<'a> {
    fn enable(core: &'a AmdDeviceCore) -> Self {
        let prev = core.pm4_graph();
        core.set_pm4_graph(true);
        Self { core, prev }
    }
}

impl Drop for Pm4GraphOverride<'_> {
    fn drop(&mut self) {
        self.core.set_pm4_graph(self.prev);
    }
}

struct ProbeBuffer {
    _raw: AmdAllocation,
    gpu: u64,
    host: std::ptr::NonNull<u8>,
}

impl ProbeBuffer {
    fn new(alloc: &AmdAllocator) -> Self {
        let raw = alloc.alloc_uncached(64).expect("output buffer");
        let (gpu, host) = raw.require_host_ptr("output buffer").expect("output buffer must be host-visible");
        Self { gpu, host, _raw: raw }
    }

    fn set(&self, value: f32) {
        unsafe { std::ptr::write_volatile(self.host.as_ptr() as *mut f32, value) };
    }

    fn set_word(&self, index: usize, value: u32) {
        assert!(index < 16);
        unsafe { std::ptr::write_volatile((self.host.as_ptr() as *mut u32).add(index), value) };
    }

    fn get(&self) -> f32 {
        unsafe { std::ptr::read_volatile(self.host.as_ptr() as *const f32) }
    }
}

fn graph_kernel(program: &AmdProgram, buffers: Vec<u64>, deps: Vec<usize>) -> GraphKernel<'_> {
    GraphKernel { program, buffers, vals: Vec::new(), global_size: Some([1, 1, 1]), local_size: Some([1, 1, 1]), deps }
}

fn graph_capture_replay_probe(alloc: &AmdAllocator, arch: AmdArch, count: usize, profile: bool) {
    let bytes = compile_amdgcn_elf(STORE_ZERO_IR, arch);
    let program = AmdProgram::load(alloc.dev.clone(), alloc, &bytes, "store_zero", &global_f32_buffer_abi())
        .expect("load program");
    let output = ProbeBuffer::new(alloc);
    let kernels = (0..count)
        .map(|index| graph_kernel(&program, vec![output.gpu], Vec::from_iter(index.checked_sub(1))))
        .collect::<Vec<_>>();
    let graph = AmdGraph::capture(alloc, &kernels).expect("capture").expect("graphable chain");

    for trial in 0..2 {
        let sentinel = -7.5 * (trial as f32 + 1.0);
        output.set(sentinel);
        graph.replay(&[], &[]).expect("graph replay");
        alloc.dev.core().synchronize_all().expect("synchronize_all");
        assert_eq!(output.get(), 0.0, "graph replay #{trial}: the kernel store must land ({sentinel} -> ?)");
    }
    if profile {
        let timestamps = graph.replay_profiled(&[], &[]).expect("profiled graph replay").expect("profile support");
        assert_eq!(timestamps.len(), count);
        for timestamp in timestamps {
            let (start, end) = timestamp.timestamps_ns().expect("graph GPU timestamps");
            assert!(end > start, "graph end ts ({end}) must exceed start ts ({start})");
        }
    }

    drop(graph);
    let _ = output;
}

fn graph_two_kernel_raw_probe(alloc: &AmdAllocator, arch: AmdArch) {
    let set = compile_amdgcn_elf(RAW_SET_IR, arch);
    let inc = compile_amdgcn_elf(RAW_INC_IR, arch);
    let abi = global_f32_buffer_abi();
    let set = AmdProgram::load(alloc.dev.clone(), alloc, &set, "k_set", &abi).expect("load k_set");
    let inc = AmdProgram::load(alloc.dev.clone(), alloc, &inc, "k_inc", &abi).expect("load k_inc");
    let output = ProbeBuffer::new(alloc);
    output.set(-99.0);

    let kernels = vec![graph_kernel(&set, vec![output.gpu], vec![]), graph_kernel(&inc, vec![output.gpu], vec![0])];
    let graph = AmdGraph::capture(alloc, &kernels).expect("capture").expect("graphable chain");
    graph.replay(&[], &[]).expect("replay");
    alloc.dev.core().synchronize_all().expect("sync");
    assert_eq!(output.get(), 6.0, "kernel B must observe kernel A's write inside the captured chain");

    drop(graph);
    let _ = output;
}

#[test]
fn graph_capture_replay_hw() {
    let alloc = require_amd_alloc();
    let _serial = PM4_GRAPH_TEST_LOCK.lock().unwrap_or_else(|error| error.into_inner());
    let _pm4 = Pm4GraphOverride::enable(alloc.dev.core());
    ensure_hw_signal_pool(&alloc);
    let count = if alloc.dev.node.num_xcc.max(1) == 1 { 12 } else { 1 };
    let profile = alloc.dev.node.num_xcc.max(1) == 1;
    graph_capture_replay_probe(&alloc, alloc.dev.arch, count, profile);
}

#[test]
fn graph_two_kernel_raw_dependency_hw() {
    let alloc = require_amd_alloc();
    let _serial = PM4_GRAPH_TEST_LOCK.lock().unwrap_or_else(|error| error.into_inner());
    let _pm4 = Pm4GraphOverride::enable(alloc.dev.core());
    ensure_hw_signal_pool(&alloc);
    graph_two_kernel_raw_probe(&alloc, alloc.dev.arch);
}

fn calibrate_sleepy(graph: &dyn Graph, output: &ProbeBuffer, core: &AmdDeviceCore, target: Duration) -> u32 {
    if let Some(iterations) = std::env::var("SLEEPY_ITERS").ok().and_then(|value| value.parse().ok()) {
        return iterations;
    }
    let span = |iterations: u32| {
        output.set_word(1, iterations);
        let timestamps = graph.replay_profiled(&[], &[]).expect("profiled replay").expect("profile support");
        core.synchronize_all().expect("synchronize_all");
        let (start, end) = timestamps[0].timestamps_ns().expect("graph GPU timestamps");
        Duration::from_nanos(end - start)
    };
    const MAX_SLEEPS: f64 = (1u32 << 22) as f64;
    let (mut iterations, mut measured) = (1_000u32, span(1_000));
    while measured < target {
        let ratio = (target.as_secs_f64() / measured.as_secs_f64().max(1e-9)).clamp(2.0, 64.0);
        let grown = (f64::from(iterations) * ratio).min(MAX_SLEEPS) as u32;
        let longer = span(grown);
        assert!(
            grown > iterations && longer.as_secs_f64() > 1.25 * measured.as_secs_f64(),
            "the span does not grow with the sleep count ({iterations} -> {grown})"
        );
        (iterations, measured) = (grown, longer);
    }
    iterations
}

#[test]
fn graph_waiters_wake_as_the_replay_retires() {
    const MIN_SPAN: Duration = Duration::from_millis(10);
    let alloc = require_amd_alloc();
    let _serial = PM4_GRAPH_TEST_LOCK.lock().unwrap_or_else(|error| error.into_inner());
    let _pm4 = Pm4GraphOverride::enable(alloc.dev.core());
    ensure_hw_signal_pool(&alloc);
    let bytes = compile_amdgcn_elf(SLEEPY_IR, alloc.dev.arch);
    let program =
        AmdProgram::load(alloc.dev.clone(), &alloc, &bytes, "sleepy", &global_f32_buffer_abi()).expect("load program");
    let output = ProbeBuffer::new(&alloc);
    let graph = AmdGraph::capture(&alloc, &[graph_kernel(&program, vec![output.gpu], Vec::new())])
        .expect("capture")
        .expect("graphable");
    output.set_word(1, calibrate_sleepy(&*graph, &output, alloc.dev.core(), 4 * MIN_SPAN));

    for trial in 0..3 {
        output.set(-1.0);
        let started = Instant::now();
        let timestamps = graph.replay_profiled(&[], &[]).expect("profiled replay").expect("profile support");
        let woke = std::thread::scope(|scope| {
            let waiters = [(); 2].map(|()| {
                scope.spawn(|| {
                    alloc.dev.core().synchronize_all().expect("synchronize_all");
                    started.elapsed()
                })
            });
            waiters.map(|waiter| waiter.join().unwrap())
        });
        assert_eq!(output.get(), 0.0, "trial {trial}: the kernel store must land");
        let (start, end) = timestamps[0].timestamps_ns().expect("graph GPU timestamps");
        let span = Duration::from_nanos(end - start);
        assert!(span > MIN_SPAN, "trial {trial}: the kernel must outlast the spin, {span:?}");
        for wall in woke {
            let late = wall.saturating_sub(span);
            assert!(late < Duration::from_millis(30), "trial {trial}: {late:?} late past {span:?}");
        }
    }
    drop(graph);
    let _ = output;
}

#[test]
fn dispatch_timestamp_probe() {
    let alloc = require_amd_alloc();
    ensure_hw_signal_pool(&alloc);
    let bytes = compile_amdgcn_elf(STORE_ZERO_IR, alloc.dev.arch);
    let program = AmdProgram::load(alloc.dev.clone(), &alloc, &bytes, "store_zero", &global_f32_buffer_abi())
        .expect("load program");
    let output = ProbeBuffer::new(&alloc);

    let ctx = program.new_exec_context().expect("exec context").expect("AMD yields a plan context");
    let handle =
        unsafe { ctx.dispatch(&program as &dyn Program, &[output.gpu], &[], Some([1, 1, 1]), Some([1, 1, 1]), true) }
            .expect("dispatch");
    ctx.synchronize().expect("synchronize");

    let (start, end) =
        handle.expect("a profiled dispatch yields a timestamp handle").timestamps_ns().expect("gpu-clock timestamps");
    assert!(end > start, "end ts ({end}) must exceed start ts ({start})");
    assert!(end - start < 1_000_000_000, "a trivial kernel should run in < 1s, got {} ns", end - start);
    let _ = output;
}

#[test]
fn execute_timed_reports_the_gpu_span() {
    let alloc = require_amd_alloc();
    ensure_hw_signal_pool(&alloc);
    let bytes = compile_amdgcn_elf(STORE_ZERO_IR, alloc.dev.arch);
    let program = AmdProgram::load(alloc.dev.clone(), &alloc, &bytes, "store_zero", &global_f32_buffer_abi())
        .expect("load program");
    let output = ProbeBuffer::new(&alloc);

    let wall = Instant::now();
    let gpu = unsafe { program.execute_timed(&[output.gpu], &[], Some([64, 1, 1]), Some([64, 1, 1])) }
        .expect("timed dispatch")
        .expect("a profiled AMD dispatch stamps its own span");
    let wall = wall.elapsed();

    assert!(gpu.as_nanos() > 0, "the 100 MHz clock must advance across a dispatch");
    assert!(gpu < wall, "gpu {gpu:?} must exclude the submit path the wall clock {wall:?} holds");
    let _ = output;
}

#[test]
fn concurrent_lanes_survive_kernarg_wraps_probe() {
    const COUNT_IR: &str = r#"target triple = "amdgcn-amd-amdhsa"
define amdgpu_kernel void @count(ptr noalias %buf0) #0 {
  %old = atomicrmw add ptr %buf0, i32 1 monotonic
  ret void
}
attributes #0 = { alwaysinline nounwind "amdgpu-flat-work-group-size"="1,64" }
"#;
    const THREADS: usize = 4;
    const ROUNDS: usize = 400;
    const BURST: usize = 32;
    let alloc = require_amd_alloc();
    ensure_hw_signal_pool(&alloc);
    let bytes = compile_amdgcn_elf(COUNT_IR, alloc.dev.arch);
    let program = AmdProgram::load(alloc.dev.clone(), &alloc, &bytes, "count", &global_f32_buffer_abi()).expect("load");
    let counters = (0..THREADS).map(|_| ProbeBuffer::new(&alloc)).collect::<Vec<_>>();
    counters.iter().for_each(|counter| counter.set(0.0));
    let addresses = counters.iter().map(|counter| counter.gpu).collect::<Vec<_>>();
    std::thread::scope(|scope| {
        for &address in &addresses {
            let (alloc, program) = (&alloc, &program);
            scope.spawn(move || {
                let context = program.new_exec_context().expect("context").expect("AMD context");
                for _ in 0..ROUNDS {
                    for _ in 0..BURST {
                        unsafe { context.dispatch(program, &[address], &[], Some([1, 1, 1]), Some([1, 1, 1]), false) }
                            .expect("dispatch");
                    }
                    let arena = alloc.dev.core().kernarg_arena.lock().upgrade().expect("a lane holds the arena");
                    drop(arena.reserve(arena.size / 8, 16).expect("filler"));
                    context.synchronize().expect("synchronize");
                }
            });
        }
    });
    let counts = counters.iter().map(|counter| counter.get().to_bits()).collect::<Vec<_>>();
    for counter in counters {
        let _ = counter;
    }
    assert!(counts.iter().all(|&count| count == (ROUNDS * BURST) as u32), "per-thread dispatch counts {counts:?}");
}

// --------------------------------------------------- tensor-level AMD HW tests

fn with_amd0<R>(f: impl FnOnce(AmdArch) -> R) -> R {
    svod_amd::register();
    assert!(svod_amd::has_devices(), "hw-tests requires a supported AMD GPU");
    let arch = svod_amd::resolve_amd_arch_from_topology(0).expect("AMD:0 arch");
    svod_dtype::default_device::with_default_device(DeviceSpec::amd(0), || f(arch))
}

#[test]
fn test_custom_kernel_hand_ranged_loop_amd() {
    with_amd0(|_| {
        let n = 8usize;
        let src = Tensor::from_slice([0.0f32, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]);
        let dst = Tensor::empty(&[n], DType::Float32);

        let mut outputs = dst
            .custom_kernel(&[&src], |placeholders| {
                let out_buf = placeholders[0].clone();
                let in_buf = placeholders[1].clone();
                let end = UOp::index_const(n as i64);
                let r = UOp::range_axis(end, AxisId::Unrenumbered(0), AxisType::Loop);
                let load_idx = UOp::index().buffer(in_buf).indices(vec![r.clone()]).call().unwrap();
                let loaded = UOp::load().index(load_idx).call();
                let added = loaded.try_add(&UOp::native_const(1.0f32)).unwrap();
                let store_idx = UOp::index().buffer(out_buf).indices(vec![r.clone()]).call().unwrap();
                let ended = store_idx.store(added).end(smallvec![r]);
                UOp::sink(vec![ended])
            })
            .expect("custom kernel should build");

        let out = outputs.remove(0);
        out.realize_with(&PrepareConfig::from_env()).unwrap();
        let result = out.as_vec::<f32>().unwrap();
        let expected: Vec<f32> = (0..n).map(|x| x as f32 + 1.0).collect();
        for (got, want) in result.iter().zip(&expected) {
            assert!((got - want).abs() <= 1e-6, "got {got}, want {want}");
        }
    });
}

#[test]
fn test_tensor_custom_op_amd_end_to_end() {
    with_amd0(|_| {
        let src = Tensor::from_slice([3.5f32]);
        let dst = Tensor::empty(&[1], DType::Float32);

        let mut outputs = dst
            .custom_kernel(&[&src], |placeholders| {
                let out_buf = placeholders[0].clone();
                let in_buf = placeholders[1].clone();
                let idx = UOp::index_const(0);
                let load_idx = UOp::index().buffer(in_buf).indices(vec![idx.clone()]).call().unwrap();
                let store_idx = UOp::index().buffer(out_buf).indices(vec![idx]).call().unwrap();
                let loaded = UOp::load().index(load_idx).call();
                let custom = UOp::custom(smallvec![loaded], "fmul float {0}, 2.0".to_string(), DType::Float32);
                UOp::sink(vec![store_idx.store(custom)])
            })
            .expect("custom kernel should build");

        let out = outputs.remove(0);
        out.realize_with(&PrepareConfig::from_env()).unwrap();
        let result = out.as_vec::<f32>().unwrap();
        assert!((result[0] - 7.0).abs() <= 1e-6, "got {}", result[0]);
    });
}
