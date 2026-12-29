//! Live Apple Metal hardware tests (`cargo test -p svod-metal --features hw-tests --test metal_hardware`).
//!
//! Every test requires a real Metal GPU and asserts/panics loudly if Metal
//! hardware is unavailable (zero silent skips).

use std::sync::Arc;
use std::time::Instant;

use smallvec::SmallVec;
use svod_device::allocator::{AllocSpec, Allocator, BufferSpec, Storage};
use svod_device::device::{AbiParamDescriptor, AbiParamKind, Graph, GraphKernel, Program, ProgramSpec};
use svod_device::registry::{DeviceRegistry, DeviceSpecExt};
use svod_device::{Buffer, Error};
use svod_dtype::{AddrSpace, DType, DeviceSpec};
use svod_ir::{AxisId, AxisType, ConstValue, Op, ReduceOp, RendererDevice, UOp, WmmaMetadata, ops};
use svod_metal::compile::{
    codegen_service_available, compile_msl, compile_msl_public, macos_product_version, metal_std_flag,
    validate_metallib,
};
use svod_metal::{
    MetalAllocator, MetalDevice, MetalGraph, MetalProgram, MetalStorage, create_metal_codegen, create_metal_device,
    create_metal_program, has_devices, render_metal, simd_shuffle, simd_shuffle_xor,
};
use svod_runtime::{DEVICE_FACTORIES, ProfileOptions};
use svod_tensor::{PrepareConfig, Tensor};

const VADD_MSL: &str = "#include <metal_stdlib>\nusing namespace metal;\n\
kernel void vadd(device float* out, device const float* a, device const float* b, \
uint3 gid [[threadgroup_position_in_grid]], uint3 lid [[thread_position_in_threadgroup]]) {\n\
  uint i = gid.x * 32 + lid.x;\n  out[i] = a[i] + b[i];\n}\n";

const SCALE_MSL: &str = "#include <metal_stdlib>\nusing namespace metal;\n\
kernel void scale(device float* out, device const float* a, constant int& n, \
uint3 gid [[threadgroup_position_in_grid]], uint3 lid [[thread_position_in_threadgroup]]) {\n\
  uint i = gid.x * 32 + lid.x;\n  out[i] = a[i] * float(n);\n}\n";

fn require_metal_device() -> Arc<MetalDevice> {
    svod_cpu::register();
    svod_metal::register();
    assert!(has_devices(), "Metal hardware tests require a live Metal GPU on this host");
    MetalDevice::open(0).expect("MetalDevice::open(0) must succeed on Metal host")
}

fn require_metal_alloc() -> MetalAllocator {
    MetalAllocator { dev: require_metal_device(), device_id: 0 }
}

fn compile_for_test(dev: &MetalDevice, source: &str) -> svod_device::Result<Vec<u8>> {
    if codegen_service_available() {
        let params =
            format!("-fno-fast-math -std={} --driver-mode=metal -x metal -fno-caret-diagnostics", metal_std_flag());
        compile_msl(source, &params)
    } else {
        compile_msl_public(dev, source)
    }
}

fn pattern(len: usize) -> Vec<u8> {
    (0..len).map(|i| (i * 7 % 251) as u8).collect()
}

fn f32_bytes(values: &[f32]) -> &[u8] {
    // SAFETY: f32 has no padding; the slice is re-viewed byte-wise.
    unsafe { std::slice::from_raw_parts(values.as_ptr().cast(), std::mem::size_of_val(values)) }
}

fn storage(slot: usize) -> AbiParamDescriptor {
    AbiParamDescriptor { slot, kind: AbiParamKind::Storage(AddrSpace::Global), dtype: DType::Float32, name: None }
}

fn scalar(slot: usize, name: &str) -> AbiParamDescriptor {
    AbiParamDescriptor { slot, kind: AbiParamKind::Scalar, dtype: DType::Int32, name: Some(name.to_string()) }
}

fn vadd_abi() -> Vec<AbiParamDescriptor> {
    vec![storage(0), storage(1), storage(2)]
}

fn vadd_spec() -> ProgramSpec {
    let mut spec = ProgramSpec::new("vadd".into(), VADD_MSL.into(), DeviceSpec::metal(0), UOp::sink(vec![]));
    spec.abi = vadd_abi();
    spec.buf_count = 3;
    spec
}

fn upload(alloc: &MetalAllocator, values: &[f32]) -> Box<dyn Storage> {
    let buffer = alloc._alloc(&AllocSpec::bytes(values.len() * 4, BufferSpec::default()), false).unwrap();
    alloc._copyin(buffer.as_ref(), 0, f32_bytes(values)).unwrap();
    buffer
}

fn download(alloc: &MetalAllocator, buffer: &dyn Storage, len: usize) -> Vec<f32> {
    let mut bytes = vec![0u8; len * 4];
    alloc._copyout(&mut bytes, buffer, 0).unwrap();
    bytes.as_chunks::<4>().0.iter().map(|chunk| f32::from_le_bytes(*chunk)).collect()
}

fn host_addr(buffer: &dyn Storage) -> u64 {
    buffer.device_address(0).unwrap()
}

// ── Allocator hardware tests ─────────────────────────────────────────────

#[test]
fn alloc_copyin_copyout_roundtrip() {
    let alloc = require_metal_alloc();
    let buffer = alloc._alloc(&AllocSpec::bytes(4096, BufferSpec::default()), false).expect("alloc");
    assert!(buffer.as_any().is::<MetalStorage>());
    assert_eq!(buffer.size(), 4096);
    assert!(buffer.host_mapped().is_some());
    let data = pattern(4096);
    alloc._copyin(buffer.as_ref(), 0, &data).expect("copyin");
    let mut back = vec![0u8; 4096];
    alloc._copyout(&mut back, buffer.as_ref(), 0).expect("copyout");
    assert_eq!(back, data);
    // Offset copies address a sub-range.
    let mut tail = vec![0u8; 16];
    alloc._copyout(&mut tail, buffer.as_ref(), 4080).expect("copyout tail");
    assert_eq!(tail, &data[4080..]);
    drop(buffer);
}

#[test]
fn zero_initializes_fresh_and_recycled_allocations() {
    let alloc = require_metal_alloc();
    let reg = DeviceRegistry::new();
    reg.register_class(svod_device::DeviceClass {
        name: "METAL",
        aliases: &[],
        max_buffers: Some(31),
        parse_instance: None,
        create_allocator: Arc::new(move |_| Ok(Arc::new(alloc.clone()))),
        use_buffer_pool: true,
        has_kernel_backend: true,
        supported_storage_dtypes: None,
        preferred_compute_dtype: None,
    });
    let alloc: Arc<dyn Allocator> = reg.get(&DeviceSpec::metal(0)).expect("pooled Metal allocator");
    let spec = BufferSpec::default();
    let mut first = Buffer::new_with_zero_init(alloc.clone(), DType::UInt8, vec![256], spec, true);
    first.ensure_allocated().unwrap();
    assert!(first.as_slice::<u8>().unwrap().iter().all(|byte| *byte == 0));
    first.copyin(&pattern(256)).unwrap();
    let recycled_base = first.device_address().unwrap();
    drop(first);
    // The LRU hands the same allocation back; it must be re-zeroed.
    let second = Buffer::new_with_zero_init(alloc, DType::UInt8, vec![256], spec, true);
    second.ensure_allocated().unwrap();
    assert_eq!(second.device_address().unwrap(), recycled_base, "expected LRU reuse");
    assert!(second.as_slice::<u8>().unwrap().iter().all(|byte| *byte == 0));
}

#[test]
fn transfer_copies_between_and_within_buffers() {
    let alloc = require_metal_alloc();
    let spec = BufferSpec::default();
    let src = alloc._alloc(&AllocSpec::bytes(64, spec), false).unwrap();
    let dst = alloc._alloc(&AllocSpec::bytes(64, spec), true).unwrap();
    let data = pattern(64);
    alloc._copyin(src.as_ref(), 0, &data).unwrap();
    alloc._transfer(dst.as_ref(), 8, src.as_ref(), 0, 32).unwrap();
    let mut back = vec![0u8; 64];
    alloc._copyout(&mut back, dst.as_ref(), 0).unwrap();
    assert_eq!(&back[8..40], &data[..32]);
    assert!(back[..8].iter().chain(&back[40..]).all(|byte| *byte == 0));
    // Overlapping views (memory planning) must behave like memmove.
    alloc._transfer(src.as_ref(), 4, src.as_ref(), 0, 32).unwrap();
    alloc._copyout(&mut back, src.as_ref(), 0).unwrap();
    assert_eq!(&back[4..36], &data[..32]);
    drop(src);
    drop(dst);
}

#[test]
fn free_unregisters_the_host_pointer() {
    let alloc = require_metal_alloc();
    let buffer = alloc._alloc(&AllocSpec::bytes(128, BufferSpec::default()), false).unwrap();
    let addr = buffer.device_address(0).unwrap();
    assert_eq!(alloc.dev.resolve_buffer_offset(addr).unwrap(), 0);
    assert_eq!(alloc.dev.resolve_buffer_offset(addr + 127).unwrap(), 127);
    drop(buffer);
    assert!(alloc.dev.resolve_buffer_offset(addr).is_err());
}

#[test]
fn buffer_views_expose_typed_host_slices() {
    let alloc = require_metal_alloc();
    let alloc: Arc<dyn Allocator> = Arc::new(alloc);
    let mut buffer = Buffer::new(alloc, DType::Float32, vec![8], BufferSpec::default());
    let values: Vec<f32> = (0..8).map(|i| i as f32).collect();
    buffer.copyin(f32_bytes(&values)).unwrap();
    assert_eq!(buffer.as_slice::<f32>().unwrap(), &values[..]);
    let view = buffer.view(8, 8).unwrap();
    assert_eq!(view.as_slice::<f32>().unwrap(), &values[2..4]);
    assert_eq!(view.device_address().unwrap(), buffer.device_address().unwrap() + 8);
}

// ── Compiler hardware tests ──────────────────────────────────────────────

#[test]
fn compiles_hand_written_msl() {
    let dev = require_metal_device();
    let bytes = compile_for_test(&dev, VADD_MSL).expect("compile vadd");
    validate_metallib(&bytes, "vadd").expect("valid payload");
    assert!(validate_metallib(&bytes, "not_there").is_err());
    if codegen_service_available() {
        assert!(bytes.starts_with(b"MTLB") && bytes.ends_with(b"ENDT"), "private service must return a metallib");
    }
}

#[test]
fn compile_error_surfaces_a_diagnostic() {
    let dev = require_metal_device();
    let error = compile_for_test(&dev, "kernel void k() { this is not msl }").expect_err("invalid MSL");
    let message = format!("{error}");
    assert!(message.contains("Metal compile failed"), "{message}");
    assert!(message.contains("error"), "diagnostic expected: {message}");
}

#[test]
fn both_compile_paths_load_and_agree() {
    let dev = require_metal_device();
    assert!(codegen_service_available(), "private MTLCompiler.framework should be available on macOS");
    let params =
        format!("-fno-fast-math -std={} --driver-mode=metal -x metal -fno-caret-diagnostics", metal_std_flag());
    let private = compile_msl(VADD_MSL, &params).expect("private compile");
    let public = compile_msl_public(&dev, VADD_MSL).expect("public compile");
    assert!(private.starts_with(b"MTLB"));
    assert_eq!(public, VADD_MSL.as_bytes());
    let abi = vadd_abi();
    let a = MetalProgram::load(dev.clone(), &private, "vadd", &abi).expect("load metallib");
    let b = MetalProgram::load(dev, &public, "vadd", &abi).expect("load source");
    assert_eq!(a.max_total_threads_per_threadgroup(), b.max_total_threads_per_threadgroup());
}

#[test]
fn rendered_msl_kernels_compile_with_metal_compiler() {
    let dev = require_metal_device();

    // 1. Elementwise add with SPECIAL launch axes
    let g = UOp::special_dtype(UOp::const_(DType::Int32, ConstValue::Int(256)), "gidx0".to_string(), DType::Int32);
    let l = UOp::special_dtype(UOp::const_(DType::Int32, ConstValue::Int(4)), "lidx0".to_string(), DType::Int32);
    let idx = g.try_mul(&UOp::const_(DType::Int32, ConstValue::Int(4))).unwrap().try_add(&l).unwrap();
    let at = |slot| {
        UOp::index().buffer(UOp::param(slot, 1024, DType::Float32, None)).indices(vec![idx.clone()]).call().unwrap()
    };
    let a = UOp::load().index(at(1)).call();
    let b = UOp::load().index(at(2)).call();
    let add_linear =
        UOp::linear(svod_schedule::linearize_with_cfg(UOp::sink(vec![at(0).store(a.try_add(&b).unwrap())])).into());
    let add_msl = render_metal(&add_linear, Some("add1024")).expect("render add1024").code;
    compile_for_test(&dev, &add_msl).expect("compile rendered add1024 MSL");

    // 2. Threadgroup memory + barrier + reduction
    let g = UOp::special_dtype(UOp::const_(DType::Int32, ConstValue::Int(64)), "gidx0".to_string(), DType::Int32);
    let l = UOp::special_dtype(UOp::const_(DType::Int32, ConstValue::Int(16)), "lidx0".to_string(), DType::Int32);
    let local = UOp::buffer(0, 16, DType::Float32, AddrSpace::Local, None);
    let input = UOp::param(1, 1024, DType::Float32, None);
    let output = UOp::param(0, 64, DType::Float32, None);
    let flat = g.try_mul(&UOp::const_(DType::Int32, ConstValue::Int(16))).unwrap().try_add(&l).unwrap();
    let load = UOp::load().index(UOp::index().buffer(input).indices(vec![flat]).call().unwrap()).call();
    let fill = UOp::index().buffer(local.clone()).indices(vec![l]).call().unwrap().store(load);
    let barrier = fill.barrier(SmallVec::new());
    let ready = local.after(smallvec::smallvec![barrier]);
    let range = UOp::new(
        Op::Range(ops::Range {
            end: UOp::const_(DType::Int32, ConstValue::Int(16)),
            axis_id: AxisId::Renumbered(0),
            axis_type: AxisType::Reduce,
            deps: SmallVec::new(),
        }),
        DType::Int32,
    );
    let partial = UOp::load().index(UOp::index().buffer(ready).indices(vec![range.clone()]).call().unwrap()).call();
    let sum = partial.reduce(smallvec::smallvec![range.clone()], ReduceOp::Add);
    let store = UOp::index().buffer(output).indices(vec![g]).call().unwrap().store(sum.clone());
    let red_linear = UOp::linear(
        svod_schedule::linearize_with_cfg(UOp::sink(vec![sum.end(smallvec::smallvec![range]), store])).into(),
    );
    let red_msl = render_metal(&red_linear, Some("local_sum")).expect("render local_sum").code;
    compile_for_test(&dev, &red_msl).expect("compile rendered local_sum MSL");

    // 3. Simdgroup WMMA + cross-lane shuffles
    let element0 = |buf: Arc<UOp>| {
        UOp::index().buffer(buf).indices(vec![UOp::const_(DType::Index, ConstValue::Int(0))]).call().unwrap()
    };
    let load0 = |slot, dt: DType| UOp::load().index(element0(UOp::param(slot, 4, dt, None))).call();
    for (dt_in, dt_out, inp, out) in
        [(DType::Float16, DType::Float32, "half", "float"), (DType::BFloat16, DType::Float32, "bfloat", "float")]
    {
        let meta = WmmaMetadata {
            name: format!("WMMA_8_8_8_{inp}_{out}"),
            dims: (8, 8, 8),
            dtype_in: dt_in.clone(),
            dtype_out: dt_out.clone(),
            device: RendererDevice::Metal,
            threads: 32,
            upcast_axes: None,
            reduce_axes: vec![],
        };
        let sink = UOp::sink(vec![UOp::wmma(
            load0(0, dt_in.clone()).broadcast(2),
            load0(1, dt_in).broadcast(2),
            load0(2, dt_out).broadcast(2),
            meta,
        )]);
        let linear = UOp::linear(svod_schedule::linearize_with_cfg(sink).into());
        let msl = render_metal(&linear, Some("wmma_test")).expect("render wmma").code;
        compile_for_test(&dev, &msl).expect("compile rendered WMMA MSL");
    }

    let v = load0(1, DType::Float32);
    let sh1 = simd_shuffle(&v, &UOp::const_(DType::Int32, ConstValue::Int(3)));
    let sh2 = simd_shuffle_xor(&sh1, &UOp::const_(DType::Int32, ConstValue::Int(8)));
    let sh_sink = UOp::sink(vec![element0(UOp::param(0, 4, DType::Float32, None)).store(sh2)]);
    let sh_linear = UOp::linear(svod_schedule::linearize_with_cfg(sh_sink).into());
    let sh_msl = render_metal(&sh_linear, Some("shuffle_test")).expect("render shuffle").code;
    compile_for_test(&dev, &sh_msl).expect("compile rendered simd_shuffle MSL");
}

// ── Program hardware tests ───────────────────────────────────────────────

#[test]
fn vector_add_executes_on_the_gpu() {
    let alloc = require_metal_alloc();
    let bytes = compile_for_test(&alloc.dev, VADD_MSL).unwrap();
    let program = MetalProgram::load(alloc.dev.clone(), &bytes, "vadd", &vadd_abi()).expect("load vadd");
    assert_eq!(program.name(), "vadd");
    const N: usize = 1024;
    let a: Vec<f32> = (0..N).map(|i| i as f32).collect();
    let b: Vec<f32> = (0..N).map(|i| (2 * i) as f32).collect();
    let (out, a_buf, b_buf) = (upload(&alloc, &vec![0.0; N]), upload(&alloc, &a), upload(&alloc, &b));
    unsafe {
        program.execute(
            &[host_addr(out.as_ref()), host_addr(a_buf.as_ref()), host_addr(b_buf.as_ref())],
            &[],
            Some([N / 32, 1, 1]),
            Some([32, 1, 1]),
            true,
        )
    }
    .expect("dispatch");
    let expected: Vec<f32> = (0..N).map(|i| (3 * i) as f32).collect();
    assert_eq!(download(&alloc, out.as_ref(), N), expected);
}

#[test]
fn scalar_argument_is_bound_with_set_bytes() {
    let alloc = require_metal_alloc();
    let bytes = compile_for_test(&alloc.dev, SCALE_MSL).unwrap();
    let abi = vec![storage(0), storage(1), scalar(2, "n")];
    let program = MetalProgram::load(alloc.dev.clone(), &bytes, "scale", &abi).expect("load scale");
    let a: Vec<f32> = (0..64).map(|i| i as f32).collect();
    let (out, a_buf) = (upload(&alloc, &vec![0.0; 64]), upload(&alloc, &a));
    unsafe {
        program.execute(
            &[host_addr(out.as_ref()), host_addr(a_buf.as_ref())],
            &[5],
            Some([2, 1, 1]),
            Some([32, 1, 1]),
            true,
        )
    }
    .unwrap();
    assert_eq!(download(&alloc, out.as_ref(), 64), a.iter().map(|x| x * 5.0).collect::<Vec<_>>());

    let error = unsafe {
        program.execute(
            &[host_addr(out.as_ref()), host_addr(a_buf.as_ref())],
            &[i64::MAX],
            Some([2, 1, 1]),
            Some([32, 1, 1]),
            true,
        )
    }
    .expect_err("scalar must fit i32");
    assert!(format!("{error}").contains("does not fit i32"), "{error}");
    let error = unsafe { program.execute(&[host_addr(out.as_ref())], &[5], Some([2, 1, 1]), Some([32, 1, 1]), true) }
        .expect_err("arity is checked");
    assert!(matches!(error, Error::ProgramAbiMismatch { .. }), "{error:?}");
}

#[test]
fn async_dispatches_are_drained_by_copyout() {
    let alloc = require_metal_alloc();
    let bytes = compile_for_test(&alloc.dev, VADD_MSL).unwrap();
    let program = MetalProgram::load(alloc.dev.clone(), &bytes, "vadd", &vadd_abi()).unwrap();
    const N: usize = 1 << 16;
    let ones = vec![1.0f32; N];
    let (a, b, mid, out) =
        (upload(&alloc, &ones), upload(&alloc, &ones), upload(&alloc, &vec![0.0; N]), upload(&alloc, &vec![0.0; N]));
    for _ in 0..8 {
        unsafe {
            program
                .execute(
                    &[host_addr(mid.as_ref()), host_addr(a.as_ref()), host_addr(b.as_ref())],
                    &[],
                    Some([N / 32, 1, 1]),
                    Some([32, 1, 1]),
                    false,
                )
                .unwrap();
            program
                .execute(
                    &[host_addr(out.as_ref()), host_addr(mid.as_ref()), host_addr(b.as_ref())],
                    &[],
                    Some([N / 32, 1, 1]),
                    Some([32, 1, 1]),
                    false,
                )
                .unwrap();
        }
    }
    assert!(download(&alloc, out.as_ref(), N).iter().all(|value| *value == 3.0));
}

#[test]
fn wait_blocks_until_completion() {
    let alloc = require_metal_alloc();
    let bytes = compile_for_test(&alloc.dev, VADD_MSL).unwrap();
    let program = MetalProgram::load(alloc.dev.clone(), &bytes, "vadd", &vadd_abi()).unwrap();
    const N: usize = 1 << 20;
    let (out, a, b) = (upload(&alloc, &vec![0.0; N]), upload(&alloc, &vec![1.0; N]), upload(&alloc, &vec![2.0; N]));
    let started = Instant::now();
    unsafe {
        program.execute(
            &[host_addr(out.as_ref()), host_addr(a.as_ref()), host_addr(b.as_ref())],
            &[],
            Some([N / 32, 1, 1]),
            Some([32, 1, 1]),
            true,
        )
    }
    .unwrap();
    assert!(started.elapsed().as_nanos() > 0);
    let contents = out.as_any().downcast_ref::<MetalStorage>().unwrap().contents();
    assert_eq!(unsafe { *(contents.as_ptr() as *const f32).add(N - 1) }, 3.0);
}

#[test]
fn wrong_entry_point_is_rejected_at_load() {
    let dev = require_metal_device();
    let bytes = compile_for_test(&dev, VADD_MSL).unwrap();
    let error = MetalProgram::load(dev, &bytes, "not_there", &vadd_abi()).expect_err("missing entry point");
    assert!(format!("{error}").contains("not_there"), "{error}");
}

#[test]
fn oversized_threadgroup_is_rejected_with_limits() {
    let alloc = require_metal_alloc();
    let bytes = compile_for_test(&alloc.dev, VADD_MSL).unwrap();
    let program = MetalProgram::load(alloc.dev.clone(), &bytes, "vadd", &vadd_abi()).unwrap();
    let (out, a, b) = (upload(&alloc, &[0.0; 32]), upload(&alloc, &[0.0; 32]), upload(&alloc, &[0.0; 32]));
    let error = unsafe {
        program.execute(
            &[host_addr(out.as_ref()), host_addr(a.as_ref()), host_addr(b.as_ref())],
            &[],
            Some([1, 1, 1]),
            Some([2048, 1, 1]),
            true,
        )
    }
    .expect_err("2048 threads exceed the pipeline limit");
    let message = format!("{error}");
    for needle in ["maxTotalThreadsPerThreadgroup", "threadExecutionWidth", "staticThreadgroupMemoryLength"] {
        assert!(message.contains(needle), "{message}");
    }
}

#[test]
fn non_contiguous_slots_load_and_execute() {
    let alloc = require_metal_alloc();
    let bytes = compile_for_test(&alloc.dev, VADD_MSL).unwrap();
    let sparse = vec![storage(0), storage(2), storage(4)];
    let program = MetalProgram::load(alloc.dev.clone(), &bytes, "vadd", &sparse).expect("sparse slots must load");
    let (a, b) = (upload(&alloc, &[1.0f32; 32]), upload(&alloc, &[2.0f32; 32]));
    let out = upload(&alloc, &[0.0f32; 32]);
    unsafe {
        program.execute(
            &[host_addr(out.as_ref()), host_addr(a.as_ref()), host_addr(b.as_ref())],
            &[],
            Some([1, 1, 1]),
            Some([32, 1, 1]),
            true,
        )
    }
    .expect("sparse-slot dispatch");
    let host = download(&alloc, out.as_ref(), 32);
    assert!(host.iter().all(|&v| v == 3.0), "positional binding paired the wrong buffers: {host:?}");
}

#[test_case::test_case(vec![storage(1), storage(0)]; "descending slots")]
#[test_case::test_case((0..32).map(storage).collect(); "more than 31 bindings")]
fn positional_abi_violations_are_rejected(abi: Vec<AbiParamDescriptor>) {
    let dev = require_metal_device();
    let bytes = compile_for_test(&dev, VADD_MSL).unwrap();
    let error = MetalProgram::load(dev, &bytes, "vadd", &abi).expect_err("ABI contract");
    assert!(matches!(error, Error::ProgramAbiMismatch { .. }), "{error:?}");
}

#[test]
fn unregistered_pointer_is_reported() {
    let alloc = require_metal_alloc();
    let bytes = compile_for_test(&alloc.dev, VADD_MSL).unwrap();
    let program = MetalProgram::load(alloc.dev.clone(), &bytes, "vadd", &vadd_abi()).unwrap();
    let (a, b) = (upload(&alloc, &[0.0; 32]), upload(&alloc, &[0.0; 32]));
    let mut host = vec![0f32; 32];
    let error = unsafe {
        program.execute(
            &[host.as_mut_ptr() as usize as u64, host_addr(a.as_ref()), host_addr(b.as_ref())],
            &[],
            Some([1, 1, 1]),
            Some([32, 1, 1]),
            true,
        )
    }
    .expect_err("host memory is not a Metal buffer");
    assert!(format!("{error}").contains("no registered MTLBuffer"), "{error}");
}

#[test]
fn timed_execution_reports_gpu_duration() {
    let alloc = require_metal_alloc();
    let bytes = compile_for_test(&alloc.dev, VADD_MSL).unwrap();
    let program = MetalProgram::load(alloc.dev.clone(), &bytes, "vadd", &vadd_abi()).unwrap();
    const N: usize = 1 << 20;
    let (out, a, b) = (upload(&alloc, &vec![0.0; N]), upload(&alloc, &vec![1.0; N]), upload(&alloc, &vec![2.0; N]));
    let wall = Instant::now();
    let gpu = unsafe {
        program.execute_timed(
            &[host_addr(out.as_ref()), host_addr(a.as_ref()), host_addr(b.as_ref())],
            &[],
            Some([N / 32, 1, 1]),
            Some([32, 1, 1]),
        )
    }
    .unwrap()
    .expect("Metal stamps every command buffer");
    let wall = wall.elapsed();
    assert!(gpu.as_nanos() > 0 && gpu <= wall, "gpu {gpu:?} wall {wall:?}");
    assert_eq!(download(&alloc, out.as_ref(), N)[N - 1], 3.0);
}

#[test]
fn resource_usage_reports_pipeline_limits() {
    let dev = require_metal_device();
    let bytes = compile_for_test(&dev, VADD_MSL).unwrap();
    let vadd = MetalProgram::load(dev.clone(), &bytes, "vadd", &vadd_abi()).unwrap();
    let resources = vadd.resource_usage().expect("Metal reports static limits");
    assert_eq!((resources.vgprs, resources.sgprs, resources.scratch_bytes), (None, None, None));
    assert_eq!((resources.wave_size, resources.lds_bytes), (32, 0));
    assert_eq!(resources.occupancy, Some(1.0));

    const LOCAL_MSL: &str = "#include <metal_stdlib>\nusing namespace metal;\n\
kernel void scratch(device float* out, uint3 gid [[threadgroup_position_in_grid]], uint3 lid [[thread_position_in_threadgroup]]) {\n\
  threadgroup float tile[1024];\n  tile[lid.x] = float(lid.x);\n  threadgroup_barrier(mem_flags::mem_threadgroup);\n\
  out[gid.x * 32 + lid.x] = tile[31 - lid.x];\n}\n";
    let bytes = compile_for_test(&dev, LOCAL_MSL).unwrap();
    let scratch = MetalProgram::load(dev, &bytes, "scratch", &vadd_abi()[..1]).unwrap();
    assert_eq!(scratch.resource_usage().unwrap().lds_bytes, 1024 * 4);
}

// ── Graph (indirect command buffer) hardware tests ───────────────────────

const CHAIN_N: usize = 4096;

struct Chain {
    alloc: MetalAllocator,
    program: MetalProgram,
    a: Box<dyn Storage>,
    b: Box<dyn Storage>,
    mid1: Box<dyn Storage>,
    mid2: Box<dyn Storage>,
    out: Box<dyn Storage>,
}

impl Chain {
    fn new() -> Self {
        let alloc = require_metal_alloc();
        let bytes = compile_for_test(&alloc.dev, VADD_MSL).unwrap();
        let program = MetalProgram::load(alloc.dev.clone(), &bytes, "vadd", &vadd_abi()).unwrap();
        let a: Vec<f32> = (0..CHAIN_N).map(|i| i as f32).collect();
        let b: Vec<f32> = (0..CHAIN_N).map(|i| (2 * i) as f32).collect();
        let zeros = vec![0.0f32; CHAIN_N];
        Self {
            a: upload(&alloc, &a),
            b: upload(&alloc, &b),
            mid1: upload(&alloc, &zeros),
            mid2: upload(&alloc, &zeros),
            out: upload(&alloc, &zeros),
            alloc,
            program,
        }
    }

    fn kernels(&self) -> Vec<GraphKernel<'_>> {
        let launch = |buffers: Vec<u64>| GraphKernel {
            program: &self.program as &dyn Program,
            buffers,
            vals: vec![],
            global_size: Some([CHAIN_N / 32, 1, 1]),
            local_size: Some([32, 1, 1]),
            deps: vec![],
        };
        vec![
            launch(vec![host_addr(self.mid1.as_ref()), host_addr(self.a.as_ref()), host_addr(self.b.as_ref())]),
            launch(vec![host_addr(self.mid2.as_ref()), host_addr(self.mid1.as_ref()), host_addr(self.b.as_ref())]),
            launch(vec![host_addr(self.out.as_ref()), host_addr(self.mid2.as_ref()), host_addr(self.mid1.as_ref())]),
        ]
    }

    fn flattened(&self) -> Vec<u64> {
        self.kernels().into_iter().flat_map(|kernel| kernel.buffers).collect()
    }

    fn expected(&self) -> Vec<f32> {
        (0..CHAIN_N).map(|i| (2 * i + 3 * 2 * i) as f32).collect()
    }

    fn capture(&self) -> Box<dyn Graph> {
        assert!(
            self.alloc.dev.supports_graph(),
            "Metal graph hardware tests require indirect command buffer support (device '{}' is paravirtualized)",
            self.alloc.dev.name()
        );
        MetalGraph::capture(self.alloc.dev.clone(), &self.kernels()).unwrap().expect("static chain is graphable")
    }
}

#[test]
fn captured_chain_replays_in_order() {
    let chain = Chain::new();
    let graph = chain.capture();
    graph.replay(&[], &[]).unwrap();
    assert_eq!(download(&chain.alloc, chain.out.as_ref(), CHAIN_N), chain.expected());
    for _ in 0..3 {
        graph.replay(&chain.flattened(), &[]).unwrap();
    }
    assert_eq!(download(&chain.alloc, chain.out.as_ref(), CHAIN_N), chain.expected());
}

#[test]
fn replay_matches_per_call_dispatch() {
    let chain = Chain::new();
    let graph = chain.capture();
    graph.replay(&[], &[]).unwrap();
    let batched = download(&chain.alloc, chain.out.as_ref(), CHAIN_N);
    chain.alloc._copyin(chain.out.as_ref(), 0, &vec![0u8; CHAIN_N * 4]).unwrap();
    for kernel in chain.kernels() {
        unsafe { kernel.program.execute(&kernel.buffers, &[], kernel.global_size, kernel.local_size, false) }.unwrap();
    }
    assert_eq!(download(&chain.alloc, chain.out.as_ref(), CHAIN_N), batched);
}

#[test]
fn replay_rebinds_changed_buffers() {
    let chain = Chain::new();
    let graph = chain.capture();
    graph.replay(&[], &[]).unwrap();
    let a2 = upload(&chain.alloc, &vec![10.0; CHAIN_N]);
    let b2 = upload(&chain.alloc, &vec![1.0; CHAIN_N]);
    let out2 = upload(&chain.alloc, &vec![0.0; CHAIN_N]);
    let mut buffers = chain.flattened();
    buffers[1] = host_addr(a2.as_ref());
    buffers[2] = host_addr(b2.as_ref());
    buffers[5] = host_addr(b2.as_ref());
    buffers[6] = host_addr(out2.as_ref());
    graph.replay(&buffers, &[]).unwrap();
    assert!(download(&chain.alloc, out2.as_ref(), CHAIN_N).iter().all(|value| *value == 23.0));
    assert_eq!(download(&chain.alloc, chain.out.as_ref(), CHAIN_N), chain.expected());
    buffers[6] = host_addr(out2.as_ref()) + (64 * 4) as u64;
    graph.replay(&buffers, &[]).unwrap();
    let shifted = download(&chain.alloc, out2.as_ref(), CHAIN_N);
    assert!(shifted[64..].iter().all(|value| *value == 23.0));
    assert_eq!(shifted[..64], download(&chain.alloc, out2.as_ref(), CHAIN_N)[..64]);
}

#[test]
fn replay_arguments_are_validated() {
    let chain = Chain::new();
    let graph = chain.capture();
    let error = graph.replay(&chain.flattened()[..4], &[]).expect_err("buffer count");
    assert!(matches!(error, Error::ProgramAbiMismatch { .. }), "{error:?}");
    let error = graph.replay(&[], &[1]).expect_err("scalars");
    assert!(matches!(error, Error::ProgramAbiMismatch { .. }), "{error:?}");
    let mut host = vec![0f32; CHAIN_N];
    let mut buffers = chain.flattened();
    buffers[0] = host.as_mut_ptr() as u64;
    let error = graph.replay(&buffers, &[]).expect_err("host memory");
    assert!(format!("{error}").contains("no registered MTLBuffer"), "{error}");
    graph.replay(&chain.flattened(), &[]).unwrap();
    assert_eq!(download(&chain.alloc, chain.out.as_ref(), CHAIN_N), chain.expected());
}

#[test]
fn profiled_replay_stamps_every_kernel() {
    let chain = Chain::new();
    let graph = chain.capture();
    let handles = graph.replay_profiled(&[], &[]).unwrap().expect("Metal graphs stamp dispatches");
    assert_eq!(handles.len(), 3);
    let mut previous_end = 0;
    for handle in handles {
        let (start, end) = handle.timestamps_ns().expect("completed command buffer has GPU stamps");
        assert!(start > 0 && end >= start, "{start} {end}");
        assert!(start >= previous_end, "kernels retire in order: {start} < {previous_end}");
        previous_end = end;
    }
    assert_eq!(download(&chain.alloc, chain.out.as_ref(), CHAIN_N), chain.expected());
}

#[test]
fn chains_with_scalars_are_declined() {
    let alloc = require_metal_alloc();
    let bytes = compile_for_test(&alloc.dev, SCALE_MSL).unwrap();
    let abi = vec![storage(0), storage(1), scalar(2, "n")];
    let program = MetalProgram::load(alloc.dev.clone(), &bytes, "scale", &abi).unwrap();
    let (out, a) = (upload(&alloc, &[0.0; 64]), upload(&alloc, &[1.0; 64]));
    let kernel = GraphKernel {
        program: &program,
        buffers: vec![host_addr(out.as_ref()), host_addr(a.as_ref())],
        vals: vec![3],
        global_size: Some([2, 1, 1]),
        local_size: Some([32, 1, 1]),
        deps: vec![],
    };
    assert!(MetalGraph::capture(Arc::clone(&alloc.dev), &[kernel]).unwrap().is_none());
    assert!(MetalGraph::capture(alloc.dev.clone(), &[]).unwrap().is_none());
}

struct NotMetal;

impl Program for NotMetal {
    unsafe fn execute(
        &self,
        _: &[u64],
        _: &[i64],
        _: Option<[usize; 3]>,
        _: Option<[usize; 3]>,
        _: bool,
    ) -> svod_device::Result<()> {
        Ok(())
    }

    fn name(&self) -> &str {
        "not_metal"
    }
}

#[test]
fn foreign_programs_are_declined() {
    let alloc = require_metal_alloc();
    let kernel = GraphKernel {
        program: &NotMetal,
        buffers: vec![],
        vals: vec![],
        global_size: None,
        local_size: None,
        deps: vec![],
    };
    assert!(MetalGraph::capture(alloc.dev, &[kernel]).unwrap().is_none());
}

// ── Metal 4 profiler hardware tests ──────────────────────────────────────

#[test]
fn profiler_availability_follows_the_os() {
    let dev = require_metal_device();
    let major: u32 = macos_product_version()
        .and_then(|version| version.split('.').next()?.parse().ok())
        .expect("Darwin reports a product version");
    match dev.mtl4() {
        Some(profiler) => {
            assert!(major >= 26, "Metal 4 profiler on macOS {major}");
            assert!(profiler.timestamp_frequency() > 0);
        }
        None => assert!(major < 26, "macOS {major} should offer Metal 4"),
    }
}

/// Requires macOS 26+ with Metal 4 profiler support (absence on older macOS is
/// verified by `profiler_availability_follows_the_os`).
#[test]
fn metal4_stamps_match_command_buffer_timing() {
    let chain = Chain::new();
    let major: u32 = macos_product_version()
        .and_then(|version| version.split('.').next()?.parse().ok())
        .expect("Darwin reports a product version");
    assert!(major >= 26, "metal4_stamps_match_command_buffer_timing requires macOS 26+ Metal 4 (found macOS {major})");
    assert!(chain.alloc.dev.mtl4().is_some(), "macOS {major} must provide Metal 4 profiler");
    let graph = chain.capture();
    let wall = Instant::now();
    let stamps: Vec<(u64, u64)> = graph
        .replay_profiled(&[], &[])
        .unwrap()
        .expect("stamped")
        .iter()
        .map(|handle| handle.timestamps_ns().expect("resolved"))
        .collect();
    let wall = wall.elapsed().as_nanos() as u64;
    assert_eq!(stamps.len(), 3);
    let mut previous_end = 0;
    for &(start, end) in &stamps {
        assert!(end > start, "{stamps:?}");
        assert!(start >= previous_end, "{stamps:?}");
        previous_end = end;
    }
    let total: u64 = stamps.iter().map(|(start, end)| end - start).sum();
    assert!(total < wall, "GPU spans {total} ns exceed the wall clock {wall} ns");
    let mut legacy = 0u64;
    for kernel in chain.kernels() {
        legacy += unsafe { kernel.program.execute_timed(&kernel.buffers, &[], kernel.global_size, kernel.local_size) }
            .unwrap()
            .expect("stamped")
            .as_nanos() as u64;
    }
    let ratio = total as f64 / legacy as f64;
    assert!((0.25..=4.0).contains(&ratio), "metal4 {total} ns vs command buffers {legacy} ns");
    assert_eq!(download(&chain.alloc, chain.out.as_ref(), CHAIN_N), chain.expected());
}

// ── Runtime integration hardware tests ───────────────────────────────────

#[test]
fn factory_registered_and_resolves_metal_device() {
    let _dev = require_metal_device();
    let spec = DeviceSpec::metal(0);
    let device = DEVICE_FACTORIES.device(&spec, svod_device::registry::registry()).expect("resolve METAL:0");
    assert_eq!(device.device, spec);
    assert_eq!(device.base_device_key(), "METAL");
}

#[test]
fn compiler_emits_loadable_bytes_with_launch_dims() {
    let dev = require_metal_device();
    let device = create_metal_device(svod_device::registry::registry(), 0).unwrap();
    let kernel = device.require_kernel().unwrap();
    let compiled = kernel.compiler.compile(&vadd_spec()).expect("compile MSL");
    assert!(compiled.src.is_none() && !compiled.bytes.is_empty());
    validate_metallib(&compiled.bytes, "vadd").unwrap();
    let program = create_metal_program(&dev, &compiled).expect("load compiled kernel");
    assert_eq!(program.name(), "vadd");

    let mut broken = vadd_spec();
    broken.src = "kernel void vadd() { nonsense }".into();
    assert!(kernel.compiler.compile(&broken).is_err(), "MSL diagnostics must fail the compile stage");
}

#[test]
fn compiler_identity_is_stable_and_backend_specific() {
    let _dev = require_metal_device();
    let (_, first) = create_metal_codegen(0).unwrap();
    let (_, second) = create_metal_codegen(0).unwrap();
    assert_eq!(first.cache_key(), second.cache_key());
    assert!(first.cache_key().starts_with("metal:"), "{}", first.cache_key());
    let (_, cpu) = svod_cpu::create_cpu_codegen(svod_cpu::CpuBackend::Clang).unwrap();
    assert_ne!(first.cache_key(), cpu.cache_key());
    assert_eq!(first.compile(&vadd_spec()).unwrap().bytes, second.compile(&vadd_spec()).unwrap().bytes);
}

#[test]
fn runtime_factory_rejects_empty_bytes_and_bad_abi() {
    let dev = require_metal_device();
    let device = create_metal_device(svod_device::registry::registry(), 0).unwrap();
    let kernel = device.require_kernel().unwrap();
    let mut compiled = kernel.compiler.compile(&vadd_spec()).unwrap();
    compiled.bytes.clear();
    let Err(error) = create_metal_program(&dev, &compiled) else { panic!("empty bytes must be rejected") };
    assert!(format!("{error}").contains("empty metallib bytes"), "{error}");

    let mut compiled = kernel.compiler.compile(&vadd_spec()).unwrap();
    compiled.buf_count = 2;
    let Err(error) = create_metal_program(&dev, &compiled) else { panic!("ABI projection mismatch must be rejected") };
    assert!(matches!(error, Error::ProgramAbiMismatch { .. }), "{error:?}");
}

#[test]
fn metal_spec_round_trips_through_registry_parse() {
    let _dev = require_metal_device();
    assert_eq!(DeviceSpec::parse("METAL:1").unwrap(), DeviceSpec::metal(1));
    assert_eq!(DeviceSpec::metal(0).base_type(), "METAL");
    // Standalone registry without register() does not know METAL until registered.
    let fresh = DeviceRegistry::new();
    assert!(fresh.parse_spec("METAL:0").is_err());
}

#[test]
fn device_installs_indirect_command_buffer_graphs() {
    let dev = require_metal_device();
    let device = create_metal_device(svod_device::registry::registry(), 0).unwrap();
    let kernel = device.require_kernel().unwrap();
    let factory = kernel.graph.clone().expect("Metal devices graph static plans");
    let compiled = kernel.compiler.compile(&vadd_spec()).unwrap();
    let program = create_metal_program(&dev, &compiled).unwrap();
    let alloc = MetalAllocator::new(0).unwrap();
    let spec = BufferSpec::default();
    let buffers: Vec<_> = (0..3).map(|_| alloc._alloc(&AllocSpec::bytes(256, spec), true).unwrap()).collect();
    let pointers: Vec<u64> = buffers.iter().map(|buffer| buffer.device_address(0).unwrap()).collect();
    let kernel = GraphKernel {
        program: program.as_ref(),
        buffers: pointers,
        vals: vec![],
        global_size: Some([2, 1, 1]),
        local_size: Some([32, 1, 1]),
        deps: vec![],
    };
    let graph = factory(&[kernel]).unwrap().expect("static Metal chain is graphable");
    graph.replay(&[], &[]).unwrap();
    dev.synchronize().unwrap();
}

// ── Tensor profiling hardware test ─────────────────────────────────────

#[test]
fn metal_profile_reports_pipeline_limits() {
    let _dev = require_metal_device();
    svod_dtype::default_device::with_default_device(DeviceSpec::metal(0), || {
        let config = PrepareConfig::from_env();
        let a = Tensor::randn(&[128, 128]).unwrap().cast(DType::Float16);
        let b = Tensor::randn(&[128, 128]).unwrap().cast(DType::Float16);
        a.realize_with(&config).unwrap();
        b.realize_with(&config).unwrap();
        let c = a.matmul_with().other(&b).dtype(DType::Float32).call().unwrap();
        let plan = c.prepare_with(&config).unwrap();
        let report = plan.profile(&ProfileOptions::default()).unwrap();

        let kernels: Vec<_> = report.stages.iter().flat_map(|stage| &stage.kernels).collect();
        assert!(!kernels.is_empty());
        for kernel in &kernels {
            let resources = kernel.static_info.as_ref().and_then(|info| info.resources).expect("static resources");
            assert_eq!(resources.wave_size, 32, "{}", kernel.kernel.entry_point);
            assert!(resources.occupancy.is_some_and(|occ| occ > 0.0 && occ <= 1.0), "{}", kernel.kernel.entry_point);
            assert_eq!((resources.vgprs, resources.sgprs, resources.scratch_bytes), (None, None, None));
            assert!(kernel.gpu_start_ns.is_some(), "{} has GPU stamps", kernel.kernel.entry_point);
        }
        let table = report.render_table();
        for column in ["VGPR", "LDS", "occ%"] {
            assert!(table.contains(column), "{table}");
        }
    });
}
