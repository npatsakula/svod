//! Arch- and privilege-conditional CUDA hardware tests (`libtest-mimic`).
//!
//! Fails loudly if no CUDA GPU is present; marks individual sub-tests as
//! honestly `ignored` when the detected GPU lacks Hopper TMA (`sm_90+`),
//! Ampere BF16 MMA (`sm_80+`), or privileged CUPTI hardware counter access.

use std::process::ExitCode;
use std::sync::Arc;

use libtest_mimic::{Arguments, Failed, Trial};
use ndarray::{Array1, Array2, Array4};
use svod_cpu::CpuBackend;
use svod_cuda::{CudaAllocator, CudaGraph, CudaProgram, has_devices, resolve_cuda_arch};
use svod_device::allocator::{AllocSpec, Allocator, BufferSpec, Storage};
use svod_device::device::{AbiParamDescriptor, AbiParamKind, GraphKernel, Program};
use svod_device::error::Error;
use svod_device::profile::{CudaCounter, PmcCounter};
use svod_dtype::{DType, DeviceSpec, ScalarDType};
use svod_ir::{AddrSpace, ConstValue, TensorMap, TensorMapSwizzle};
use svod_schedule::optimizer::{HeuristicsConfig, Opt, OptArg, OptOps, OptStrategy, OptimizerConfig, TcSelect};
use svod_tensor::{PrepareConfig, Tensor};

const TMA_PTX: &str = r#"
.version 8.4
.target sm_90a
.address_size 64

.visible .entry tma_tile(
	.param .u64 tma_tile_param_0,
	.param .align 64 .b8 tma_tile_param_1[128],
	.param .u64 tma_tile_param_2
)
{
	.reg .pred 	%p<3>;
	.reg .b32 	%r<5>;
	.reg .b64 	%rd<9>;
	.shared .align 128 .b8 tile[512];
	.shared .align 8 .b64 bar;

	mov.u32 	%r1, %tid.x;
	setp.eq.u32 	%p1, %r1, 0;
	@%p1 mbarrier.init.shared::cta.b64 	[bar], 1;
	@%p1 fence.proxy.async.shared::cta;
	bar.sync 	0;
	@!%p1 bra 	$L_wait;
	mov.b64 	%rd1, tma_tile_param_1;
	cvta.param.u64 	%rd2, %rd1;
	mov.b32 	%r2, 16;
	mov.b32 	%r3, 8;
	mbarrier.arrive.expect_tx.shared::cta.b64 	_, [bar], 512;
	cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [tile], [%rd2, {%r2, %r3}], [bar];
$L_wait:
	mbarrier.try_wait.parity.shared::cta.b64 	%p2, [bar], 0;
	@!%p2 bra 	$L_wait;
	ld.param.u64 	%rd3, [tma_tile_param_2];
	cvta.to.global.u64 	%rd4, %rd3;
	mul.wide.u32 	%rd5, %r1, 4;
	mov.u64 	%rd6, tile;
	add.s64 	%rd7, %rd6, %rd5;
	ld.shared.b32 	%r4, [%rd7];
	add.s64 	%rd8, %rd4, %rd5;
	st.global.b32 	[%rd8], %r4;
	ret;
}
"#;

const VADD_PTX: &str = r#"
.version 7.0
.target sm_75
.address_size 64

.visible .entry vadd(
	.param .u64 vadd_param_0,
	.param .u64 vadd_param_1,
	.param .u64 vadd_param_2
)
{
	.reg .f32 	%f<4>;
	.reg .b32 	%r<5>;
	.reg .b64 	%rd<10>;

	ld.param.u64 	%rd1, [vadd_param_0];
	ld.param.u64 	%rd2, [vadd_param_1];
	ld.param.u64 	%rd3, [vadd_param_2];
	mov.u32 	%r1, %ctaid.x;
	mov.u32 	%r2, %ntid.x;
	mov.u32 	%r3, %tid.x;
	mad.lo.s32 	%r4, %r1, %r2, %r3;
	mul.wide.s32 	%rd4, %r4, 4;
	cvta.to.global.u64 	%rd5, %rd2;
	add.s64 	%rd6, %rd5, %rd4;
	ld.global.f32 	%f1, [%rd6];
	cvta.to.global.u64 	%rd7, %rd3;
	add.s64 	%rd8, %rd7, %rd4;
	ld.global.f32 	%f2, [%rd8];
	add.f32 	%f3, %f1, %f2;
	cvta.to.global.u64 	%rd9, %rd1;
	add.s64 	%rd9, %rd9, %rd4;
	st.global.f32 	[%rd9], %f3;
	ret;
}
"#;

fn storage_abi(slot: usize) -> AbiParamDescriptor {
    AbiParamDescriptor { slot, kind: AbiParamKind::Storage(AddrSpace::Global), dtype: DType::Float32, name: None }
}

fn tma_tile_abi() -> Vec<AbiParamDescriptor> {
    let map = TensorMap::new(0, ScalarDType::Float32, [64, 32], [16, 8], TensorMapSwizzle::None).unwrap();
    vec![
        storage_abi(0),
        AbiParamDescriptor { slot: 1, kind: AbiParamKind::TensorMap(map), dtype: DType::Float32, name: None },
        storage_abi(2),
    ]
}

fn tma_tile_of(src: &[f32]) -> Vec<f32> {
    (0..128).map(|i| src[(8 + i / 16) * 64 + 16 + i % 16]).collect()
}

fn f32_bytes(values: &[f32]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(values.as_ptr().cast::<u8>(), std::mem::size_of_val(values)) }
}

fn upload(alloc: &CudaAllocator, values: &[f32]) -> Box<dyn Storage> {
    let buf = alloc._alloc(&AllocSpec::bytes(std::mem::size_of_val(values), BufferSpec::default()), false).unwrap();
    alloc._copyin(buf.as_ref(), 0, f32_bytes(values)).unwrap();
    buf
}

fn download(alloc: &CudaAllocator, buf: &dyn Storage, count: usize) -> Vec<f32> {
    let mut raw = vec![0u8; count * size_of::<f32>()];
    alloc._copyout(&mut raw, buf, 0).unwrap();
    raw.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect()
}

fn device_ptr(buf: &dyn Storage) -> u64 {
    buf.device_address(0).expect("CUDA storage has a device address")
}

fn assert_all_close(actual: &[f32], expected: &[f32], tol: f32) {
    assert_eq!(actual.len(), expected.len());
    for (i, (&a, &e)) in actual.iter().zip(expected).enumerate() {
        assert!((a - e).abs() <= tol, "mismatch at {i}: got {a}, expected {e} (tol {tol})");
    }
}

fn replay_reencodes_tensor_maps() {
    let alloc = CudaAllocator::new(0).unwrap();
    let program = CudaProgram::load_ptx(Arc::clone(&alloc.dev), TMA_PTX.as_bytes(), "tma_tile", &tma_tile_abi())
        .expect("JIT of the TMA kernel");
    let values = |seed: f32| (0..64 * 32 + 4).map(|i| seed + i as f32).collect::<Vec<_>>();
    let (src_a, src_b) = (values(0.0), values(10_000.0));
    let (src_a_buf, src_b_buf) = (upload(&alloc, &src_a), upload(&alloc, &src_b));
    let (dst_a, dst_b) = (upload(&alloc, &[0.0; 128]), upload(&alloc, &[0.0; 128]));
    let kernel = GraphKernel {
        program: &program,
        buffers: vec![device_ptr(src_a_buf.as_ref()), device_ptr(dst_a.as_ref())],
        vals: vec![],
        global_size: Some([1, 1, 1]),
        local_size: Some([128, 1, 1]),
        deps: vec![],
    };
    let (grid, block) = (kernel.global_size, kernel.local_size);
    unsafe { program.execute(&kernel.buffers, &[], grid, block, true) }.unwrap();
    assert_eq!(download(&alloc, dst_a.as_ref(), 128), tma_tile_of(&src_a));

    alloc._copyin(dst_a.as_ref(), 0, &[0; 512]).unwrap();
    let graph = CudaGraph::capture(Arc::clone(&alloc.dev), std::slice::from_ref(&kernel))
        .unwrap()
        .expect("TMA kernels are graphable");
    graph.replay(&[], &[]).unwrap();
    assert_eq!(download(&alloc, dst_a.as_ref(), 128), tma_tile_of(&src_a));

    let src_b_ptr = device_ptr(src_b_buf.as_ref());
    graph.replay(&[src_b_ptr, device_ptr(dst_b.as_ref())], &[]).unwrap();
    assert_eq!(download(&alloc, dst_b.as_ref(), 128), tma_tile_of(&src_b));
    assert_eq!(download(&alloc, dst_a.as_ref(), 128), tma_tile_of(&src_a), "the captured output is untouched");

    let view = src_b_ptr + 16;
    graph.replay(&[view, device_ptr(dst_b.as_ref())], &[]).unwrap();
    assert_eq!(download(&alloc, dst_b.as_ref(), 128), tma_tile_of(&src_b[4..]));

    let misaligned = src_b_ptr + 4;
    let error = graph.replay(&[misaligned, device_ptr(dst_b.as_ref())], &[]).unwrap_err();
    assert!(matches!(error, Error::MisalignedTensorMapAddress { slot: 1, address } if address == misaligned));
    let error =
        unsafe { program.execute(&[misaligned, device_ptr(dst_b.as_ref())], &[], grid, block, true) }.unwrap_err();
    assert!(matches!(error, Error::MisalignedTensorMapAddress { slot: 1, .. }), "{error:?}");

    alloc._copyin(dst_a.as_ref(), 0, &[0; 512]).unwrap();
    graph.replay(&[], &[]).unwrap();
    assert_eq!(download(&alloc, dst_a.as_ref(), 128), tma_tile_of(&src_a));
}

fn plan_context_captures_hardware_counters() {
    let alloc = CudaAllocator::new(0).unwrap();
    let vadd_abi = [storage_abi(0), storage_abi(1), storage_abi(2)];
    let program = CudaProgram::load_ptx(Arc::clone(&alloc.dev), VADD_PTX.as_bytes(), "vadd", &vadd_abi).unwrap();
    let ctx = program.new_exec_context().unwrap().expect("CUDA mints a plan context");
    const N: usize = 1 << 16;
    const BLOCK: usize = 32;
    let ones = vec![1.0f32; N];
    let (a, out) = (upload(&alloc, &ones), upload(&alloc, &vec![0.0; N]));

    let counters = ctx.pmc_default();
    assert!(counters.contains(&PmcCounter::Cuda(CudaCounter::SmWarpsLaunched)));
    ctx.set_pmc(&counters).unwrap();
    let handle = unsafe {
        ctx.dispatch(
            &program,
            &[device_ptr(out.as_ref()), device_ptr(a.as_ref()), device_ptr(a.as_ref())],
            &[],
            Some([N / BLOCK, 1, 1]),
            Some([BLOCK, 1, 1]),
            true,
        )
    }
    .unwrap()
    .expect("profiled dispatch stamps");
    ctx.synchronize().unwrap();

    let set = handle.counters().expect("armed dispatch reports counters");
    let warps = set.values[&PmcCounter::Cuda(CudaCounter::SmWarpsLaunched)];
    assert_eq!(warps, (N / 32) as u64, "one warp per 32 threads of the launch");
    for counter in [CudaCounter::SmCyclesActive, CudaCounter::SmspInstExecuted, CudaCounter::DramBytes] {
        assert!(set.values[&PmcCounter::Cuda(counter)] > 0, "{counter:?} came back zero for a live kernel");
    }
    assert_eq!(set.values[&PmcCounter::Cuda(CudaCounter::SmPipeTensorCyclesActive)], 0);

    ctx.set_pmc(&[]).unwrap();
    let plain = unsafe {
        ctx.dispatch(
            &program,
            &[device_ptr(out.as_ref()), device_ptr(a.as_ref()), device_ptr(a.as_ref())],
            &[],
            Some([N / BLOCK, 1, 1]),
            Some([BLOCK, 1, 1]),
            true,
        )
    }
    .unwrap()
    .expect("profiled dispatch stamps");
    ctx.synchronize().unwrap();
    assert!(plain.counters().is_none(), "a disarmed dispatch reports no counters");
    assert_eq!(download(&alloc, out.as_ref(), N)[0], 2.0, "the counted kernel still computed");
}

fn matmul_cuda_tensor_core_matches_reference(in_dtype: DType, out_dtype: DType, tc_index: usize, intrinsic: &str) {
    svod_dtype::default_device::with_default_device(DeviceSpec::cuda(0), || {
        let size = 64;
        let a_nd = Array2::from_shape_fn((size, size), |(m, k)| ((m * 7 + k) % 7) as f32 - 3.0);
        let b_nd = Array2::from_shape_fn((size, size), |(k, n)| ((k * 5 + n) % 5) as f32 - 2.0);
        let a = Tensor::from_ndarray(&a_nd).cast(in_dtype.clone());
        let b = Tensor::from_ndarray(&b_nd).cast(in_dtype);
        let heuristics = HeuristicsConfig::builder().tc_select(TcSelect::Index(tc_index)).matvec_enabled(false).build();
        let optimizer = OptimizerConfig::builder().strategy(OptStrategy::Heuristic).heuristics(heuristics).build();
        let mut config = PrepareConfig::from_env();
        config.optimizer = optimizer;

        let build = || a.matmul_with().other(&b).dtype(out_dtype.clone()).call().unwrap();
        let plan = build().prepare_with(&config).unwrap();
        let mma = format!("@llvm.nvvm.mma.{intrinsic}(");
        assert!(
            plan.kernels().any(|kernel| kernel.code.contains(&mma)),
            "the prepared plan must carry {mma}:\n{}",
            plan.kernels().map(|kernel| kernel.code.as_str()).collect::<Vec<_>>().join("\n")
        );
        let c = build();
        assert_eq!(c.uop().dtype(), out_dtype);
        c.realize_with(&config).unwrap();
        let (actual, tolerance) = if out_dtype.is_float() {
            (c.as_vec::<f32>().unwrap(), 1e-3)
        } else {
            (c.as_vec::<i32>().unwrap().into_iter().map(|value| value as f32).collect(), 0.5)
        };
        let expected: Vec<f32> = a_nd.dot(&b_nd).iter().copied().collect();
        assert_all_close(&actual, &expected, tolerance);
    });
}

fn sdpa_scores_cuda_tc_warp_with_three_locals_matches_cpu() {
    let (b, h, t, d) = (8, 16, 256, 64);
    let sample = |seed: usize| {
        Array4::from_shape_fn((b, t, h, d), |(i, j, k, l)| {
            let x = (i * 7919 + j * 104729 + k * 1301 + l * 7 + seed * 31) % 997;
            (x as f32 / 498.5) - 1.0
        })
    };
    let key_lens: Vec<i32> = (0..b).map(|i| (t - (i * t) / (2 * b)) as i32).collect();
    let run = |device: DeviceSpec, inputs: &PrepareConfig, config: &PrepareConfig| -> Vec<f32> {
        svod_dtype::default_device::with_default_device(device, || {
            let realized = |x: Tensor| {
                x.realize_with(inputs).unwrap();
                x
            };
            let heads = |seed: usize| {
                realized(Tensor::from_ndarray(&sample(seed)).cast(DType::Float16)).try_permute(&[0, 2, 1, 3]).unwrap()
            };
            let (q, k) = (heads(1), heads(2));
            let lens =
                realized(Tensor::from_ndarray(&Array1::from(key_lens.clone()))).try_reshape([b, 1, 1, 1]).unwrap();
            let range = Tensor::arange(t as i64, None, None).unwrap().try_reshape([1usize, 1, 1, t]).unwrap();
            let keep = range.try_ge(&lens).unwrap().logical_not().unwrap();
            let kt = k.try_transpose(-1, -2).unwrap();
            let scores = q.matmul_with().other(&kt).dtype(DType::Float32).call().unwrap();
            let scores = scores.try_mul(Tensor::const_(0.125f64, DType::Float32)).unwrap();
            let out =
                scores.where_(&keep, Tensor::const_(ConstValue::min(ScalarDType::Float32), DType::Float32)).unwrap();
            out.realize_with(config).unwrap();
            out.as_vec::<f32>().unwrap()
        })
    };

    let cpu = PrepareConfig::for_cpu_backend(CpuBackend::Llvm);
    let expected = run(DeviceSpec::cpu(), &cpu, &cpu);
    let swap = |axis: usize, other_axis: usize| Opt::new(OptOps::SWAP, Some(axis), OptArg::Swap { other_axis });
    let plan = vec![
        Opt::new(OptOps::TC, Some(0), OptArg::TensorCore { tc_select: -1, opt_level: 0, use_tc: 1 }),
        Opt::upcast(3, 4),
        Opt::upcast(2, 4),
        swap(2, 3),
        Opt::new(OptOps::UNROLL, Some(0), OptArg::Int(0)),
        Opt::upcast(2, 2),
        Opt::local(2, 2),
        Opt::local(1, 2),
        Opt::local(2, 2),
        swap(0, 1),
    ];
    let config = PrepareConfig::from_env();
    let optimizer = OptimizerConfig::builder().strategy(OptStrategy::Heuristic).opts_to_apply(plan).build();
    let mut forced = config.clone();
    forced.optimizer = optimizer;
    let actual = run(DeviceSpec::cuda(0), &config, &forced);
    assert_all_close(&actual, &expected, 1e-2);
}

const TRIAL_NAMES: &[&str] = &[
    "replay_reencodes_tensor_maps",
    "plan_context_captures_hardware_counters",
    "matmul_cuda_tensor_core::f16",
    "matmul_cuda_tensor_core::bf16",
    "matmul_cuda_tensor_core::int8",
    "sdpa_scores_cuda_tc_warp_with_three_locals_matches_cpu",
];

fn ignored_trial(name: &str, reason: impl Into<String>) -> Trial {
    let reason = reason.into();
    Trial::test(name, move || Err(Failed::from(reason))).with_ignored_flag(true)
}

fn trial_if(name: &str, supported: bool, reason: impl Into<String>, f: impl FnOnce() + Send + 'static) -> Trial {
    if supported {
        Trial::test(name, move || {
            f();
            Ok::<(), Failed>(())
        })
    } else {
        ignored_trial(name, reason)
    }
}

fn main() -> ExitCode {
    let args = Arguments::from_args();
    if args.list {
        let trials = TRIAL_NAMES.iter().map(|name| svod_conformance::list_trial(*name)).collect();
        return libtest_mimic::run(&args, trials).exit_code();
    }

    svod_cpu::register();
    svod_cuda::register();
    if !has_devices() {
        let reason = "CUDA hardware tests require a live NVIDIA GPU (`hw-tests`)";
        if std::env::var("SVOD_ALLOW_UNAVAILABLE_HW").as_deref() == Ok("1") {
            let trials = TRIAL_NAMES.iter().map(|name| ignored_trial(name, reason)).collect();
            return libtest_mimic::run(&args, trials).exit_code();
        }
        eprintln!("{reason}");
        return ExitCode::FAILURE;
    }
    let arch = resolve_cuda_arch(0).expect("CUDA device 0 arch");
    let alloc = CudaAllocator::new(0).expect("CUDA allocator");
    let has_tma = alloc.dev.limits().tensor_map_access;
    let has_bf16_mma = arch.has_bf16_mma();
    let vadd_abi = [storage_abi(0), storage_abi(1), storage_abi(2)];
    let has_pmc = CudaProgram::load_ptx(Arc::clone(&alloc.dev), VADD_PTX.as_bytes(), "vadd", &vadd_abi)
        .ok()
        .and_then(|p| p.new_exec_context().ok().flatten())
        .is_some_and(|ctx| ctx.pmc_available());

    let trials = vec![
        trial_if(
            "replay_reencodes_tensor_maps",
            has_tma,
            format!("CUDA device ({arch}) does not support Hopper TMA tensor maps"),
            replay_reencodes_tensor_maps,
        ),
        trial_if(
            "plan_context_captures_hardware_counters",
            has_pmc,
            "CUPTI hardware performance counters are unavailable or require elevated privileges",
            plan_context_captures_hardware_counters,
        ),
        trial_if(
            "matmul_cuda_tensor_core::f16",
            has_bf16_mma,
            format!("CUDA device ({arch}) does not support Ampere+ MMA instructions"),
            || {
                matmul_cuda_tensor_core_matches_reference(
                    DType::Float16,
                    DType::Float32,
                    0,
                    "m16n8k16.row.col.f32.f32",
                );
            },
        ),
        trial_if(
            "matmul_cuda_tensor_core::bf16",
            has_bf16_mma,
            format!("CUDA device ({arch}) does not support Ampere+ BF16 MMA instructions"),
            || {
                matmul_cuda_tensor_core_matches_reference(DType::BFloat16, DType::Float32, 1, "m16n8k16.row.col.bf16");
            },
        ),
        trial_if(
            "matmul_cuda_tensor_core::int8",
            has_bf16_mma,
            format!("CUDA device ({arch}) does not support Ampere+ INT8 MMA instructions"),
            || {
                matmul_cuda_tensor_core_matches_reference(
                    DType::Int8,
                    DType::Int32,
                    5,
                    "m16n8k32.row.col.satfinite.s8",
                );
            },
        ),
        trial_if(
            "sdpa_scores_cuda_tc_warp_with_three_locals_matches_cpu",
            has_bf16_mma,
            format!("CUDA device ({arch}) does not support Ampere+ MMA instructions"),
            sdpa_scores_cuda_tc_warp_with_three_locals_matches_cpu,
        ),
    ];
    libtest_mimic::run(&args, trials).exit_code()
}
