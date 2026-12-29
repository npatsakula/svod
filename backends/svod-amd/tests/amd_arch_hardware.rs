//! Arch- and queue-mode-conditional AMD GPU hardware tests (`libtest-mimic`).
//!
//! Fails loudly if no AMD GPU is present; marks individual sub-tests as
//! honestly `ignored` when the detected AMD GPU does not match the required
//! architecture (`gfx1151` padded WMMA, CDNA MFMA) or queue mode (AQL).

use std::process::ExitCode;

use libtest_mimic::{Arguments, Failed, Trial};
use ndarray::Array2;
use svod_amd::allocator::AmdAllocator;
use svod_amd::compile::{compile_ir_to_amd_object, has_amdgpu_target};
use svod_amd::device::{AqlScratchDesc, alloc_scratch};
use svod_amd::program::AmdProgram;
use svod_amd::queue::AmdComputeQueue;
use svod_amd::signal::SignalPool;
use svod_device::allocator::{AllocSpec, Allocator, BufferSpec};
use svod_device::device::{AbiParamDescriptor, AbiParamKind, Program};
use svod_dtype::{AddrSpace, AmdArch, DType, DeviceSpec};
use svod_schedule::{BeamConfig, HeuristicsConfig, OptStrategy, OptimizerConfig, TcOptLevel, TcSelect};
use svod_tensor::{PrepareConfig, Tensor};

fn global_f32_buffer_abi() -> [AbiParamDescriptor; 1] {
    [AbiParamDescriptor { slot: 0, kind: AbiParamKind::Storage(AddrSpace::Global), dtype: DType::Float32, name: None }]
}

fn ensure_hw_signal_pool(alloc: &AmdAllocator) {
    if alloc.dev.core().signal_pool().is_none() {
        alloc.dev.core().install_signal_pool(SignalPool::new(alloc, 64).expect("signal pool"));
    }
}

fn set_aql_scratch_round_trips_through_gart() {
    let alloc = AmdAllocator::new(0).expect("open AMD:0 allocator");
    let q = AmdComputeQueue::create(&alloc).expect("create compute queue");
    assert!(!q.is_pm4(), "set_aql_scratch requires an AQL queue");
    let (va, size, tmpring, _rounded, handle, desc) =
        alloc_scratch(alloc.dev.core().iface(), &alloc.dev.node, &alloc.dev.arch, 256).expect("alloc scratch");
    assert_ne!(desc, AqlScratchDesc::default(), "every AQL arch must synthesize a descriptor");
    q.set_aql_scratch(&desc);
    assert_eq!(q.read_aql_scratch(), desc, "the GART descriptor must match what we wrote");
    assert_eq!((desc.backing_va, desc.tmpring_size), (va, tmpring));
    alloc.dev.core().iface().free_raw(va, size, handle);
}

fn aql_timeline_stress_probe() {
    const STORE_ONE_IR: &str = r#"target triple = "amdgcn-amd-amdhsa"
define amdgpu_kernel void @aql_stress(ptr noalias %buf0) #0 {
  store float 1.0, ptr %buf0
  ret void
}
attributes #0 = { alwaysinline nounwind "amdgpu-flat-work-group-size"="1,64" }
"#;
    assert!(has_amdgpu_target(), "hw-tests requires clang built with --target=amdgcn-amd-amdhsa");
    let alloc = AmdAllocator::new(0).expect("open AMD:0 allocator");
    ensure_hw_signal_pool(&alloc);
    let bytes = compile_ir_to_amd_object(STORE_ONE_IR, alloc.dev.arch).expect("clang amdgcn compile");
    let program =
        AmdProgram::load(alloc.dev.clone(), &alloc, &bytes, "aql_stress", &global_f32_buffer_abi()).expect("load");
    let storage = alloc._alloc(&AllocSpec::bytes(4, BufferSpec::default()), false).expect("probe buffer");
    let gpu = storage.device_address(0).expect("probe gpu va");
    let context = program.new_exec_context().expect("context").expect("AMD context");
    let dispatch =
        |profile| unsafe { context.dispatch(&program, &[gpu], &[], Some([1, 1, 1]), Some([1, 1, 1]), profile) };

    for _ in 0..2_000 {
        dispatch(false).expect("asynchronous AQL dispatch");
    }
    context.synchronize().expect("asynchronous AQL drain");

    for _ in 0..128 {
        dispatch(false).expect("synchronous AQL dispatch");
        context.synchronize().expect("synchronous AQL drain");
    }

    for _ in 0..4 {
        let timestamps = (0..32)
            .map(|_| dispatch(true).expect("profiled AQL dispatch").expect("timestamp handle"))
            .collect::<Vec<_>>();
        context.synchronize().expect("profiled AQL drain");
        for timestamp in timestamps {
            let (start, end) = timestamp.timestamps_ns().expect("AQL PM4 timestamps");
            assert!(end > start, "end ts ({end}) must exceed start ts ({start})");
        }
    }

    let mut raw = [0u8; 4];
    alloc._copyout(&mut raw, storage.as_ref(), 0).expect("readback");
    assert_eq!(f32::from_le_bytes(raw), 1.0);
}

fn matmul_m5_gfx1151_padded_wmma_amd() {
    svod_dtype::default_device::with_default_device(DeviceSpec::amd(0), || {
        let a_data = (0..5 * 16).map(|i| (i as f32 % 11.0 - 5.0) * 0.125).collect::<Vec<_>>();
        let b_data = (0..16 * 16).map(|i| (i as f32 % 13.0 - 6.0) * 0.0625).collect::<Vec<_>>();
        let expected = (0..5)
            .flat_map(|m| {
                let a_data = &a_data;
                let b_data = &b_data;
                (0..16).map(move |n| (0..16).map(|k| a_data[m * 16 + k] * b_data[k * 16 + n]).sum::<f32>())
            })
            .collect::<Vec<_>>();

        let a = Tensor::from_slice(&a_data).try_reshape([5, 16]).unwrap().cast(DType::Float16);
        let b = Tensor::from_slice(&b_data).try_reshape([16, 16]).unwrap().cast(DType::Float16);
        let heuristics = HeuristicsConfig::builder()
            .tc_opt(TcOptLevel::Padded)
            .tc_select(TcSelect::Index(0))
            .matvec_enabled(false)
            .build();
        let optimizer = OptimizerConfig::builder().strategy(OptStrategy::Heuristic).heuristics(heuristics).build();
        let config = PrepareConfig::from(optimizer);
        let c = a.matmul_with().other(&b).dtype(DType::Float32).call().expect("tensor matmul");

        let plan = c.prepare_with(&config).expect("prepare padded WMMA on AMD:0");
        assert!(
            plan.kernels().any(|kernel| kernel.code.contains("llvm.amdgcn.wmma.f32.16x16x16.f16")),
            "prepared plan must contain gfx11 f16-to-f32 WMMA before execution"
        );

        plan.execute().expect("dispatch padded WMMA");
        let output = plan.output_buffer().expect("matmul output buffer");
        output.synchronize().expect("synchronize padded WMMA immediately after dispatch");
        let mut actual = vec![0.0f32; 5 * 16];
        output
            .copyout(unsafe {
                std::slice::from_raw_parts_mut(
                    actual.as_mut_ptr().cast::<u8>(),
                    actual.len() * std::mem::size_of::<f32>(),
                )
            })
            .expect("copy padded WMMA output to host");

        for (i, (&actual, &expected)) in actual.iter().zip(&expected).enumerate() {
            assert!(
                (actual - expected).abs() <= 2e-2,
                "mismatch at output {i}: GPU={actual}, CPU={expected}, diff={}",
                (actual - expected).abs()
            );
        }
    });
}

fn validate_mfma_square(size: usize, in_dtype: DType, intrinsic: &str, tol: f32) {
    let arch = svod_amd::resolve_amd_arch_from_topology(0).expect("AMD:0 arch");
    svod_dtype::default_device::with_default_device(DeviceSpec::amd(0), || {
        let a_data: Vec<f32> = (0..size * size).map(|x| ((x % 7) as f32) - 3.0).collect();
        let b_data: Vec<f32> = (0..size * size).map(|x| ((x % 5) as f32) - 2.0).collect();
        let a_nd = Array2::from_shape_vec((size, size), a_data).unwrap();
        let b_nd = Array2::from_shape_vec((size, size), b_data).unwrap();

        let beam = PrepareConfig::from(
            OptimizerConfig::builder()
                .strategy(OptStrategy::Beam { width: 2 })
                .beam(BeamConfig::builder().disable_cache(true).build())
                .build(),
        );
        let build = || {
            let a = Tensor::from_ndarray(&a_nd).cast(in_dtype.clone());
            let b = Tensor::from_ndarray(&b_nd).cast(in_dtype.clone());
            a.matmul_with().other(&b).dtype(DType::Float32).call().unwrap()
        };

        let probe = build();
        let plan = probe.prepare_with(&beam).expect("prepare should succeed");
        assert!(
            plan.prepared_kernels().iter().any(|k| k.kernel.code.contains(intrinsic)),
            "BEAM did not select {intrinsic} for a {in_dtype:?} {size}x{size} matmul on {arch}"
        );

        let c = build();
        c.realize_with(&beam).unwrap();
        let expected = a_nd.dot(&b_nd);
        for (i, (&got, &want)) in c.as_vec::<f32>().unwrap().iter().zip(expected.iter()).enumerate() {
            assert!((got - want).abs() <= tol, "index {i}: got {got}, want {want}");
        }
    });
}

const TRIAL_NAMES: &[&str] = &[
    "set_aql_scratch_round_trips_through_gart",
    "aql_timeline_stress_probe",
    "matmul_m5_gfx1151_padded_wmma_amd",
    "matmul_bf16_mfma_validated",
    "matmul_f16_mfma_validated",
    "matmul_fp8_mfma_validated",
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

    svod_amd::register();
    if !svod_amd::has_devices() {
        let reason = "AMD hardware tests require a supported AMD GPU (/dev/kfd + KFD topology)";
        if std::env::var("SVOD_ALLOW_UNAVAILABLE_HW").as_deref() == Ok("1") {
            let trials = TRIAL_NAMES.iter().map(|name| ignored_trial(name, reason)).collect();
            return libtest_mimic::run(&args, trials).exit_code();
        }
        eprintln!("{reason}");
        return ExitCode::FAILURE;
    }
    let arch = svod_amd::resolve_amd_arch_from_topology(0).expect("AMD:0 arch");
    let alloc = AmdAllocator::new(0).expect("open AMD:0 allocator");
    let is_aql = !AmdComputeQueue::will_use_pm4(alloc.dev.core());
    let is_gfx1151 = arch == AmdArch::Gfx1151;
    let is_cdna = arch.is_cdna();

    let trials = vec![
        trial_if(
            "set_aql_scratch_round_trips_through_gart",
            is_aql,
            format!("AMD device ({arch}) is configured for PM4 queues rather than AQL"),
            set_aql_scratch_round_trips_through_gart,
        ),
        trial_if(
            "aql_timeline_stress_probe",
            is_aql,
            format!("AMD device ({arch}) is configured for PM4 queues rather than AQL"),
            aql_timeline_stress_probe,
        ),
        trial_if(
            "matmul_m5_gfx1151_padded_wmma_amd",
            is_gfx1151,
            format!("padded gfx1151 WMMA test requires gfx1151 (detected {arch})"),
            matmul_m5_gfx1151_padded_wmma_amd,
        ),
        trial_if(
            "matmul_bf16_mfma_validated",
            is_cdna,
            format!("MFMA BF16 test requires a CDNA GPU (detected {arch})"),
            || {
                validate_mfma_square(512, DType::BFloat16, "llvm.amdgcn.mfma.f32.16x16x16bf16.1k", 1.0);
            },
        ),
        trial_if(
            "matmul_f16_mfma_validated",
            is_cdna,
            format!("MFMA F16 test requires a CDNA GPU (detected {arch})"),
            || {
                validate_mfma_square(512, DType::Float16, "llvm.amdgcn.mfma.f32.16x16x16f16", 1.0);
            },
        ),
        trial_if(
            "matmul_fp8_mfma_validated",
            is_cdna,
            format!("MFMA FP8 test requires a CDNA GPU (detected {arch})"),
            || {
                validate_mfma_square(128, DType::FP8E4M3, "llvm.amdgcn.mfma.f32.16x16x32.fp8.fp8", 1.0);
            },
        ),
    ];
    libtest_mimic::run(&args, trials).exit_code()
}
