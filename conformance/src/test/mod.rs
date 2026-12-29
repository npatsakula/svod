use enumset::EnumSet;
use svod_dtype::{DType, DeviceSpec, ScalarDType};
use svod_tensor::PrepareConfig;

use crate::{BackendCapabilities, DTypeSet, FeatureFlags, all_cases, default_atol, default_rtol};

#[test]
fn fp16_npu_matches_at_least_30_conformance_cases() {
    let caps = BackendCapabilities {
        device: DeviceSpec::cpu(),
        prepare_config: PrepareConfig::default(),
        reference_config: None,
        dtypes: DTypeSet::FP16_NPU,
        features: FeatureFlags::NONE,
        atol: default_atol,
        rtol: default_rtol,
        unsupported_cases: &[],
    };
    assert_eq!(caps.primary_float_dtype(), Some(DType::Float16));

    let matched = all_cases().into_iter().filter(|case| case.requires.check(&caps)).count();
    assert!(
        matched >= 30,
        "expected DTypeSet::FP16_NPU (with FeatureFlags::NONE) to match >= 30 conformance cases, got {matched}"
    );
}

#[test]
fn bf16_only_backend_matches_at_least_28_conformance_cases() {
    let caps = BackendCapabilities {
        device: DeviceSpec::cpu(),
        prepare_config: PrepareConfig::default(),
        reference_config: None,
        dtypes: DTypeSet::BF16,
        features: FeatureFlags::NONE,
        atol: default_atol,
        rtol: default_rtol,
        unsupported_cases: &[],
    };
    assert_eq!(caps.primary_float_dtype(), Some(DType::BFloat16));

    let matched = all_cases().into_iter().filter(|case| case.requires.check(&caps)).count();
    assert!(matched >= 28, "expected BF16-only backend to match >= 28 conformance cases, got {matched}");
}

#[test]
fn dtype_set_enum_set_roundtrips_all_scalar_variants() {
    let all = EnumSet::<ScalarDType>::all();
    let set = DTypeSet::from_enum_set(all);
    assert_eq!(set.as_enum_set(), all);

    for variant in all.iter() {
        let single = DTypeSet::from_enum_set(EnumSet::only(variant));
        assert_eq!(single.as_enum_set(), EnumSet::only(variant));
        assert!(set.contains_scalar(variant));
        assert!(set.contains_all(single));
        assert!(set.contains_any(single));
        assert!(!set.without(single).contains_scalar(variant));
    }

    let fp8 = DTypeSet::FP8;
    assert!(fp8.contains_scalar(ScalarDType::FP8E4M3));
    assert!(fp8.contains_scalar(ScalarDType::FP8E5M2));
    assert!(!fp8.contains_scalar(ScalarDType::Float32));
    assert!((DTypeSet::BF16 | DTypeSet::FP8).contains_all(DTypeSet::BF16 | DTypeSet::FP8E4M3));
}

#[test]
fn kernel_backend_all_preset_contains_expected_flags() {
    let all = FeatureFlags::KERNEL_BACKEND_ALL;
    assert!(all.contains(FeatureFlags::VIEWS));
    assert!(all.contains(FeatureFlags::DYNAMIC_SHAPES));
    assert!(all.contains(FeatureFlags::PROFILING));
    assert!(all.contains(FeatureFlags::REPLICATE));
    assert!(all.contains(FeatureFlags::MUTATING_INPUTS));
    assert!(all.contains(FeatureFlags::BITWISE));
    assert!(!all.contains(FeatureFlags::BAKED_WEIGHTS));
    assert!(!all.contains(FeatureFlags::COMPANION_FALLBACK));
}

#[test]
fn ignored_trial_is_marked_ignored_and_never_passes_when_forced() {
    let default_run = libtest_mimic::run(
        &libtest_mimic::Arguments { quiet: true, ..Default::default() },
        vec![crate::runner::ignored_trial("demo::case", "skipped: missing hardware")],
    );
    assert_eq!(default_run.num_ignored, 1);
    assert_eq!(default_run.num_passed, 0);

    let forced_run = libtest_mimic::run(
        &libtest_mimic::Arguments { ignored: true, quiet: true, ..Default::default() },
        vec![crate::runner::ignored_trial("demo::case", "skipped: missing hardware")],
    );
    assert_eq!(forced_run.num_failed, 1, "forced ignored trial must fail rather than report fake ok");
    assert_eq!(forced_run.num_passed, 0);
}

#[test]
fn fp16_parameterized_cases_execute_cleanly() {
    let caps = BackendCapabilities {
        device: DeviceSpec::cpu(),
        prepare_config: PrepareConfig::for_cpu_backend(svod_runtime::CpuBackend::Clang),
        reference_config: Some(PrepareConfig::for_cpu_backend(svod_runtime::CpuBackend::Llvm)),
        dtypes: DTypeSet::FP16_NPU,
        features: FeatureFlags::VIEWS | FeatureFlags::MUTATING_INPUTS | FeatureFlags::REPLICATE,
        atol: default_atol,
        rtol: default_rtol,
        unsupported_cases: &[],
    };
    let selected = [
        "storage::zero_init_fresh_and_recycled",
        "storage::buffer_transfer_and_overlap",
        "storage::cross_device_cpu_roundtrip",
        "activations::softmax_last_axis",
        "reduce::sum_multi_axis_keepdim",
        "matmul_conv::linear_with_bias",
        "blocks::repeated_residual_norm_shared_scalar",
        "blocks::multi_branch_avg_pool",
        "plan::repeated_execute_mutating_inputs",
        "plan::replicate_concurrent_2_threads",
        "plan::symbolic_shape_declined_cleanly",
    ];
    svod_dtype::default_device::with_default_device(DeviceSpec::cpu(), || {
        for case in all_cases() {
            if selected.contains(&case.name.as_ref()) {
                assert!(case.requires.check(&caps), "case {} should match FP16_NPU caps", case.name);
                (case.run)(&caps).unwrap_or_else(|e| panic!("FP16 case {} failed: {e}", case.name));
            }
        }
    });
}

#[cfg(feature = "onnx")]
#[test]
fn onnx_effective_dtypes_handles_kernel_and_companion_backends() {
    let metal_caps = BackendCapabilities {
        device: DeviceSpec::metal(0),
        prepare_config: PrepareConfig::default(),
        reference_config: None,
        dtypes: DTypeSet::METAL_ALL,
        features: FeatureFlags::KERNEL_BACKEND_ALL,
        atol: default_atol,
        rtol: default_rtol,
        unsupported_cases: &[],
    };
    let metal_dts = crate::onnx::effective_onnx_dtypes(&metal_caps);
    assert!(metal_dts.contains(&ScalarDType::Float32));
    assert!(!metal_dts.contains(&ScalarDType::Float64));

    let npu_caps = BackendCapabilities {
        device: DeviceSpec::indexed("ANE", 0),
        prepare_config: PrepareConfig::default(),
        reference_config: None,
        dtypes: DTypeSet::F16 | DTypeSet::F32 | DTypeSet::BOOL,
        features: FeatureFlags::COMPANION_FALLBACK,
        atol: default_atol,
        rtol: default_rtol,
        unsupported_cases: &[],
    };
    let npu_dts = crate::onnx::effective_onnx_dtypes(&npu_caps);
    assert!(npu_dts.contains(&ScalarDType::Float16));
    assert!(npu_dts.contains(&ScalarDType::Int64), "companion fallback allows auxiliary int64 ops");
    assert!(!npu_dts.contains(&ScalarDType::Float64), "f64 stays skipped when not advertised");
}

#[cfg(feature = "onnx")]
#[test]
fn onnx_discovery_and_single_node_case_execute_cleanly() {
    let data_dir = svod_onnx::conformance::discover_onnx_test_data()
        .expect("ONNX test data directory not found; set ONNX_TEST_DATA or initialize submodules/onnx");
    let nodes = svod_onnx::conformance::discover_node_cases(&data_dir).expect("discover node cases");
    let lights = svod_onnx::conformance::discover_light_cases(&data_dir).expect("discover light cases");
    assert!(nodes.len() > 1000, "expected >1000 ONNX node cases, got {}", nodes.len());
    assert!(!lights.is_empty(), "expected ONNX light model cases");

    let add_case = nodes.iter().find(|c| c.name == "test_add").expect("test_add case must exist");
    let cfg = PrepareConfig::for_cpu_backend(svod_runtime::CpuBackend::Clang);
    let run_cfg = svod_onnx::conformance::OnnxRunConfig {
        device: DeviceSpec::cpu(),
        prepare_config: &cfg,
        supported_dtypes: None,
        atol: None,
        rtol: None,
    };
    let outcome = svod_onnx::conformance::run_node_case(add_case, &run_cfg).expect("test_add must pass");
    assert_eq!(outcome, svod_onnx::conformance::OnnxOutcome::Passed);
}
