//! Pluggable full-ONNX conformance runner (`light/` + `node/` suites, ~1,687+ cases)
//! for any [`ConformanceTarget`].

use std::collections::HashSet;
use std::process::ExitCode;
use std::sync::Arc;

use libtest_mimic::{Arguments, Failed, Trial};
use svod_dtype::{DType, ScalarDType};
use svod_onnx::conformance::{
    OnnxLightCase, OnnxNodeCase, OnnxOutcome, OnnxRunConfig, discover_light_cases, discover_node_cases,
    discover_onnx_test_data, model_required_dtypes_from_file, run_light_case, run_node_case,
};

use crate::capabilities::{BackendCapabilities, ConformanceTarget, DTypeSet, FeatureFlags, default_atol, default_rtol};
use crate::runner::{ignored_trial, list_trial};

/// Compute the effective set of scalar dtypes an ONNX case may use on `caps`.
///
/// Kernel backends require native storage for every dtype in `caps.dtypes`.
/// Graph-only backends with `COMPANION_FALLBACK` run unclaimed integer/auxiliary
/// ops on the host CPU companion, while still honoring `caps.dtypes` for `Float64`.
pub(crate) fn effective_onnx_dtypes(caps: &BackendCapabilities) -> HashSet<ScalarDType> {
    let set = if caps.features.contains(FeatureFlags::COMPANION_FALLBACK) {
        caps.dtypes | DTypeSet::CPU_ALL.without(DTypeSet::F64)
    } else {
        caps.dtypes
    };
    set.as_enum_set().iter().collect()
}

type ToleranceFn = fn(&DType) -> f32;

fn onnx_tolerance_overrides(caps: &BackendCapabilities) -> (Option<ToleranceFn>, Option<ToleranceFn>) {
    let floats = [DType::Float32, DType::Float16, DType::BFloat16];
    let atol = floats.iter().any(|dt| (caps.atol)(dt) > default_atol(dt)).then_some(caps.atol);
    let rtol = floats.iter().any(|dt| (caps.rtol)(dt) > default_rtol(dt)).then_some(caps.rtol);
    (atol, rtol)
}

fn check_pre_skip_dtype(model_path: &std::path::Path, supported: &HashSet<ScalarDType>) -> Option<String> {
    match model_required_dtypes_from_file(model_path) {
        Ok(Ok(required)) => required
            .into_iter()
            .find(|dt| !supported.contains(dt))
            .map(|missing| format!("skipped: backend does not support required ONNX dtype {missing:?}")),
        Ok(Err(raw_dt)) => Some(format!("skipped: unsupported ONNX elem_type {raw_dt}")),
        Err(_) => None, // Let the active trial report decode/read errors normally.
    }
}

/// Run the full ONNX backend test suite (`light/` models + `node/` operator tests)
/// against any pluggable [`ConformanceTarget`] using `libtest-mimic`.
///
/// - Handles `--list` BEFORE calling `target.init()` so test discovery works on any host.
/// - Emits importer-skipped, `unsupported_cases`, and unsupported-dtype cases honestly as
///   `ignored` trials whose closures return `Err` (never fake `ok`).
pub fn run_onnx(target: impl ConformanceTarget) -> ExitCode {
    let args = Arguments::from_args();

    let Some(data_dir) = discover_onnx_test_data() else {
        let msg = "ONNX test data directory not found (set ONNX_TEST_DATA or initialize submodules/onnx)";
        if args.list || std::env::var("SVOD_ALLOW_UNAVAILABLE_HW").as_deref() == Ok("1") {
            let trials = vec![ignored_trial("onnx::dataset_missing", msg)];
            return libtest_mimic::run(&args, trials).exit_code();
        }
        eprintln!("svod-conformance: {msg}");
        return ExitCode::FAILURE;
    };

    let light_cases: Vec<OnnxLightCase> = match discover_light_cases(&data_dir) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("svod-conformance: failed to discover ONNX light cases in {}: {e}", data_dir.display());
            return ExitCode::FAILURE;
        }
    };
    let node_cases: Vec<OnnxNodeCase> = match discover_node_cases(&data_dir) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("svod-conformance: failed to discover ONNX node cases in {}: {e}", data_dir.display());
            return ExitCode::FAILURE;
        }
    };

    if args.list {
        let mut trials = Vec::with_capacity(light_cases.len() + node_cases.len());
        for c in light_cases {
            let name = format!("onnx::light::{}", c.name);
            if c.skipped_by_importer {
                trials.push(ignored_trial(name, "skipped: unsupported by svod-onnx importer"));
            } else {
                trials.push(list_trial(name));
            }
        }
        for c in node_cases {
            let name = format!("onnx::node::{}", c.name);
            if c.skipped_by_importer {
                trials.push(ignored_trial(name, "skipped: unsupported by svod-onnx importer"));
            } else {
                trials.push(list_trial(name));
            }
        }
        return libtest_mimic::run(&args, trials).exit_code();
    }

    let caps = match target.init() {
        Ok(caps) => Arc::new(caps),
        Err(reason) => {
            if std::env::var("SVOD_ALLOW_UNAVAILABLE_HW").as_deref() == Ok("1") {
                let msg = format!("skipped: target '{}' unavailable: {reason}", target.name());
                let mut trials = Vec::with_capacity(light_cases.len() + node_cases.len());
                for c in light_cases {
                    trials.push(ignored_trial(format!("onnx::light::{}", c.name), msg.clone()));
                }
                for c in node_cases {
                    trials.push(ignored_trial(format!("onnx::node::{}", c.name), msg.clone()));
                }
                return libtest_mimic::run(&args, trials).exit_code();
            }
            eprintln!("svod-conformance: target '{}' unavailable: {reason}", target.name());
            return ExitCode::FAILURE;
        }
    };

    let supported = Arc::new(effective_onnx_dtypes(&caps));
    let (atol_override, rtol_override) = onnx_tolerance_overrides(&caps);

    let mut trials = Vec::with_capacity(light_cases.len() + node_cases.len());

    for case in light_cases {
        let trial_name = format!("onnx::light::{}", case.name);
        if case.skipped_by_importer {
            trials.push(ignored_trial(trial_name, "skipped: unsupported by svod-onnx importer"));
            continue;
        }
        if let Some(reason) = caps.unsupported_reason(&trial_name) {
            trials.push(ignored_trial(trial_name, format!("skipped: unsupported_cases: {reason}")));
            continue;
        }
        if let Some(reason) = check_pre_skip_dtype(&case.model_path, &supported) {
            trials.push(ignored_trial(trial_name, reason));
            continue;
        }
        let caps = Arc::clone(&caps);
        let supported = Arc::clone(&supported);
        trials.push(Trial::test(trial_name, move || {
            let cfg = OnnxRunConfig {
                device: caps.device,
                prepare_config: &caps.prepare_config,
                supported_dtypes: Some(&supported),
                atol: atol_override,
                rtol: rtol_override,
            };
            match run_light_case(&case, &cfg) {
                Ok(OnnxOutcome::Passed) => Ok(()),
                Ok(OnnxOutcome::UnsupportedDType(dt)) => {
                    Err(Failed::from(format!("unsupported ONNX dtype {dt:?} for {:?}", caps.device)))
                }
                Ok(OnnxOutcome::UnsupportedOnnxDType(raw)) => {
                    Err(Failed::from(format!("unsupported ONNX elem_type {raw}")))
                }
                Err(e) => Err(Failed::from(e)),
            }
        }));
    }

    for case in node_cases {
        let trial_name = format!("onnx::node::{}", case.name);
        if case.skipped_by_importer {
            trials.push(ignored_trial(trial_name, "skipped: unsupported by svod-onnx importer"));
            continue;
        }
        if let Some(reason) = caps.unsupported_reason(&trial_name) {
            trials.push(ignored_trial(trial_name, format!("skipped: unsupported_cases: {reason}")));
            continue;
        }
        if let Some(reason) = check_pre_skip_dtype(&case.dir.join("model.onnx"), &supported) {
            trials.push(ignored_trial(trial_name, reason));
            continue;
        }
        let caps = Arc::clone(&caps);
        let supported = Arc::clone(&supported);
        trials.push(Trial::test(trial_name, move || {
            let cfg = OnnxRunConfig {
                device: caps.device,
                prepare_config: &caps.prepare_config,
                supported_dtypes: Some(&supported),
                atol: atol_override,
                rtol: rtol_override,
            };
            match run_node_case(&case, &cfg) {
                Ok(OnnxOutcome::Passed) => Ok(()),
                Ok(OnnxOutcome::UnsupportedDType(dt)) => {
                    Err(Failed::from(format!("unsupported ONNX dtype {dt:?} for {:?}", caps.device)))
                }
                Ok(OnnxOutcome::UnsupportedOnnxDType(raw)) => {
                    Err(Failed::from(format!("unsupported ONNX elem_type {raw}")))
                }
                Err(e) => Err(Failed::from(e)),
            }
        }));
    }

    libtest_mimic::run(&args, trials).exit_code()
}
