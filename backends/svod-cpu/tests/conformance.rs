use std::process::ExitCode;
use std::sync::Arc;

use libtest_mimic::{Arguments, Failed, Trial};
use svod_conformance::{
    BackendCapabilities, ConformanceCase, DTypeSet, FeatureFlags, all_cases, default_atol, default_rtol,
};
use svod_cpu::CpuBackend;
use svod_dtype::DeviceSpec;
use svod_tensor::PrepareConfig;

fn ignored_trial(name: impl Into<String>, reason: impl Into<String>) -> Trial {
    let reason = reason.into();
    Trial::test(name, move || Err(Failed::from(reason))).with_ignored_flag(true)
}

fn push_backend_trials(
    trials: &mut Vec<Trial>,
    prefix: &str,
    cases: &[ConformanceCase],
    caps: Result<Arc<BackendCapabilities>, String>,
    allow_unavailable: bool,
) -> Result<(), String> {
    match caps {
        Ok(caps) => {
            for case in cases {
                let trial_name = format!("{prefix}::{}", case.name);
                if let Some(reason) = caps.unsupported_reason(&case.name) {
                    trials.push(ignored_trial(trial_name, format!("skipped: unsupported_cases: {reason}")));
                    continue;
                }
                if !case.requires.check(&caps) {
                    trials.push(ignored_trial(
                        trial_name,
                        format!("skipped: target '{prefix}' does not satisfy requirements {:?}", case.requires),
                    ));
                    continue;
                }
                let caps = Arc::clone(&caps);
                let run = Arc::clone(&case.run);
                trials.push(Trial::test(trial_name, move || {
                    svod_dtype::default_device::with_default_device(caps.device, || (run)(&caps).map_err(Failed::from))
                }));
            }
            Ok(())
        }
        Err(reason) if allow_unavailable => {
            for case in cases {
                trials.push(ignored_trial(format!("{prefix}::{}", case.name), format!("skipped: {reason}")));
            }
            Ok(())
        }
        Err(reason) => Err(reason),
    }
}

fn main() -> ExitCode {
    let args = Arguments::from_args();
    let cases = all_cases();

    if args.list {
        let mut trials = Vec::with_capacity(cases.len() * 2);
        for prefix in ["clang", "llvm"] {
            for case in &cases {
                trials.push(svod_conformance::list_trial(format!("{prefix}::{}", case.name)));
            }
        }
        return libtest_mimic::run(&args, trials).exit_code();
    }

    svod_cpu::register();
    let registry = svod_device::registry::registry();
    let clang_probe = svod_cpu::cpu_device_with_backend(registry, CpuBackend::Clang)
        .map_err(|e| format!("failed to initialize CPU Clang backend: {e}"));
    let llvm_probe = svod_cpu::cpu_device_with_backend(registry, CpuBackend::Llvm)
        .map_err(|e| format!("failed to initialize CPU LLVM backend: {e}"));

    let device = DeviceSpec::cpu();
    let dtypes = DTypeSet::from_registry(&device).unwrap_or(DTypeSet::CPU_ALL);
    let allow_unavailable = std::env::var("SVOD_ALLOW_UNAVAILABLE_HW").as_deref() == Ok("1");

    let clang_caps = clang_probe
        .as_ref()
        .map(|_| {
            Arc::new(BackendCapabilities {
                device,
                prepare_config: PrepareConfig::for_cpu_backend(CpuBackend::Clang),
                reference_config: llvm_probe.is_ok().then(|| PrepareConfig::for_cpu_backend(CpuBackend::Llvm)),
                dtypes,
                features: FeatureFlags::KERNEL_BACKEND_ALL,
                atol: default_atol,
                rtol: default_rtol,
                unsupported_cases: &[],
            })
        })
        .map_err(Clone::clone);

    let llvm_caps = llvm_probe
        .as_ref()
        .map(|_| {
            Arc::new(BackendCapabilities {
                device,
                prepare_config: PrepareConfig::for_cpu_backend(CpuBackend::Llvm),
                reference_config: clang_probe.is_ok().then(|| PrepareConfig::for_cpu_backend(CpuBackend::Clang)),
                dtypes,
                features: FeatureFlags::KERNEL_BACKEND_ALL,
                atol: default_atol,
                rtol: default_rtol,
                unsupported_cases: &[],
            })
        })
        .map_err(Clone::clone);

    let mut trials = Vec::with_capacity(cases.len() * 2);
    if let Err(err) = push_backend_trials(&mut trials, "clang", &cases, clang_caps, allow_unavailable) {
        eprintln!("svod-cpu conformance: {err}");
        return ExitCode::FAILURE;
    }
    if let Err(err) = push_backend_trials(&mut trials, "llvm", &cases, llvm_caps, allow_unavailable) {
        eprintln!("svod-cpu conformance: {err}");
        return ExitCode::FAILURE;
    }

    libtest_mimic::run(&args, trials).exit_code()
}
