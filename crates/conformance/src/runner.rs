//! `libtest-mimic` runner and registry for conformance cases.

use std::borrow::Cow;
use std::process::ExitCode;
use std::sync::Arc;

use libtest_mimic::{Arguments, Failed, Trial};

use crate::capabilities::{BackendCapabilities, ConformanceTarget, Requirements};
use crate::suites;

/// Type-erased runner closure for a [`ConformanceCase`].
pub type ConformanceFn = Arc<dyn Fn(&BackendCapabilities) -> Result<(), String> + Send + Sync>;

/// One named conformance test case with its capability requirements.
#[derive(Clone)]
pub struct ConformanceCase {
    pub name: Cow<'static, str>,
    pub requires: Requirements,
    pub run: ConformanceFn,
}

impl ConformanceCase {
    pub fn new(
        name: impl Into<Cow<'static, str>>,
        requires: Requirements,
        run: impl Fn(&BackendCapabilities) -> Result<(), String> + Send + Sync + 'static,
    ) -> Self {
        Self { name: name.into(), requires, run: Arc::new(run) }
    }
}

/// Build an ignored `libtest-mimic` trial whose closure returns `Err` so
/// `--ignored` / `--include-ignored` can never report a skipped test as fake `ok`.
pub(crate) fn ignored_trial(name: impl Into<String>, reason: impl Into<String>) -> Trial {
    let reason = reason.into();
    Trial::test(name, move || Err(Failed::from(reason.clone()))).with_ignored_flag(true)
}

/// Build a non-ignored placeholder trial used strictly during `--list` discovery
/// so `cargo nextest` / `cargo test -- --list` see active tests as runnable
/// rather than statically ignored.
pub fn list_trial(name: impl Into<String>) -> Trial {
    Trial::test(name, || Err(Failed::from("list-only trial")))
}

/// All conformance cases across every suite, in deterministic registration order.
pub fn all_cases() -> Vec<ConformanceCase> {
    let mut cases = Vec::with_capacity(64);
    cases.extend(suites::storage::cases());
    cases.extend(suites::elementwise::cases());
    cases.extend(suites::activations::cases());
    cases.extend(suites::reduce::cases());
    cases.extend(suites::matmul_conv::cases());
    cases.extend(suites::blocks::cases());
    cases.extend(suites::plan::cases());
    cases
}

/// Execute the conformance suite against `target` using `libtest-mimic`.
///
/// Handles `--list` BEFORE calling `target.init()` so test listing (`cargo test -- --list`,
/// `cargo nextest list`) always succeeds on hosts without the target hardware.
///
/// If `target.init()` fails:
/// - When `SVOD_ALLOW_UNAVAILABLE_HW=1`, all cases are emitted as `ignored` (whose closure
///   returns `Err` if forced with `--ignored`, never fake `ok`).
/// - Otherwise an error is printed to stderr and `ExitCode::FAILURE` is returned.
pub fn run(target: impl ConformanceTarget) -> ExitCode {
    let args = Arguments::from_args();
    let cases = all_cases();

    if args.list {
        let list_trials: Vec<Trial> = cases.into_iter().map(|case| list_trial(case.name.into_owned())).collect();
        return libtest_mimic::run(&args, list_trials).exit_code();
    }

    let caps = match target.init() {
        Ok(caps) => Arc::new(caps),
        Err(reason) => {
            if std::env::var("SVOD_ALLOW_UNAVAILABLE_HW").as_deref() == Ok("1") {
                let msg = format!("skipped: target '{}' unavailable: {reason}", target.name());
                let trials = cases.into_iter().map(|case| ignored_trial(case.name.into_owned(), msg.clone())).collect();
                return libtest_mimic::run(&args, trials).exit_code();
            }
            eprintln!("svod-conformance: target '{}' unavailable: {reason}", target.name());
            return ExitCode::FAILURE;
        }
    };

    let trials: Vec<Trial> = cases
        .into_iter()
        .map(|case| {
            if !caps.satisfies(&case.requires) {
                ignored_trial(
                    case.name.into_owned(),
                    format!("skipped: target '{}' does not satisfy case requirements", target.name()),
                )
            } else if let Some(reason) = caps.unsupported_reason(case.name.as_ref()) {
                ignored_trial(case.name.into_owned(), format!("skipped: unsupported_cases: {reason}"))
            } else {
                let caps = Arc::clone(&caps);
                let run_fn = case.run;
                Trial::test(case.name.into_owned(), move || {
                    svod_dtype::default_device::with_default_device(caps.device, || (run_fn)(&caps))
                        .map_err(Failed::from)
                })
            }
        })
        .collect();

    libtest_mimic::run(&args, trials).exit_code()
}
