//! Host-only CUPTI binding tests: the symbol table and the params ABI.

use crate::cupti::{self, CUptiResult};

#[test]
fn symbol_table_is_well_formed() {
    assert!(!cupti::SYMBOLS.is_empty());
    for (field, symbol) in cupti::SYMBOLS {
        assert!(symbol.starts_with("cupti"), "{field} binds non-CUPTI symbol {symbol}");
        assert!(!field.is_empty());
    }
    let mut symbols: Vec<&str> = cupti::SYMBOLS.iter().map(|(_, s)| *s).collect();
    symbols.sort_unstable();
    let bound = symbols.len();
    symbols.dedup();
    assert_eq!(symbols.len(), bound, "a CUPTI symbol is bound twice");
}

#[test]
fn the_full_capture_sequence_is_bound() {
    let bound: Vec<&str> = cupti::SYMBOLS.iter().map(|(_, s)| *s).collect();
    for required in [
        "cuptiProfilerInitialize",
        "cuptiDeviceGetChipName",
        "cuptiProfilerGetCounterAvailability",
        "cuptiProfilerHostInitialize",
        "cuptiProfilerHostConfigAddMetrics",
        "cuptiProfilerHostGetConfigImageSize",
        "cuptiProfilerHostGetConfigImage",
        "cuptiProfilerHostEvaluateToGpuValues",
        "cuptiRangeProfilerEnable",
        "cuptiRangeProfilerSetConfig",
        "cuptiRangeProfilerStart",
        "cuptiRangeProfilerStop",
        "cuptiRangeProfilerDecodeData",
        "cuptiRangeProfilerGetCounterDataSize",
        "cuptiRangeProfilerCounterDataImageInitialize",
        "cuptiRangeProfilerGetCounterDataInfo",
    ] {
        assert!(bound.contains(&required), "{required} is not bound");
    }
    for never in ["NVPW_InitializeHost", "NVPW_CUDA_MetricsContext_Create"] {
        assert!(!bound.contains(&never), "{never} must not be bound: CUPTI loads PerfWorks itself");
    }
}

#[test]
fn result_codes_describe_themselves() {
    let described = CUptiResult::INSUFFICIENT_PRIVILEGES.describe();
    assert!(!described.is_empty());
    if cupti::api().is_none() {
        assert_eq!(described, "CUptiResult(35)");
    }
    assert_eq!(CUptiResult::SUCCESS, CUptiResult(0));
}

#[test]
fn abi_ladder_steps_back_to_the_size_an_older_cupti_knows() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    let chosen = AtomicUsize::new(0);
    let mut tried = Vec::new();
    let outcome = cupti::abi_ladder(&[56, 48], &chosen, "probe", |size| {
        tried.push(size);
        if size == 48 { CUptiResult::SUCCESS } else { CUptiResult::INVALID_PARAMETER }
    });
    assert!(outcome.is_ok());
    assert_eq!(tried, [56, 48]);
    assert_eq!(chosen.load(Ordering::Relaxed), 48);

    tried.clear();
    cupti::abi_ladder(&[56, 48], &chosen, "probe", |size| {
        tried.push(size);
        CUptiResult::SUCCESS
    })
    .expect("remembered size");
    assert_eq!(tried, [48]);

    let chosen = AtomicUsize::new(0);
    tried.clear();
    let outcome = cupti::abi_ladder(&[56, 48], &chosen, "probe", |size| {
        tried.push(size);
        CUptiResult::INSUFFICIENT_PRIVILEGES
    });
    assert!(outcome.is_err());
    assert_eq!(tried, [56]);
    assert_eq!(chosen.load(Ordering::Relaxed), 56);

    let outcome = cupti::abi_ladder(&[56, 48], &AtomicUsize::new(0), "probe", |_| CUptiResult::INVALID_PARAMETER);
    assert!(outcome.is_err_and(|error| error.starts_with("probe")));
}
