use std::collections::HashSet;

use test_case::test_case;

use crate::ascend::sys::{AclError, LIBRARIES, OPTIONAL_SYMBOLS, SYMBOLS, api};

#[test]
fn cann_libraries_are_probed_in_contract_order() {
    assert_eq!(LIBRARIES, &["libacl_rt.so", "libascendcl.so"]);
}

#[test]
fn required_symbol_names_are_unique_and_exact() {
    let rust: HashSet<_> = SYMBOLS.iter().map(|(name, _)| *name).collect();
    let symbols: HashSet<_> = SYMBOLS.iter().map(|(_, symbol)| *symbol).collect();
    assert_eq!((rust.len(), symbols.len()), (SYMBOLS.len(), SYMBOLS.len()));
    assert!(symbols.iter().all(|symbol| symbol.starts_with("acl")));
    assert_eq!(OPTIONAL_SYMBOLS, &[("get_soc_name", "aclrtGetSocName")]);
}

#[test_case("init", "aclInit")]
#[test_case("get_device_count", "aclrtGetDeviceCount")]
#[test_case("set_device", "aclrtSetDevice")]
#[test_case("malloc", "aclrtMalloc")]
#[test_case("malloc_host", "aclrtMallocHost")]
#[test_case("memcpy_async", "aclrtMemcpyAsync")]
#[test_case("memset_async", "aclrtMemsetAsync")]
#[test_case("binary_load_from_data", "aclrtBinaryLoadFromData")]
#[test_case("binary_load_from_file", "aclrtBinaryLoadFromFile")]
#[test_case("binary_get_function", "aclrtBinaryGetFunction")]
#[test_case("binary_unload", "aclrtBinaryUnLoad")]
#[test_case("kernel_args_init", "aclrtKernelArgsInit")]
#[test_case("kernel_args_append", "aclrtKernelArgsAppend")]
#[test_case("kernel_args_finalize", "aclrtKernelArgsFinalize")]
#[test_case("launch_kernel_with_config", "aclrtLaunchKernelWithConfig")]
fn rust_names_map_to_exact_exports(rust: &str, symbol: &str) {
    assert!(SYMBOLS.contains(&(rust, symbol)), "{rust} -> {symbol}");
}

#[test]
fn acl_errors_are_structured() {
    assert!(AclError::SUCCESS.check("probe").is_ok());
    let error = AclError(123).check("aclrtSynchronizeStream").expect_err("nonzero code");
    assert!(matches!(error, crate::Error::AscendRuntime { call: "aclrtSynchronizeStream", code: 123 }), "{error:?}");
}

#[test]
fn allocation_errors_participate_in_pool_oom_recovery() {
    let error = crate::Error::AscendAllocFailed { size: 4096, reason: "test allocation failure".into() };
    assert!(error.is_out_of_memory());
}

#[test]
fn loader_absence_is_typed_and_has_devices_is_consistent() {
    match api() {
        Ok(_) => assert!(AclError::SUCCESS.check("probe").is_ok()),
        Err(error) => {
            assert!(matches!(error, crate::Error::DeviceUnavailable { .. }), "{error:?}");
            let message = error.to_string();
            assert!(message.contains("libacl_rt.so"), "{message}");
            assert!(message.contains("libascendcl.so"), "{message}");
            assert!(!crate::ascend::has_devices());
        }
    }
}
