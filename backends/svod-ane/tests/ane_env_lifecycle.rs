//! Process-level lifecycle integration tests for `svod-ane`:
//! - `SVOD_DEVICE=ANE:0` resolution after `svod_ane::register()` before first `default_device()` read
//! - Safe double-registration (re-registering replaces class/factory/planner cleanly)

use std::process::Command;

use svod_ane::{AneConfig, ane_device};

#[test]
fn svod_device_env_ane_and_double_register() {
    // Child-process branch: runs with `SVOD_DEVICE=ANE:0` and fresh `OnceLock`.
    if std::env::var("SVOD_ANE_ENV_CHILD").as_deref() == Ok("1") {
        let cache_dir = std::env::temp_dir().join("svod_ane_env_test_cache");
        // Double-register before reading `default_device()`.
        let _m1 = svod_ane::register_with_config(AneConfig::default().with_cache_dir(&cache_dir));
        let _m2 = svod_ane::register_with_config(AneConfig::default().with_cache_dir(&cache_dir));

        let resolved = svod_dtype::default_device::default_device();
        assert_eq!(resolved, ane_device(0), "SVOD_DEVICE=ANE:0 must resolve to ANE:0");

        #[cfg(feature = "hw-tests")]
        {
            svod_cpu::register();
            assert!(
                svod_ane::has_devices(),
                "ANE hardware test enabled (`hw-tests`) but ANE is unavailable: {}",
                svod_ane::ffi::runtime_unavailable_reason().unwrap_or_default()
            );
            let a = svod_tensor::Tensor::from_slice(vec![1.0f32; 64 * 64]).try_reshape([64, 64]).unwrap();
            let b = svod_tensor::Tensor::from_slice(vec![0.5f32; 64 * 64]).try_reshape([64, 64]).unwrap();
            let c = a.matmul(&b).unwrap();
            assert_eq!(c.device(), ane_device(0));
            c.realize().expect("SVOD_DEVICE=ANE:0 end-to-end realize");
            let vals = c.as_vec::<f32>().unwrap();
            assert!(vals.iter().all(|&v| (v - 32.0).abs() < 1e-1), "expected 32.0, got {:?}", &vals[..4]);
        }
        return;
    }

    // Child-process branch 2: `set_platform_default` hook before first `default_device()` read.
    if std::env::var("SVOD_ANE_ENV_CHILD").as_deref() == Ok("platform_default") {
        let cache_dir = std::env::temp_dir().join("svod_ane_env_test_cache");
        let _m = svod_ane::register_with_config(AneConfig::default().with_cache_dir(&cache_dir));
        svod_dtype::default_device::set_platform_default(|| ane_device(0));
        assert_eq!(svod_dtype::default_device::default_device(), ane_device(0));
        return;
    }

    // Parent: spawn child processes with clean `OnceLock` state.
    let exe = std::env::current_exe().expect("current test executable path");
    let output = Command::new(&exe)
        .arg("--exact")
        .arg("svod_device_env_ane_and_double_register")
        .env("SVOD_ANE_ENV_CHILD", "1")
        .env("SVOD_DEVICE", "ANE:0")
        .output()
        .expect("spawn child test process");

    assert!(
        output.status.success(),
        "SVOD_DEVICE=ANE:0 child process failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );

    let output2 = Command::new(&exe)
        .arg("--exact")
        .arg("svod_device_env_ane_and_double_register")
        .env("SVOD_ANE_ENV_CHILD", "platform_default")
        .env_remove("SVOD_DEVICE")
        .output()
        .expect("spawn platform-default child process");

    assert!(
        output2.status.success(),
        "platform_default child process failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&output2.stdout),
        String::from_utf8_lossy(&output2.stderr)
    );
}
