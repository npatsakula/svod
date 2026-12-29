use super::*;

/// `-march=native` resolves against the running CPU, so its `-###` probe must
/// never be shared between hosts; an explicit arch must be.
#[test_case::test_case("-march=native" => false; "host-resolved arch")]
#[test_case::test_case("-mcpu=native" => false; "host-resolved cpu")]
#[test_case::test_case("-march=x86-64" => true; "explicit arch")]
fn probe_key_is_shared_between_hosts(flag: &str) -> bool {
    let flags = vec![flag.to_string()];
    let executable = [7u8; 32];
    probe_key(&executable, &flags, Some(&[1u8; 32])) == probe_key(&executable, &flags, Some(&[2u8; 32]))
}

#[test]
fn unfingerprintable_host_disables_probe_sharing_for_native_flags() {
    let executable = [7u8; 32];
    assert!(probe_key(&executable, &["-march=native".into()], None).is_none());
    assert!(probe_key(&executable, &["-march=x86-64".into()], None).is_some());
}

/// A dump is named by its tag, module and IR: two programs of one kernel
/// name (configs of one tile kernel) get two files, one IR keeps its name
/// across runs, and its IR and assembly share a stem.
#[test]
fn dumps_of_one_kernel_name_do_not_collide() {
    let ir = |body: &str| format!("; ModuleID = 'gemm'\ndefine void @gemm() {{\n{body}\n}}\n");
    let (a, b) = (ir("  ret void"), ir("  br label %x\nx:\n  ret void"));
    let name = dump_name("gfx942", &a, "ll");
    assert!(name.starts_with("gfx942_gemm_") && name.ends_with(".ll"), "{name}");
    assert_eq!(name.len(), "gfx942_gemm_".len() + 8 + ".ll".len(), "{name}");
    assert_eq!(name, dump_name("gfx942", &a, "ll"));
    assert_ne!(name, dump_name("gfx942", &b, "ll"));
    assert_eq!(name.trim_end_matches(".ll"), dump_name("gfx942", &a, "s").trim_end_matches(".s"));
}

#[test_case::test_case("; ModuleID = 'r_4_4'\n", "sm_86_r_4_4_"; "a graph kernel")]
#[test_case::test_case("; ModuleID = 'a.b c'\n", "sm_86_a_b_c_"; "unsafe characters")]
#[test_case::test_case("define void @k() {\n}\n", "sm_86_unknown_"; "no module id")]
fn a_dump_is_named_by_its_module(ir: &str, stem: &str) {
    assert!(dump_name("sm_86", ir, "ll").starts_with(stem));
}

/// A compiler process past the thread's deadline is killed and its compile
/// fails at once; one that exits first returns its output whole, however much
/// it writes; outside the deadline's scope nothing is killed.
#[test]
fn a_compile_past_its_deadline_is_killed() {
    use std::process::Command;
    use std::time::{Duration, Instant};
    let sleeper = || {
        let mut c = Command::new("sh");
        c.args(["-c", "sleep 5; echo late"]);
        c
    };
    let start = Instant::now();
    let killed = with_compile_deadline(start + Duration::from_millis(100), || run_piped(sleeper(), b"", "sleep"));
    assert!(killed.is_err_and(|e| e.to_string().contains("deadline")));
    assert!(start.elapsed() < Duration::from_secs(2), "killed at the deadline, not after the sleep");
    let input = vec![b'x'; 1 << 20];
    let deadline = Instant::now() + Duration::from_secs(30);
    let echoed = with_compile_deadline(deadline, || run_piped(Command::new("cat"), &input, "cat"));
    assert_eq!(echoed.unwrap(), input);
    let mut quick = Command::new("sh");
    quick.args(["-c", "sleep 0.2; echo done"]);
    assert_eq!(run_piped(quick, b"", "sleep").unwrap(), b"done\n");
}

/// The wait the C and LLVM-object compiles run on their own spawned process
/// honours the thread's deadline too: an in-process BEAM candidate is bounded
/// whichever clang path it takes.
#[test]
fn a_spawned_compiler_past_its_deadline_is_killed() {
    use std::process::{Command, Stdio};
    use std::time::{Duration, Instant};
    let spawn = || Command::new("sh").args(["-c", "sleep 5"]).stdin(Stdio::piped()).spawn().expect("spawn sh");
    let start = Instant::now();
    let killed = with_compile_deadline(start + Duration::from_millis(100), || wait_compiler(spawn(), b"", "sh"));
    assert!(killed.is_err_and(|e| e.to_string().contains("deadline")));
    assert!(start.elapsed() < Duration::from_secs(2), "killed at the deadline, not after the sleep");
    let finished = wait_compiler(spawn(), b"", "sh").expect("sh exits on its own");
    assert!(finished.status.success());
}

/// The LLVM major is read off the `clang version` line whoever packaged it; a
/// banner without one has no version to check.
#[test_case::test_case("clang version 22.1.8\nTarget: x86_64-pc-linux-gnu\n" => Some(22); "upstream")]
#[test_case::test_case("Ubuntu clang version 18.1.3 (1ubuntu1)\n" => Some(18); "distro prefix")]
#[test_case::test_case("Homebrew clang version 22.1.0\n" => Some(22); "homebrew")]
#[test_case::test_case("Apple clang version 17.0.0 (clang-1700.0.13.5)\n" => Some(17); "apple")]
#[test_case::test_case("AMD clang version 19.0.0git (https://github.com/RadeonOpenCompute/llvm-project roc-6.4.0)\n" => Some(19); "rocm")]
#[test_case::test_case("gcc (GCC) 15.2.1\n" => None; "not clang")]
fn clang_major_version_reads_the_banner(banner: &str) -> Option<u32> {
    crate::clang::clang_major_version(banner)
}
