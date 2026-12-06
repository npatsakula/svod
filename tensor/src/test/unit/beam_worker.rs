#[cfg(unix)]
use super::started::{BusyTask, SlotOutcome, accept_worker, poll_slot, worker_listener};
use super::*;
#[cfg(unix)]
use std::process::{Command, Stdio};

#[cfg(unix)]
fn response(index: usize) -> WorkerResponse {
    WorkerResponse { index, result: None, error: None }
}

#[cfg(unix)]
fn overdue(timeout: Duration) -> BusyTask {
    BusyTask { index: 0, started: Instant::now() - timeout }
}

#[cfg(unix)]
/// A response written exactly on the deadline is already in the channel,
/// so it must be delivered instead of dropping the candidate and SIGKILLing a
/// healthy worker.
#[test]
fn a_response_on_the_deadline_is_delivered_not_timed_out() {
    let timeout = Duration::from_millis(50);
    let (send, responses) = mpsc::channel();
    send.send(Ok(response(7))).unwrap();

    let outcome = poll_slot(&responses, Some(&overdue(timeout)), timeout);
    assert!(matches!(outcome, SlotOutcome::Response(response) if response.index == 7), "on-deadline response dropped");
}

#[cfg(unix)]
#[test]
fn an_empty_channel_past_the_deadline_times_out() {
    let timeout = Duration::from_millis(50);
    let (_send, responses) = mpsc::channel::<std::io::Result<WorkerResponse>>();
    assert!(matches!(poll_slot(&responses, Some(&overdue(timeout)), timeout), SlotOutcome::TimedOut));
    assert!(matches!(poll_slot(&responses, Some(&overdue(timeout)), Duration::ZERO), SlotOutcome::Idle));
    assert!(matches!(poll_slot(&responses, None, timeout), SlotOutcome::Idle), "an idle worker never times out");
}

#[cfg(unix)]
#[test]
fn a_closed_worker_fails_the_slot_regardless_of_the_deadline() {
    let timeout = Duration::from_millis(50);
    let (send, responses) = mpsc::channel();
    send.send(Err(std::io::Error::other("socket closed"))).unwrap();
    assert!(matches!(poll_slot(&responses, Some(&overdue(timeout)), timeout), SlotOutcome::Failed(Some(_))));

    let (send, responses) = mpsc::channel::<std::io::Result<WorkerResponse>>();
    drop(send);
    assert!(matches!(poll_slot(&responses, Some(&overdue(timeout)), timeout), SlotOutcome::Failed(None)));
}

/// The worker constructor survives linking into this test binary. Every
/// started worker depends on it: without it the pool cannot start this
/// program again, for it would run `main` in the worker's place.
#[cfg(unix)]
#[test]
fn the_worker_constructor_runs_in_this_program() {
    assert!(worker_entry_armed(), "the BEAM worker constructor was not run");
}

/// A worker runs with the dispositions the runtime would have given it at
/// `main`, in a fresh process as a started one is: a compiler that exits
/// before reading its source fails that write instead of ending the worker
/// (SIGPIPE), and a compiler is waited for though the host ignored SIGCHLD.
#[cfg(unix)]
#[test]
fn a_worker_keeps_the_runtimes_signal_dispositions() {
    use std::io::Write;
    const CHILD: &str = "SVOD_TEST_SIGNAL_CHILD";
    if std::env::var_os(CHILD).is_some() {
        // What `Command` leaves a child, and a host ignoring SIGCHLD leaves it.
        // SAFETY: `signal` changes this process's dispositions.
        unsafe {
            libc::signal(libc::SIGPIPE, libc::SIG_DFL);
            libc::signal(libc::SIGCHLD, libc::SIG_IGN);
        }
        worker_signals();
        let mut compiler = Command::new("sh")
            .args(["-c", "exit 1"])
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .spawn()
            .expect("spawn a compiler that exits at once");
        std::thread::sleep(Duration::from_millis(50));
        let written = compiler.stdin.take().expect("stdin piped").write_all(&vec![b' '; 256 * 1024]);
        assert!(
            written.as_ref().is_err_and(|error| error.kind() == std::io::ErrorKind::BrokenPipe),
            "the write to the exited compiler: {written:?}"
        );
        compiler.wait().expect("reap the exited compiler");
        let waited = Command::new("sh").args(["-c", "exit 0"]).output().expect("wait for a compiler");
        assert!(waited.status.success());
        return;
    }
    let status = Command::new(std::env::current_exe().expect("this test binary"))
        .args(["--exact", "beam_worker::tests::a_worker_keeps_the_runtimes_signal_dispositions"])
        .env(CHILD, "1")
        .status()
        .expect("start the child");
    assert!(status.success(), "ended by SIGPIPE or ECHILD: {status}");
}

#[cfg(not(unix))]
#[test]
fn a_program_without_the_constructor_is_not_armed() {
    assert!(!worker_entry_armed());
}

#[cfg(unix)]
/// The handshake never waits past its deadline: the program started could be
/// one whose other constructors hang.
#[test]
fn the_handshake_gives_up_at_its_deadline() {
    let bound = worker_listener().expect("a worker socket");
    let mut hanging = Command::new("sleep").arg("5").spawn().expect("a program that hangs before it connects");
    let started = Instant::now();
    let error = accept_worker(&bound.listener, started + Duration::from_millis(80), &mut hanging)
        .expect_err("nothing connects");
    assert_eq!(error.kind(), std::io::ErrorKind::TimedOut, "{error}");
    assert!(started.elapsed() >= Duration::from_millis(80), "gave up early");
    hanging.kill().expect("end the hanging program");
    hanging.wait().expect("reap it");
}

#[cfg(unix)]
/// A worker that exits before it connects — one killed at `exec` — is reported
/// at once with its status, not left to the deadline.
#[test]
fn a_worker_that_exits_before_it_connects_is_reported_at_once() {
    let bound = worker_listener().expect("a worker socket");
    let mut exited = Command::new("sh").args(["-c", "exit 3"]).spawn().expect("a program that exits at once");
    let started = Instant::now();
    let error = accept_worker(&bound.listener, started + Duration::from_secs(5), &mut exited).expect_err("it exited");
    assert!(error.to_string().contains("exit status: 3"), "{error}");
    assert!(started.elapsed() < Duration::from_secs(2), "reported at its exit, not at the deadline");
    exited.wait().expect("reap it");
}

#[cfg(unix)]
/// Whoever connects is taken for the worker, so nothing but this user may
/// reach it: the socket sits in a directory closed to group and other, gone
/// with it.
#[test]
fn a_slots_socket_is_this_users_alone() {
    use std::os::unix::fs::PermissionsExt;
    let bound = worker_listener().expect("a worker socket");
    let directory = bound.path.parent().expect("the socket's directory").to_path_buf();
    let mode = std::fs::metadata(&directory).expect("the directory").permissions().mode();
    assert_eq!(mode & 0o077, 0, "{mode:o}");
    drop(bound);
    assert!(!directory.exists(), "the directory outlived its listener");
}

#[cfg(unix)]
/// Every slot's socket file goes with its listener, whether or not a worker
/// ever connected.
#[test]
fn a_slots_socket_file_is_gone_once_it_stops_listening() {
    let bound = worker_listener().expect("a worker socket");
    let path = bound.path.clone();
    assert!(path.exists());
    drop(bound);
    assert!(!path.exists(), "the socket file outlived its listener");
}

/// A CPU worker initialization for the first backend this host can compile.
#[cfg(unix)]
fn cpu_worker_init() -> Option<WorkerInit> {
    let mut found = None;
    for backend in [svod_runtime::CpuBackend::Clang, svod_runtime::CpuBackend::Llvm] {
        let Ok((renderer, compiler)) = svod_runtime::create_cpu_codegen(backend) else { continue };
        let profile = svod_schedule::OptimizerRenderer::cpu().with_codegen_renderer(renderer.as_ref());
        found = Some(WorkerInit {
            protocol_version: BEAM_WORKER_PROTOCOL_VERSION,
            graph: svod_ir::OptimizerWireGraph::from_root(&svod_ir::UOp::sink(vec![])).ok()?,
            device: DeviceSpec::Cpu,
            gpu_arch: None,
            ascend_soc: None,
            compiler_key: compiler.cache_key().to_string(),
            renderer_fingerprint: profile.cache_fingerprint(),
            base_opt_count: 0,
            beam: BeamConfig { compile_timeout_secs: 30, ..BeamConfig::default() },
            transcendental: 0,
            disable_fast_idiv: false,
            log_surpass: false,
        });
        break;
    }
    if found.is_none() {
        eprintln!("skipped: no CPU compiler toolchain");
    }
    found
}

/// Started copies of this very test binary serve the pool: one indexed
/// response per candidate. Through the started backend by name, so a pool
/// that quietly fell back to compiling in process cannot pass this.
#[cfg(unix)]
#[test]
fn started_workers_answer_every_candidate() {
    if !worker_entry_armed() {
        eprintln!("skipped: this program cannot start itself as a worker");
        return;
    }
    let Some(init) = cpu_worker_init() else { return };
    let mut pool = WorkerPool::started(2, init, Duration::from_secs(30)).expect("start this program as workers");
    let candidates: Vec<Vec<svod_schedule::optimizer::Opt>> = vec![vec![], vec![], vec![], vec![], vec![]];
    let mut answered = Vec::new();
    pool.run(&candidates, |response| answered.push(response.index)).expect("run the wave");
    drop(pool);
    answered.sort_unstable();
    assert_eq!(answered, (0..candidates.len()).collect::<Vec<_>>());
}

/// A worker that died while idle — killed here between two waves, as an OOM
/// kill or a stray signal would — is replaced, and every candidate of the next
/// wave is answered; before, the first write to it ended the search.
#[cfg(unix)]
#[test]
fn a_worker_that_died_while_idle_is_replaced() {
    if !worker_entry_armed() {
        eprintln!("skipped: this program cannot start itself as a worker");
        return;
    }
    let Some(init) = cpu_worker_init() else { return };
    let mut pool = WorkerPool::started(2, init, Duration::from_secs(30)).expect("start this program as workers");
    let Backend::Started(pool) = &mut pool.backend else { panic!("started workers") };
    let wave: Vec<Vec<svod_schedule::optimizer::Opt>> = vec![vec![], vec![], vec![], vec![]];
    let mut answered = Vec::new();
    pool.run(&wave, |response| answered.push(response.index)).expect("the first wave");
    let pid = pool.pid(0).expect("a worker in slot 0");
    // SAFETY: a signal to a worker this test started, idle and childless.
    unsafe {
        libc::kill(pid as libc::pid_t, libc::SIGKILL);
    }
    std::thread::sleep(Duration::from_millis(20));
    answered.clear();
    pool.run(&wave, |response| answered.push(response.index)).expect("the wave after a worker died while idle");
    answered.sort_unstable();
    assert_eq!(answered, (0..wave.len()).collect::<Vec<_>>());
}

/// A worker that fails initialization is reported, not left running.
#[cfg(unix)]
#[test]
fn a_worker_that_cannot_reproduce_the_compiler_is_unavailable() {
    let Some(mut init) = cpu_worker_init() else { return };
    init.compiler_key = "no-such-compiler".into();
    let Err(error) = WorkerPool::started(1, init, Duration::from_secs(30)) else {
        panic!("no backend has this identity")
    };
    assert!(error.to_string().contains("initialization failed"), "{error}");
}

/// A pool that could start no worker compiles on the calling thread: the
/// search is not ended by a program file gone from disk or a handshake lost.
#[cfg(unix)]
#[test]
fn a_pool_that_starts_no_worker_compiles_in_process() {
    let Some(init) = cpu_worker_init() else { return };
    let refused = Err(BeamWorker::WorkerUnavailable { reason: "the program file is gone".into() });
    let mut pool = WorkerPool::or_in_process(refused, init, Duration::from_secs(30)).expect("the calling thread");
    assert!(matches!(pool.backend, Backend::InProcess { .. }), "not the calling thread");
    let wave: Vec<Vec<svod_schedule::optimizer::Opt>> = vec![vec![], vec![]];
    let mut answered = Vec::new();
    pool.run(&wave, |response| answered.push(response.index)).expect("run the wave");
    assert_eq!(answered, vec![0, 1]);
}

/// A worker that cannot be replaced costs its slot, and a wave the last
/// worker cannot carry is finished on the calling thread.
#[cfg(unix)]
#[test]
fn a_wave_survives_workers_that_cannot_be_replaced() {
    if !worker_entry_armed() {
        eprintln!("skipped: this program cannot start itself as a worker");
        return;
    }
    let Some(init) = cpu_worker_init() else { return };
    let mut pool = WorkerPool::started(2, init, Duration::from_secs(30)).expect("start this program as workers");
    let Backend::Started(pool) = &mut pool.backend else { panic!("started workers") };
    pool.lose_executable();
    for slot in 0..2 {
        let pid = pool.pid(slot).expect("a worker in the slot");
        // SAFETY: a signal to a worker this test started, idle and childless.
        unsafe {
            libc::kill(pid as libc::pid_t, libc::SIGKILL);
        }
    }
    std::thread::sleep(Duration::from_millis(20));
    let wave: Vec<Vec<svod_schedule::optimizer::Opt>> = vec![vec![], vec![], vec![], vec![]];
    let mut answered = Vec::new();
    pool.run(&wave, |response| answered.push(response.index)).expect("the wave without a worker");
    answered.sort_unstable();
    assert_eq!(answered, (0..wave.len()).collect::<Vec<_>>());
}

/// The in-process backend answers the same wave, on the calling thread.
#[cfg(unix)]
#[test]
fn the_in_process_backend_answers_every_candidate() {
    let Some(init) = cpu_worker_init() else { return };
    let mut pool = WorkerPool::in_process(init, Duration::from_secs(30)).expect("set up in-process compilation");
    let candidates: Vec<Vec<svod_schedule::optimizer::Opt>> = vec![vec![], vec![], vec![]];
    let mut answered = Vec::new();
    pool.run(&candidates, |response| answered.push(response.index)).expect("run the wave");
    assert_eq!(answered, vec![0, 1, 2], "in order, on the calling thread");
}

/// Pool failures are typed, so a caller can tell an out-of-order worker
/// from an unavailable one instead of matching on a rendered string.
#[test]
fn worker_misorder_is_a_distinguishable_variant() {
    let misorder = BeamWorker::WorkerMisorder { got: 3, expected: Some(1) };
    assert!(matches!(misorder, BeamWorker::WorkerMisorder { got: 3, expected: Some(1) }));
    assert!(misorder.to_string().contains("expected Some(1)"), "{misorder}");
}

#[test]
fn ascend_worker_without_an_arch_is_unavailable() {
    let mut init = cuda_worker_init(None, "unused");
    init.device = DeviceSpec::Ascend { device_id: 0 };
    let Err(error) = worker_codegen(&init) else { panic!("Ascend requires an architecture") };
    assert!(
        matches!(&error, BeamWorker::WorkerUnavailable { reason } if reason.contains("target architecture")),
        "{error}"
    );
}

fn cuda_worker_init(gpu_arch: Option<GpuArch>, compiler_key: &str) -> WorkerInit {
    WorkerInit {
        protocol_version: BEAM_WORKER_PROTOCOL_VERSION,
        graph: svod_ir::OptimizerWireGraph::from_root(&svod_ir::UOp::sink(vec![])).unwrap(),
        device: DeviceSpec::Cuda { device_id: 0 },
        gpu_arch,
        ascend_soc: None,
        compiler_key: compiler_key.to_string(),
        renderer_fingerprint: 0,
        base_opt_count: 0,
        beam: BeamConfig::default(),
        transcendental: 0,
        disable_fast_idiv: false,
        log_surpass: false,
    }
}

/// The CUDA arm needs the compute capability on the wire: without it the
/// worker reports itself unavailable instead of guessing an arch.
#[test]
fn cuda_worker_without_an_arch_is_unavailable() {
    let Err(error) = worker_codegen(&cuda_worker_init(None, "nvptx-clang:none")) else { panic!("no arch on the wire") };
    assert!(
        matches!(&error, BeamWorker::WorkerUnavailable { reason } if reason.contains("target architecture")),
        "{error}"
    );
}

/// A clean worker rebuilds the parent's compiler from the wire arch alone, so
/// it fills the parent's object-cache slot and optimizes with the parent's
/// profile.
#[test]
fn cuda_worker_codegen_reproduces_the_parent_identity() {
    let Some(arch) = crate::config::cuda_test_arch() else {
        eprintln!("skipped: no CUDA device");
        return;
    };
    // A device without the toolkit that compiles for it: nothing to reproduce.
    let Ok((parent_renderer, parent)) = svod_runtime::create_cuda_codegen(0, arch) else {
        eprintln!("skipped: no CUDA toolchain");
        return;
    };
    let codegen = worker_codegen(&cuda_worker_init(Some(GpuArch::Cuda(arch)), parent.cache_key())).unwrap();
    assert_eq!(codegen.compiler.cache_key(), parent.cache_key());
    let parent_profile =
        svod_schedule::OptimizerRenderer::for_cuda_arch(arch).with_codegen_renderer(parent_renderer.as_ref());
    assert_eq!(codegen.optimizer_renderer.cache_fingerprint(), parent_profile.cache_fingerprint());
}
