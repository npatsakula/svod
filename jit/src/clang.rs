//! Clang compilation backend for C codegen.
//!
//! By default, compiles C source via `clang -c` stdin→stdout and loads the
//! resulting object via custom ELF parsing + mmap (no temp files, no dlopen).
//!
//! With `dlopen-fallback` feature: compiles via `clang -shared -O2` and loads
//! the resulting shared library via `dlopen` for kernel execution.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::Instant;

use object::read::{Object, ObjectSymbol};
use object::{Architecture, BinaryFormat, Endianness, ObjectKind};
use sha2::{Digest, Sha256};

use crate::error::JitResultExt;
use crate::object_cache::ObjectCache;
use crate::{Error, Result};

/// Resolved Clang executable plus an exact persisted identity. The executable
/// digest makes replacement unambiguous; `--version` remains in the identity
/// for diagnostics and toolchain-version auditability.
#[derive(Debug, Clone)]
#[doc(hidden)]
pub struct ClangToolchain {
    executable: PathBuf,
    executable_digest: [u8; 32],
    version: String,
    identity: String,
    llvm_major: Option<u32>,
}

#[doc(hidden)]
impl ClangToolchain {
    pub fn discover(cache: Option<&ObjectCache>) -> Result<Self> {
        let executable = resolve_executable("clang")?;
        let executable_bytes = std::fs::read(&executable).jit("read clang executable")?;
        let executable_digest: [u8; 32] = Sha256::digest(&executable_bytes).into();
        let probe_input = executable_digest;
        let version = if let Some(cache) = cache {
            cache.get_or_create_probe("clang-version", &probe_input, || run_probe(&executable, &["--version"]))?
        } else {
            run_probe(&executable, &["--version"])?
        };
        let version = String::from_utf8(version)
            .map_err(|error| Error::JitCompilation { reason: format!("clang --version was not UTF-8: {error}") })?;
        let version = version.trim().to_string();
        let llvm_major = clang_major_version(&version);
        let identity = format!("path={};sha256={};version={version}", executable.display(), hex(&executable_digest));
        Ok(Self { executable, executable_digest, version, identity, llvm_major })
    }

    /// The LLVM major version this clang reports, when its banner names one.
    pub fn llvm_major(&self) -> Option<u32> {
        self.llvm_major
    }

    /// The SHA-256 of the executable, which keys the probes persisted of it.
    pub fn digest(&self) -> &[u8; 32] {
        &self.executable_digest
    }

    pub fn identity(&self) -> &str {
        &self.identity
    }

    /// `clang --version`'s output, trimmed.
    pub fn version(&self) -> &str {
        &self.version
    }

    /// Resolve `flags` into the concrete target description clang will use —
    /// `-###` reports the selected `-target-cpu` and feature list — so it can
    /// be persisted as `CompilerIdentity::target_architecture`.
    pub fn target_identity(&self, cache: Option<&ObjectCache>, flags: &[String]) -> Result<String> {
        let probe_input = probe_key(&self.executable_digest, flags, host_cpu_fingerprint());
        let create = || {
            let mut command = Command::new(&self.executable);
            command.args(flags).arg("-###").stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::piped());
            let output = command.output().jit("probe clang target architecture")?;
            if !output.status.success() {
                return Err(Error::JitCompilation {
                    reason: format!("clang target probe failed:\n{}", String::from_utf8_lossy(&output.stderr)),
                });
            }
            let mut identity = output.stderr;
            identity.extend_from_slice(&output.stdout);
            Ok(identity)
        };
        let output = match (cache, &probe_input) {
            (Some(cache), Some(probe_input)) => cache.get_or_create_probe("clang-target", probe_input, create)?,
            _ => create()?,
        };
        String::from_utf8(output)
            .map_err(|error| Error::JitCompilation { reason: format!("clang target probe was not UTF-8: {error}") })
    }

    /// The LLVM tool `name` (`llvm-objdump`) installed beside this clang, else the one on `PATH`.
    pub fn sibling(&self, name: &str) -> Result<PathBuf> {
        let beside = self.executable.parent().map(|dir| dir.join(name)).filter(|tool| tool.is_file());
        beside.map_or_else(|| resolve_executable(name), Ok)
    }

    pub(crate) fn command(&self) -> Command {
        Command::new(&self.executable)
    }

    /// Does this clang advertise `target` (an LLVM target name such as
    /// `amdgcn` or `nvptx64`)? Memoized per executable: an installation does
    /// not change during a run, and the probe forks a subprocess.
    pub fn has_target(&self, target: &'static str) -> bool {
        cached_target(&self.executable, target)
    }

    /// Feed LLVM IR text to clang on stdin and return its stdout. `args` must
    /// already select `-x ir`, the target and the output form; `what` names
    /// the target in diagnostics.
    pub fn compile_ir(&self, args: &[String], ir: &str, what: &str) -> Result<Vec<u8>> {
        let mut command = self.command();
        command.args(args);
        run_piped(command, ir.as_bytes(), &format!("clang {what} compilation"))
    }
}

thread_local! {
    /// When the compiler processes this thread runs are killed ([`with_compile_deadline`]).
    static DEADLINE: std::cell::Cell<Option<Instant>> = const { std::cell::Cell::new(None) };
}

/// `f` with every compiler process this thread runs before `deadline` killed
/// there, its compile failing: a tuner's candidate whose compile would take
/// minutes is not worth them. Compiles fanned out to other threads keep none.
pub fn with_compile_deadline<R>(deadline: Instant, f: impl FnOnce() -> R) -> R {
    struct Restore(Option<Instant>);
    impl Drop for Restore {
        fn drop(&mut self) {
            DEADLINE.set(self.0);
        }
    }
    let _restore = Restore(DEADLINE.replace(Some(deadline)));
    f()
}

/// Run `command` with `input` on its stdin and return its stdout; a failing
/// status carries the stderr, and empty output is a failure too (`what`
/// names the tool in both). Under a [`with_compile_deadline`] the process
/// is killed at the deadline.
#[doc(hidden)]
pub fn run_piped(mut command: Command, input: &[u8], what: &str) -> Result<Vec<u8>> {
    let child = spawn_compiler(&mut command, "spawn the compiler")?;
    let output = wait_compiler(child, input, what)?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        return Err(Error::JitCompilation { reason: format!("{what} failed:\n{stderr}") });
    }
    if output.stdout.is_empty() {
        return Err(Error::JitCompilation { reason: format!("{what} produced empty output") });
    }
    Ok(output.stdout)
}

/// A compiler process with its input, output and error piped. Under a
/// [`with_compile_deadline`] it is its own process group, so a kill at the
/// deadline reaches the tools the driver runs (the linker), which would hold
/// the pipes open.
fn spawn_compiler(command: &mut Command, what: &'static str) -> Result<std::process::Child> {
    #[cfg(unix)]
    if DEADLINE.get().is_some() {
        std::os::unix::process::CommandExt::process_group(command, 0);
    }
    command.stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped()).spawn().jit(what)
}

/// A compiler's output once it exits, `input` written and its pipes drained
/// meanwhile. Under a [`with_compile_deadline`] on this thread the process is
/// killed there and its compile fails ([`wait_until`]).
pub(crate) fn wait_compiler(mut child: std::process::Child, input: &[u8], what: &str) -> Result<std::process::Output> {
    match DEADLINE.get() {
        Some(deadline) => wait_until(child, input, deadline, what),
        None => {
            child.stdin.take().expect("stdin piped").write_all(input).jit("write the compiler's stdin")?;
            child.wait_with_output().jit("wait for the compiler")
        }
    }
}

/// `child`'s output once it exits, `input` written and its pipes drained
/// meanwhile; killed and an error at `deadline`.
fn wait_until(
    mut child: std::process::Child,
    input: &[u8],
    deadline: Instant,
    what: &str,
) -> Result<std::process::Output> {
    let (mut stdin, stdout, stderr) = (child.stdin.take(), child.stdout.take(), child.stderr.take());
    std::thread::scope(|s| {
        // A stream the caller did not pipe has nothing to drain: a compile
        // writing its object to a file pipes no stdout.
        let drain = |pipe: Option<Box<dyn std::io::Read + Send>>| {
            s.spawn(move || {
                let mut bytes = vec![];
                if let Some(mut pipe) = pipe {
                    let _ = pipe.read_to_end(&mut bytes);
                }
                bytes
            })
        };
        let (stdout, stderr) = (drain(stdout.map(|p| Box::new(p) as _)), drain(stderr.map(|p| Box::new(p) as _)));
        // Dropped once written: the compiler sees the end of its input.
        let written = s.spawn(move || stdin.take().expect("stdin piped").write_all(input));
        let mut poll = std::time::Duration::from_millis(1);
        let status = loop {
            if let Some(status) = child.try_wait().jit("wait for the compiler")? {
                break status;
            }
            let now = Instant::now();
            if now >= deadline {
                // SAFETY: a signal to the group `run_piped` gave the child, which is not reaped yet.
                #[cfg(unix)]
                unsafe {
                    libc::killpg(child.id() as libc::pid_t, libc::SIGKILL);
                }
                let _ = child.kill();
                let _ = child.wait();
                return Err(Error::JitCompilation { reason: format!("{what} killed at its deadline") });
            }
            std::thread::sleep(poll.min(deadline - now));
            poll = (poll * 2).min(std::time::Duration::from_millis(20));
        };
        let joined = |h: std::thread::ScopedJoinHandle<'_, Vec<u8>>| h.join().unwrap_or_default();
        let output = std::process::Output { status, stdout: joined(stdout), stderr: joined(stderr) };
        if status.success() {
            written.join().expect("the stdin writer").jit("write the compiler's stdin")?;
        }
        Ok(output)
    })
}

/// Does `executable` list `target` under `--print-targets`?
pub(crate) fn probe_target(executable: &Path, target: &str) -> bool {
    let Ok(output) = Command::new(executable).arg("--print-targets").output() else { return false };
    output.status.success()
        && String::from_utf8_lossy(&output.stdout).lines().any(|line| line.split_whitespace().next() == Some(target))
}

/// [`probe_target`] memoized per executable for the process: an installation
/// does not change during a run, and the probe forks a subprocess.
fn cached_target(executable: &Path, target: &'static str) -> bool {
    static CACHE: std::sync::OnceLock<papaya::HashMap<(PathBuf, &'static str), bool>> = std::sync::OnceLock::new();
    let probed = CACHE.get_or_init(papaya::HashMap::new).pin();
    let key = (executable.to_path_buf(), target);
    if let Some(known) = probed.get(&key) {
        return *known;
    }
    let result = probe_target(executable, target);
    probed.insert(key, result);
    result
}

/// Does the `clang` on `PATH` advertise `target`?
#[doc(hidden)]
pub fn path_clang_has_target(target: &'static str) -> bool {
    cached_target(Path::new("clang"), target)
}

/// When `env_var` names a directory, write `ir` there as [`dump_name`]`(tag, ir, "ll")`.
#[doc(hidden)]
pub fn dump_ir(env_var: &str, tag: &str, ir: &str) {
    dump(env_var, &dump_name(tag, ir, "ll"), ir.as_bytes());
}

/// When `env_var` names a directory, write `bytes` there as `name`.
#[doc(hidden)]
pub fn dump(env_var: &str, name: &str, bytes: &[u8]) {
    let Ok(dir) = std::env::var(env_var) else { return };
    let _ = std::fs::create_dir_all(&dir);
    let _ = std::fs::write(Path::new(&dir).join(name), bytes);
}

/// The file a dump of what `ir` compiles to takes: `<tag>_<module>_<digest>.<ext>`.
/// The module name comes from the `; ModuleID = '<name>'` directive, so each
/// kernel lands in its own file (the dispatcher pre-compiles many kernels
/// ahead of any dispatch: one fixed path would hold only the last); the
/// digest, the first four bytes of the IR's SHA-256 in hex, keeps apart two
/// programs of one name (the configs of a tile kernel) and gives an IR and
/// its assembly one stem.
#[doc(hidden)]
pub fn dump_name(tag: &str, ir: &str, ext: &str) -> String {
    let module = ir
        .lines()
        .find_map(|l| l.strip_prefix("; ModuleID = '").and_then(|s| s.strip_suffix("'")))
        .unwrap_or("unknown");
    // Kernel names are `[A-Za-z0-9_]` in practice; be defensive anyway.
    let safe: String = module.chars().map(|c| if c.is_ascii_alphanumeric() || c == '_' { c } else { '_' }).collect();
    let digest: String = Sha256::digest(ir.as_bytes())[..4].iter().map(|b| format!("{b:02x}")).collect();
    format!("{tag}_{safe}_{digest}.{ext}")
}

/// Probe-cache key for one flag set, or `None` when the result must not be
/// shared at all.
///
/// `-march=native` / `-mcpu=native` resolve against the *running* CPU, so a
/// `-###` result cached in a directory shared between machines would hand a
/// second host the first host's `-target-cpu` — and, through
/// `CompilerIdentity::target_architecture`, its compiled objects. Tinygrad
/// avoids this by never resolving `native` implicitly: its CPU compiler is
/// constructed from an explicit `<arch>,<cpu>,<feats>` string
/// (`runtime/support/compiler_cpu.py:8-15`) that is baked into the cache key
/// (`compiler_llvm.py:46`). We keep `native` and discriminate on the host
/// instead.
#[doc(hidden)]
pub fn probe_key(executable_digest: &[u8; 32], flags: &[String], host: Option<&[u8; 32]>) -> Option<Vec<u8>> {
    let mut input = Vec::with_capacity(executable_digest.len() + flags.len() * 16);
    input.extend_from_slice(executable_digest);
    for flag in flags {
        input.extend_from_slice(&(flag.len() as u64).to_le_bytes());
        input.extend_from_slice(flag.as_bytes());
    }
    if flags.iter().any(|flag| flag.contains("native")) {
        input.extend_from_slice(host?);
    }
    Some(input)
}

/// Digest of the stable `/proc/cpuinfo` lines that decide what `native`
/// resolves to. Per-core frequency and bogomips are excluded: they change
/// between runs on one machine and must not evict the probe.
fn host_cpu_fingerprint() -> Option<&'static [u8; 32]> {
    static FINGERPRINT: std::sync::OnceLock<Option<[u8; 32]>> = std::sync::OnceLock::new();
    FINGERPRINT
        .get_or_init(|| {
            const STABLE: &[&str] = &[
                "vendor_id",
                "cpu family",
                "model",
                "model name",
                "stepping",
                "flags",
                "Features",
                "CPU implementer",
                "CPU architecture",
                "CPU variant",
                "CPU part",
                "isa",
                "uarch",
            ];
            let cpuinfo = std::fs::read_to_string("/proc/cpuinfo").ok()?;
            let mut digest = Sha256::new();
            digest.update(std::env::consts::ARCH.as_bytes());
            for line in cpuinfo.lines() {
                let Some((key, _)) = line.split_once(':') else { continue };
                if STABLE.contains(&key.trim()) {
                    digest.update(line.trim().as_bytes());
                    digest.update(b"\n");
                }
            }
            Some(digest.finalize().into())
        })
        .as_ref()
}

/// `CompilerIdentity::object_format` of the relocatable ELF objects the
/// in-memory loader takes, which both LLVM producers and `clang -c` emit.
#[doc(hidden)]
pub const RELOCATABLE_OBJECT_FORMAT: &str = "elf-relocatable-svod-jit-loader-v1";

/// `CompilerIdentity::object_format` of what the C path emits. Selected here,
/// beside the `c_object_flags` and `validate_c_object` the same cfg selects,
/// so unified features across crates cannot make the emitted object and the
/// cached identity disagree.
#[cfg(feature = "dlopen-fallback")]
#[doc(hidden)]
pub const C_OBJECT_FORMAT: &str = "elf-shared-dlopen-v1";

#[cfg(not(feature = "dlopen-fallback"))]
#[doc(hidden)]
pub const C_OBJECT_FORMAT: &str = RELOCATABLE_OBJECT_FORMAT;

#[doc(hidden)]
pub fn c_object_flags() -> Vec<String> {
    #[cfg(feature = "dlopen-fallback")]
    {
        let march = match std::env::consts::ARCH {
            "x86_64" | "loongarch64" => "-march=native",
            "riscv64" => "-march=rv64g",
            _ => "-mcpu=native",
        };
        let mut flags = vec!["-shared", "-O2", march, "-fPIC", "-fno-math-errno", "-fno-ident", "-lm", "-x", "c"]
            .into_iter()
            .map(str::to_string)
            .collect::<Vec<_>>();
        #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
        flags.push("-ffixed-x18".into());
        flags.extend(["-", "-o", "<temporary-shared-object>"].map(str::to_string));
        flags
    }
    #[cfg(not(feature = "dlopen-fallback"))]
    {
        crate::jit_loader::c_object_flags()
    }
}

#[doc(hidden)]
pub fn compile_c_object(toolchain: &ClangToolchain, src: &str, flags: &[String]) -> Result<Vec<u8>> {
    #[cfg(not(feature = "dlopen-fallback"))]
    {
        let child = spawn_compiler(toolchain.command().args(flags), "spawn clang (is clang installed?)")?;
        let output = wait_compiler(child, src.as_bytes(), "clang compilation")?;
        if !output.status.success() {
            return Err(Error::JitCompilation {
                reason: format!(
                    "clang compilation failed:\n{}\nSource:\n{src}",
                    String::from_utf8_lossy(&output.stderr)
                ),
            });
        }
        if output.stdout.is_empty() {
            return Err(Error::JitCompilation { reason: "clang produced empty output".into() });
        }
        Ok(output.stdout)
    }
    #[cfg(feature = "dlopen-fallback")]
    {
        let directory = tempfile::tempdir().jit("create clang output directory")?;
        let output_path = directory.path().join("kernel.so");
        let mut args = flags.to_vec();
        *args.last_mut().expect("C flags have output placeholder") = output_path.display().to_string();
        #[cfg(unix)]
        let mut command = {
            let mut command = toolchain.command();
            if DEADLINE.get().is_some() {
                std::os::unix::process::CommandExt::process_group(&mut command, 0);
            }
            command
        };
        #[cfg(not(unix))]
        let mut command = toolchain.command();
        let child = command
            .args(&args)
            .stdin(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .jit("spawn clang shared-object compiler")?;
        let output = wait_compiler(child, src.as_bytes(), "clang shared-object compilation")?;
        if !output.status.success() {
            return Err(Error::JitCompilation {
                reason: format!("clang shared-object compilation failed:\n{}", String::from_utf8_lossy(&output.stderr)),
            });
        }
        std::fs::read(output_path).jit("read clang shared object")
    }
}

#[doc(hidden)]
pub fn validate_c_object(bytes: &[u8], symbol: &str) -> Result<()> {
    #[cfg(not(feature = "dlopen-fallback"))]
    let expected_kind = ObjectKind::Relocatable;
    #[cfg(feature = "dlopen-fallback")]
    let expected_kind = ObjectKind::Dynamic;
    validate_host_object(bytes, symbol, expected_kind)
}

#[doc(hidden)]
pub fn validate_relocatable_object(bytes: &[u8], symbol: &str) -> Result<()> {
    validate_host_object(bytes, symbol, ObjectKind::Relocatable)
}

fn validate_host_object(bytes: &[u8], symbol: &str, expected_kind: ObjectKind) -> Result<()> {
    let file = object::File::parse(bytes).jit("parse cached CPU object")?;
    if file.format() != BinaryFormat::Elf
        || file.endianness() != host_endianness()
        || file.architecture() != host_architecture()?
    {
        return Err(Error::JitCompilation { reason: "cached CPU object has incompatible ELF target".into() });
    }
    if file.kind() != expected_kind {
        return Err(Error::JitCompilation {
            reason: format!("cached CPU object kind {:?} does not match expected {expected_kind:?}", file.kind()),
        });
    }
    if !file.symbols().any(|candidate| candidate.is_definition() && candidate.name() == Ok(symbol)) {
        return Err(Error::JitCompilation { reason: format!("cached CPU object has no entry symbol {symbol:?}") });
    }
    Ok(())
}

fn host_architecture() -> Result<Architecture> {
    match std::env::consts::ARCH {
        "x86_64" => Ok(Architecture::X86_64),
        "aarch64" => Ok(Architecture::Aarch64),
        "riscv64" => Ok(Architecture::Riscv64),
        "loongarch64" => Ok(Architecture::LoongArch64),
        "powerpc64" => Ok(Architecture::PowerPc64),
        arch => Err(Error::JitCompilation { reason: format!("unsupported CPU object architecture {arch}") }),
    }
}

fn host_endianness() -> Endianness {
    if cfg!(target_endian = "little") { Endianness::Little } else { Endianness::Big }
}

#[doc(hidden)]
pub fn resolve_executable(name: &str) -> Result<PathBuf> {
    let path = std::env::var_os("PATH").ok_or_else(|| Error::JitCompilation { reason: "PATH is not set".into() })?;
    for directory in std::env::split_paths(&path) {
        let candidate = directory.join(name);
        if candidate.is_file() {
            return candidate.canonicalize().jit("canonicalize clang executable");
        }
    }
    Err(Error::JitCompilation { reason: format!("{name} not found in PATH") })
}

/// The LLVM major version `clang --version` names (`clang version 22.1.8`,
/// `Ubuntu clang version 22.1.0 (…)`); `None` when it names none.
#[doc(hidden)]
pub fn clang_major_version(version: &str) -> Option<u32> {
    let (_, rest) = version.split_once("clang version ")?;
    rest.split(|c: char| !c.is_ascii_digit()).next()?.parse().ok()
}

#[doc(hidden)]
pub fn run_probe(executable: &Path, args: &[&str]) -> Result<Vec<u8>> {
    let output = Command::new(executable).args(args).output().jit("run compiler identity probe")?;
    if !output.status.success() {
        return Err(Error::JitCompilation {
            reason: format!(
                "{} identity probe failed:\n{}",
                executable.display(),
                String::from_utf8_lossy(&output.stderr)
            ),
        });
    }
    let mut bytes = output.stdout;
    bytes.extend_from_slice(&output.stderr);
    Ok(bytes)
}

pub(crate) fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|byte| format!("{byte:02x}")).collect()
}

// Default: JIT ELF loader (no temp files, no dlopen)
#[cfg(not(feature = "dlopen-fallback"))]
pub use crate::jit_loader::JitKernel as ClangKernel;

// Fallback: dlopen-based loading
#[cfg(feature = "dlopen-fallback")]
mod dlopen_impl {
    use crate::Result;
    use crate::dispatch::KernelCif;
    use crate::error::JitResultExt;

    /// A compiled C kernel loaded as a shared library.
    pub struct ClangKernel {
        _lib: libloading::Library,
        fn_ptr: *const (),
        name: String,
        var_names: Vec<String>,
        cif: KernelCif,
        _tmp_dir: tempfile::TempDir,
    }

    // SAFETY: The function pointer points to read-only compiled code
    // in the loaded shared library. Multiple threads can call it concurrently.
    unsafe impl Send for ClangKernel {}
    unsafe impl Sync for ClangKernel {}

    impl ClangKernel {
        pub fn compile_with_abi(
            src: &str,
            name: &str,
            var_names: Vec<String>,
            abi: &[svod_device::device::AbiParamDescriptor],
        ) -> Result<Self> {
            let buffer_count = abi.iter().filter(|arg| arg.is_storage()).count();
            svod_device::device::validate_abi_descriptors(abi, buffer_count, &var_names)?;
            let toolchain = super::ClangToolchain::discover(None)?;
            let flags = super::c_object_flags();
            let bytes = super::compile_c_object(&toolchain, src, &flags)?;
            Self::load_object_with_abi(&bytes, name, var_names, abi)
        }

        pub fn load_object_with_abi(
            bytes: &[u8],
            name: &str,
            var_names: Vec<String>,
            abi: &[svod_device::device::AbiParamDescriptor],
        ) -> Result<Self> {
            let buffer_count = abi.iter().filter(|arg| arg.is_storage()).count();
            svod_device::device::validate_abi_descriptors(abi, buffer_count, &var_names)?;
            super::validate_c_object(bytes, name)?;
            let tmp_dir = tempfile::tempdir().jit("create shared-object load directory")?;
            let so_path = tmp_dir.path().join(format!("{name}.so"));
            std::fs::write(&so_path, bytes).jit("write cached shared object")?;
            let lib = unsafe { libloading::Library::new(&so_path).jit("load shared library")? };

            let fn_ptr = unsafe {
                let func: libloading::Symbol<unsafe extern "C" fn()> = lib
                    .get(name.as_bytes())
                    .map_err(|e| crate::Error::FunctionNotFound { name: format!("{name}: {e}") })?;
                *func as *const ()
            };

            let cif = KernelCif::from_abi(abi)?;
            tracing::debug!(target: "svod_runtime::clang", { kernel.name = %name }, "Clang kernel compiled and loaded (dlopen)");

            Ok(Self { _lib: lib, fn_ptr, name: name.to_string(), var_names, cif, _tmp_dir: tmp_dir })
        }

        /// Execute the kernel with buffer pointers and variable values.
        ///
        /// # Safety
        ///
        /// Caller must ensure buffer pointers are valid/aligned and `vals` length
        /// matches `var_names`.
        pub unsafe fn execute_with_vals(&self, buffers: &[*mut u8], vals: &[i64]) -> Result<()> {
            unsafe { self.cif.dispatch(self.fn_ptr, buffers, vals, None)? };
            Ok(())
        }

        #[doc(hidden)]
        pub fn cif(&self) -> &KernelCif {
            &self.cif
        }

        pub fn var_names(&self) -> &[String] {
            &self.var_names
        }

        pub fn fn_ptr(&self) -> *const () {
            self.fn_ptr
        }

        pub fn name(&self) -> &str {
            &self.name
        }
    }
}

#[cfg(feature = "dlopen-fallback")]
pub use dlopen_impl::ClangKernel;

#[cfg(test)]
#[path = "test/unit/clang.rs"]
mod tests;
