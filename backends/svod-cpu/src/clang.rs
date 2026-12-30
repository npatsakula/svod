//! Host CPU C-object compilation, ELF validation, and `ClangKernel` loading.
//!
//! By default, compiles C source via `clang -c` stdin→stdout and loads the
//! resulting object via [`crate::jit_loader::JitKernel`] (no temp files, no
//! dlopen).
//!
//! With the `dlopen-fallback` feature: compiles via `clang -shared -O3` and
//! loads the resulting shared library via `dlopen`.

use object::read::{Object, ObjectSymbol};
use object::{Architecture, BinaryFormat, Endianness, ObjectKind};
use svod_runtime::clang::{ClangToolchain, wait_compiler};
use svod_runtime::error::JitResultExt;
use svod_runtime::{Error, Result};

#[cfg(feature = "dlopen-fallback")]
fn dlopen_common_flags() -> Vec<String> {
    let march = match std::env::consts::ARCH {
        "x86_64" | "loongarch64" => "-march=native",
        "riscv64" => "-march=rv64g",
        _ => "-mcpu=native",
    };
    let mut flags = vec!["-O3", march, "-fPIC", "-fno-math-errno", "-fno-ident"]
        .into_iter()
        .map(str::to_string)
        .collect::<Vec<_>>();
    #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
    flags.push("-ffixed-x18".into());
    flags
}

pub(crate) fn c_object_flags() -> Vec<String> {
    #[cfg(feature = "dlopen-fallback")]
    {
        let mut flags = vec!["-shared".to_string()];
        flags.extend(dlopen_common_flags());
        flags.extend(["-lm", "-x", "c", "-", "-o", "<temporary-shared-object>"].map(str::to_string));
        flags
    }
    #[cfg(not(feature = "dlopen-fallback"))]
    {
        crate::jit_loader::c_object_flags()
    }
}

/// Compile-only (`-c - -o -`) flags used for `clang -###` target-architecture
/// probing. Passing `-shared` to `clang -###` emits a random intermediate
/// `/tmp/--XXXXXX.o` path between `cc1` and `ld`, which makes uncached
/// `target_identity()` calls non-deterministic (e.g. in sandboxes without a
/// writable cache directory).
pub(crate) fn c_target_probe_flags() -> Vec<String> {
    #[cfg(feature = "dlopen-fallback")]
    {
        let mut flags = vec!["-c".to_string()];
        flags.extend(dlopen_common_flags());
        flags.extend(["-x", "c", "-", "-o", "-"].map(str::to_string));
        flags
    }
    #[cfg(not(feature = "dlopen-fallback"))]
    {
        crate::jit_loader::c_object_flags()
    }
}

pub(crate) fn compile_c_object(toolchain: &ClangToolchain, src: &str, flags: &[String]) -> Result<Vec<u8>> {
    #[cfg(not(feature = "dlopen-fallback"))]
    {
        let child =
            svod_runtime::clang::spawn_compiler(toolchain.command().args(flags), "spawn clang (is clang installed?)")?;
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
        use std::process::Stdio;
        let directory = tempfile::tempdir().jit("create clang output directory")?;
        let output_path = directory.path().join("kernel.so");
        let mut args = flags.to_vec();
        *args.last_mut().expect("C flags have output placeholder") = output_path.display().to_string();
        let mut command = toolchain.command();
        svod_runtime::clang::apply_compile_deadline_process_group(&mut command);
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

pub(crate) fn validate_c_object(bytes: &[u8], symbol: &str) -> Result<()> {
    #[cfg(not(feature = "dlopen-fallback"))]
    let expected_kind = ObjectKind::Relocatable;
    #[cfg(feature = "dlopen-fallback")]
    let expected_kind = ObjectKind::Dynamic;
    validate_host_object(bytes, symbol, expected_kind)
}

pub(crate) fn validate_relocatable_object(bytes: &[u8], symbol: &str) -> Result<()> {
    validate_host_object(bytes, symbol, ObjectKind::Relocatable)
}

fn validate_host_object(bytes: &[u8], symbol: &str, expected_kind: ObjectKind) -> Result<()> {
    let file = object::File::parse(bytes).jit("parse cached CPU object")?;
    let expected_format = if cfg!(target_os = "macos") && expected_kind == ObjectKind::Dynamic {
        BinaryFormat::MachO
    } else {
        BinaryFormat::Elf
    };
    if file.format() != expected_format
        || file.endianness() != host_endianness()
        || file.architecture() != host_architecture()?
    {
        return Err(Error::JitCompilation {
            reason: format!("cached CPU object has incompatible {expected_format:?} target"),
        });
    }
    if file.kind() != expected_kind {
        return Err(Error::JitCompilation {
            reason: format!("cached CPU object kind {:?} does not match expected {expected_kind:?}", file.kind()),
        });
    }
    let prefixed = format!("_{symbol}");
    let has_symbol = file.symbols().any(|candidate| {
        candidate.is_definition()
            && match candidate.name() {
                Ok(name) => name == symbol || (expected_format == BinaryFormat::MachO && name == prefixed),
                Err(_) => false,
            }
    });
    if !has_symbol {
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

// Default: JIT ELF loader (no temp files, no dlopen)
#[cfg(not(feature = "dlopen-fallback"))]
pub use crate::jit_loader::JitKernel as ClangKernel;

// Fallback: dlopen-based loading
#[cfg(feature = "dlopen-fallback")]
mod dlopen_impl {
    use svod_device::error::describe;
    use svod_runtime::error::JitResultExt;
    use svod_runtime::{Error, Result};

    use crate::dispatch::KernelCif;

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
            let toolchain = svod_runtime::clang::ClangToolchain::discover(None)?;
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
            let lib = unsafe { libloading::Library::new(&so_path) }.map_err(|source| Error::JitCompilation {
                reason: format!("load shared library {}: {}", so_path.display(), describe(&source)),
            })?;

            let fn_ptr = unsafe {
                let func: libloading::Symbol<unsafe extern "C" fn()> =
                    lib.get(name.as_bytes()).map_err(|e| Error::FunctionNotFound { name: format!("{name}: {e}") })?;
                *func as *const ()
            };

            let cif = KernelCif::from_host_abi(abi)?;
            tracing::debug!(kernel.name = %name, "Clang kernel compiled and loaded (dlopen)");

            Ok(Self { _lib: lib, fn_ptr, name: name.to_string(), var_names, cif, _tmp_dir: tmp_dir })
        }

        /// Execute the kernel with buffer pointers and variable values.
        ///
        /// # Safety
        ///
        /// Caller must ensure buffer pointers are valid/aligned and `vals` length
        /// matches `var_names`.
        pub unsafe fn execute_with_vals(&self, buffers: &[u64], vals: &[i64]) -> Result<()> {
            unsafe { self.cif.dispatch(self.fn_ptr, buffers, vals, None)? };
            Ok(())
        }

        pub(crate) fn cif(&self) -> &KernelCif {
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
