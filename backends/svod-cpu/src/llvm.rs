//! LLVM JIT compilation: IR text → relocatable object → ELF loader.
//!
//! Objects come from libLLVM in process when it can be loaded (see
//! `llvm_inprocess`), otherwise from `clang -x ir -c -O3` stdin→stdout. Either
//! way the result goes through the shared JIT ELF loader; no linked LLVM
//! required.

use tracing::debug;

use svod_runtime::Result;
use svod_runtime::clang::ClangToolchain;
use svod_runtime::object_cache::{CompilerIdentity, OBJECT_CACHE_SCHEMA, ObjectCache};

use crate::dispatch::KernelCif;

/// LLVM JIT-compiled kernel using external clang + mmap ELF loader.
pub struct LlvmKernel {
    _mmap: memmap2::MmapMut,
    fn_ptr: *const (),
    entry_point: String,
    name: String,
    var_names: Vec<String>,
    cif: KernelCif,
}

// SAFETY: Function pointer points to read-only compiled code in mmap'd memory.
// Multiple threads can call it concurrently.
unsafe impl Send for LlvmKernel {}
unsafe impl Sync for LlvmKernel {}

impl LlvmKernel {
    pub fn compile_ir_with_abi(
        ir: &str,
        entry_point: impl Into<String>,
        name: impl Into<String>,
        var_names: Vec<String>,
        abi: &[svod_device::device::AbiParamDescriptor],
    ) -> Result<Self> {
        let entry_point = entry_point.into();
        let name = name.into();
        let buffer_count = abi.iter().filter(|arg| arg.is_storage()).count();
        svod_device::device::validate_abi_descriptors(abi, buffer_count, &var_names)?;
        debug!(kernel.name = %name, ir.length = ir.len(), "Compiling LLVM IR");
        if let Ok(dir) = std::env::var("SVOD_DUMP_LLVM_IR") {
            let path = std::path::Path::new(&dir).join(format!("{name}.ll"));
            let _ = std::fs::create_dir_all(&dir);
            let _ = std::fs::write(&path, ir);
        }
        if let Ok(dir) = std::env::var("SVOD_DUMP_POST_O2_IR") {
            let _ = std::fs::create_dir_all(&dir);
            if let Some(post_ir) = compile_ir_to_post_opt_text(ir) {
                let path = std::path::Path::new(&dir).join(format!("{name}.post.ll"));
                let _ = std::fs::write(&path, post_ir);
            }
        }
        let obj = compile_ir_to_object(ir)?;
        Self::load_object_with_abi(&obj, entry_point, name, var_names, abi)
    }

    pub fn load_object_with_abi(
        object: &[u8],
        entry_point: impl Into<String>,
        name: impl Into<String>,
        var_names: Vec<String>,
        abi: &[svod_device::device::AbiParamDescriptor],
    ) -> Result<Self> {
        let entry_point = entry_point.into();
        let name = name.into();
        let buffer_count = abi.iter().filter(|arg| arg.is_storage()).count();
        svod_device::device::validate_abi_descriptors(abi, buffer_count, &var_names)?;
        crate::clang::validate_relocatable_object(object, &entry_point)?;
        let (fn_ptr, mmap) = crate::jit_loader::jit_load(object, &entry_point)?;
        let cif = KernelCif::from_abi(abi)?;
        debug!(kernel.name = %name, "LLVM kernel object loaded");
        Ok(Self { _mmap: mmap, fn_ptr, entry_point, name, var_names, cif })
    }

    /// Compile a RenderedKernel from the codegen crate.
    pub fn compile(kernel: &svod_codegen::RenderedKernel) -> Result<Self> {
        Self::compile_ir_with_abi(&kernel.code, &kernel.name, &kernel.name, kernel.var_names.clone(), &kernel.abi)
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

    /// Execute the kernel with buffer pointers and variable values.
    ///
    /// # Safety
    ///
    /// Caller must ensure buffer pointers are valid/aligned and `vals` length
    /// matches `var_names`.
    pub unsafe fn execute_with_vals(&self, buffers: &[u64], vals: &[i64]) -> Result<()> {
        debug!(
            kernel.entry_point = %self.entry_point,
            kernel.num_buffers = buffers.len(),
            kernel.num_vals = vals.len(),
            "Executing LLVM kernel"
        );

        unsafe { self.cif.dispatch(self.fn_ptr, buffers, vals, None)? };

        Ok(())
    }

    pub(crate) fn cif(&self) -> &KernelCif {
        &self.cif
    }
}

/// Compile LLVM IR text to a relocatable object with whichever producer is
/// available.
fn compile_ir_to_object(ir: &str) -> Result<Vec<u8>> {
    llvm_object_producer(None)?.0.compile(ir)
}

/// Where LLVM-backend objects come from. Both emit `<arch>-none-unknown-elf`
/// relocatable objects for the JIT ELF loader.
pub(crate) struct ClangBackend {
    pub(crate) toolchain: ClangToolchain,
    pub(crate) flags: Vec<String>,
    pub(crate) base_features: String,
}

impl ClangBackend {
    fn compile(&self, ir: &str) -> Result<Vec<u8>> {
        let merged = merge_ir_target_features(ir, &self.base_features);
        compile_ir_to_object_with(&self.toolchain, &merged, &self.flags)
    }
}

pub(crate) enum LlvmObjectProducer {
    InProcess {
        library: &'static crate::llvm_inprocess::LlvmLibrary,
        cpu: String,
        features: String,
        /// Subprocess clang fallback for AArch64 streaming-SVE (`aarch64_pstate_sm_body`)
        /// modules when in-process `libLLVM` is affected by upstream LLVM 23
        /// streaming-SVE codegen bugs (`v8bf16` ISel crash / `copyPhysReg` trap).
        sme_fallback: Option<Box<ClangBackend>>,
    },
    Clang(ClangBackend),
}

impl LlvmObjectProducer {
    pub(crate) fn compile(&self, ir: &str) -> Result<Vec<u8>> {
        match self {
            Self::InProcess { library, cpu, features, sme_fallback } => {
                if let Some(clang) = sme_fallback
                    && ir.contains("aarch64_pstate_sm_body")
                {
                    return clang.compile(ir);
                }
                library.compile_ir_to_object_for(cpu, features, ir).map_err(Into::into)
            }
            Self::Clang(clang) => clang.compile(ir),
        }
    }
}

fn push_feature_unique<'a>(list: &mut Vec<&'a str>, tok: &'a str) {
    let tok = tok.trim();
    if tok.is_empty() {
        return;
    }
    let bare = tok.trim_start_matches(['+', '-']);
    list.retain(|existing| existing.trim_start_matches(['+', '-']) != bare);
    list.push(tok);
}

/// Merge resolved node/host `base_features` and `platform_target_features()`
/// into any function-level `"target-features"="..."` attribute in `ir`.
///
/// LLVM treats a function's `"target-features"` attribute as a replacement for
/// `TargetMachine`'s `TargetFS` rather than an additive overlay. Without
/// merging, kernels carrying `; target_feature: +amx-tile` or `+sme` would
/// strip host features (`+avx512f`, `+avx2`, `+fma`, `+dotprod`, `+reserve-x18`, etc.).
pub(crate) fn merge_ir_target_features<'a>(ir: &'a str, base_features: &str) -> std::borrow::Cow<'a, str> {
    const PREFIX: &str = "\"target-features\"=\"";
    if !ir.contains(PREFIX) {
        return std::borrow::Cow::Borrowed(ir);
    }

    let mut base: Vec<&str> = Vec::new();
    for tok in base_features.split(',') {
        push_feature_unique(&mut base, tok);
    }
    for &tok in crate::llvm_inprocess::platform_target_features() {
        push_feature_unique(&mut base, tok);
    }

    let mut out = String::with_capacity(ir.len() + base_features.len() + 64);
    let mut rest = ir;
    while let Some(pos) = rest.find(PREFIX) {
        let val_start = pos + PREFIX.len();
        out.push_str(&rest[..val_start]);
        let after_prefix = &rest[val_start..];
        let Some(end_rel) = after_prefix.find('"') else {
            out.push_str(after_prefix);
            return std::borrow::Cow::Owned(out);
        };
        let extra = &after_prefix[..end_rel];
        let mut merged: Vec<&str> = base.clone();
        for tok in extra.split(',') {
            push_feature_unique(&mut merged, tok);
        }
        for &tok in crate::llvm_inprocess::platform_target_features() {
            push_feature_unique(&mut merged, tok);
        }
        out.push_str(&merged.join(","));
        out.push('"');
        rest = &after_prefix[end_rel + 1..];
    }
    out.push_str(rest);
    std::borrow::Cow::Owned(out)
}

/// Pick the object producer and its persisted identity: libLLVM in process
/// when it loads (and `SVOD_LLVM_INPROCESS` is not `0`), else the clang
/// subprocess. The identities differ so cached objects never cross producers.
pub(crate) fn llvm_object_producer(cache: Option<&ObjectCache>) -> Result<(LlvmObjectProducer, CompilerIdentity)> {
    let profile =
        svod_device::CpuNodeProfile::probe(0).unwrap_or_else(|_| svod_device::CpuNodeProfile::synthetic_default());
    llvm_object_producer_for_profile(cache, &profile)
}

/// Pick the object producer and persisted identity tuned for a specific CPU node profile.
pub(crate) fn llvm_object_producer_for_profile(
    cache: Option<&ObjectCache>,
    profile: &svod_device::CpuNodeProfile,
) -> Result<(LlvmObjectProducer, CompilerIdentity)> {
    use crate::llvm_inprocess::LlvmLibrary;

    let abi = format!(
        "svod-llvm-kernel-abi-v1;pointer-width={};endian={}",
        usize::BITS,
        if cfg!(target_endian = "little") { "little" } else { "big" }
    );
    let identity =
        |backend: &str, target_architecture: String, toolchain: String, flags: Vec<String>| CompilerIdentity {
            schema: OBJECT_CACHE_SCHEMA,
            backend: backend.into(),
            target_architecture,
            toolchain,
            flags,
            abi: abi.clone(),
            object_format: "elf-relocatable-svod-jit-loader-v1".into(),
        };
    match crate::llvm_inprocess::library() {
        Ok(library) => {
            debug!(version = %library.version_string(), "LLVM backend compiles in process through libLLVM");
            let (cpu, features) = library.resolve_node_target(profile);
            let target_id = library.target_identity_for(&cpu, &features);
            // Upstream LLVM 23 (bundled in rustc 1.100+) hits `v8bf16` ISel
            // crashes and `AArch64InstrInfo::copyPhysReg` bugs inside
            // `aarch64_pstate_sm_body` streaming-SVE functions. Route those
            // modules through the host `clang` subprocess when available so
            // non-SME kernels keep fast in-process compilation while SME
            // kernels stay crash-free.
            let sme_fallback = if cfg!(target_arch = "aarch64") && library.version()[0] >= 23 {
                discover_clang_backend(cache, profile).ok().map(|(backend, _)| Box::new(backend))
            } else {
                None
            };
            let toolchain = match &sme_fallback {
                Some(fb) => format!("{};sme-fallback={}", library.toolchain_identity(), fb.toolchain.identity()),
                None => library.toolchain_identity(),
            };
            let identity = identity("cpu-llvm-inprocess", target_id, toolchain, LlvmLibrary::pipeline_flags());
            Ok((LlvmObjectProducer::InProcess { library, cpu, features, sme_fallback }, identity))
        }
        Err(error) if crate::llvm_inprocess::disabled_by_env() => {
            debug!(%error, "LLVM backend compiles through the clang subprocess");
            clang_producer(cache, profile, identity)
        }
        Err(error) => {
            tracing::warn!(%error, "LLVM backend falls back to the clang subprocess");
            clang_producer(cache, profile, identity)
        }
    }
}

fn discover_clang_backend(
    cache: Option<&ObjectCache>,
    profile: &svod_device::CpuNodeProfile,
) -> Result<(ClangBackend, String)> {
    let toolchain = ClangToolchain::discover(cache)?;
    let flags = llvm_object_flags_for_profile(profile);
    let target_architecture = toolchain.target_identity(cache, &flags)?;
    let base_features = clang_base_features(&target_architecture, profile);
    Ok((ClangBackend { toolchain, flags, base_features }, target_architecture))
}

fn clang_producer(
    cache: Option<&ObjectCache>,
    profile: &svod_device::CpuNodeProfile,
    identity: impl FnOnce(&str, String, String, Vec<String>) -> CompilerIdentity,
) -> Result<(LlvmObjectProducer, CompilerIdentity)> {
    let (backend, target_architecture) = discover_clang_backend(cache, profile)?;
    let identity =
        identity("cpu-llvm-clang", target_architecture, backend.toolchain.identity().into(), backend.flags.clone());
    Ok((LlvmObjectProducer::Clang(backend), identity))
}

/// Extract the resolved comma-separated LLVM target features from `clang -###`
/// output, falling back to `profile.isa.llvm_features` + platform features.
pub(crate) fn clang_base_features(target_identity: &str, profile: &svod_device::CpuNodeProfile) -> String {
    let mut feats: Vec<&str> = Vec::new();

    // Parse `"-target-feature" "<feat>"` pairs from `clang -###` output.
    const FLAG: &str = "\"-target-feature\" \"";
    let mut rest = target_identity;
    while let Some(pos) = rest.find(FLAG) {
        let after = &rest[pos + FLAG.len()..];
        let Some(end) = after.find('"') else { break };
        push_feature_unique(&mut feats, &after[..end]);
        rest = &after[end + 1..];
    }

    for tok in profile.isa.llvm_features.split(',') {
        push_feature_unique(&mut feats, tok);
    }
    for &tok in crate::llvm_inprocess::platform_target_features() {
        push_feature_unique(&mut feats, tok);
    }
    feats.join(",")
}

#[cfg(test)]
pub(crate) fn llvm_object_flags() -> Vec<String> {
    llvm_object_flags_for_profile(&svod_device::CpuNodeProfile::synthetic_default())
}

pub(crate) fn llvm_object_flags_for_profile(profile: &svod_device::CpuNodeProfile) -> Vec<String> {
    let cpu_flag = if !profile.isa.llvm_cpu.is_empty() {
        if cfg!(target_arch = "aarch64") {
            format!("-mcpu={}", profile.isa.llvm_cpu)
        } else {
            format!("-march={}", profile.isa.llvm_cpu)
        }
    } else if profile.total_numa_nodes > 1 {
        if cfg!(target_arch = "x86_64") { "-march=x86-64".to_string() } else { "-mcpu=generic".to_string() }
    } else if cfg!(target_arch = "aarch64") {
        "-mcpu=native".to_string()
    } else {
        "-march=native".to_string()
    };

    let mut args = vec![
        "-x".to_string(),
        "ir".to_string(),
        "-c".to_string(),
        "-O3".to_string(),
        cpu_flag,
        "-fPIC".to_string(),
        "-fno-math-errno".to_string(),
        "-fno-stack-protector".to_string(),
        "-funroll-loops".to_string(),
        "-fvectorize".to_string(),
        "-fslp-vectorize".to_string(),
    ];
    for feat in profile.isa.llvm_features.split(',').map(str::trim).filter(|s| !s.is_empty()) {
        args.push("-Xclang".to_string());
        args.push("-target-feature".to_string());
        args.push("-Xclang".to_string());
        args.push(feat.to_string());
    }
    args.push(crate::jit_loader::elf_target_triple());
    args.extend(crate::jit_loader::platform_clang_flags().iter().map(|flag| (*flag).to_string()));
    args.extend(["-", "-o", "-"].map(str::to_string));
    args
}

pub(crate) fn compile_ir_to_object_with(toolchain: &ClangToolchain, ir: &str, args: &[String]) -> Result<Vec<u8>> {
    // Through the deadline-aware run: under `with_compile_deadline` a
    // candidate's compile is killed there instead of outlasting it.
    toolchain.compile_ir(args, ir, "IR")
}

/// Run the same `-O3` LLVM pass pipeline as the JIT compile but emit
/// textual LLVM IR. Returns `None` on compile failure (silent — this
/// is a diagnostic-only path, never load-bearing).
fn compile_ir_to_post_opt_text(ir: &str) -> Option<String> {
    use std::io::Write;
    use std::process::{Command, Stdio};

    let march = if cfg!(target_arch = "aarch64") { "-mcpu=native" } else { "-march=native" };
    let mut args = vec![
        "-x",
        "ir",
        "-S",
        "-emit-llvm",
        "-O3",
        march,
        "-fno-math-errno",
        "-funroll-loops",
        "-fvectorize",
        "-fslp-vectorize",
    ];
    args.extend_from_slice(crate::jit_loader::platform_clang_flags());
    args.extend_from_slice(&["-", "-o", "-"]);

    let mut child = Command::new("clang")
        .args(&args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .ok()?;
    child.stdin.take()?.write_all(ir.as_bytes()).ok()?;
    let output = child.wait_with_output().ok()?;
    if !output.status.success() {
        return None;
    }
    String::from_utf8(output.stdout).ok()
}

#[cfg(test)]
#[path = "test/unit/llvm.rs"]
mod tests;
