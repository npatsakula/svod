//! `clang -target amdgcn-amd-amdhsa` driver: lowers AMD LLVM text-IR
//! to an AMDGPU code object (ELF) that the KFD runtime can dispatch.

use svod_dtype::AmdArch;
use svod_jit::error::JitResultExt;
use tracing::debug;

use crate::clang::{ClangToolchain, dump, dump_ir, dump_name, path_clang_has_target};

/// Compile AMD LLVM IR text into a fully-linked AMDGPU code object.
///
/// `clang --target=amdgcn-amd-amdhsa -mcpu={arch}` produces an `ET_DYN` ELF
/// that already has lld's amdgpu-link step applied (clang invokes lld
/// internally for single-TU compilations), so the output is directly loadable
/// by the KFD runtime — no further link step required.
///
/// # Errors
///
/// - [`svod_jit::Error::JitCompilation`] when `clang` is missing, the AMDGPU
///   target is not enabled in the host LLVM, or compilation fails.
pub fn compile_ir_to_amd_object(ir: &str, arch: AmdArch) -> svod_jit::Result<Vec<u8>> {
    let toolchain = amd_toolchain(None)?;
    dump_amd(&toolchain, ir, arch);
    compile_ir_to_amd_object_with(&toolchain, ir, arch)
}

/// The AMDGCN assembly [`compile_ir_to_amd_object`] assembles: the same
/// flags, `-S` for `-c`, for reading what the code object holds (its
/// comments carry the registers, LDS, scratch and occupancy).
///
/// # Errors
///
/// As [`compile_ir_to_amd_object`].
pub fn compile_ir_to_amd_asm(ir: &str, arch: AmdArch) -> svod_jit::Result<Vec<u8>> {
    compile_ir_to_amd_asm_with(&amd_toolchain(None)?, ir, arch)
}

fn compile_ir_to_amd_asm_with(toolchain: &ClangToolchain, ir: &str, arch: AmdArch) -> svod_jit::Result<Vec<u8>> {
    let flags =
        amd_object_flags(ir, arch, toolchain.llvm_major()).into_iter().map(|f| if f == "-c" { "-S".into() } else { f });
    toolchain.compile_ir(&flags.collect::<Vec<_>>(), ir, &format!("amdgcn assembly (mcpu={})", arch.mcpu()))
}

/// The dumps of a kernel compiled for `arch`, whether its object then
/// comes from the object cache or from clang: its IR under
/// `SVOD_DUMP_AMD_IR`, and under `SVOD_DUMP_AMD_ASM` the AMDGCN assembly of
/// [`compile_ir_to_amd_asm`] (one more clang run per kernel), each named by
/// [`dump_name`](crate::clang::dump_name).
pub(crate) fn dump_amd(toolchain: &ClangToolchain, ir: &str, arch: AmdArch) {
    dump_ir("SVOD_DUMP_AMD_IR", arch.mcpu(), ir);
    if std::env::var_os("SVOD_DUMP_AMD_ASM").is_none() {
        return;
    }
    match compile_ir_to_amd_asm_with(toolchain, ir, arch) {
        Ok(asm) => dump("SVOD_DUMP_AMD_ASM", &dump_name(arch.mcpu(), ir, "s"), &asm),
        Err(e) => tracing::warn!("SVOD_DUMP_AMD_ASM: {e}"),
    }
}

/// The oldest clang whose AMDGPU code is verified. 20.1.2 compiles some kernels
/// that spill to wrong values or NaN, with the loop hint in place too.
pub(crate) const MIN_AMD_CLANG_MAJOR: u32 = 22;

/// The clang on `PATH`, refused for AMDGPU code when older than
/// [`MIN_AMD_CLANG_MAJOR`].
pub(crate) fn amd_toolchain(cache: Option<&crate::object_cache::ObjectCache>) -> svod_jit::Result<ClangToolchain> {
    let toolchain = ClangToolchain::discover(cache)?;
    check_amd_clang(toolchain.version())?;
    Ok(toolchain)
}

/// Refuse a clang older than [`MIN_AMD_CLANG_MAJOR`], given its `--version`
/// output; one whose version it cannot read passes.
pub(crate) fn check_amd_clang(version: &str) -> svod_jit::Result<()> {
    match crate::clang::clang_major_version(version) {
        Some(major) if major < MIN_AMD_CLANG_MAJOR => Err(svod_jit::Error::JitCompilation {
            reason: format!(
                "{} is too old for AMD GPUs: clang 20 compiles some AMDGPU kernels that spill to wrong \
                 values, and svod's AMD code is verified with clang {MIN_AMD_CLANG_MAJOR} or newer",
                version.lines().next().unwrap_or(version).trim()
            ),
        }),
        _ => Ok(()),
    }
}

/// The first LLVM whose AMDGPU matrix instructions are convergent machine
/// instructions (llvm-project #165602, and #178314 for the gfx11
/// `V_WMMA_*_twoaddr` forms).
pub(crate) const AMD_CONVERGENT_WMMA_LLVM: u32 = 23;

/// Whether machine sinking may move a `v_wmma` into a divergent branch under
/// a clang of LLVM `major`: below [`AMD_CONVERGENT_WMMA_LLVM`], or when the
/// version is unknown. Inside the branch the lanes it skips never write the
/// product's operands, so the product reads garbage.
pub(crate) fn amd_sinks_wmma(major: Option<u32>) -> bool {
    major.is_none_or(|major| major < AMD_CONVERGENT_WMMA_LLVM)
}

/// Clang driver flags for one kernel.
///
/// `-nogpulib` skips the ROCm device-library search entirely, the way tinygrad
/// drives amdgcn straight through LLVM (`runtime/support/compiler_llvm.py:19-24`
/// links no device libs). The renderer emits `@llvm.*` intrinsics for every
/// float unary the AMDGPU backend can select, so the libraries are only needed
/// when the IR still references the f64 `__ocml_*` entry points
/// (`codegen/src/llvm/amd/ops.rs::render_float_unary`). Each kernel's object
/// key carries the flags its IR selects ([`amd_object_key`]).
///
/// Below [`AMD_CONVERGENT_WMMA_LLVM`] (or when the version is unreadable)
/// machine sinking is off for IR holding a matrix product; see
/// [`amd_sinks_wmma`]. The toolchain's version is part of the cache key too.
pub(crate) fn amd_object_flags(ir: &str, arch: AmdArch, llvm_major: Option<u32>) -> Vec<String> {
    let mut flags: Vec<String> = vec![
        "-x".into(),
        "ir".into(),
        "-c".into(),
        "-O3".into(),
        "--target=amdgcn-amd-amdhsa".into(),
        format!("-mcpu={}", arch.mcpu()),
        "-mcumode".into(),
        "-nogpuinc".into(),
        "-Wno-override-module".into(),
        "-fno-math-errno".into(),
    ];
    if amd_sinks_wmma(llvm_major) && (ir.contains("@llvm.amdgcn.wmma") || ir.contains("@llvm.amdgcn.mfma")) {
        flags.extend(["-mllvm", "-disable-machine-sink"].map(str::to_string));
    }
    if !ir.contains("@__ocml_") {
        flags.push("-nogpulib".into());
    }
    flags.extend(["-", "-o", "-"].map(str::to_string));
    flags
}

/// The object-cache key of `ir`: `identity` with the flags `ir` compiles
/// with, which follow the IR, so a change of flag policy never reuses an
/// object built under the old one.
pub(crate) fn amd_object_key(
    identity: &crate::object_cache::CompilerIdentity,
    ir: &str,
    arch: AmdArch,
    llvm_major: Option<u32>,
) -> crate::object_cache::ObjectCacheKey {
    let mut identity = identity.clone();
    identity.flags = amd_object_flags(ir, arch, llvm_major);
    crate::object_cache::ObjectCacheKey::new(ir.as_bytes(), identity)
}

/// [`compile_ir_to_amd_object`] with the flags a clang of LLVM `llvm_major`
/// compiles with (the machine-sink gate among them), by this
/// host's clang: what proves a change of the IR leaves the code alone on
/// either side of the gate.
///
/// # Errors
///
/// As [`compile_ir_to_amd_object`].
pub fn compile_ir_to_amd_object_as(ir: &str, arch: AmdArch, llvm_major: u32) -> svod_jit::Result<Vec<u8>> {
    compile_ir_to_amd_object_flagged(&amd_toolchain(None)?, ir, arch, Some(llvm_major))
}

pub(crate) fn compile_ir_to_amd_object_with(
    toolchain: &ClangToolchain,
    ir: &str,
    arch: AmdArch,
) -> svod_jit::Result<Vec<u8>> {
    compile_ir_to_amd_object_flagged(toolchain, ir, arch, toolchain.llvm_major())
}

fn compile_ir_to_amd_object_flagged(
    toolchain: &ClangToolchain,
    ir: &str,
    arch: AmdArch,
    llvm_major: Option<u32>,
) -> svod_jit::Result<Vec<u8>> {
    if !toolchain.has_target("amdgcn") {
        return Err(svod_jit::Error::JitCompilation {
            reason: "AMD GPU support requires clang built with the AMDGPU target. \
                     Reinstall clang from your distro or build with \
                     -DLLVM_TARGETS_TO_BUILD='X86;AArch64;AMDGPU'."
                .to_string(),
        });
    }
    debug!(arch = arch.mcpu(), ir.length = ir.len(), "compiling amdgcn IR via clang");
    toolchain.compile_ir(&amd_object_flags(ir, arch, llvm_major), ir, &format!("amdgcn (mcpu={})", arch.mcpu()))
}

/// Validate both the generic ELF contract and the architecture encoded in
/// AMDGPU `e_flags` before cached bytes reach `AmdProgram`.
pub(crate) fn validate_amd_object(bytes: &[u8], arch: AmdArch, kernel_name: &str) -> svod_jit::Result<()> {
    use object::elf::{ELFCLASS64, ELFDATA2LSB, EM_AMDGPU};
    use object::read::elf::FileHeader;
    use object::read::{Object, ObjectSymbol};
    use object::{BinaryFormat, LittleEndian, ObjectKind};

    let header = object::elf::FileHeader64::<LittleEndian>::parse(bytes).jit("parse cached AMD ELF header")?;
    let endian = header.endian().jit("read cached AMD ELF endian")?;
    if header.e_ident().class != ELFCLASS64
        || header.e_ident().data != ELFDATA2LSB
        || header.e_machine.get(endian) != EM_AMDGPU
        || header.e_flags.get(endian).0 & 0xff != amd_elf_machine(arch)
    {
        return Err(svod_jit::Error::JitCompilation {
            reason: format!("cached AMD object is not compatible with {}", arch.mcpu()),
        });
    }
    let file = object::File::parse(bytes).jit("parse cached AMD object")?;
    if file.format() != BinaryFormat::Elf || !matches!(file.kind(), ObjectKind::Relocatable | ObjectKind::Dynamic) {
        return Err(svod_jit::Error::JitCompilation { reason: "cached AMD object has invalid ELF format".into() });
    }
    let descriptor = format!("{kernel_name}.kd");
    if !file.symbols().any(|symbol| symbol.is_definition() && symbol.name() == Ok(&descriptor)) {
        return Err(svod_jit::Error::JitCompilation {
            reason: format!("cached AMD object has no kernel descriptor {descriptor:?}"),
        });
    }
    Ok(())
}

fn amd_elf_machine(arch: AmdArch) -> u32 {
    match arch {
        AmdArch::Gfx1100 => 0x041,
        AmdArch::Gfx1101 => 0x046,
        AmdArch::Gfx1102 => 0x047,
        AmdArch::Gfx1200 => 0x048,
        AmdArch::Gfx1151 => 0x04a,
        AmdArch::Gfx942 => 0x04c,
        AmdArch::Gfx1201 => 0x04e,
        AmdArch::Gfx950 => 0x04f,
    }
}

/// Does the host `clang` advertise the `amdgpu` target?
///
/// Cached for the lifetime of the process: clang installation doesn't change
/// during a run, and the subprocess is too slow to do per-call.
pub fn has_amdgpu_target() -> bool {
    path_clang_has_target("amdgcn")
}

/// Assemble hand-written AMDGCN text for `arch`: the assembler's own
/// accept/reject of an instruction, which is how instruction availability is
/// probed per target ("instruction not supported on this GPU" names the mcpu
/// it refuses it for). No kernel is built or run.
///
/// # Errors
///
/// - [`svod_jit::Error::JitCompilation`] when `clang` is missing or too old (as
///   [`compile_ir_to_amd_object`]) or the assembler rejects the text for
///   `arch`.
pub fn assemble_gcn(asm: &str, arch: AmdArch) -> svod_jit::Result<Vec<u8>> {
    let toolchain = amd_toolchain(None)?;
    if !toolchain.has_target("amdgcn") {
        return Err(svod_jit::Error::JitCompilation {
            reason: "AMD GPU support requires clang built with the AMDGPU target.".to_string(),
        });
    }
    let flags = [
        "-x".to_string(),
        "assembler".to_string(),
        "-c".to_string(),
        "--target=amdgcn-amd-amdhsa".to_string(),
        format!("-mcpu={}", arch.mcpu()),
        "-o".to_string(),
        "-".to_string(),
        "-".to_string(),
    ];
    toolchain.compile_ir(&flags, asm, &format!("amdgcn assembly (mcpu={})", arch.mcpu()))
}

#[cfg(test)]
#[path = "../test/unit/amd_compile.rs"]
mod tests;
