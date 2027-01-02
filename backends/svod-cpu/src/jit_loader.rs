//! JIT ELF loader: compiles C source via clang stdin→stdout, parses the
//! relocatable ELF with the `object` crate, copies sections into an anonymous
//! mmap, applies relocations, and returns an executable function pointer.
//!
//! Supports x86_64, aarch64, riscv64, loongarch64, and powerpc64le.

use std::collections::HashMap;

use object::read::{Object, ObjectSection, ObjectSymbol};
use object::{Architecture, RelocationFlags, SectionKind};

use svod_runtime::error::JitResultExt;
use svod_runtime::{Error, Result};

use crate::dispatch::KernelCif;

/// A compiled C kernel loaded via custom ELF relocator + mmap.
pub struct JitKernel {
    _mmap: memmap2::MmapMut,
    fn_ptr: *const (),
    name: String,
    var_names: Vec<String>,
    cif: KernelCif,
}

// SAFETY: Function pointer points to read-only compiled code in mmap'd memory.
// Multiple threads can call it concurrently.
unsafe impl Send for JitKernel {}
unsafe impl Sync for JitKernel {}

impl JitKernel {
    pub fn compile_with_abi(
        src: &str,
        name: &str,
        var_names: Vec<String>,
        abi: &[svod_device::device::AbiParamDescriptor],
    ) -> Result<Self> {
        let buffer_count = abi.iter().filter(|arg| arg.is_storage()).count();
        svod_device::device::validate_abi_descriptors(abi, buffer_count, &var_names)?;
        let toolchain = svod_runtime::clang::ClangToolchain::discover(None)?;
        let flags = c_object_flags();
        let object = crate::clang::compile_c_object(&toolchain, src, &flags)?;
        Self::load_object_with_abi(&object, name, var_names, abi)
    }

    pub fn load_object_with_abi(
        object: &[u8],
        name: &str,
        var_names: Vec<String>,
        abi: &[svod_device::device::AbiParamDescriptor],
    ) -> Result<Self> {
        let buffer_count = abi.iter().filter(|arg| arg.is_storage()).count();
        svod_device::device::validate_abi_descriptors(abi, buffer_count, &var_names)?;
        crate::clang::validate_relocatable_object(object, name)?;
        let (fn_ptr, mmap) = jit_load(object, name)?;
        let cif = KernelCif::from_abi(abi)?;
        Ok(Self { _mmap: mmap, fn_ptr, name: name.to_string(), var_names, cif })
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

    #[cfg(not(feature = "dlopen-fallback"))]
    pub(crate) fn cif(&self) -> &KernelCif {
        &self.cif
    }

    pub fn fn_ptr(&self) -> *const () {
        self.fn_ptr
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    pub fn var_names(&self) -> &[String] {
        &self.var_names
    }
}

// ── Compilation ─────────────────────────────────────────────────────────────

/// Returns the `--target=<arch>-none-unknown-elf` flag for the host architecture.
/// Shared between the C and LLVM IR compilation paths.
pub(crate) fn elf_target_triple() -> String {
    format!("--target={}", elf_triple())
}

/// Bare `<arch>-none-unknown-elf` triple shared by the clang and in-process
/// LLVM object producers.
pub(crate) fn elf_triple() -> String {
    let arch = std::env::consts::ARCH;
    if arch == "powerpc64" && cfg!(target_endian = "little") {
        "powerpc64le-none-unknown-elf".to_string()
    } else {
        format!("{arch}-none-unknown-elf")
    }
}

/// Extra clang flags required for correct JIT code on the host platform.
/// Shared between the C and LLVM IR compilation paths.
pub(crate) fn platform_clang_flags() -> &'static [&'static str] {
    // Reserve x18 only on macOS ARM, where the kernel clobbers it on context
    // switch. Linux ARM treats x18 as a free GPR; Windows ARM is not a target
    // svod currently supports.
    #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
    {
        &["-ffixed-x18"]
    }
    #[cfg(not(all(target_arch = "aarch64", target_os = "macos")))]
    {
        &[]
    }
}

pub(crate) fn c_object_flags() -> Vec<String> {
    let arch = std::env::consts::ARCH;

    // Architecture-specific tuning. On ARM, `-march=native` only sets the
    // base ISA family (e.g. `armv8-a`); CPU-specific tuning (Apple-Silicon
    // pipelines, NEON dual-issue scheduling, FP cost model) requires
    // `-mcpu=native`.
    let march = match arch {
        "x86_64" | "loongarch64" => "-march=native",
        "riscv64" => "-march=rv64g",
        _ => "-mcpu=native",
    };

    let target = elf_target_triple();

    let args = vec![
        "-c",
        "-x",
        "c",
        "-O3",
        march,
        "-fPIC",
        "-ffreestanding",
        "-fno-math-errno",
        "-fno-stack-protector",
        "-nostdlib",
        "-fno-ident",
    ];
    let mut flags = args.into_iter().map(str::to_string).collect::<Vec<_>>();
    flags.push(target);
    flags.extend(platform_clang_flags().iter().map(|flag| (*flag).to_string()));
    flags.extend(["-", "-o", "-"].map(str::to_string));
    flags
}

// ── ELF Loading ─────────────────────────────────────────────────────────────

/// Parse an ELF relocatable object, copy loadable sections into an anonymous
/// mmap, apply relocations, mprotect to executable, and return the function
/// pointer for the named symbol.
pub(crate) fn jit_load(obj: &[u8], name: &str) -> Result<(*const (), memmap2::MmapMut)> {
    let elf = object::File::parse(obj).jit("parse ELF")?;

    let arch = elf.architecture();

    // Collect loadable sections and compute layout.
    let mut section_offsets: HashMap<object::SectionIndex, usize> = HashMap::new();
    let mut total_size: usize = 0;

    for section in elf.sections() {
        match section.kind() {
            SectionKind::Text | SectionKind::ReadOnlyData => {
                let align = usize::try_from(section.align().max(1)).map_err(|_| Error::JitCompilation {
                    reason: format!("ELF section alignment overflow: {}", section.align()),
                })?;
                if !align.is_power_of_two() {
                    return Err(Error::JitCompilation {
                        reason: format!("ELF section alignment {align} is not a power of two"),
                    });
                }
                let aligned = total_size
                    .checked_add(align - 1)
                    .map(|v| v & !(align - 1))
                    .ok_or_else(|| Error::JitCompilation { reason: "ELF layout size overflow".to_string() })?;
                let size = usize::try_from(section.size())
                    .map_err(|_| Error::JitCompilation { reason: "ELF section size overflow".to_string() })?;
                total_size = aligned
                    .checked_add(size)
                    .ok_or_else(|| Error::JitCompilation { reason: "ELF layout size overflow".to_string() })?;
                section_offsets.insert(section.index(), aligned);
            }
            SectionKind::Data | SectionKind::UninitializedData if section.size() > 0 => {
                let sec_name = section.name().unwrap_or("<unnamed>");
                return Err(Error::JitCompilation {
                    reason: format!(
                        "Unsupported writable ELF section {sec_name:?} ({:?}, {} bytes); JIT kernels must be stateless",
                        section.kind(),
                        section.size()
                    ),
                });
            }
            _ => {}
        }
    }

    if total_size == 0 {
        return Err(Error::JitCompilation { reason: "No loadable sections in ELF".to_string() });
    }

    // Reserve space for branch veneers (trampolines) after the loadable
    // sections. Direct branches are PC-relative with a limited reach —
    // ±128 MiB for aarch64 CALL26/JUMP26, ±2 GiB for x86-64 call/jmp rel32 —
    // while external symbols (libm etc.) sit wherever the loader put them. A
    // long-lived process fills its mmap area top-down, so an anonymous JIT
    // mapping eventually lands beyond that reach and every direct call must be
    // routed through a trampoline instead.
    let veneer_base = match arch {
        Architecture::Aarch64 | Architecture::X86_64 => {
            let n = count_external_branch_targets(&elf, &section_offsets, arch);
            let base = total_size
                .checked_next_multiple_of(VENEER_ALIGN)
                .ok_or_else(|| Error::JitCompilation { reason: "ELF veneer alignment overflow".to_string() })?;
            let veneer_bytes = n
                .checked_mul(VENEER_SIZE)
                .ok_or_else(|| Error::JitCompilation { reason: "ELF veneer pool size overflow".to_string() })?;
            total_size = base
                .checked_add(veneer_bytes)
                .ok_or_else(|| Error::JitCompilation { reason: "ELF total size overflow".to_string() })?;
            base
        }
        _ => total_size,
    };

    // Allocate and populate mmap.
    let mut mmap = memmap2::MmapMut::map_anon(total_size).jit("allocate anon mmap")?;

    for section in elf.sections() {
        if let Some(&offset) = section_offsets.get(&section.index()) {
            let data = section.data().jit("read ELF section")?;
            let end =
                offset.checked_add(data.len()).filter(|&e| e <= mmap.len()).ok_or_else(|| Error::JitCompilation {
                    reason: format!(
                        "ELF section data exceeds mapped size ({offset} + {} > {})",
                        data.len(),
                        mmap.len()
                    ),
                })?;
            mmap[offset..end].copy_from_slice(data);
        }
    }

    // Build symbol address table.
    let mmap_base = mmap.as_ptr() as u64;
    let mut symbol_addrs: HashMap<object::SymbolIndex, u64> = HashMap::new();

    for symbol in elf.symbols() {
        if let Some(&sec_offset) = symbol.section_index().and_then(|si| section_offsets.get(&si)) {
            symbol_addrs.insert(symbol.index(), mmap_base + sec_offset as u64 + symbol.address());
        }
    }

    // Apply relocations.
    let mut state = RelocState { veneers: VeneerPool::new(veneer_base), ..Default::default() };

    // PPC64 ELFv2: find TOC base for TOC-relative relocations.
    if arch == Architecture::PowerPc64 {
        state.toc_base = elf.symbols().find(|s| s.name() == Ok(".TOC.")).and_then(|s| {
            s.section_index().and_then(|si| section_offsets.get(&si)).map(|&off| mmap_base + off as u64 + s.address())
        });
    }

    for section in elf.sections() {
        if !matches!(section.kind(), SectionKind::Text | SectionKind::ReadOnlyData) {
            continue;
        }
        let Some(&sec_offset) = section_offsets.get(&section.index()) else { continue };

        for (reloc_offset, reloc) in section.relocations() {
            let reloc_off = usize::try_from(reloc_offset)
                .map_err(|_| Error::JitCompilation { reason: format!("Relocation offset overflow: {reloc_offset}") })?;
            let patch_mmap_offset = sec_offset.checked_add(reloc_off).ok_or_else(|| Error::JitCompilation {
                reason: format!("Relocation mmap offset overflow: {sec_offset} + {reloc_off}"),
            })?;
            let patch_addr = mmap_base
                .checked_add(patch_mmap_offset as u64)
                .ok_or_else(|| Error::JitCompilation { reason: "Relocation patch address overflow".to_string() })?;

            let target_addr = match reloc.target() {
                object::RelocationTarget::Symbol(sym_idx) => {
                    if let Some(&addr) = symbol_addrs.get(&sym_idx) {
                        addr
                    } else {
                        let sym = elf.symbol_by_index(sym_idx).jit("bad symbol index")?;
                        let sym_name = sym.name().jit("bad symbol name")?;
                        let addr = resolve_symbol(sym_name)?;
                        symbol_addrs.insert(sym_idx, addr);
                        addr
                    }
                }
                object::RelocationTarget::Section(sec_idx) => {
                    section_offsets.get(&sec_idx).map(|&off| mmap_base + off as u64).ok_or_else(|| {
                        Error::JitCompilation { reason: format!("Relocation references unloaded section {sec_idx:?}") }
                    })?
                }
                other => {
                    return Err(Error::JitCompilation { reason: format!("Unsupported relocation target: {other:?}") });
                }
            };

            let r_type = match reloc.flags() {
                RelocationFlags::Elf { r_type } => r_type,
                other => {
                    return Err(Error::JitCompilation { reason: format!("Non-ELF relocation format: {other:?}") });
                }
            };

            apply_relocation(
                &mut mmap,
                patch_mmap_offset,
                patch_addr,
                target_addr,
                reloc.addend(),
                r_type,
                arch,
                &mut state,
            )?;
        }
    }

    // Work around an upstream LLVM 23 AArch64 SME codegen bug where
    // `AArch64InstrInfo::copyPhysReg` emits AdvSIMD `mov vD.8b, vS.8b`
    // (`ORRv8i8`) for `DD` register-pair copies inside `aarch64_pstate_sm_body`
    // functions, which traps with SIGILL under `SVCR.SM = 1` on CPUs without
    // `FEAT_SME_FA64` (e.g. Apple M4). Rewriting those copies to `fmov dD, dS`
    // is bit-for-bit identical in both streaming and non-streaming modes.
    if arch == Architecture::Aarch64 {
        for section in elf.sections() {
            if section.kind() != SectionKind::Text {
                continue;
            }
            let Some(&sec_offset) = section_offsets.get(&section.index()) else { continue };
            let sec_len = usize::try_from(section.size()).unwrap_or(0);
            if let Some(text) = mmap.get_mut(sec_offset..sec_offset + sec_len) {
                sanitize_aarch64_streaming_copies(text, &elf, section.index());
            }
        }
    }

    // Find kernel entry point.
    let fn_offset = find_symbol_offset(&elf, name, &section_offsets)?;

    // mprotect to executable.
    unsafe {
        let ret = libc::mprotect(mmap.as_ptr() as *mut libc::c_void, mmap.len(), libc::PROT_READ | libc::PROT_EXEC);
        if ret != 0 {
            return Err(std::io::Error::last_os_error()).jit("mprotect to executable");
        }
    }

    // Flush instruction cache on architectures with non-coherent I/D caches.
    #[cfg(not(target_arch = "x86_64"))]
    unsafe {
        unsafe extern "C" {
            fn __clear_cache(start: *mut libc::c_void, end: *mut libc::c_void);
        }
        __clear_cache(mmap.as_ptr() as *mut _, mmap.as_ptr().add(mmap.len()) as *mut _);
    }

    Ok(((mmap_base + fn_offset as u64) as *const (), mmap))
}

// ── Relocation dispatch ─────────────────────────────────────────────────────

/// Auxiliary state for multi-instruction relocations.
#[derive(Default)]
struct RelocState {
    /// RISC-V: maps patch address of PCREL_HI20 → full (S + A - P) value
    /// for subsequent LO12 relocations that reference the same label.
    pcrel_hi: HashMap<u64, i64>,
    /// PPC64 ELFv2: TOC base address (.TOC. symbol), needed for TOC16 relocations.
    toc_base: Option<u64>,
    /// Veneer (branch trampoline) pool for direct branches that exceed the
    /// architecture's PC-relative reach.
    veneers: VeneerPool,
}

/// Pool of branch veneers (trampolines) for direct-branch range overflow.
///
/// When the target of a direct branch is out of reach, we emit a small
/// trampoline inside the JIT mapping — always within reach of the call site —
/// that materialises the full 64-bit address and branches indirectly:
///
/// ```text
///   aarch64:            x86-64:
///   LDR X16, [PC, #8]   MOVABS $target, %r11
///   BR  X16             JMP    *%r11
///   .quad <target>
/// ```
///
/// Both scratch registers are call-clobbered and never carry arguments under
/// their respective C ABIs, so the trampoline is transparent to the callee.
#[derive(Default)]
struct VeneerPool {
    /// Next available offset for a new veneer.
    next: usize,
    /// Reuse map: target address → veneer mmap offset (avoid duplicate veneers).
    map: HashMap<u64, usize>,
}

const VENEER_SIZE: usize = 16; // aarch64: LDR X16 + BR X16 + .quad; x86-64: MOVABS + JMP (13B, padded)
const VENEER_ALIGN: usize = 16;
const CALL26_MAX: i64 = (1 << 27) - 4; // ±128 MiB (signed 28-bit range, 4-byte aligned)

impl VeneerPool {
    fn new(base: usize) -> Self {
        Self { next: base, map: HashMap::new() }
    }

    /// Reserve the next veneer slot for `target_addr`, or return the offset of
    /// an existing one. The flag is `true` when the slot is fresh and the
    /// caller still has to write the trampoline into it.
    fn reserve(&mut self, mmap_len: usize, target_addr: u64) -> Result<(usize, bool)> {
        if let Some(&off) = self.map.get(&target_addr) {
            return Ok((off, false));
        }
        let off = self.next;
        let next = off.checked_add(VENEER_SIZE).filter(|&end| end <= mmap_len).ok_or_else(|| {
            Error::JitCompilation { reason: format!("JIT veneer pool overflow at offset {off} (mmap len {mmap_len})") }
        })?;
        self.next = next;
        self.map.insert(target_addr, off);
        Ok((off, true))
    }

    /// Get or create an aarch64 veneer for `target_addr`, returning its mmap offset.
    fn get_or_create(&mut self, mmap: &mut [u8], target_addr: u64) -> Result<usize> {
        let (off, fresh) = self.reserve(mmap.len(), target_addr)?;
        if fresh {
            // LDR X16, [PC, #8]  →  0x58000050
            mmap[off..off + 4].copy_from_slice(&0x5800_0050u32.to_le_bytes());
            // BR X16              →  0xD61F0200
            mmap[off + 4..off + 8].copy_from_slice(&0xD61F_0200u32.to_le_bytes());
            // .quad target_addr
            mmap[off + 8..off + 16].copy_from_slice(&target_addr.to_le_bytes());
        }
        Ok(off)
    }

    /// Get or create an x86-64 veneer for `target_addr`, returning its mmap offset.
    fn get_or_create_x86_64(&mut self, mmap: &mut [u8], target_addr: u64) -> Result<usize> {
        let (off, fresh) = self.reserve(mmap.len(), target_addr)?;
        if fresh {
            // MOVABS $target_addr, %r11  →  49 BB <imm64>
            mmap[off..off + 2].copy_from_slice(&[0x49, 0xBB]);
            mmap[off + 2..off + 10].copy_from_slice(&target_addr.to_le_bytes());
            // JMP *%r11                  →  41 FF E3
            mmap[off + 10..off + 13].copy_from_slice(&[0x41, 0xFF, 0xE3]);
        }
        Ok(off)
    }
}

#[allow(clippy::too_many_arguments)]
fn apply_relocation(
    mmap: &mut memmap2::MmapMut,
    off: usize,
    patch: u64,
    target: u64,
    addend: i64,
    r_type: object::elf::RelocationType,
    arch: Architecture,
    state: &mut RelocState,
) -> Result<()> {
    match arch {
        Architecture::X86_64 => reloc_x86_64(mmap, off, patch, target, addend, r_type, state),
        Architecture::Aarch64 => reloc_aarch64(mmap, off, patch, target, addend, r_type, state),
        Architecture::Riscv64 => reloc_riscv64(mmap, off, patch, target, addend, r_type, state),
        Architecture::LoongArch64 => reloc_loongarch64(mmap, off, patch, target, addend, r_type),
        Architecture::PowerPc64 => reloc_ppc64(mmap, off, patch, target, addend, r_type, state),
        other => Err(unsupported_arch(other)),
    }
}

// ── x86_64 relocations ─────────────────────────────────────────────────────

fn reloc_x86_64(
    mmap: &mut [u8],
    off: usize,
    patch: u64,
    target: u64,
    addend: i64,
    r_type: object::elf::RelocationType,
    state: &mut RelocState,
) -> Result<()> {
    use object::elf::*;
    match r_type {
        // S + A - P, 32-bit PC-relative (GOT-indirect relocations such as
        // `R_X86_64_GOTPCRELX` / `R_X86_64_REX_GOTPCRELX` are intentionally
        // rejected because this loader allocates no GOT slots).
        R_X86_64_PC32 | R_X86_64_PLT32 => {
            let displacement = target as i64 + addend - patch as i64;
            let v = match i32::try_from(displacement) {
                Ok(v) => v,
                // Beyond ±2 GiB. A direct `call`/`jmp rel32` can still reach the
                // symbol through a veneer emitted inside this mapping; anything
                // else (RIP-relative data) has no such escape and must fail
                // loudly rather than branch into truncated garbage.
                Err(_) => {
                    let is_direct_branch =
                        matches!(off.checked_sub(1).and_then(|i| mmap.get(i).copied()), Some(0xE8 | 0xE9));
                    if !is_direct_branch {
                        return Err(out_of_range_reloc("x86_64", r_type, displacement));
                    }
                    // `call`/`jmp rel32` resume at `patch + 4`, so the absolute
                    // destination is `S + A + 4` and the veneer is reached with
                    // the same +4 correction folded back in.
                    let mmap_base = patch - off as u64;
                    let veneer_off = state.veneers.get_or_create_x86_64(mmap, (target as i64 + addend + 4) as u64)?;
                    let hop = mmap_base as i64 + veneer_off as i64 - 4 - patch as i64;
                    i32::try_from(hop).map_err(|_| out_of_range_reloc("x86_64", r_type, hop))?
                }
            };
            write_reloc_bytes(mmap, off, &v.to_le_bytes())?;
        }
        // S + A, signed 32-bit
        R_X86_64_32S => {
            let value = target as i64 + addend;
            let v = i32::try_from(value).map_err(|_| out_of_range_reloc("x86_64", r_type, value))?;
            write_reloc_bytes(mmap, off, &v.to_le_bytes())?;
        }
        // S + A, unsigned 32-bit
        R_X86_64_32 => {
            let value = target as i64 + addend;
            let v = u32::try_from(value).map_err(|_| out_of_range_reloc("x86_64", r_type, value))?;
            write_reloc_bytes(mmap, off, &v.to_le_bytes())?;
        }
        // S + A, 64-bit
        R_X86_64_64 => {
            let v = (target as i64 + addend) as u64;
            write_reloc_bytes(mmap, off, &v.to_le_bytes())?;
        }
        _ => return Err(unsupported_reloc("x86_64", r_type)),
    }
    Ok(())
}

// ── aarch64 relocations ────────────────────────────────────────────────────

fn reloc_aarch64(
    mmap: &mut [u8],
    off: usize,
    patch: u64,
    target: u64,
    addend: i64,
    r_type: object::elf::RelocationType,
    state: &mut RelocState,
) -> Result<()> {
    use object::elf::*;
    match r_type {
        // 26-bit PC-relative branch: (S+A-P)>>2, encoded in [25:0]
        // Range: ±128 MiB. Use a veneer when the target is out of range.
        R_AARCH64_CALL26 | R_AARCH64_JUMP26 => {
            let dest = (target as i64).wrapping_add(addend);
            let offset = dest.wrapping_sub(patch as i64);
            let final_offset = if !(-CALL26_MAX..=CALL26_MAX).contains(&offset) {
                let mmap_base = patch - off as u64;
                let veneer_off = state.veneers.get_or_create(mmap, dest as u64)?;
                mmap_base as i64 + veneer_off as i64 - patch as i64
            } else {
                offset
            };
            let imm26 = (final_offset >> 2) as u32 & 0x03FF_FFFF;
            patch_insn(mmap, off, 0xFC00_0000, imm26)?;
        }
        // ADRP page-relative: ((S+A) & ~0xFFF) - (P & ~0xFFF), split into immlo[30:29] immhi[23:5]
        R_AARCH64_ADR_PREL_PG_HI21 => {
            let page_delta = ((target as i64 + addend) & !0xFFF) - (patch as i64 & !0xFFF);
            let imm = (page_delta >> 12) as u32;
            patch_insn(mmap, off, 0x9F00_001F, ((imm & 0x3) << 29) | (((imm >> 2) & 0x7FFFF) << 5))?;
        }
        // Low 12-bit page offset for ADD/LDR/STR: (S+A) & 0xFFF, shifted by access size
        R_AARCH64_ADD_ABS_LO12_NC
        | R_AARCH64_LDST8_ABS_LO12_NC
        | R_AARCH64_LDST16_ABS_LO12_NC
        | R_AARCH64_LDST32_ABS_LO12_NC
        | R_AARCH64_LDST64_ABS_LO12_NC
        | R_AARCH64_LDST128_ABS_LO12_NC => {
            let shift = match r_type {
                R_AARCH64_LDST16_ABS_LO12_NC => 1,
                R_AARCH64_LDST32_ABS_LO12_NC => 2,
                R_AARCH64_LDST64_ABS_LO12_NC => 3,
                R_AARCH64_LDST128_ABS_LO12_NC => 4,
                _ => 0,
            };
            let imm12 = (((target as i64 + addend) as u32) & 0xFFF) >> shift;
            patch_insn(mmap, off, 0xFFC0_03FF, imm12 << 10)?;
        }
        _ => return Err(unsupported_reloc("aarch64", r_type)),
    }
    Ok(())
}

// ── RISC-V relocations ─────────────────────────────────────────────────────
//
// Instruction formats referenced below:
//   U-type (lui, auipc):  imm[31:12] | rd[11:7]  | opcode[6:0]
//   I-type (jalr, loads):  imm[31:20] | rs1[19:15] | f3[14:12] | rd[11:7]  | opcode[6:0]
//   S-type (stores):  imm[31:25] | rs2[24:20] | rs1[19:15] | f3[14:12] | imm[11:7] | opcode[6:0]
//   B-type (branches): imm[31] | imm[30:25] | rs2[24:20] | rs1[19:15] | f3[14:12] | imm[11:8] | imm[7] | opcode[6:0]
//   J-type (jal):  imm[31] | imm[30:21] | imm[20] | imm[19:12] | rd[11:7] | opcode[6:0]

const RV_U_MASK: u32 = 0x0000_0FFF; // preserve rd + opcode
const RV_I_MASK: u32 = 0x000F_FFFF; // preserve rs1 + f3 + rd + opcode
const RV_S_MASK: u32 = 0x01FF_F07F; // preserve rs2 + rs1 + f3 + opcode

fn reloc_riscv64(
    mmap: &mut [u8],
    off: usize,
    patch: u64,
    target: u64,
    addend: i64,
    r_type: object::elf::RelocationType,
    state: &mut RelocState,
) -> Result<()> {
    use object::elf::*;
    match r_type {
        // auipc+jalr pair: S+A-P split into hi20 (U-type) + lo12 (I-type)
        R_RISCV_CALL | R_RISCV_CALL_PLT => {
            let v = target as i64 + addend - patch as i64;
            let hi = ((v + 0x800) >> 12) as u32;
            let lo = (v as u32) & 0xFFF;
            let off4 = off.checked_add(4).ok_or_else(|| Error::JitCompilation {
                reason: format!("RISC-V CALL relocation offset overflow at {off}"),
            })?;
            patch_insn(mmap, off, RV_U_MASK, hi << 12)?;
            patch_insn(mmap, off4, RV_I_MASK, lo << 20)?;
        }
        // PC-relative high 20 bits (auipc) — store full value for paired LO12
        R_RISCV_PCREL_HI20 => {
            let v = target as i64 + addend - patch as i64;
            let hi = ((v + 0x800) >> 12) as u32;
            patch_insn(mmap, off, RV_U_MASK, hi << 12)?;
            state.pcrel_hi.insert(patch, v);
        }
        // PC-relative low 12 bits (I-type), paired with PCREL_HI20
        R_RISCV_PCREL_LO12_I => {
            let full = *state.pcrel_hi.get(&target).ok_or_else(|| Error::JitCompilation {
                reason: format!("PCREL_LO12_I: no paired HI20 at {target:#x}"),
            })?;
            patch_insn(mmap, off, RV_I_MASK, ((full as u32) & 0xFFF) << 20)?;
        }
        // PC-relative low 12 bits (S-type), paired with PCREL_HI20
        R_RISCV_PCREL_LO12_S => {
            let full = *state.pcrel_hi.get(&target).ok_or_else(|| Error::JitCompilation {
                reason: format!("PCREL_LO12_S: no paired HI20 at {target:#x}"),
            })?;
            let lo = (full as u32) & 0xFFF;
            patch_insn(mmap, off, RV_S_MASK, ((lo >> 5) << 25) | ((lo & 0x1F) << 7))?;
        }
        // Absolute high 20 bits (lui)
        R_RISCV_HI20 => {
            let v = (target as i64 + addend) as u32;
            patch_insn(mmap, off, RV_U_MASK, v.wrapping_add(0x800) & 0xFFFF_F000)?;
        }
        // Absolute low 12 bits (I-type)
        R_RISCV_LO12_I => {
            let lo = ((target as i64 + addend) as u32) & 0xFFF;
            patch_insn(mmap, off, RV_I_MASK, lo << 20)?;
        }
        // Absolute low 12 bits (S-type)
        R_RISCV_LO12_S => {
            let lo = ((target as i64 + addend) as u32) & 0xFFF;
            patch_insn(mmap, off, RV_S_MASK, ((lo >> 5) << 25) | ((lo & 0x1F) << 7))?;
        }
        // 12-bit PC-relative branch (B-type)
        R_RISCV_BRANCH => {
            let v = (target as i64 + addend - patch as i64) as u32;
            let bits = ((v >> 12) & 1) << 31 | ((v >> 5) & 0x3F) << 25 | ((v >> 1) & 0xF) << 8 | ((v >> 11) & 1) << 7;
            patch_insn(mmap, off, RV_S_MASK, bits)?;
        }
        // 20-bit PC-relative jump (J-type)
        R_RISCV_JAL => {
            let v = (target as i64 + addend - patch as i64) as u32;
            let bits =
                ((v >> 20) & 1) << 31 | ((v >> 1) & 0x3FF) << 21 | ((v >> 11) & 1) << 20 | ((v >> 12) & 0xFF) << 12;
            patch_insn(mmap, off, RV_U_MASK, bits)?;
        }
        // Data relocations
        R_RISCV_64 => {
            let v = (target as i64 + addend) as u64;
            write_reloc_bytes(mmap, off, &v.to_le_bytes())?;
        }
        R_RISCV_32 => {
            let v = (target as i64 + addend) as u32;
            write_reloc_bytes(mmap, off, &v.to_le_bytes())?;
        }
        // Linker relaxation hint — skip
        R_RISCV_RELAX => {}
        _ => return Err(unsupported_reloc("riscv64", r_type)),
    }
    Ok(())
}

// ── LoongArch relocations ──────────────────────────────────────────────────
//
// Instruction formats referenced below:
//   1RI20 (pcalau12i): opcode[31:25] | si20[24:5] | rd[4:0]
//   2RI12 (addi/ld/st): opcode[31:22] | si12[21:10] | rj[9:5] | rd[4:0]
//   I26   (b/bl):       opcode[31:26] | offs[15:0 in 25:10] | offs[25:16 in 9:0]

fn reloc_loongarch64(
    mmap: &mut [u8],
    off: usize,
    patch: u64,
    target: u64,
    addend: i64,
    r_type: object::elf::RelocationType,
) -> Result<()> {
    use object::elf::*;
    match r_type {
        // 26-bit PC-relative branch (B/BL)
        R_LARCH_B26 => {
            let offs = ((target as i64 + addend - patch as i64) >> 2) as u32;
            patch_insn(mmap, off, 0xFC00_0000, ((offs & 0xFFFF) << 10) | ((offs >> 16) & 0x3FF))?;
        }
        // PC-aligned page high 20 bits (pcalau12i): si20 in [24:5]
        R_LARCH_PCALA_HI20 => {
            let page_delta = ((target as i64 + addend + 0x800) >> 12) - (patch as i64 >> 12);
            patch_insn(mmap, off, 0xFE00_001F, ((page_delta as u32) & 0xF_FFFF) << 5)?;
        }
        // Low 12 bits (2RI12 format): si12 in [21:10]
        R_LARCH_PCALA_LO12 => {
            let lo12 = ((target as i64 + addend) as u32) & 0xFFF;
            patch_insn(mmap, off, 0xFFC0_03FF, lo12 << 10)?;
        }
        // Data relocations
        R_LARCH_64 => {
            let v = (target as i64 + addend) as u64;
            write_reloc_bytes(mmap, off, &v.to_le_bytes())?;
        }
        R_LARCH_32 => {
            let v = (target as i64 + addend) as u32;
            write_reloc_bytes(mmap, off, &v.to_le_bytes())?;
        }
        // Linker relaxation hint — skip
        R_LARCH_RELAX => {}
        _ => return Err(unsupported_reloc("loongarch64", r_type)),
    }
    Ok(())
}

// ── PPC64 relocations ───────────────────────────────────────────────────────
//
// PPC64 ELFv2 ABI (little-endian). Instructions are 32-bit, stored LE on PPC64LE.
//   I-form  (b/bl):    OPCD[31:26] | LI[25:2] | AA[1] | LK[0]
//   D-form  (addi/lwz): OPCD[31:26] | RT[25:21] | RA[20:16] | D[15:0]
//   DS-form (ld/std):   OPCD[31:26] | RT[25:21] | RA[20:16] | DS[15:2] | XO[1:0]

fn reloc_ppc64(
    mmap: &mut [u8],
    off: usize,
    patch: u64,
    target: u64,
    addend: i64,
    r_type: object::elf::RelocationType,
    state: &mut RelocState,
) -> Result<()> {
    use object::elf::*;
    match r_type {
        // 24-bit PC-relative branch (bl): LI in [25:2]
        R_PPC64_REL24 => {
            let li = ((target as i64 + addend - patch as i64) >> 2) as u32 & 0x00FF_FFFF;
            patch_insn(mmap, off, 0xFC00_0003, li << 2)?;
        }
        // 16-bit TOC-relative, high adjusted: ha16(S + A - .TOC.)
        R_PPC64_TOC16_HA => {
            let toc = toc_base(state)?;
            let v = target as i64 + addend - toc as i64;
            let ha = (((v >> 16) as u32).wrapping_add((v as u32 >> 15) & 1)) & 0xFFFF;
            patch_insn(mmap, off, 0xFFFF_0000, ha)?;
        }
        // 16-bit TOC-relative, low: lo16(S + A - .TOC.)
        R_PPC64_TOC16_LO => {
            let toc = toc_base(state)?;
            let lo = ((target as i64 + addend - toc as i64) as u32) & 0xFFFF;
            patch_insn(mmap, off, 0xFFFF_0000, lo)?;
        }
        // 16-bit TOC-relative, low DS-form: lo16(S + A - .TOC.) with bits [1:0] preserved
        R_PPC64_TOC16_LO_DS => {
            let toc = toc_base(state)?;
            let lo = ((target as i64 + addend - toc as i64) as u32) & 0xFFFC;
            patch_insn(mmap, off, 0xFFFF_0003, lo)?;
        }
        // 32-bit PC-relative
        R_PPC64_REL32 => {
            let v = (target as i64 + addend - patch as i64) as i32;
            write_reloc_bytes(mmap, off, &v.to_le_bytes())?;
        }
        // Data relocations
        R_PPC64_ADDR64 => {
            let v = (target as i64 + addend) as u64;
            write_reloc_bytes(mmap, off, &v.to_le_bytes())?;
        }
        R_PPC64_ADDR32 => {
            let v = (target as i64 + addend) as u32;
            write_reloc_bytes(mmap, off, &v.to_le_bytes())?;
        }
        // TOC-relative 16-bit halves: low or high half of (target - TOC base).
        R_PPC64_TOC16 | R_PPC64_TOC16_HI => {
            let toc = toc_base(state)?;
            let v = target as i64 + addend - toc as i64;
            let bits = match r_type {
                R_PPC64_TOC16 => (v as u32) & 0xFFFF,
                R_PPC64_TOC16_HI => ((v >> 16) as u32) & 0xFFFF,
                _ => unreachable!(),
            };
            patch_insn(mmap, off, 0xFFFF_0000, bits)?;
        }
        _ => return Err(unsupported_reloc("ppc64", r_type)),
    }
    Ok(())
}

fn toc_base(state: &RelocState) -> Result<u64> {
    state.toc_base.ok_or_else(|| Error::JitCompilation {
        reason: "PPC64 TOC relocation but no .TOC. symbol found in ELF".to_string(),
    })
}

// ── Helpers ─────────────────────────────────────────────────────────────────

/// Bounds-checked write of relocated bytes into the JIT mmap.
fn write_reloc_bytes(mmap: &mut [u8], off: usize, bytes: &[u8]) -> Result<()> {
    let end = off.checked_add(bytes.len()).filter(|&e| e <= mmap.len()).ok_or_else(|| Error::JitCompilation {
        reason: format!(
            "Relocation write out of bounds: offset {off}..{} exceeds mmap length {}",
            off.saturating_add(bytes.len()),
            mmap.len()
        ),
    })?;
    mmap[off..end].copy_from_slice(bytes);
    Ok(())
}

/// Read-modify-write a 32-bit LE instruction: `insn = (insn & mask) | bits`.
fn patch_insn(mmap: &mut [u8], off: usize, mask: u32, bits: u32) -> Result<()> {
    let end = off.checked_add(4).filter(|&e| e <= mmap.len()).ok_or_else(|| Error::JitCompilation {
        reason: format!(
            "Instruction patch out of bounds: offset {off}..{} exceeds mmap length {}",
            off.saturating_add(4),
            mmap.len()
        ),
    })?;
    let insn = u32::from_le_bytes(mmap[off..end].try_into().unwrap());
    mmap[off..end].copy_from_slice(&((insn & mask) | bits).to_le_bytes());
    Ok(())
}

fn unsupported_reloc(arch: &str, r_type: object::elf::RelocationType) -> Error {
    Error::JitCompilation { reason: format!("Unsupported {arch} relocation type: {r_type}") }
}

fn out_of_range_reloc(arch: &str, r_type: object::elf::RelocationType, value: i64) -> Error {
    Error::JitCompilation {
        reason: format!("{arch} relocation type {r_type} out of range: {value:#x} does not fit its field"),
    }
}

fn unsupported_arch(arch: Architecture) -> Error {
    Error::JitCompilation { reason: format!("Unsupported ELF architecture: {arch:?}") }
}

/// Look up a symbol's offset within the mmap by name.
fn find_symbol_offset(
    elf: &object::File,
    name: &str,
    section_offsets: &HashMap<object::SectionIndex, usize>,
) -> Result<usize> {
    let prefixed = format!("_{name}");
    for symbol in elf.symbols() {
        let sym_name = symbol.name().unwrap_or("");
        if (sym_name == name || sym_name == prefixed)
            && let Some(&sec_offset) = symbol.section_index().and_then(|si| section_offsets.get(&si))
        {
            return Ok(sec_offset + symbol.address() as usize);
        }
    }
    Err(Error::FunctionNotFound { name: name.to_string() })
}

/// Count unique external symbols reachable only through a direct branch.
/// Used to pre-allocate veneer space before mmap: only symbols resolved outside
/// the mapping can land beyond the branch's PC-relative reach.
fn count_external_branch_targets(
    elf: &object::File,
    section_offsets: &HashMap<object::SectionIndex, usize>,
    arch: Architecture,
) -> usize {
    use std::collections::HashSet;
    let mut external = HashSet::new();
    for section in elf.sections() {
        if !matches!(section.kind(), SectionKind::Text | SectionKind::ReadOnlyData) {
            continue;
        }
        for (_, reloc) in section.relocations() {
            let r_type = match reloc.flags() {
                RelocationFlags::Elf { r_type } => r_type,
                _ => continue,
            };
            let branch = match arch {
                Architecture::Aarch64 => {
                    matches!(r_type, object::elf::R_AARCH64_CALL26 | object::elf::R_AARCH64_JUMP26)
                }
                Architecture::X86_64 => matches!(r_type, object::elf::R_X86_64_PC32 | object::elf::R_X86_64_PLT32),
                _ => false,
            };
            if !branch {
                continue;
            }
            if let object::RelocationTarget::Symbol(sym_idx) = reloc.target()
                && let Ok(sym) = elf.symbol_by_index(sym_idx)
                && sym.section_index().and_then(|si| section_offsets.get(&si)).is_none()
            {
                external.insert((sym_idx, reloc.addend()));
            }
        }
    }
    external.len()
}

/// Resolve an external symbol (e.g. `sqrtf`, `expf`) via dlsym at runtime,
/// falling back to built-in ARM AAPCS64 SME ABI runtime helpers when compiling
/// SME kernels on platforms where `compiler-rt` / `libSystem` does not export
/// them directly.
fn resolve_symbol(name: &str) -> Result<u64> {
    let cname = std::ffi::CString::new(name).jit("symbol name has interior NUL")?;
    let ptr = unsafe { libc::dlsym(libc::RTLD_DEFAULT, cname.as_ptr()) };
    if !ptr.is_null() {
        return Ok(ptr as u64);
    }
    #[cfg(target_arch = "aarch64")]
    if let Some(addr) = resolve_arm_sme_abi_symbol(name) {
        return Ok(addr);
    }
    Err(Error::JitCompilation { reason: format!("Cannot resolve symbol: {name}") })
}

/// ARM AAPCS64 SME ABI runtime helpers (`__arm_get_current_vg`,
/// `__arm_tpidr2_save`, `__arm_tpidr2_restore`, `__arm_za_disable`).
///
/// Emitted with raw `.inst` encodings so `svod-cpu` compiles on any AArch64
/// host toolchain without requiring `-C target-feature=+sme`. Only invoked
/// when an SME kernel executes on SME-capable silicon.
#[cfg(target_arch = "aarch64")]
fn resolve_arm_sme_abi_symbol(name: &str) -> Option<u64> {
    // Strip an optional Mach-O leading underscore (`___arm_*` -> `__arm_*`).
    let canonical = name.strip_prefix('_').filter(|s| s.starts_with("__")).unwrap_or(name);
    match canonical {
        "__arm_get_current_vg" => Some(svod_arm_get_current_vg as *const () as usize as u64),
        "__arm_tpidr2_save" => Some(svod_arm_tpidr2_save as *const () as usize as u64),
        "__arm_tpidr2_restore" => Some(svod_arm_tpidr2_restore as *const () as usize as u64),
        "__arm_za_disable" => Some(svod_arm_za_disable as *const () as usize as u64),
        "__arm_sc_memset" => Some(svod_arm_sc_memset as *const () as usize as u64),
        "__arm_sc_memcpy" => Some(svod_arm_sc_memcpy as *const () as usize as u64),
        "__arm_sc_memmove" => Some(svod_arm_sc_memmove as *const () as usize as u64),
        _ => None,
    }
}

/// Streaming-compatible scalar `memset` (uses only base AArch64 GPRs, zero NEON).
#[cfg(target_arch = "aarch64")]
#[unsafe(naked)]
unsafe extern "C" fn svod_arm_sc_memset(_dst: *mut u8, _val: i32, _len: usize) -> *mut u8 {
    core::arch::naked_asm!(
        "mov x3, x0",
        "cbz x2, 2f",
        "1:",
        "strb w1, [x3], #1",
        "subs x2, x2, #1",
        "b.ne 1b",
        "2:",
        "ret",
    );
}

/// Streaming-compatible scalar `memcpy` (uses only base AArch64 GPRs, zero NEON).
#[cfg(target_arch = "aarch64")]
#[unsafe(naked)]
unsafe extern "C" fn svod_arm_sc_memcpy(_dst: *mut u8, _src: *const u8, _len: usize) -> *mut u8 {
    core::arch::naked_asm!(
        "mov x3, x0",
        "cbz x2, 2f",
        "1:",
        "ldrb w4, [x1], #1",
        "strb w4, [x3], #1",
        "subs x2, x2, #1",
        "b.ne 1b",
        "2:",
        "ret",
    );
}

/// Streaming-compatible scalar `memmove` (uses only base AArch64 GPRs, zero NEON).
#[cfg(target_arch = "aarch64")]
#[unsafe(naked)]
unsafe extern "C" fn svod_arm_sc_memmove(_dst: *mut u8, _src: *const u8, _len: usize) -> *mut u8 {
    core::arch::naked_asm!(
        "cbz x2, 3f",
        "cmp x0, x1",
        "b.lo 1f",
        "add x3, x0, x2",
        "add x4, x1, x2",
        "0:",
        "ldrb w5, [x4, #-1]!",
        "strb w5, [x3, #-1]!",
        "subs x2, x2, #1",
        "b.ne 0b",
        "ret",
        "1:",
        "mov x3, x0",
        "2:",
        "ldrb w5, [x1], #1",
        "strb w5, [x3], #1",
        "subs x2, x2, #1",
        "b.ne 2b",
        "3:",
        "ret",
    );
}

/// Return current vector length in 64-bit granules (`SVCR.SM ? SVL/8 : 0`).
///
/// Assumes no non-streaming SVE (matching Apple Silicon M4+, which implements
/// SME/SME2 without non-streaming SVE, so non-streaming `VG == 0`). On Linux
/// SVE+SME hosts, `resolve_symbol` looks up `compiler-rt` / `libgcc`'s
/// `__arm_get_current_vg` via `dlsym` first before falling back here.
/// Preserves all GPRs other than `x0` and all condition flags.
#[cfg(target_arch = "aarch64")]
#[unsafe(naked)]
unsafe extern "C" fn svod_arm_get_current_vg() -> u64 {
    core::arch::naked_asm!(
        ".inst 0xd53b4240", // mrs x0, SVCR
        "tbz x0, #0, 1f",   // if SVCR.SM == 0 (non-streaming), VG = 0
        ".inst 0x04bf5820", // rdsvl x0, #1
        "lsr x0, x0, #3",   // x0 = SVL / 8
        "ret",
        "1:",
        "mov x0, #0",
        "ret",
    );
}

/// Save lazy-saved ZA slices described by `TPIDR2_EL0` into its save buffer,
/// preserving `x0..x15`, `x19..x29`, `v0..v31`, and `NZCV` per ARM SME ABI.
#[cfg(target_arch = "aarch64")]
#[unsafe(naked)]
unsafe extern "C" fn svod_arm_tpidr2_save() {
    core::arch::naked_asm!(
        ".inst 0xd53bd0b0", // mrs x16, TPIDR2_EL0
        "cbz x16, 2f",
        "stp x12, x13, [sp, #-32]!",
        "stp x14, x15, [sp, #16]",
        "mrs x14, nzcv",
        "ldr x17, [x16]", // za_save_buffer
        "cbz x17, 1f",
        "ldrh w13, [x16, #8]", // num_za_save_slices
        "cbz w13, 1f",
        ".inst 0x04bf582f", // rdsvl x15, #1
        "mov w12, #0",
        "0:",
        ".inst 0xe1200220", // str za[w12, 0], [x17]
        "add x17, x17, x15",
        "add w12, w12, #1",
        "cmp w12, w13",
        "b.lo 0b",
        "1:",
        ".inst 0xd51bd0bf", // msr TPIDR2_EL0, xzr
        "msr nzcv, x14",
        "ldp x14, x15, [sp, #16]",
        "ldp x12, x13, [sp], #32",
        "2:",
        "ret",
    );
}

/// Restore ZA slices from the TPIDR2 block pointed to by `x0`, preserving
/// `x1..x15`, `x19..x29`, `v0..v31`, and `NZCV` per ARM SME ABI.
#[cfg(target_arch = "aarch64")]
#[unsafe(naked)]
unsafe extern "C" fn svod_arm_tpidr2_restore() {
    core::arch::naked_asm!(
        "cbz x0, 2f",
        "stp x12, x13, [sp, #-32]!",
        "stp x14, x15, [sp, #16]",
        "mrs x14, nzcv",
        "ldr x17, [x0]", // za_save_buffer
        "cbz x17, 1f",
        "ldrh w13, [x0, #8]", // num_za_save_slices
        "cbz w13, 1f",
        ".inst 0x04bf582f", // rdsvl x15, #1
        "mov w12, #0",
        "0:",
        ".inst 0xe1000220", // ldr za[w12, 0], [x17]
        "add x17, x17, x15",
        "add w12, w12, #1",
        "cmp w12, w13",
        "b.lo 0b",
        "1:",
        "msr nzcv, x14",
        "ldp x14, x15, [sp, #16]",
        "ldp x12, x13, [sp], #32",
        "2:",
        "ret",
    );
}

/// Commit any lazy ZA save and disable ZA (`smstop za`), preserving `x0..x15`
/// and `NZCV` per ARM SME ABI.
#[cfg(target_arch = "aarch64")]
#[unsafe(naked)]
unsafe extern "C" fn svod_arm_za_disable() {
    core::arch::naked_asm!(
        ".inst 0xd53bd0b0", // mrs x16, TPIDR2_EL0
        "cbz x16, 1f",
        "stp x29, x30, [sp, #-16]!",
        "bl {save}",
        "ldp x29, x30, [sp], #16",
        "1:",
        ".inst 0xd503447f", // smstop za
        "ret",
        save = sym svod_arm_tpidr2_save,
    );
}

/// Rewrite AdvSIMD `mov vD.8b, vS.8b` (`ORRv8i8` with `Rn == Rm`) to scalar
/// `fmov dD, dS` in AArch64 `.text` sections that enter streaming SVE mode
/// (`smstart sm` or `smstart`).
///
/// Both instructions copy bits `[63:0]` without FP exceptions and zero-extend
/// bits `[SVL-1:64]`, so the rewrite is architecturally bit-for-bit identical
/// in both streaming and non-streaming modes while avoiding `SIGILL` on SME
/// CPUs without `FEAT_SME_FA64` (such as Apple M4) when LLVM 23 emits `ORRv8i8`
/// for `DD` register-pair copies inside `aarch64_pstate_sm_body`.
fn sanitize_aarch64_streaming_copies(text: &mut [u8], elf: &object::File<'_>, sec_idx: object::SectionIndex) {
    // Collect AArch64 ELF mapping symbols (`$x` code / `$d` data) for this
    // section so embedded literal pools or jump tables are never touched.
    let mut markers: Vec<(usize, bool)> = elf
        .symbols()
        .filter(|sym| sym.section_index() == Some(sec_idx))
        .filter_map(|sym| {
            let name = sym.name().ok()?;
            let is_code = if name == "$x" || name.starts_with("$x.") {
                true
            } else if name == "$d" || name.starts_with("$d.") {
                false
            } else {
                return None;
            };
            Some((usize::try_from(sym.address()).ok()?, is_code))
        })
        .collect();
    markers.sort_by_key(|&(off, _)| off);
    markers.dedup_by_key(|m| m.0);

    let code_ranges: Vec<(usize, usize)> = if markers.is_empty() {
        vec![(0, text.len())]
    } else {
        let mut ranges = Vec::new();
        for (i, &(start, is_code)) in markers.iter().enumerate() {
            if !is_code {
                continue;
            }
            let end = markers.get(i + 1).map_or(text.len(), |&(next, _)| next.min(text.len()));
            if start < end {
                ranges.push((start, end));
            }
        }
        ranges
    };
    sanitize_aarch64_streaming_copies_in_ranges(text, &code_ranges);
}

fn sanitize_aarch64_streaming_copies_in_ranges(text: &mut [u8], code_ranges: &[(usize, usize)]) {
    const SMSTART_SM: u32 = 0xd503_437f;
    const SMSTART_BOTH: u32 = 0xd503_477f;
    const ORR_V8I8_MASK: u32 = 0xffe0_fc00;
    const ORR_V8I8_BITS: u32 = 0x0ea0_1c00;
    const FMOV_D_BASE: u32 = 0x1e60_4000;

    let has_smstart = code_ranges.iter().any(|&(start, end)| {
        text[start..end].as_chunks::<4>().0.iter().any(|&chunk| {
            let insn = u32::from_le_bytes(chunk);
            insn == SMSTART_SM || insn == SMSTART_BOTH
        })
    });
    if !has_smstart {
        return;
    }

    for &(start, end) in code_ranges {
        for chunk in text[start..end].as_chunks_mut::<4>().0 {
            let insn = u32::from_le_bytes(*chunk);
            if (insn & ORR_V8I8_MASK) == ORR_V8I8_BITS {
                let rd = insn & 0x1f;
                let rn = (insn >> 5) & 0x1f;
                let rm = (insn >> 16) & 0x1f;
                if rn == rm {
                    let fmov = FMOV_D_BASE | (rn << 5) | rd;
                    *chunk = fmov.to_le_bytes();
                }
            }
        }
    }
}

#[cfg(test)]
#[path = "test/unit/jit_loader.rs"]
mod tests;
