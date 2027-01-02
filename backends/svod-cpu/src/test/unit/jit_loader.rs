use super::*;

fn abi(buffers: usize, vars: &[&str]) -> Vec<svod_device::device::AbiParamDescriptor> {
    use svod_device::device::{AbiParamDescriptor, AbiParamKind};
    (0..buffers)
        .map(|slot| AbiParamDescriptor {
            slot,
            kind: AbiParamKind::Storage(svod_dtype::AddrSpace::Global),
            dtype: svod_dtype::DType::Float32,
            name: None,
        })
        .chain(vars.iter().enumerate().map(|(index, name)| AbiParamDescriptor {
            slot: buffers + index,
            kind: AbiParamKind::Scalar,
            dtype: svod_dtype::DType::Int32,
            name: Some((*name).into()),
        }))
        .collect()
}

/// CPU kernels take no tensor map: a loaded object whose ABI carries one is
/// refused by slot rather than called with the map as an `i32`.
#[test]
fn jit_loader_rejects_a_tensor_map_param() {
    let map = svod_ir::TensorMap::new(
        0,
        svod_dtype::ScalarDType::Float32,
        [64, 32],
        [16, 8],
        svod_ir::TensorMapSwizzle::None,
    )
    .unwrap();
    let mut abi = abi(1, &[]);
    abi.push(svod_device::device::AbiParamDescriptor {
        slot: 1,
        kind: svod_device::device::AbiParamKind::TensorMap(map),
        dtype: svod_dtype::DType::Float32,
        name: None,
    });
    let error = JitKernel::compile_with_abi("void k(float* restrict a) { }\n", "k", vec![], &abi)
        .err()
        .expect("CPU cannot pass a tensor map");
    assert!(
        matches!(
            error,
            svod_runtime::Error::Device {
                source: svod_device::Error::UnsupportedTensorMapParam { backend: "CPU", slot: 1 }
            }
        ),
        "{error:?}"
    );
}

#[test]
fn test_jit_loader_noop() {
    let kernel =
        JitKernel::compile_with_abi("void test_kernel(void) { }\n", "test_kernel", vec![], &abi(0, &[])).unwrap();
    assert_eq!(kernel.name(), "test_kernel");
    unsafe { kernel.execute_with_vals(&[], &[]).unwrap() };
}

/// A JIT'd C kernel reads and writes its buffer arguments and its scalar
/// variables. `__builtin_sqrtf` pulls in a libm relocation, which the loader
/// has to resolve rather than leave dangling.
#[test]
fn jit_loader_runs_kernels_over_buffers_and_vars() {
    let kernel = JitKernel::compile_with_abi(
        "void add_kernel(float* restrict a, float* restrict b, float* restrict out) { out[0] = a[0] + b[0]; }\n",
        "add_kernel",
        vec![],
        &abi(3, &[]),
    )
    .unwrap();
    let (mut a, mut b, mut out) = ([1.0f32], [2.0f32], [0.0f32]);
    let buffers = [a.as_mut_ptr() as usize as u64, b.as_mut_ptr() as usize as u64, out.as_mut_ptr() as usize as u64];
    unsafe { kernel.execute_with_vals(&buffers, &[]).unwrap() };
    assert_eq!(out[0], 3.0);

    let kernel = JitKernel::compile_with_abi(
        "void math_kernel(float* restrict in_buf, float* restrict out) { out[0] = __builtin_sqrtf(in_buf[0]); }\n",
        "math_kernel",
        vec![],
        &abi(2, &[]),
    )
    .unwrap();
    let (mut input, mut out) = ([9.0f32], [0.0f32]);
    let buffers = [input.as_mut_ptr() as usize as u64, out.as_mut_ptr() as usize as u64];
    unsafe { kernel.execute_with_vals(&buffers, &[]).unwrap() };
    assert!((out[0] - 3.0).abs() < 1e-6, "{}", out[0]);

    let kernel = JitKernel::compile_with_abi(
        "void var_kernel(float* restrict out, const int N) { for (int i = 0; i < N; i++) out[i] = (float)i; }\n",
        "var_kernel",
        vec!["N".to_string()],
        &abi(1, &["N"]),
    )
    .unwrap();
    let mut out = [-1.0f32; 8];
    let buffers = [out.as_mut_ptr() as usize as u64];
    unsafe { kernel.execute_with_vals(&buffers, &[5]).unwrap() };
    assert_eq!(out, [0.0, 1.0, 2.0, 3.0, 4.0, -1.0, -1.0, -1.0]);
}

// ── x86-64 direct-branch range ──────────────────────────────────────────────

/// Build a scratch buffer holding `<opcode> <rel32>` at offset 3, followed by
/// the veneer pool. Returns (buffer, displacement offset, veneer pool base).
#[cfg(target_arch = "x86_64")]
fn call_site(opcode: u8) -> (Vec<u8>, usize, usize) {
    let veneer_base = 16;
    let mut buf = vec![0u8; veneer_base + VENEER_SIZE];
    buf[3] = opcode;
    (buf, 4, veneer_base)
}

/// A branch whose target is inside `rel32` reach stays direct and mints no
/// veneer; one beyond it routes through a `MOVABS %r11 ; JMP *%r11` trampoline
/// rather than truncating to a bogus address.
#[cfg(target_arch = "x86_64")]
#[test]
fn test_x86_64_direct_call_beyond_two_gib_routes_through_veneer() {
    let (mut buf, off, veneer_base) = call_site(0xE8);
    let base = buf.as_ptr() as u64;
    let patch = base + off as u64;
    let mut state = RelocState { veneers: VeneerPool::new(veneer_base), ..Default::default() };

    let near = patch + 0x1000;
    reloc_x86_64(&mut buf, off, patch, near, -4, object::elf::R_X86_64_PLT32, &mut state).unwrap();
    let disp = i32::from_le_bytes(buf[off..off + 4].try_into().unwrap()) as i64;
    assert_eq!(patch as i64 + 4 + disp, near as i64);
    assert_eq!(state.veneers.next, veneer_base, "no veneer needed for an in-range call");

    // 3 GiB above the call site: the rel32 field cannot encode this.
    let far = patch + (3 << 30);
    reloc_x86_64(&mut buf, off, patch, far, -4, object::elf::R_X86_64_PLT32, &mut state).unwrap();
    let disp = i32::from_le_bytes(buf[off..off + 4].try_into().unwrap()) as i64;
    assert_eq!(patch as i64 + 4 + disp, base as i64 + veneer_base as i64);
    assert_eq!(&buf[veneer_base..veneer_base + 2], &[0x49, 0xBB], "MOVABS $target, %r11");
    assert_eq!(u64::from_le_bytes(buf[veneer_base + 2..veneer_base + 10].try_into().unwrap()), far);
    assert_eq!(&buf[veneer_base + 10..veneer_base + 13], &[0x41, 0xFF, 0xE3], "JMP *%r11");
}

#[cfg(target_arch = "x86_64")]
#[test]
fn test_x86_64_far_calls_to_one_target_share_a_veneer() {
    let veneer_base = 32;
    let mut buf = vec![0u8; veneer_base + VENEER_SIZE];
    buf[3] = 0xE8;
    buf[11] = 0xE9;
    let base = buf.as_ptr() as u64;
    let mut state = RelocState { veneers: VeneerPool::new(veneer_base), ..Default::default() };
    let target = base + (3 << 30);

    for off in [4usize, 12] {
        reloc_x86_64(&mut buf, off, base + off as u64, target, -4, object::elf::R_X86_64_PLT32, &mut state).unwrap();
    }

    assert_eq!(state.veneers.next, veneer_base + VENEER_SIZE, "one veneer for both call sites");
    for off in [4usize, 12] {
        let disp = i32::from_le_bytes(buf[off..off + 4].try_into().unwrap()) as i64;
        assert_eq!(base as i64 + off as i64 + 4 + disp, base as i64 + veneer_base as i64);
    }
}

#[cfg(target_arch = "x86_64")]
#[test]
fn test_x86_64_out_of_range_non_branch_reloc_is_an_error() {
    // A RIP-relative data reference has no trampoline escape: it must fail
    // loudly instead of silently truncating to a bogus address.
    let (mut buf, off, veneer_base) = call_site(0x8B);
    let patch = buf.as_ptr() as u64 + off as u64;
    let mut state = RelocState { veneers: VeneerPool::new(veneer_base), ..Default::default() };

    let err =
        reloc_x86_64(&mut buf, off, patch, patch + (3 << 30), -4, object::elf::R_X86_64_PC32, &mut state).unwrap_err();
    assert!(err.to_string().contains("out of range"), "{err}");
    for r_type in [object::elf::R_X86_64_GOTPCRELX, object::elf::R_X86_64_REX_GOTPCRELX] {
        let err = reloc_x86_64(&mut buf, off, patch, patch + 0x100, -4, r_type, &mut state).unwrap_err();
        assert!(err.to_string().contains("Unsupported"), "{err}");
    }
    assert_eq!(state.veneers.next, veneer_base);
}

/// A veneer is only useful if it actually runs: map two regions 4 GiB apart —
/// beyond the reach of `call rel32` — and check the relocated call reaches the
/// callee and returns through it.
#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
#[test]
fn test_x86_64_veneer_executes_a_call_beyond_two_gib() {
    const LEN: usize = 4096;

    fn reserve(addr: usize) -> *mut u8 {
        let p = unsafe {
            libc::mmap(
                addr as *mut libc::c_void,
                LEN,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_FIXED_NOREPLACE,
                -1,
                0,
            )
        };
        assert_eq!(p as usize, addr, "reserve {addr:#x}");
        p.cast()
    }

    let caller = reserve(0x2000_0000_0000);
    let callee = reserve(0x2001_0000_0000);

    // callee: MOV $42, %eax ; RET
    unsafe { std::ptr::copy_nonoverlapping([0xB8, 0x2A, 0x00, 0x00, 0x00, 0xC3].as_ptr(), callee, 6) };

    // caller: CALL rel32 ; RET, with the veneer pool starting at offset 16.
    let veneer_base = 16;
    let code = unsafe { std::slice::from_raw_parts_mut(caller, LEN) };
    code[0] = 0xE8;
    code[5] = 0xC3;
    let mut state = RelocState { veneers: VeneerPool::new(veneer_base), ..Default::default() };
    reloc_x86_64(code, 1, caller as u64 + 1, callee as u64, -4, object::elf::R_X86_64_PLT32, &mut state).unwrap();

    for region in [caller, callee] {
        assert_eq!(unsafe { libc::mprotect(region.cast(), LEN, libc::PROT_READ | libc::PROT_EXEC) }, 0);
    }

    let entry: extern "C" fn() -> u32 = unsafe { std::mem::transmute(caller as *const ()) };
    let answer = entry();

    for region in [caller, callee] {
        unsafe { libc::munmap(region.cast(), LEN) };
    }
    assert_eq!(answer, 42);
}

#[test]
fn veneer_pool_overflow_and_oob_reloc_return_err() {
    let mut pool = VeneerPool::new(16);
    let mut buf = vec![0u8; 24]; // only 8 bytes left after base=16, < VENEER_SIZE (16)
    let err = pool.reserve(buf.len(), 0x1234_5678).expect_err("veneer overflow must return Err");
    assert!(err.to_string().contains("veneer pool overflow"), "{err}");

    let err_write = write_reloc_bytes(&mut buf, 22, &[1, 2, 3, 4]).expect_err("oob write must return Err");
    assert!(err_write.to_string().contains("out of bounds"), "{err_write}");

    let err_patch = patch_insn(&mut buf, 22, 0, 0).expect_err("oob patch must return Err");
    assert!(err_patch.to_string().contains("out of bounds"), "{err_patch}");
}

#[test]
fn jit_loader_rejects_writable_data_section() {
    let src = "static int counter = 42;\nvoid stateful(int* out) { counter += 1; out[0] = counter; }\n";
    let err = JitKernel::compile_with_abi(src, "stateful", vec![], &abi(1, &[]))
        .err()
        .expect("mutable .data section must be rejected");
    assert!(err.to_string().contains("Unsupported writable ELF section"), "{err}");
}

#[cfg(target_arch = "aarch64")]
#[test]
fn jit_loader_resolves_arm_sme_abi_helpers() {
    for sym in [
        "__arm_get_current_vg",
        "__arm_tpidr2_save",
        "__arm_tpidr2_restore",
        "__arm_za_disable",
        "__arm_sc_memset",
        "__arm_sc_memcpy",
        "__arm_sc_memmove",
    ] {
        let addr = resolve_symbol(sym).unwrap_or_else(|e| panic!("failed to resolve {sym}: {e}"));
        assert_ne!(addr, 0, "{sym} resolved to null");
    }
}

#[test]
fn sanitize_aarch64_streaming_copies_rewrites_orr_v8i8_only_in_streaming_text() {
    // Streaming text: `smstart sm`, `mov v28.8b, v26.8b` (copy), `orr v28.8b, v26.8b, v27.8b` (non-copy),
    // `mov v0.8b, v16.8b`, plus a trailing `$d` data word that must remain untouched.
    let mut streaming: Vec<u8> = [0xd503_437fu32, 0x0eba_1f5c, 0x0ebb_1f5c, 0x0eb0_1e00, 0x0eba_1f5c]
        .into_iter()
        .flat_map(u32::to_le_bytes)
        .collect();
    sanitize_aarch64_streaming_copies_in_ranges(&mut streaming, &[(0, 16)]);
    let words: Vec<u32> = streaming.as_chunks::<4>().0.iter().copied().map(u32::from_le_bytes).collect();
    assert_eq!(words, vec![0xd503_437f, 0x1e60_435c, 0x0ebb_1f5c, 0x1e60_4200, 0x0eba_1f5c]);

    // Non-streaming text: untouched.
    let orig = [0xd503_201fu32, 0x0eba_1f5c];
    let mut non_streaming: Vec<u8> = orig.into_iter().flat_map(u32::to_le_bytes).collect();
    let len = non_streaming.len();
    sanitize_aarch64_streaming_copies_in_ranges(&mut non_streaming, &[(0, len)]);
    let words_ns: Vec<u32> = non_streaming.as_chunks::<4>().0.iter().copied().map(u32::from_le_bytes).collect();
    assert_eq!(words_ns, orig);
}
