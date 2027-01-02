use super::*;

fn storage_abi(count: usize) -> Vec<svod_device::device::AbiParamDescriptor> {
    (0..count)
        .map(|slot| svod_device::device::AbiParamDescriptor {
            slot,
            kind: svod_device::device::AbiParamKind::Storage(svod_dtype::AddrSpace::Global),
            dtype: svod_dtype::DType::Float32,
            name: None,
        })
        .collect()
}

/// A JIT'd LLVM module runs through the declared storage ABI, with or without
/// pointer arguments, and unloads cleanly when the kernel handle is dropped.
#[test_case::test_case("define void @kernel() {\n  ret void\n}\n", 0; "no arguments")]
#[test_case::test_case("define void @kernel(ptr noalias %data0, ptr noalias %data1) {\n  ret void\n}\n", 2; "two buffers")]
fn llvm_kernel_compiles_and_executes(ir: &str, buffers: usize) {
    let kernel = LlvmKernel::compile_ir_with_abi(ir, "kernel", "kernel", vec![], &storage_abi(buffers)).unwrap();
    assert_eq!(kernel.name(), "kernel");

    let mut storage = vec![vec![0u8; 16]; buffers];
    let pointers = storage.iter_mut().map(|buffer| buffer.as_mut_ptr() as usize as u64).collect::<Vec<_>>();
    unsafe { kernel.execute_with_vals(&pointers, &[]).unwrap() };
    drop(kernel);
}

/// Regression test for macOS Apple Silicon (Darwin ARM64) calling ELF JIT
/// (`aarch64-none-unknown-elf`, AAPCS64) kernels with >8 arguments where
/// multiple `i32` scalars spill onto the stack (8-byte AAPCS64 slots vs
/// 4-byte Darwin packing).
#[test]
fn llvm_kernel_passes_stack_spilled_i32_scalars() {
    let ir = "\
define void @spill(ptr noalias %p0, ptr noalias %p1, ptr noalias %p2, ptr noalias %p3, ptr noalias %p4, ptr noalias %p5, ptr noalias %p6, i32 %s0, i32 %s1, i32 %s2) {
  %q1 = getelementptr inbounds i32, ptr %p0, i64 1
  %q2 = getelementptr inbounds i32, ptr %p0, i64 2
  %q3 = getelementptr inbounds i32, ptr %p0, i64 3
  store i32 %s0, ptr %p0, align 4
  store i32 %s1, ptr %q1, align 4
  store i32 %s2, ptr %q2, align 4
  %sum01 = add i32 %s0, %s1
  %sum = add i32 %sum01, %s2
  store i32 %sum, ptr %q3, align 4
  ret void
}
";
    let mut abi = storage_abi(7);
    for (idx, name) in ["s0", "s1", "s2"].into_iter().enumerate() {
        abi.push(svod_device::device::AbiParamDescriptor {
            slot: 7 + idx,
            kind: svod_device::device::AbiParamKind::Scalar,
            dtype: svod_dtype::DType::Int32,
            name: Some(name.into()),
        });
    }
    let var_names = vec!["s0".into(), "s1".into(), "s2".into()];
    let kernel = LlvmKernel::compile_ir_with_abi(ir, "spill", "spill", var_names, &abi).unwrap();

    let mut out = [0i32; 4];
    let mut dummy = [0u8; 8];
    let pointers = [
        out.as_mut_ptr() as usize as u64,
        dummy.as_mut_ptr() as usize as u64,
        dummy.as_mut_ptr() as usize as u64,
        dummy.as_mut_ptr() as usize as u64,
        dummy.as_mut_ptr() as usize as u64,
        dummy.as_mut_ptr() as usize as u64,
        dummy.as_mut_ptr() as usize as u64,
    ];
    unsafe { kernel.execute_with_vals(&pointers, &[11, 22, 33]).unwrap() };
    assert_eq!(out, [11, 22, 33, 66]);
}

#[test]
fn llvm_object_flags_use_native_host_cpu() {
    let flags = llvm_object_flags();
    assert!(flags.iter().any(|f| f == "-mcpu=native" || f == "-march=native"), "expected native flag: {flags:?}");
}
