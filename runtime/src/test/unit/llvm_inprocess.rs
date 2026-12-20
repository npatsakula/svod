//! The CPU device pipeline's LLVM fallback, which stays here because it
//! creates a CPU device: libLLVM discovery itself is tested in `svod-jit`.

use svod_device::device::{AbiParamDescriptor, AbiParamKind, ProgramSpec};
use svod_device::registry::DeviceRegistry;

use crate::LlvmKernel;
use crate::devices::cpu::{CpuBackend, create_cpu_device_with_backend};

/// `out[i] = a[i] * b[i] + sqrt(a[i])` over `n` floats, in the shape codegen
/// emits: opaque pointers, fast-math flags and the CPU attribute set.
const AXPY_SQRT_IR: &str = r#"
define void @axpy_sqrt(ptr noalias %data0, ptr noalias %data1, ptr noalias %data2, i32 %n) #0 {
entry:
  br label %loop
loop:
  %i = phi i32 [ 0, %entry ], [ %next, %loop ]
  %pa = getelementptr inbounds float, ptr %data1, i32 %i
  %pb = getelementptr inbounds float, ptr %data2, i32 %i
  %a = load float, ptr %pa, align 4
  %b = load float, ptr %pb, align 4
  %s = call float @llvm.sqrt.f32(float %a)
  %m = fmul nsz arcp contract afn float %a, %b
  %r = fadd nsz arcp contract afn float %m, %s
  %po = getelementptr inbounds float, ptr %data0, i32 %i
  store float %r, ptr %po, align 4
  %next = add nuw nsw i32 %i, 1
  %done = icmp eq i32 %next, %n
  br i1 %done, label %exit, label %loop
exit:
  ret void
}

declare float @llvm.sqrt.f32(float)

attributes #0 = { nounwind "no-builtins" "no-trapping-math"="true" }
"#;

const N: usize = 1000;

fn axpy_abi() -> Vec<AbiParamDescriptor> {
    let storage = |slot| AbiParamDescriptor {
        slot,
        kind: AbiParamKind::Storage(svod_dtype::AddrSpace::Global),
        dtype: svod_dtype::DType::Float32,
        name: None,
    };
    vec![
        storage(0),
        storage(1),
        storage(2),
        AbiParamDescriptor {
            slot: 3,
            kind: AbiParamKind::Scalar,
            dtype: svod_dtype::DType::Int32,
            name: Some("n".into()),
        },
    ]
}

fn axpy_inputs() -> (Vec<f32>, Vec<f32>) {
    let a = (0..N).map(|i| (i as f32) * 0.37 + 0.5).collect();
    let b = (0..N).map(|i| ((i % 17) as f32) - 8.0).collect();
    (a, b)
}

fn run_axpy(object: &[u8]) -> Vec<f32> {
    let kernel = LlvmKernel::load_object_with_abi(object, "axpy_sqrt", "axpy_sqrt", vec!["n".into()], &axpy_abi())
        .expect("object loads through the jit loader");
    let (mut a, mut b) = axpy_inputs();
    let mut out = vec![0.0f32; N];
    let buffers = [out.as_mut_ptr().cast::<u8>(), a.as_mut_ptr().cast(), b.as_mut_ptr().cast()];
    unsafe { kernel.execute_with_vals(&buffers, &[N as i64]).expect("kernel executes") };
    out
}

/// With `SVOD_LLVM_LIB` pointing at a nonexistent file the LLVM backend falls
/// back to the clang subprocess: it identifies itself as that producer and
/// still compiles and runs kernels. Runs in a child process because library
/// discovery is memoised per process.
#[cfg(unix)]
#[test]
fn fallback_engages_when_library_is_missing() {
    const HELPER: &str = "SVOD_TEST_LLVM_FALLBACK_CHILD";
    if std::env::var_os(HELPER).is_some() {
        let registry = DeviceRegistry::default();
        let device = create_cpu_device_with_backend(&registry, CpuBackend::Llvm).unwrap();
        assert!(device.compiler.cache_key().starts_with("cpu-llvm-clang:"), "{}", device.compiler.cache_key());
        let spec = ProgramSpec::new(
            "axpy_sqrt".into(),
            AXPY_SQRT_IR.into(),
            svod_dtype::DeviceSpec::Cpu,
            svod_ir::UOp::sink(vec![]),
        );
        let compiled = device.compiler.compile(&spec).unwrap();
        let out = run_axpy(&compiled.bytes);
        let (a, b) = axpy_inputs();
        assert!((out[N - 1] - (a[N - 1] * b[N - 1] + a[N - 1].sqrt())).abs() < 1e-2);
        return;
    }

    let test_name = std::thread::current().name().unwrap().to_string();
    let status = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", &test_name, "--nocapture"])
        .env(HELPER, "1")
        .env("SVOD_LLVM_LIB", "/nonexistent/libLLVM.so")
        .env("SVOD_OBJECT_CACHE", "0")
        .status()
        .unwrap();
    assert!(status.success());
}
