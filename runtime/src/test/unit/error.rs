//! JIT failures cross into runtime exactly once: `?` on a `svod_jit::Result`
//! yields `Error::Compiler` carrying the JIT error whole, and the JIT boundary
//! itself fails fast — untrusted bytes are parsed before any kernel exists.

use crate::Error;
use crate::clang::ClangKernel;
use crate::jit_loader::JitKernel;
use crate::llvm::LlvmKernel;

/// Runtime code propagating a JIT failure: the one conversion point.
fn compile_ir(ir: &str) -> crate::Result<Vec<u8>> {
    Ok(crate::llvm::llvm_object_producer(None)?.0.compile(ir)?)
}

#[test]
fn jit_failures_become_one_subsystem_variant() {
    let jit = svod_jit::Error::JitCompilation { reason: "clang not found".into() };
    let text = jit.to_string();
    let error = Error::from(jit);
    assert!(
        matches!(&error, Error::Compiler { source: svod_jit::Error::JitCompilation { reason } } if reason == "clang not found"),
        "{error:?}"
    );
    assert_eq!(error.to_string(), text, "the wrapper adds no message of its own");
    let source = std::error::Error::source(&error).and_then(|source| source.downcast_ref::<svod_jit::Error>());
    assert!(matches!(source, Some(svod_jit::Error::JitCompilation { .. })), "the JIT error stays on the chain");

    // Through `?`, as runtime code propagates it, whatever the producer reported.
    let error = compile_ir("this is not LLVM IR").expect_err("bad IR must fail");
    assert!(
        matches!(
            error,
            Error::Compiler { source: svod_jit::Error::LlvmError { .. } | svod_jit::Error::JitCompilation { .. } }
        ),
        "{error:?}"
    );
}

/// A device failure raised inside the JIT is the same subsystem error to
/// runtime: one variant, no second mapping to keep in sync.
#[test]
fn device_failures_from_the_jit_take_the_same_variant() {
    let jit = svod_jit::Error::Device { source: svod_device::Error::Runtime { message: "no queue".into() } };
    let text = jit.to_string();
    let error = Error::from(jit);
    assert!(matches!(&error, Error::Compiler { source: svod_jit::Error::Device { .. } }), "{error:?}");
    assert_eq!(error.to_string(), text);
}

/// Parse, don't validate: garbage never becomes a kernel, whichever loader is
/// handed it, and the refusal is a JIT error the runtime wraps once.
#[test]
fn loaders_parse_untrusted_bytes_before_returning_a_kernel() {
    for error in [
        JitKernel::load_object_with_abi(b"not an object", "kernel", vec![], &[]).err().unwrap(),
        ClangKernel::load_object_with_abi(b"not an object", "kernel", vec![], &[]).err().unwrap(),
        LlvmKernel::load_object_with_abi(b"not an object", "kernel", "kernel", vec![], &[]).err().unwrap(),
    ] {
        assert!(matches!(&error, svod_jit::Error::Jit { context: "parse cached CPU object", .. }), "{error:?}");
        assert!(matches!(Error::from(error), Error::Compiler { .. }));
    }
}
