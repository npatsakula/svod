use std::sync::Arc;

use svod_dtype::DType;
use svod_ir::{ConstValue, UOp};
use test_case::test_case;

use crate::codegen::render_cpu_llvm;
use crate::isa::simd_dot::CpuDotKind;

fn render_sink(sink: Arc<UOp>, name: &str) -> String {
    let linear = UOp::linear(svod_schedule::linearize_with_cfg(sink).into());
    render_cpu_llvm(&linear, Some(name)).expect("render CPU LLVM IR").code
}

fn load_vec(slot: usize, dt: DType, lanes: usize) -> Arc<UOp> {
    let buf = UOp::param(slot, 1, dt, None);
    let idx = UOp::index().buffer(buf).indices(vec![UOp::const_(DType::Int32, ConstValue::Int(0))]).call().unwrap();
    let val = UOp::load().index(idx).call();
    if lanes > 1 { val.broadcast(lanes) } else { val }
}

fn store_at(slot: usize, scalar_dt: DType, val: Arc<UOp>) -> Arc<UOp> {
    let buf = UOp::param(slot, 1, scalar_dt, None);
    let idx = UOp::index().buffer(buf).indices(vec![UOp::const_(DType::Int32, ConstValue::Int(0))]).call().unwrap();
    idx.store(val)
}

fn llvm_vec_ty(scalar_ty: &str, lanes: usize) -> String {
    if lanes > 1 { format!("<{lanes} x {scalar_ty}>") } else { scalar_ty.to_string() }
}

#[test_case(
    CpuDotKind::Avx512Bf16, 2, 32, 16,
    &[
        "+avx512f,+avx512bf16",
        "declare <16 x float> @llvm.x86.avx512bf16.dpbf16ps.512(<16 x float>, <32 x bfloat>, <32 x bfloat>)",
        "call <16 x float> @llvm.x86.avx512bf16.dpbf16ps.512(<16 x float>",
        "bitcast <2 x bfloat>",
        "shufflevector <1 x i32>",
    ];
    "avx512 vdpbf16ps with k-group broadcast"
)]
#[test_case(
    CpuDotKind::Avx512Vnni, 4, 64, 16,
    &[
        "+avx512f,+avx512vnni",
        "declare <16 x i32> @llvm.x86.avx512.vpdpbusd.512(<16 x i32>, <16 x i32>, <16 x i32>)",
        "call <16 x i32> @llvm.x86.avx512.vpdpbusd.512(<16 x i32>",
        "xor i32",
        "-2139062144",
        "bitcast <64 x i8>",
    ];
    "avx512 vpdpbusd with vnni sign-flip and i8 vector bitcast"
)]
#[test_case(
    CpuDotKind::NeonBfdot, 8, 8, 4,
    &[
        "+bf16",
        "declare <4 x float> @llvm.aarch64.neon.bfdot.v4f32.v8bf16(<4 x float>, <8 x bfloat>, <8 x bfloat>)",
        "call <4 x float> @llvm.aarch64.neon.bfdot.v4f32.v8bf16(<4 x float>",
    ];
    "neon bfdot"
)]
#[test_case(
    CpuDotKind::NeonSdot, 16, 16, 4,
    &[
        "+dotprod",
        "declare <4 x i32> @llvm.aarch64.neon.sdot.v4i32.v16i8(<4 x i32>, <16 x i8>, <16 x i8>)",
        "call <4 x i32> @llvm.aarch64.neon.sdot.v4i32.v16i8(<4 x i32>",
    ];
    "neon sdot"
)]
fn cpu_target_hooks_lowers_cpu_wmma_dot_intrinsics(
    kind: CpuDotKind,
    a_lanes: usize,
    b_lanes: usize,
    c_lanes: usize,
    needles: &[&str],
) {
    let in_dt = DType::Scalar(kind.in_dtype());
    let out_dt = DType::Scalar(kind.out_dtype());
    let a = load_vec(0, in_dt.clone(), a_lanes);
    let b = load_vec(1, in_dt, b_lanes);
    let c = load_vec(2, out_dt.clone(), c_lanes);
    let res = kind.wmma(a, b, c);
    let ir = render_sink(UOp::sink(vec![store_at(3, out_dt, res)]), kind.wmma_name());
    for needle in needles {
        assert!(ir.contains(needle), "{kind:?}: missing `{needle}` in IR:\n{ir}");
    }
}

#[test_case(1; "scalar")]
#[test_case(4; "vector v4")]
fn cpu_target_hooks_lowers_nan_preserving_bf16_casts(lanes: usize) {
    let vec_dt = |dt: DType| if lanes > 1 { dt.vec(lanes).unwrap() } else { dt };
    let f32_dt = vec_dt(DType::Float32);
    let bf16_dt = vec_dt(DType::BFloat16);

    let src_f32 = load_vec(0, DType::Float32, lanes);
    let back_f32 = src_f32.cast(bf16_dt).cast(f32_dt);
    let ir = render_sink(UOp::sink(vec![store_at(1, DType::Float32, back_f32)]), "bf16_roundtrip");

    assert!(!ir.contains("fptrunc") && !ir.contains("fpext"), "CPU bf16 casts must avoid fptrunc/fpext:\n{ir}");
    let (f32_ty, i32_ty, i16_ty, i1_ty, bf16_ty) = (
        llvm_vec_ty("float", lanes),
        llvm_vec_ty("i32", lanes),
        llvm_vec_ty("i16", lanes),
        llvm_vec_ty("i1", lanes),
        llvm_vec_ty("bfloat", lanes),
    );
    for needle in [
        format!("bitcast {f32_ty}"),
        format!("to {i32_ty}"),
        "32767".to_string(),
        format!("icmp ugt {i32_ty}"),
        "2139095040".to_string(),
        format!("select {i1_ty}"),
        format!("trunc {i32_ty}"),
        format!("to {i16_ty}"),
        format!("to {bf16_ty}"),
        format!("zext {i16_ty}"),
        format!("shl {i32_ty}"),
    ] {
        assert!(ir.contains(&needle), "lanes={lanes}: missing `{needle}` in bf16 cast IR:\n{ir}");
    }
}
