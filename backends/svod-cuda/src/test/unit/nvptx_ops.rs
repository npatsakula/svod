use std::sync::Arc;

use svod_codegen::Renderer;
use svod_codegen::llvm::LlvmTextRenderer;
use svod_dtype::{AddrSpace, CudaArch, DType, ScalarDType};
use svod_ir::{BarrierFence, TensorMapSwizzle, UOp};

use crate::nvptx::ops::{SHARED_ALIGN, ShflMode, clock64, globaltimer, red_add, shfl, shfl_bfly, shfl_down, shfl_idx};
use crate::nvptx::smem::{bulk_tensor_load, mbarrier_arrive_expect, mbarrier_init, mbarrier_wait};
use crate::nvptx::{clang_flags, march, nvptx_extra_matcher, nvptx_renderer};

pub(crate) const SM75: CudaArch = CudaArch { major: 7, minor: 5 };
pub(crate) const SM86: CudaArch = CudaArch { major: 8, minor: 6 };
pub(crate) const SM89: CudaArch = CudaArch { major: 8, minor: 9 };
pub(crate) const SM90: CudaArch = CudaArch { major: 9, minor: 0 };

/// Run the scheduler's post-optimization with the CUDA profile for `arch`
/// (renderer ops left at `all()` so the renderer's own lowering is exercised),
/// then render for NVPTX.
pub(crate) fn render_nvptx_linearized(root: &Arc<UOp>, arch: CudaArch, name: &str) -> svod_codegen::RenderedKernel {
    let code_renderer = nvptx_renderer(arch);
    let profile = if arch.has_fp8() {
        svod_schedule::OptimizerRenderer::cuda_sm89(false)
    } else {
        svod_schedule::OptimizerRenderer::for_cuda_arch(arch)
    };
    let optimizer_renderer = profile.with_rewrite_capabilities(
        svod_ir::RendererOps::all(),
        Some(svod_ir::decompositions::nvptx_decomposition_patterns()),
        Some(nvptx_extra_matcher()),
    );
    let lowered = svod_schedule::apply_post_optimization_with_renderer(root.clone(), &optimizer_renderer)
        .expect("post optimization");
    let linear = UOp::linear(svod_schedule::linearize_with_cfg(lowered).into());
    code_renderer.render(&linear, Some(name)).expect("NVPTX render")
}

fn render_raw(root: Arc<UOp>, arch: CudaArch, name: &str) -> svod_codegen::Result<svod_codegen::RenderedKernel> {
    let linear = UOp::linear(svod_schedule::linearize_with_cfg(root).into());
    nvptx_renderer(arch).render(&linear, Some(name))
}

fn indexed(slot: usize, dtype: DType, index: Arc<UOp>) -> Arc<UOp> {
    UOp::index().buffer(UOp::param(slot, 1, dtype, None)).indices(vec![index]).call().unwrap()
}

fn load(slot: usize, dtype: DType) -> Arc<UOp> {
    UOp::load().index(indexed(slot, dtype, UOp::native_const(0i32))).call()
}

#[test]
fn nvptx_emits_kernel_abi_datalayout_and_launch_bound() {
    let store = indexed(0, DType::Float32, UOp::native_const(0i32)).store(UOp::native_const(1.0f32));
    let result = render_nvptx_linearized(&UOp::sink(vec![store]), SM86, "nvptx_smoke");

    for needle in [
        "target datalayout = \"e-p6:32:32-i64:64-i128:128-i256:256-v16:16-v32:32-n16:32:64\"",
        "target triple = \"nvptx64-nvidia-cuda\"",
        "define ptx_kernel void @nvptx_smoke(ptr noalias align 32 %data0)",
        "\"nvvm.maxntid\"=\"1\"",
        "\"no-trapping-math\"=\"true\"",
    ] {
        assert!(result.code.contains(needle), "missing {needle}:\n{}", result.code);
    }
    assert!(!result.code.contains("amdgpu"), "{}", result.code);
    assert_eq!(nvptx_renderer(SM86).backend_name(), "nvptx");
    assert_eq!(nvptx_renderer(SM89).target_arch().as_deref(), Some("sm_89"));
    assert!(nvptx_renderer(SM89).optimizer_spec().unwrap().parallel_beam_compile);
}

fn tma_kernel() -> Arc<UOp> {
    let map = svod_ir::TensorMap::new(0, ScalarDType::Float32, [64, 32], [16, 8], TensorMapSwizzle::None).unwrap();
    let tile = UOp::buffer(0, 128, DType::Float32, AddrSpace::Local, None);
    let barrier = UOp::buffer(1, 1, DType::Int64, AddrSpace::Local, None);
    let first =
        |buffer: &Arc<UOp>| UOp::index().buffer(buffer.clone()).indices(vec![UOp::native_const(0i32)]).call().unwrap();
    let barrier = barrier.after(smallvec::smallvec![mbarrier_init(&first(&barrier), 1)]);
    let barrier = barrier.after(smallvec::smallvec![mbarrier_arrive_expect(&first(&barrier), 16 * 8 * 4)]);
    let at = [UOp::native_const(16i32), UOp::native_const(8i32)];
    let load = bulk_tensor_load(
        &first(&tile),
        &first(&barrier),
        &UOp::tensor_map_param(1, map),
        [&at[0], &at[1]],
        &UOp::param(0, 64 * 32, DType::Float32, None),
    );
    let lane = UOp::special(UOp::native_const(128i32), "lidx0".to_string());
    let wait = mbarrier_wait(&first(&barrier), &UOp::native_const(0i32));
    let loaded = tile.after(smallvec::smallvec![load]).after(smallvec::smallvec![wait]);
    let value = UOp::load().index(UOp::index().buffer(loaded).indices(vec![lane.clone()]).call().unwrap()).call();
    UOp::sink(vec![indexed(2, DType::Float32, lane).store(value)])
}

#[test]
fn nvptx_tensor_map_param_stays_in_the_param_space() {
    let rendered = render_nvptx_linearized(&tma_kernel(), SM90, "tma_load");
    let signature = "define ptx_kernel void @tma_load(ptr noalias align 32 %data0, \
        ptr byval([128 x i8]) align 64 \"nvvm.grid_constant\" %data1, ptr noalias align 32 %data2)";
    assert!(rendered.code.contains(signature), "{}", rendered.code);
    assert_eq!(rendered.buffer_args.iter().map(|arg| arg.index).collect::<Vec<_>>(), [0, 2]);
    assert!(rendered.var_names.is_empty());
    assert!(
        matches!(&rendered.abi[1].kind, svod_device::device::AbiParamKind::TensorMap(map) if map.buffer == 0),
        "{:?}",
        rendered.abi
    );
}

#[test]
fn llvm_targets_without_tma_reject_a_tensor_map_param() {
    let map = svod_ir::TensorMap::new(0, ScalarDType::Float32, [64, 32], [16, 8], TensorMapSwizzle::None).unwrap();
    let read = UOp::custom(
        smallvec::smallvec![UOp::tensor_map_param(1, map), UOp::param(0, 64 * 32, DType::Float32, None)],
        "; {0} {1}".to_string(),
        DType::Void,
    );
    let linear = UOp::linear(svod_schedule::linearize_with_cfg(UOp::sink(vec![read])).into());
    for renderer in [LlvmTextRenderer::new(), LlvmTextRenderer::amd(svod_dtype::AmdArch::Gfx1100)] {
        let error = renderer.render(&linear, Some("k")).unwrap_err();
        assert!(matches!(error, svod_codegen::Error::UnsupportedTensorMapParam { slot: 1, .. }), "{error:?}");
    }
}

#[test]
fn nvptx_special_emits_ctaid_and_tid_sregs() {
    let g = UOp::special(UOp::native_const(8i32), "gidx0".to_string());
    let l = UOp::special(UOp::native_const(4i32), "lidx1".to_string());
    let value = UOp::load().index(indexed(0, DType::Float32, l)).call();
    let store = indexed(1, DType::Float32, g).store(value);

    let result = render_nvptx_linearized(&UOp::sink(vec![store]), SM86, "nvptx_special");

    for needle in [
        "tail call i32 @llvm.nvvm.read.ptx.sreg.ctaid.x()",
        "tail call i32 @llvm.nvvm.read.ptx.sreg.tid.y()",
        "declare i32 @llvm.nvvm.read.ptx.sreg.ctaid.x()",
        "declare i32 @llvm.nvvm.read.ptx.sreg.tid.y()",
        "\"nvvm.maxntid\"=\"1,4\"",
    ] {
        assert!(result.code.contains(needle), "missing {needle}:\n{}", result.code);
    }
}

#[test]
fn nvptx_direct_global_axis_reads_the_block_index() {
    let i = UOp::special(UOp::native_const(64i32), "idx0".to_string());
    let store = indexed(0, DType::Float32, i).store(UOp::native_const(2.0f32));
    let result = render_nvptx_linearized(&UOp::sink(vec![store]), SM86, "nvptx_direct");
    assert!(result.code.contains("@llvm.nvvm.read.ptx.sreg.ctaid.x()"), "{}", result.code);
    assert!(!result.code.contains("sreg.tid"), "{}", result.code);
}

#[test_case::test_case(BarrierFence::All; "graph")]
#[test_case::test_case(BarrierFence::Local; "lds only")]
fn nvptx_barrier_is_bar_sync_alone(fence: BarrierFence) {
    let barrier = UOp::noop().fenced_barrier(smallvec::SmallVec::new(), fence);
    let result = render_nvptx_linearized(&UOp::sink(vec![barrier]), SM86, "nvptx_barrier");

    assert!(result.code.contains("tail call void @llvm.nvvm.barrier0()"), "{}", result.code);
    assert!(result.code.contains("declare void @llvm.nvvm.barrier0()"), "{}", result.code);
    assert!(!result.code.contains("fence "), "the barrier needs no fence:\n{}", result.code);
}

#[test]
fn nvptx_define_local_emits_addrspace3_module_global() {
    let local = UOp::buffer(42, 16, DType::Float32, AddrSpace::Local, None);
    let result = render_nvptx_linearized(&UOp::sink(vec![local]), SM86, "nvptx_shared");
    for needle in [
        &format!("@local42 = internal unnamed_addr addrspace(3) global [16 x float] undef, align {SHARED_ALIGN}"),
        "addrspacecast ptr addrspace(3) @local42 to ptr",
    ] {
        assert!(result.code.contains(needle), "missing {needle}:\n{}", result.code);
    }
}

#[test_case::test_case(&[(DType::Float32, 8192), (DType::Float32, 4096)], None; "exactly 48 KB stays static")]
#[test_case::test_case(&[(DType::Float32, 12289), (DType::Float16, 8192)], Some(&[0, 50176][..]); "unaligned first buffer pads to the alignment")]
#[test_case::test_case(&[(DType::Float16, 3), (DType::Float32, 16384), (DType::Int8, 1)], Some(&[0, 1024, 66560][..]); "three buffers")]
fn nvptx_locals_above_static_cap_share_one_dynamic_array(buffers: &[(DType, usize)], offsets: Option<&[usize]>) {
    let lane = UOp::special(UOp::native_const(32i32), "lidx0".to_string());
    let stores = buffers
        .iter()
        .enumerate()
        .map(|(slot, (dtype, size))| {
            let local = UOp::buffer(slot, *size, dtype.clone(), AddrSpace::Local, None);
            let at = UOp::index().buffer(local).indices(vec![UOp::native_const(0i32)]).call().unwrap();
            let value = UOp::load().index(indexed(buffers.len() + slot, dtype.clone(), lane.clone())).call();
            at.store(value)
        })
        .collect();
    let result = render_nvptx_linearized(&UOp::sink(stores), SM86, "nvptx_dynamic_shared");
    let symbol = crate::DYNAMIC_SHARED_BYTES_SYMBOL;
    let Some(offsets) = offsets else {
        assert!(!result.code.contains("@svod_dynamic_shared") && !result.code.contains(symbol), "{}", result.code);
        assert!(result.code.contains("@local0 = internal unnamed_addr addrspace(3) global"), "{}", result.code);
        return;
    };
    let (dtype, size) = buffers.last().unwrap();
    let total = (offsets.last().unwrap() + dtype.bytes() * size).next_multiple_of(SHARED_ALIGN);
    assert!(
        result
            .code
            .contains(&format!("@svod_dynamic_shared = external addrspace(3) global [0 x i8], align {SHARED_ALIGN}")),
        "{}",
        result.code
    );
    assert!(
        result.code.contains(&format!("@{symbol} = addrspace(4) constant i32 {total}, align 4")),
        "{}",
        result.code
    );
    assert!(!result.code.contains("@local"), "no static LOCAL global may remain:\n{}", result.code);
    for (slot, offset) in offsets.iter().enumerate() {
        let needle = format!(
            "%local{slot}.shared = getelementptr inbounds i8, ptr addrspace(3) @svod_dynamic_shared, i64 {offset}"
        );
        assert!(result.code.contains(&needle), "missing {needle}:\n{}", result.code);
    }
}

#[test_case::test_case(DType::Float32, &["call float @llvm.exp2.f32(", "call float @llvm.nvvm.lg2.approx.f(float", "declare float @llvm.nvvm.lg2.approx.f(float)", "fdiv contract float"]; "f32")]
#[test_case::test_case(DType::Float16, &["call half @llvm.exp2.f16(", "fpext half", "call float @llvm.nvvm.lg2.approx.f(float", "fptrunc float", "fdiv contract half"]; "f16 widens around lg2")]
#[test_case::test_case(DType::Float64, &["fdiv contract double"]; "f64 decomposes polynomially")]
fn nvptx_exp2_log2_lowering(dtype: DType, present: &[&str]) {
    let value = load(0, dtype.clone());
    let result = value.try_exp2().unwrap().try_log2().unwrap().try_div(&value).unwrap();
    let sink = UOp::sink(vec![indexed(1, dtype.clone(), UOp::native_const(0i32)).store(result)]);
    let rendered = render_nvptx_linearized(&sink, SM86, "nvptx_transcendental");

    for needle in present {
        assert!(rendered.code.contains(needle), "missing {needle}:\n{}", rendered.code);
    }
    assert!(!rendered.code.contains(" arcp "), "NVPTX must not permit approximate reciprocal:\n{}", rendered.code);
    assert!(!rendered.code.contains("@llvm.log2."), "`@llvm.log2` has no NVPTX lowering:\n{}", rendered.code);
    if dtype == DType::Float64 {
        assert!(
            !rendered.code.contains("@llvm.exp2.f64") && !rendered.code.contains("lg2.approx"),
            "{}",
            rendered.code
        );
    }
}

#[test]
fn nvptx_log2_splits_vectors_per_lane() {
    let lanes: smallvec::SmallVec<[Arc<UOp>; 4]> =
        (0..4).map(|lane| UOp::load().index(indexed(0, DType::Float32, UOp::native_const(lane))).call()).collect();
    let vector = UOp::stack(lanes).try_log2().unwrap();
    let out = UOp::new(
        svod_ir::Op::Shrink(svod_ir::ops::Shrink {
            src: UOp::param(1, 8, DType::Float32, None),
            offsets: UOp::native_const(0i32),
            sizes: UOp::native_const(4i32),
        }),
        DType::Float32,
    );
    let rendered = render_raw(UOp::sink(vec![out.store(vector)]), SM86, "nvptx_log2_vec").expect("render");
    assert_eq!(rendered.code.matches("call float @llvm.nvvm.lg2.approx.f(float").count(), 4, "{}", rendered.code);
    for needle in ["extractelement <4 x float>", "insertelement <4 x float>"] {
        assert!(rendered.code.contains(needle), "missing {needle}:\n{}", rendered.code);
    }
}

#[test_case::test_case(|x: &Arc<UOp>| x.try_sin().unwrap(), "Sin"; "sin")]
#[test_case::test_case(|x: &Arc<UOp>| x.erf().unwrap(), "Erf"; "erf")]
fn nvptx_rejects_undecomposed_transcendentals(build: fn(&Arc<UOp>) -> Arc<UOp>, op: &str) {
    let value = load(0, DType::Float32);
    let sink = UOp::sink(vec![indexed(1, DType::Float32, UOp::native_const(0i32)).store(build(&value))]);
    let optimizer_renderer = svod_schedule::OptimizerRenderer::for_cuda_arch(SM86).with_rewrite_capabilities(
        svod_ir::RendererOps::all(),
        Some(svod_ir::decompositions::nvptx_decomposition_patterns()),
        Some(nvptx_extra_matcher()),
    );
    let lowered =
        svod_schedule::apply_post_optimization_with_renderer(sink, &optimizer_renderer).expect("post optimization");
    let err = render_raw(lowered, SM86, "nvptx_undecomposed").expect_err("must fail the render");
    assert!(err.to_string().contains(&format!("un-decomposed {op}")), "{err}");
}

#[test_case::test_case(|x: &Arc<UOp>| x.try_log2().unwrap(), "Log2"; "log2")]
#[test_case::test_case(|x: &Arc<UOp>| x.try_exp2().unwrap(), "Exp2"; "exp2")]
fn nvptx_rejects_f64_exp2_log2_without_decomposition(build: fn(&Arc<UOp>) -> Arc<UOp>, op: &str) {
    let value = load(0, DType::Float64);
    let sink = UOp::sink(vec![indexed(1, DType::Float64, UOp::native_const(0i32)).store(build(&value))]);
    let err = render_raw(sink, SM86, "nvptx_f64").expect_err("f64 transcendentals have no PTX lowering");
    assert!(err.to_string().contains(op), "{err}");
}

#[test]
fn nvptx_rejects_fp8_casts() {
    let sink = UOp::sink(vec![
        indexed(1, DType::FP8E4M3, UOp::native_const(0i32)).store(load(0, DType::Float32).cast(DType::FP8E4M3)),
    ]);
    let err = render_raw(sink, SM89, "nvptx_fp8").expect_err("fp8 conversions are not lowered yet");
    assert!(err.to_string().contains("fp8 cast"), "{err}");
}

#[test_case::test_case(DType::Float32, DType::Float16, &["fptrunc float", "to half"]; "f32 to f16")]
#[test_case::test_case(DType::Float16, DType::Float32, &["fpext half"]; "f16 to f32")]
#[test_case::test_case(DType::Float32, DType::BFloat16, &["fptrunc float", "to bfloat"]; "f32 to bf16")]
#[test_case::test_case(DType::BFloat16, DType::Float32, &["fpext bfloat"]; "bf16 to f32")]
#[test_case::test_case(DType::Int32, DType::Float32, &["sitofp i32"]; "i32 to f32")]
#[test_case::test_case(DType::Float32, DType::Int64, &["fptosi float", "to i64"]; "f32 to i64")]
#[test_case::test_case(DType::UInt8, DType::Float16, &["uitofp i8", "to half"]; "u8 to f16")]
#[test_case::test_case(DType::Float32, DType::Bool, &["fcmp contract une float", "store i8"]; "f32 to bool stores a byte")]
fn nvptx_casts_select(from: DType, to: DType, present: &[&str]) {
    let sink = UOp::sink(vec![indexed(1, to.clone(), UOp::native_const(0i32)).store(load(0, from).cast(to.clone()))]);
    let rendered = render_nvptx_linearized(&sink, SM86, "nvptx_cast");
    for needle in present {
        assert!(rendered.code.contains(needle), "missing {needle}:\n{}", rendered.code);
    }
}

#[test]
fn nvptx_shfl_bfly_and_globaltimer_hoist_their_declares() {
    let l = UOp::special(UOp::native_const(32i32), "lidx0".to_string());
    let value = UOp::load().index(indexed(0, DType::Float32, l.clone())).call();
    let partner = shfl_bfly(&value, &UOp::native_const(16i32));
    let stamp = globaltimer().cast(DType::Float32);
    let out = indexed(1, DType::Float32, l).store(partner.try_add(&stamp).unwrap());
    let rendered = render_nvptx_linearized(&UOp::sink(vec![out]), SM86, "nvptx_warp");

    for needle in [
        "call i32 @llvm.nvvm.shfl.sync.bfly.i32(i32 -1, i32 %",
        ", i32 16, i32 31)",
        "call i64 @llvm.nvvm.read.ptx.sreg.globaltimer()",
        "bitcast float %",
        "to i32",
    ] {
        assert!(rendered.code.contains(needle), "missing {needle}:\n{}", rendered.code);
    }
    for decl in [
        "declare i32 @llvm.nvvm.shfl.sync.bfly.i32(i32, i32, i32, i32)",
        "declare i64 @llvm.nvvm.read.ptx.sreg.globaltimer()",
    ] {
        assert_eq!(rendered.code.matches(decl).count(), 1, "{decl} must be hoisted exactly once:\n{}", rendered.code);
    }
}

#[test]
fn nvptx_clock64_reads_the_cycle_counter_once_a_stamp_and_a_reduction_adds_it() {
    let l = UOp::special(UOp::native_const(32i32), "lidx0".to_string());
    let stamp = |tag| clock64().rtag(Some(smallvec::smallvec![tag]));
    let elapsed = stamp(2).try_sub(&stamp(1)).unwrap();
    let out = red_add(&indexed(1, DType::Int64, l), &elapsed);
    let rendered = render_nvptx_linearized(&UOp::sink(vec![out]), SM86, "nvptx_clock");
    assert_eq!(rendered.code.matches("call i64 @llvm.nvvm.read.ptx.sreg.clock64()").count(), 2, "{}", rendered.code);
    assert_eq!(rendered.code.matches("declare i64 @llvm.nvvm.read.ptx.sreg.clock64()").count(), 1, "{}", rendered.code);
    let red = "call void asm sideeffect \"red.global.add.u64 [$0], $1;\", \"l,l,~{memory}\"(i64 %";
    assert!(rendered.code.contains(red) && rendered.code.contains("ptrtoint ptr addrspace(1) %"), "{}", rendered.code);
}

#[test]
#[should_panic(expected = "must resolve to a Global buffer")]
fn nvptx_red_add_takes_a_global_address() {
    let shared = UOp::buffer(0, 4, DType::Int64, AddrSpace::Local, None);
    let at = UOp::index().buffer(shared).indices(vec![UOp::native_const(0i32)]).call().unwrap();
    red_add(&at, &UOp::native_const(1i64));
}

#[test]
fn nvptx_register_buffers_use_generic_alloca() {
    let reg = UOp::buffer(3, 4, DType::Float32, AddrSpace::Reg, None);
    let slot = UOp::index().buffer(reg).indices(vec![UOp::native_const(1i32)]).call().unwrap();
    let fill = slot.clone().store(load(0, DType::Float32));
    let read = UOp::load().index(slot.after(smallvec::smallvec![fill])).call();
    let sink = UOp::sink(vec![indexed(1, DType::Float32, UOp::native_const(0i32)).store(read)]);
    let rendered = render_raw(sink, SM86, "nvptx_reg").expect("render");
    assert!(rendered.code.contains("alloca [4 x float]"), "{}", rendered.code);
    assert!(!rendered.code.contains("addrspace(5)"), "{}", rendered.code);
}

#[test]
fn nvptx_renders_for_older_capabilities() {
    assert_eq!(SM75.wave_size(), 32);
    let old = render_nvptx_linearized(
        &UOp::sink(vec![indexed(0, DType::Float32, UOp::native_const(0i32)).store(UOp::native_const(1.0f32))]),
        SM75,
        "nvptx_sm75",
    );
    assert!(old.code.contains("define ptx_kernel void @nvptx_sm75("), "{}", old.code);
}

#[test_case::test_case(ShflMode::Idx, "idx", 31; "idx")]
#[test_case::test_case(ShflMode::Up, "up", 0; "up clamps at lane 0")]
#[test_case::test_case(ShflMode::Down, "down", 31; "down")]
#[test_case::test_case(ShflMode::Bfly, "bfly", 31; "bfly")]
fn nvptx_shfl_modes(mode: ShflMode, suffix: &str, clamp: i32) {
    let l = UOp::special(UOp::native_const(32i32), "lidx0".to_string());
    let value = UOp::load().index(indexed(0, DType::Int32, l.clone())).call();
    let out = indexed(1, DType::Int32, l).store(shfl(mode, &value, &UOp::native_const(3i32)));
    let rendered = render_nvptx_linearized(&UOp::sink(vec![out]), SM86, "nvptx_shfl_mode");

    let call = format!("call i32 @llvm.nvvm.shfl.sync.{suffix}.i32(i32 -1, i32 %");
    assert!(rendered.code.contains(&call), "missing {call}:\n{}", rendered.code);
    assert!(rendered.code.contains(&format!(", i32 3, i32 {clamp})")), "{}", rendered.code);
    assert!(!rendered.code.contains("bitcast"), "i32 needs no reinterpretation:\n{}", rendered.code);
    let decl = format!("declare i32 @llvm.nvvm.shfl.sync.{suffix}.i32(i32, i32, i32, i32)");
    assert_eq!(rendered.code.matches(&decl).count(), 1, "{}", rendered.code);
}

#[test_case::test_case(DType::Float16, "zext", 2; "f16")]
#[test_case::test_case(DType::BFloat16, "zext", 2; "bf16")]
#[test_case::test_case(DType::Int16, "sext", 0; "i16")]
#[test_case::test_case(DType::UInt16, "zext", 0; "u16")]
fn nvptx_shfl_widens_16bit_values(dtype: DType, widen: &str, bitcasts: usize) {
    let l = UOp::special(UOp::native_const(32i32), "lidx0".to_string());
    let value = UOp::load().index(indexed(0, dtype.clone(), l.clone())).call();
    let out = indexed(1, dtype.clone(), l.clone()).store(shfl_idx(&value, &l));
    let rendered = render_nvptx_linearized(&UOp::sink(vec![out]), SM86, "nvptx_shfl_16");

    for needle in [
        &format!("{widen} i16 %"),
        "to i32",
        "call i32 @llvm.nvvm.shfl.sync.idx.i32(i32 -1, i32 %",
        "trunc i32 %",
        "to i16",
    ] {
        assert!(rendered.code.contains(needle), "missing {needle}:\n{}", rendered.code);
    }
    assert_eq!(rendered.code.matches("bitcast ").count(), bitcasts, "{}", rendered.code);
}

#[test]
fn nvptx_shfl_moves_a_packed_half_pair_as_one_word() {
    let pair = load(0, DType::Float32).bitcast(DType::Float16.vec(2).unwrap());
    let shuffled = shfl_down(&pair, &UOp::native_const(1i32));
    let out = indexed(1, DType::Float16, UOp::native_const(0i32)).store(shuffled);
    let rendered = render_raw(UOp::sink(vec![out]), SM86, "nvptx_shfl_pair").expect("render");
    for needle in [
        "bitcast <2 x half> %",
        "to i32",
        "call i32 @llvm.nvvm.shfl.sync.down.i32(i32 -1, i32 %",
        "bitcast i32 %",
        "to <2 x half>",
    ] {
        assert!(rendered.code.contains(needle), "missing {needle}:\n{}", rendered.code);
    }
    assert!(!rendered.code.contains("zext"), "{}", rendered.code);
}

#[test]
fn nvptx_shfl_moves_a_packed_byte_pair_as_one_word() {
    let pair = load(0, DType::Int16).bitcast(DType::Int8.vec(2).unwrap());
    let shuffled = shfl_down(&pair, &UOp::native_const(1i32));
    let out = indexed(1, DType::Int8, UOp::native_const(0i32)).store(shuffled);
    let rendered = render_raw(UOp::sink(vec![out]), SM86, "nvptx_shfl_bytes").expect("render");
    for needle in [
        "bitcast <2 x i8> %",
        "to i16",
        "zext i16 %",
        "call i32 @llvm.nvvm.shfl.sync.down.i32(i32 -1, i32 %",
        "trunc i32 %",
        "to <2 x i8>",
    ] {
        assert!(rendered.code.contains(needle), "missing {needle}:\n{}", rendered.code);
    }
    assert!(!rendered.code.contains("<2 x i32>"), "{}", rendered.code);
}

#[test]
#[should_panic(expected = "split a shaped")]
fn nvptx_shfl_rejects_shaped_values() {
    let lanes: smallvec::SmallVec<[Arc<UOp>; 4]> =
        (0..2).map(|lane| UOp::load().index(indexed(0, DType::Float16, UOp::native_const(lane))).call()).collect();
    shfl_idx(&UOp::stack(lanes), &UOp::native_const(0i32));
}

#[test]
#[should_panic(expected = "one 32-bit register")]
fn nvptx_shfl_rejects_wide_values() {
    shfl_idx(&load(0, DType::Float64), &UOp::native_const(0i32));
}

#[test_case::test_case(LlvmTextRenderer::new(), "cpu"; "cpu")]
#[test_case::test_case(LlvmTextRenderer::amd(svod_dtype::AmdArch::Gfx942), "gfx942"; "amd")]
fn nvvm_builders_are_rejected_on_other_targets(renderer: LlvmTextRenderer, target: &str) {
    let value = load(0, DType::Float32);
    let out = indexed(1, DType::Float32, UOp::native_const(0i32)).store(shfl_idx(&value, &UOp::native_const(0i32)));
    let linear = UOp::linear(svod_schedule::linearize_with_cfg(UOp::sink(vec![out])).into());
    let err = renderer.render(&linear, Some("foreign")).expect_err("nvvm intrinsics have no lowering here");
    match &err {
        svod_codegen::Error::ForeignIntrinsic { intrinsic, target: reported } => {
            assert_eq!(intrinsic, "llvm.nvvm.shfl.sync.idx.i32");
            assert_eq!(reported, target);
        }
        other => panic!("expected ForeignIntrinsic, got {other}"),
    }
}

#[test_case::test_case(SM75, "+ptx78"; "turing")]
#[test_case::test_case(SM86, "+ptx78"; "ampere")]
#[test_case::test_case(SM89, "+ptx84"; "ada has fp8")]
#[test_case::test_case(CudaArch::from_compute_capability(9, 0), "+ptx84"; "hopper")]
#[test_case::test_case(CudaArch::from_compute_capability(10, 0), "+ptx86"; "blackwell b100")]
#[test_case::test_case(CudaArch::from_compute_capability(10, 3), "+ptx88"; "blackwell b300")]
#[test_case::test_case(CudaArch::from_compute_capability(12, 0), "+ptx87"; "blackwell rtx 50")]
#[test_case::test_case(CudaArch::from_compute_capability(12, 1), "+ptx88"; "blackwell dgx spark")]
fn clang_flags_pin_the_ptx_isa_per_arch(arch: CudaArch, feature: &str) {
    let flags = clang_flags(arch);
    assert_eq!(&flags[..2], ["-x", "ir"]);
    assert!(flags.contains(&"-S".to_string()));
    assert!(flags.contains(&"--target=nvptx64-nvidia-cuda".to_string()));
    assert!(flags.contains(&format!("-march={}", march(arch))));
    assert!(flags.contains(&format!("--cuda-feature={feature}")));
    assert_eq!(&flags[flags.len() - 3..], ["-", "-o", "-"]);
}
