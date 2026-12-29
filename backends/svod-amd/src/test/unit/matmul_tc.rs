//! Compile-only AMD tensor-core lowering tests: verify optimizer selection,
//! WMMA/MFMA metadata, padding gates, and rendered LLVM text with zero GPU
//! hardware and zero `clang --target=amdgcn` dependency.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use svod_dtype::{AmdArch, DType, DeviceSpec, ScalarDType};
use svod_ir::{BinaryOp, ConstValue, Op, RendererDevice, UOp, ops};
use svod_schedule::{
    HeuristicsConfig, OptStrategy, OptimizerConfig, OptimizerRenderer, TcOptLevel, TcSelect,
    optimize_kernel_with_config,
};
use svod_tensor::Tensor;
use test_case::test_case;

use crate::codegen::{amd_extra_matcher, amd_renderer};

fn matmul_kernel_ast(a_shape: &[usize], b_shape: &[usize], in_dtype: DType, out: DType) -> Arc<UOp> {
    fused_matmul_kernel_ast(a_shape, b_shape, in_dtype, out, |a| a)
}

fn fused_matmul_kernel_ast(
    a_shape: &[usize],
    b_shape: &[usize],
    in_dtype: DType,
    out: DType,
    producer: impl Fn(Tensor) -> Tensor,
) -> Arc<UOp> {
    svod_dtype::default_device::with_default_device(DeviceSpec::cpu(), || {
        let a = producer(Tensor::empty(a_shape, in_dtype.clone()));
        let b = Tensor::empty(b_shape, in_dtype);
        let c = a.matmul_with().other(&b).dtype(out).call().expect("tensor matmul");
        let rangeified =
            svod_schedule::rangeify_with_map(UOp::sink(vec![c.uop().contiguous()])).expect("rangeify matmul");
        let (kernel_graph, _) = svod_schedule::try_get_kernel_graph(rangeified.sink).expect("split kernels");
        let pre = svod_tensor::schedule::create_pre_schedule(kernel_graph).expect("prepare tensor schedule");
        assert_eq!(pre.items.len(), 1, "matmul must remain one tensor kernel");
        pre.items[0].ast.clone()
    })
}

fn amd_optimizer(arch: AmdArch, decompose_with: Option<&svod_codegen::llvm::LlvmTextRenderer>) -> OptimizerRenderer {
    OptimizerRenderer::for_amd_arch(arch).with_rewrite_capabilities(
        svod_ir::RendererOps::all(),
        decompose_with.and_then(svod_codegen::traits::Renderer::decompositor),
        Some(amd_extra_matcher()),
    )
}

fn pinned_tc_config(tc_index: usize, tc_opt: TcOptLevel) -> OptimizerConfig {
    let heuristics =
        HeuristicsConfig::builder().tc_opt(tc_opt).tc_select(TcSelect::Index(tc_index)).matvec_enabled(false).build();
    OptimizerConfig::builder().strategy(OptStrategy::Heuristic).heuristics(heuristics).build()
}

fn find_wmma<'a>(nodes: impl IntoIterator<Item = &'a Arc<UOp>>) -> &'a Arc<UOp> {
    nodes.into_iter().find(|u| matches!(u.op(), Op::Wmma(..))).expect("lowered matmul must emit a tensor-core op")
}

fn render_amd(optimized: Arc<UOp>, arch: AmdArch, name: &str) -> (Arc<UOp>, svod_codegen::RenderedKernel) {
    let program =
        svod_codegen::program_pipeline::program_from_sink(optimized, DeviceSpec::amd(0)).expect("final target graph");
    let linearized = svod_codegen::program_pipeline::do_linearize(&program).expect("linearize");
    let linear = linearized.toposort().into_iter().find(|u| matches!(u.op(), Op::Linear(..))).expect("LINEAR stage");
    let renderer = amd_renderer(arch);
    let rendered = svod_codegen::traits::Renderer::render(&renderer, &linear, Some(name)).expect("render LLVM text");
    (linear, rendered)
}

#[test_case(DType::FP8E4M3, true, "llvm.amdgcn.cvt.f32.fp8"; "e4m3 converts natively")]
#[test_case(DType::FP8E5M2, true, "llvm.amdgcn.cvt.f32.bf8"; "e5m2 converts natively")]
#[test_case(DType::FP8E4M3FNUZ, false, ""; "e4m3fnuz decomposes")]
fn test_matmul_fp8_gfx1201_uses_f16_wmma_compile_only(dtype: DType, native: bool, convert: &str) {
    let ast = matmul_kernel_ast(&[16, 16], &[16, 16], dtype.clone(), DType::Float32);
    let renderer = amd_renderer(AmdArch::Gfx1201);
    let optimized = optimize_kernel_with_config(
        ast,
        &amd_optimizer(AmdArch::Gfx1201, Some(&renderer)),
        &pinned_tc_config(0, TcOptLevel::Strict),
    )
    .expect("gfx1201 FP8 TC optimization");

    let nodes = optimized.toposort();
    let Op::Wmma(ops::Wmma { metadata: wmma, .. }) = find_wmma(&nodes).op() else { unreachable!() };
    assert_eq!((wmma.dtype_in.clone(), wmma.dtype_out.clone()), (DType::Float16, DType::Float32));
    assert_eq!((wmma.device, wmma.threads), (RendererDevice::AmdRdna4, 32));
    let storage = |scalar: ScalarDType| {
        nodes.iter().any(|u| matches!(u.op(), Op::Param(ops::Param { arg, .. }) if arg.dtype.base() == scalar))
    };
    if native {
        assert!(storage(dtype.base()), "{dtype:?} storage must stay fp8");
    } else {
        assert!(!nodes.iter().any(|u| u.dtype().base() == dtype.base()), "{dtype:?} arithmetic must be decomposed");
        assert!(storage(ScalarDType::UInt8), "{dtype:?} storage must remain byte-addressed");
    }

    let (_, rendered) = render_amd(optimized, AmdArch::Gfx1201, "matmul_fp8_gfx1201");
    assert!(
        rendered.code.contains("llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v8f16"),
        "{dtype:?} must select gfx12 f16 WMMA"
    );
    let converts =
        ["llvm.amdgcn.cvt.f32.fp8", "llvm.amdgcn.cvt.f32.bf8"].iter().any(|name| rendered.code.contains(name));
    assert_eq!(converts, native, "{dtype:?} conversion path");
    if native {
        assert!(rendered.code.contains(convert), "{dtype:?} must widen through {convert}");
    }
    assert!(!rendered.code.contains("16x16x16.fp8"), "{dtype:?} must not claim native FP8 WMMA");
    assert!(!rendered.code.contains("16x16x16.bf8"), "{dtype:?} must not alias E5M2 to native BF8 WMMA");
}

#[test_case(AmdArch::Gfx1151, DType::Int8, DType::Int32, (16, 16, 16), "llvm.amdgcn.wmma.i32.16x16x16.iu8", None; "gfx1151 int8 wmma")]
#[test_case(AmdArch::Gfx950, DType::FP8E4M3, DType::Float32, (16, 16, 128), "llvm.amdgcn.mfma.scale.f32.16x16x128.f8f6f4", Some("i32 0, i32 0"); "gfx950 e4m3 scaled mfma")]
#[test_case(AmdArch::Gfx950, DType::FP8E5M2, DType::Float32, (16, 16, 128), "llvm.amdgcn.mfma.scale.f32.16x16x128.f8f6f4", Some("i32 1, i32 1"); "gfx950 e5m2 scaled mfma")]
fn native_amd_tensor_core_compile_only(
    arch: AmdArch,
    in_dtype: DType,
    out_dtype: DType,
    dims: (usize, usize, usize),
    intrinsic: &str,
    format_selectors: Option<&str>,
) {
    let ast = matmul_kernel_ast(&[16, dims.2], &[dims.2, 16], in_dtype.clone(), out_dtype.clone());
    let optimizer = amd_optimizer(arch, None);
    let tc_index = optimizer
        .tensor_cores
        .iter()
        .position(|tc| tc.dtype_in == in_dtype && tc.dtype_out == out_dtype && tc.dims == dims)
        .expect("native tensor core");
    let optimized = optimize_kernel_with_config(ast, &optimizer, &pinned_tc_config(tc_index, TcOptLevel::Strict))
        .expect("native TC optimization");

    let nodes = optimized.toposort();
    let Op::Wmma(ops::Wmma { metadata, .. }) = find_wmma(&nodes).op() else { unreachable!() };
    assert_eq!((metadata.dims, metadata.dtype_in.clone(), metadata.dtype_out.clone()), (dims, in_dtype, out_dtype));

    let (_, rendered) = render_amd(optimized, arch, "native_tc");
    assert!(rendered.code.contains(intrinsic), "must select {intrinsic}");
    if let Some(format_selectors) = format_selectors {
        assert!(rendered.code.contains(format_selectors), "wrong scaled format selectors");
    }
}

#[test]
fn test_matmul_fused_producer_gfx1151_uses_wmma_compile_only() {
    let ast = fused_matmul_kernel_ast(&[16, 16], &[16, 16], DType::Float16, DType::Float32, |a| a.relu().unwrap());
    let optimizer = amd_optimizer(AmdArch::Gfx1151, None);
    let heuristics = HeuristicsConfig::builder().matvec_enabled(false).build();
    let config = OptimizerConfig::builder().strategy(OptStrategy::Heuristic).heuristics(heuristics).build();
    let optimized = optimize_kernel_with_config(ast, &optimizer, &config).expect("heuristic optimization");
    let nodes = optimized.toposort();
    let Op::Wmma(ops::Wmma { metadata, .. }) = find_wmma(&nodes).op() else { unreachable!() };
    assert_eq!((metadata.dtype_in.clone(), metadata.dtype_out.clone()), (DType::Float16, DType::Float32));
}

fn eval_lane(u: &Arc<UOp>, lane: i64) -> i64 {
    match u.op() {
        Op::Const(value) => value.0.try_int().expect("integer constant"),
        Op::Special(ops::Special { name, .. }) if name == "lidx0" => lane,
        Op::Cast(ops::Cast { src, .. }) => eval_lane(src, lane),
        Op::Binary(op, a, b) => {
            let (a, b) = (eval_lane(a, lane), eval_lane(b, lane));
            match op {
                BinaryOp::Add => a + b,
                BinaryOp::Mul => a * b,
                BinaryOp::And => a & b,
                BinaryOp::Shl => a << b,
                BinaryOp::Shr => a >> b,
                _ => panic!("unexpected lane-index operation {op:?}"),
            }
        }
        Op::Ternary(svod_ir::TernaryOp::MulAcc, a, b, c) => {
            eval_lane(a, lane) * eval_lane(b, lane) + eval_lane(c, lane)
        }
        _ => panic!("unexpected lane-index node {}", u.op().as_ref()),
    }
}

fn eval_gate(u: &Arc<UOp>, lane: i64) -> bool {
    match u.op() {
        Op::Binary(BinaryOp::Lt, lhs, rhs) => eval_lane(lhs, lane) < eval_lane(rhs, lane),
        _ => panic!("unexpected validity gate {}", u.op().as_ref()),
    }
}

fn memory_param_slot(index: &Arc<UOp>) -> Option<usize> {
    let buffer = match index.op() {
        Op::Index(ops::Index { buffer, .. }) => buffer,
        Op::Shrink(ops::Shrink { src, .. }) => src,
        _ => return None,
    };
    match buffer.op() {
        Op::Param(ops::Param { arg, .. }) => Some(arg.slot),
        _ => None,
    }
}

fn is_zero_stack(u: &Arc<UOp>, lanes: usize) -> bool {
    let is_zero = |u: &Arc<UOp>| matches!(u.op(), Op::Const(value) if value.0 == ConstValue::Float(0.0));
    matches!(u.op(), Op::Stack(ops::Stack { sources }) if sources.len() == lanes && sources.iter().all(is_zero))
}

fn is_lidx_lt(gate: &Arc<UOp>, bound: i64) -> bool {
    matches!(gate.op(), Op::Binary(BinaryOp::Lt, lhs, rhs)
        if rhs.vmin().try_int() == Some(bound)
            && rhs.vmax().try_int() == Some(bound)
            && lhs.toposort().iter().any(|u| matches!(u.op(), Op::Special(ops::Special { end, name })
                if name == "lidx0" && end.vmax().try_int() == Some(32))))
}

struct AFragment {
    load: Arc<UOp>,
    index: Arc<UOp>,
    offsets: Arc<UOp>,
    gate: Arc<UOp>,
    alt: Arc<UOp>,
}

const A_LANES: usize = 8;
const A_LOADS: usize = 16 / A_LANES;

type CStore = (Arc<UOp>, Option<Arc<UOp>>, Arc<UOp>);

struct Fragments {
    a: Vec<AFragment>,
    b: Vec<Arc<UOp>>,
    c: Vec<CStore>,
}

impl Fragments {
    fn collect<'a>(
        ops: impl IntoIterator<Item = &'a Arc<UOp>>,
        wmma: &Arc<UOp>,
        store_gate: impl Fn(&Arc<UOp>, &Option<Arc<UOp>>) -> Option<Arc<UOp>>,
    ) -> Self {
        let mut fragments = Fragments { a: Vec::new(), b: Vec::new(), c: Vec::new() };
        for u in ops {
            if let Op::Load(ops::Load { index, alt, gate }) = u.op() {
                match memory_param_slot(index) {
                    Some(1) => {
                        let Op::Shrink(ops::Shrink { offsets, sizes, .. }) = index.op() else {
                            panic!("every A load must use a shaped SHRINK address: {}", u.tree())
                        };
                        let shape = u
                            .shape()
                            .unwrap()
                            .unwrap()
                            .iter()
                            .filter_map(|extent| extent.as_const())
                            .collect::<Vec<_>>();
                        assert_eq!(shape, [A_LANES]);
                        assert_eq!(eval_lane(sizes, 0), A_LANES as i64);
                        let alt = alt.as_ref().expect("padded A loads require a shaped zero alternative");
                        let gate = gate.as_ref().expect("padded A loads require a validity gate");
                        assert!(is_zero_stack(alt, A_LANES));
                        assert!(is_lidx_lt(gate, 5));
                        fragments.a.push(AFragment {
                            load: u.clone(),
                            index: index.clone(),
                            offsets: offsets.clone(),
                            gate: gate.clone(),
                            alt: alt.clone(),
                        });
                    }
                    Some(2) => {
                        let Op::Index(ops::Index { indices, .. }) = index.op() else {
                            panic!("every B load must use a scalar INDEX address: {}", u.tree())
                        };
                        assert_eq!(indices.len(), 1);
                        assert!(alt.is_none() && gate.is_none());
                        assert!(u.shape().unwrap().unwrap().is_empty());
                        fragments.b.push(indices[0].clone());
                    }
                    slot => panic!("unexpected or malformed load (slot {slot:?}): {}", u.tree()),
                }
            }
            if let Op::Store(ops::Store { index, value, gate }) = u.op() {
                assert_eq!(memory_param_slot(index), Some(0));
                let Op::Index(ops::Index { indices, .. }) = index.op() else {
                    panic!("C stores must use scalar INDEX addresses")
                };
                assert_eq!(indices.len(), 1);
                let Op::Index(ops::Index { buffer, indices: value_indices }) = value.op() else {
                    panic!("C store value must index the WMMA result: {}", value.tree())
                };
                assert!(Arc::ptr_eq(buffer, wmma));
                assert_eq!(value_indices.len(), 1);
                fragments.c.push((indices[0].clone(), store_gate(u, gate), value_indices[0].clone()));
            }
        }
        fragments
    }

    fn assert_padded_5x16(&self, stage: &str) {
        assert_eq!(self.a.len(), A_LOADS, "{stage}");
        let (mut loaded_a, mut padded_a) = (BTreeSet::new(), BTreeSet::new());
        for AFragment { offsets, gate, .. } in &self.a {
            for lane in 0..32 {
                for shaped_lane in 0..A_LANES as i64 {
                    let index = eval_lane(offsets, lane) + shaped_lane;
                    assert!((0..256).contains(&index), "{stage}");
                    if eval_gate(gate, lane) {
                        loaded_a.insert(index);
                    } else {
                        padded_a.insert(index);
                    }
                }
            }
        }
        assert_eq!(loaded_a, (0..80).collect(), "{stage}");
        assert_eq!(padded_a, (80..256).collect(), "{stage}");

        assert_eq!(self.b.len(), 16, "{stage}");
        let mut loaded_b = BTreeMap::new();
        for index in &self.b {
            for lane in 0..32 {
                *loaded_b.entry(eval_lane(index, lane)).or_insert(0usize) += 1;
            }
        }
        assert_eq!(loaded_b.keys().copied().collect::<BTreeSet<_>>(), (0..256).collect());
        assert!(loaded_b.values().all(|count| *count == 2), "{stage}");

        assert_eq!(self.c.len(), 3, "{stage}");
        assert_eq!(self.c.iter().filter(|(_, gate, _)| gate.is_some()).count(), 1);
        let (mut stored_c, mut padded_c, mut result_lanes) = (BTreeSet::new(), BTreeSet::new(), BTreeSet::new());
        for (index, gate, value_index) in &self.c {
            result_lanes.insert(eval_lane(value_index, 0));
            if let Some(gate) = gate {
                assert!(is_lidx_lt(gate, 16), "{stage}");
            }
            for lane in 0..32 {
                let index = eval_lane(index, lane);
                if gate.as_ref().is_none_or(|gate| eval_gate(gate, lane)) {
                    assert!((0..80).contains(&index), "{stage}");
                    assert!(stored_c.insert(index), "{stage}");
                } else {
                    assert!((80..96).contains(&index), "{stage}");
                    padded_c.insert(index);
                }
            }
        }
        assert_eq!(stored_c, (0..80).collect(), "{stage}");
        assert_eq!(padded_c, (80..96).collect(), "{stage}");
        assert_eq!(result_lanes, [0, 1, 2].into_iter().collect(), "{stage}");
    }
}

#[test]
fn test_matmul_m5_gfx1151_padded_wmma_compile_only() {
    let ast = matmul_kernel_ast(&[5, 16], &[16, 16], DType::Float16, DType::Float32);
    let optimized = optimize_kernel_with_config(
        ast,
        &amd_optimizer(AmdArch::Gfx1151, None),
        &pinned_tc_config(0, TcOptLevel::Unbounded),
    )
    .expect("gfx1151 padded tensor-core optimization");

    let nodes = optimized.toposort();
    assert!(nodes.iter().all(|u| !matches!(u.op(), Op::Reduce(..))));
    let params = nodes
        .iter()
        .filter_map(|u| match u.op() {
            Op::Param(ops::Param { shape, arg }) => Some((arg.slot, u.dtype(), shape.vmax().try_int())),
            _ => None,
        })
        .collect::<Vec<_>>();
    assert_eq!(
        params,
        vec![(0, DType::Float32, Some(80)), (1, DType::Float16, Some(80)), (2, DType::Float16, Some(256))]
    );

    let wmma_node = find_wmma(&nodes);
    let Op::Wmma(ops::Wmma { metadata: wmma, c: accumulator, .. }) = wmma_node.op() else { unreachable!() };
    assert_eq!(wmma.dims, (16, 16, 16));
    assert_eq!((wmma.dtype_in.clone(), wmma.dtype_out.clone()), (DType::Float16, DType::Float32));
    assert_eq!((wmma.device, wmma.threads), (RendererDevice::AmdRdna3, 32));
    assert!(wmma.upcast_axes.is_none());
    assert_eq!(accumulator.shape().unwrap().unwrap().last().and_then(|extent| extent.as_const()), Some(8));
    Fragments::collect(&nodes, wmma_node, |_, gate| gate.clone()).assert_padded_5x16("optimized");

    let (linear, rendered) = render_amd(optimized, AmdArch::Gfx1151, "matmul_m5_gfx1151");
    let Op::Linear(ops::Linear { ops }) = linear.op() else { unreachable!() };

    let positions = |wanted: fn(&Op) -> bool| {
        ops.iter().enumerate().filter(|(_, u)| wanted(u.op())).map(|(position, _)| position).collect::<Vec<_>>()
    };
    let ifs = positions(|op| matches!(op, Op::If(..)));
    let endifs = positions(|op| matches!(op, Op::EndIf(..)));
    assert_eq!((ifs.len(), endifs.len()), (1, 1));
    let (if_position, if_node) = (ifs[0], &ops[ifs[0]]);
    let Op::If(ops::If { condition: if_condition, body: if_body }) = if_node.op() else { unreachable!() };
    let Op::EndIf(ops::EndIf { if_op: endif_owner }) = ops[endifs[0]].op() else { unreachable!() };
    assert!(is_lidx_lt(if_condition, 16));
    assert!(Arc::ptr_eq(endif_owner, if_node));
    assert_eq!(if_body.len(), 1);
    assert_eq!(endifs[0], if_position + 2);
    let guarded_store = &ops[if_position + 1];
    let Op::Store(ops::Store { index: guarded_address, value: guarded_value, .. }) = guarded_store.op() else {
        panic!("the partial C store must immediately follow its IF")
    };
    assert!(Arc::ptr_eq(&if_body[0], guarded_address));

    let linear_fragments = Fragments::collect(ops, find_wmma(ops), |store, gate| {
        assert!(gate.is_none());
        Arc::ptr_eq(store, guarded_store).then(|| if_condition.clone())
    });
    linear_fragments.assert_padded_5x16("linearized");

    assert!(rendered.code.contains("llvm.amdgcn.wmma.f32.16x16x16.f16"));
    assert!(!rendered.code.contains("mfma"));
    let rendered_op =
        |id| rendered.operations.iter().find(|operation| operation.uop_id == id).expect("rendered UOp metadata");
    let result_of = |id| rendered_op(id).result.clone().expect("rendered result name");
    for AFragment { load, index, gate, alt, .. } in &linear_fragments.a {
        let (load_render, index_render) = (rendered_op(load.id), rendered_op(index.id));
        let (address_name, gate_name, alt_name) = (result_of(index.id), result_of(gate.id), result_of(alt.id));
        assert_eq!(index_render.lines.len(), 1);
        assert!(index_render.lines[0].contains("getelementptr") && index_render.lines[0].contains("half"));
        assert!(load_render.lines.iter().any(|line| line.contains("br i1") && line.contains(&gate_name)));
        let (load_ty, phi_ty) = (format!("load <{A_LANES} x half>"), format!("phi <{A_LANES} x half>"));
        assert!(load_render.lines.iter().any(|line| line.contains(&load_ty) && line.contains(&address_name)));
        assert!(load_render.lines.iter().any(|line| line.contains(&phi_ty) && line.contains(&alt_name)));
        assert_eq!(load_render.source_ids, vec![index.id, alt.id, gate.id]);
    }

    let (address_name, value_name) = (result_of(guarded_address.id), result_of(guarded_value.id));
    let if_render = rendered_op(if_node.id);
    assert_eq!(if_render.source_ids, vec![if_condition.id, guarded_address.id]);
    assert!(if_render.lines.iter().any(|line| line.contains("br i1") && line.contains(&result_of(if_condition.id))));
    assert!(rendered_op(guarded_address.id).lines.iter().any(|line| line.contains("getelementptr")));
    assert!(
        rendered_op(guarded_store.id)
            .lines
            .iter()
            .any(|line| line.contains("store float") && line.contains(&address_name) && line.contains(&value_name))
    );
    assert_eq!(rendered_op(guarded_store.id).source_ids, vec![guarded_address.id, guarded_value.id]);
    let endif_render = rendered_op(ops[endifs[0]].id);
    assert_eq!(endif_render.source_ids, vec![if_node.id]);
    assert!(endif_render.lines.iter().any(|line| line.contains("br label") && line.contains("if_end_")));
}
