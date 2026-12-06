//! Native Ascend C source and CANN launch metadata tests.

use std::sync::Arc;

use smallvec::{SmallVec, smallvec};
use svod_device::device::{AbiParamDescriptor, AbiParamKind, Renderer as DeviceRenderer};
use svod_dtype::{AddrSpace, DType, DeviceSpec};
use svod_ir::{AxisId, AxisType, BinaryOp, ConstValue, Op, ReduceOp, UOp, UnaryOp, ops};

use crate::ascend::{
    ASCEND_MAX_NUM_BLOCKS, AscendKernelArgKind, AscendRenderer, ascend_kernel_args, ascend_num_blocks,
    ascend_supported_ops, render,
};

fn commit_dtypes(root: &Arc<UOp>) -> Arc<UOp> {
    svod_schedule::graph_rewrite(
        &svod_schedule::symbolic::pm_lower_index_dtype(),
        root.clone(),
        &mut svod_schedule::symbolic::WeakMemo::default(),
    )
}

fn linear_of(root: &Arc<UOp>) -> Arc<UOp> {
    let root = commit_dtypes(root);
    let nodes = svod_schedule::linearize::line_rewrite_cleanups(svod_schedule::linearize_with_cfg(root));
    UOp::linear(nodes.into())
}

fn render_linearized(root: &Arc<UOp>, name: &str) -> crate::Result<crate::RenderedKernel> {
    render(&linear_of(root), Some(name))
}

fn element(buffer: Arc<UOp>, index: Arc<UOp>) -> Arc<UOp> {
    UOp::index().buffer(buffer).indices(vec![index]).call().unwrap()
}

fn at(buffer: Arc<UOp>, lane: i64) -> Arc<UOp> {
    element(buffer, UOp::index_const(lane))
}

fn block(end: i64) -> Arc<UOp> {
    UOp::special_dtype(UOp::const_(DType::Int32, ConstValue::Int(end)), "gidx0".into(), DType::Int32)
}

fn slotted_var(name: &str, slot: usize) -> Arc<UOp> {
    let var = UOp::variable(name.into(), 0, 1024, DType::Int32);
    let Op::Param(ops::Param { shape, arg }) = var.op() else { unreachable!() };
    let mut arg = arg.clone();
    arg.slot = slot;
    UOp::new(Op::Param(ops::Param { shape: shape.clone(), arg }), DType::Int32)
}

fn add_sink() -> Arc<UOp> {
    let index = block(8);
    let at_block = |slot| element(UOp::param(slot, 8, DType::Float32, None), index.clone());
    let a = UOp::load().index(at_block(1)).call();
    let b = UOp::load().index(at_block(2)).call();
    UOp::sink(vec![at_block(0).store(a.try_add(&b).unwrap())])
}

#[test]
fn golden_minimal_f32_addition() {
    let rendered = render_linearized(&add_sink(), "add_f32").expect("render Ascend f32 addition");
    let code = &rendered.code;
    let expected = [
        "#include \"kernel_operator.h\"",
        "extern \"C\" __global__ __vector__ void add_f32(GM_ADDR data0, GM_ADDR data1, GM_ADDR data2) {",
        "  const uint32_t block_idx = AscendC::GetBlockIdx();",
        "  const uint32_t block_num = AscendC::GetBlockNum();",
        "  __gm__ float* data0_ptr = (__gm__ float*)data0;",
        "  __gm__ float* data1_ptr = (__gm__ float*)data1;",
        "  __gm__ float* data2_ptr = (__gm__ float*)data2;",
        "  int32_t gidx0 = (int32_t)block_idx;",
        "  float val0 = *(data1_ptr + gidx0);",
        "  float val1 = *(data2_ptr + gidx0);",
        "  *(data0_ptr + gidx0) = (val0 + val1);",
        "}",
    ];
    let mut rest = code.as_str();
    for line in expected {
        let Some(position) = rest.find(line) else { panic!("missing/out of order {line:?}:\n{code}") };
        rest = &rest[position + line.len()..];
    }
    for forbidden in ["threadgroup", "thread_position", "uint3 ", "cuda", "blockDim", "threadIdx"] {
        assert!(!code.contains(forbidden), "unexpected {forbidden}:\n{code}");
    }
    assert_eq!(rendered.buffer_args.iter().map(|arg| arg.index).collect::<Vec<_>>(), vec![0, 1, 2]);
    assert_eq!(rendered.buffer_args.iter().map(|arg| arg.is_output).collect::<Vec<_>>(), vec![true, false, false]);
}

#[test]
fn block_bounds_gate_both_load_and_store() {
    let index = block(8);
    let n = slotted_var("n", 2);
    let valid = index.try_cmplt(&n).unwrap();
    let input = element(UOp::param(1, 8, DType::Float32, None), index.clone());
    let output = element(UOp::param(0, 8, DType::Float32, None), index);
    let zero = UOp::const_(DType::Float32, ConstValue::Float(0.0));
    let load = UOp::load().index(input).alt(zero).gate(valid.clone()).call();
    let sink = UOp::sink(vec![output.store_gated(load, valid)]);

    let code = render_linearized(&sink, "bounded_copy").expect("render bounded copy").code;
    assert!(code.contains("< data2"), "{code}");
    assert!(code.contains("if ("), "{code}");
    assert!(code.contains(" ? *(data1_ptr + gidx0) : 0.0f)"), "{code}");
    assert!(code.contains("*(data0_ptr + gidx0) ="), "{code}");
    assert!(code.contains("const int32_t data2"), "{code}");
}

#[test]
fn arithmetic_select_and_explicit_control_flow_render_in_order() {
    let input = |slot| UOp::load().index(at(UOp::param(slot, 4, DType::Float32, None), 0)).call();
    let a = input(1);
    let b = input(2);
    let product = a.try_mul(&b).unwrap();
    let sum = product.try_add(&a).unwrap();
    let positive = sum.try_cmpgt(&UOp::const_(DType::Float32, ConstValue::Float(0.0))).unwrap();
    let selected = UOp::try_where(positive.clone(), sum, UOp::const_(DType::Float32, ConstValue::Float(0.0))).unwrap();
    let store = at(UOp::param(0, 4, DType::Float32, None), 0).store_gated(selected, positive);
    let sink = UOp::sink(vec![store]);

    let code = render_linearized(&sink, "arithmetic_cfg").expect("render arithmetic/control flow").code;
    for needle in ["(val0 * val1)", "+ val0", " > 0.0f", " ? ", "if (", "*(data0_ptr + 0) ="] {
        assert!(code.contains(needle), "missing {needle}:\n{code}");
    }
    let open = code.find("if (").unwrap();
    let store = code.find("*(data0_ptr").unwrap();
    let close = code[store..].find('}').unwrap() + store;
    assert!(open < store && store < close, "STORE must be inside IF:\n{code}");
}

#[test]
fn nested_f32_max_chain_materializes_intermediates_with_linear_source_growth() {
    let input = UOp::param(1, 8, DType::Float32, None);
    let mut maximum = UOp::load().index(at(input.clone(), 0)).call();
    for lane in 1..8 {
        let value = UOp::load().index(at(input.clone(), lane)).call();
        maximum = maximum.try_max(&value).unwrap();
    }
    let output = at(UOp::param(0, 1, DType::Float32, None), 0);
    let code =
        render_linearized(&UOp::sink(vec![output.store(maximum)]), "eight_maxima").expect("render nested maxima").code;

    assert!(code.len() < 16_384, "nested maxima expanded to {} bytes", code.len());
    assert_eq!(code.lines().filter(|line| line.contains("float alu")).count(), 7, "{code}");
    assert!(
        code.contains("float alu8 = (val1 != val1 ? val0 : (val0 != val0 ? val1 : (val0 > val1 ? val0 : val1)));"),
        "{code}"
    );
    assert!(
        code.contains("float alu9 = (val2 != val2 ? alu8 : (alu8 != alu8 ? val2 : (alu8 > val2 ? alu8 : val2)));"),
        "{code}"
    );
    assert!(code.contains("float alu14 = (val7 != val7 ? alu13 :"), "{code}");
    assert!(code.contains("*(data0_ptr + 0) = alu14;"), "{code}");
}

#[test]
fn integer_casts_and_index_widths_are_explicit() {
    let input = UOp::load().index(at(UOp::param(1, 4, DType::Int16, None), 0)).call();
    let wide = input.cast(DType::Int32);
    let output = at(UOp::param(0, 4, DType::Int32, None), 0);
    let code = render_linearized(&UOp::sink(vec![output.store(wide)]), "integer_cast").expect("render integers").code;
    assert!(code.contains("__gm__ int16_t* data1_ptr"), "{code}");
    assert!(code.contains("int16_t val0"), "{code}");
    assert!(code.contains("(int32_t)val0"), "{code}");
    assert!(code.contains("data0_ptr + 0"), "{code}");
}

fn boolean_cast_sink(target: DType) -> Arc<UOp> {
    let input = |slot| UOp::load().index(at(UOp::param(slot, 4, DType::Int32, None), 0)).call();
    let equal = input(1).try_cmpeq(&input(2)).unwrap();
    let output = at(UOp::param(0, 4, target.clone(), None), 0);
    UOp::sink(vec![output.store(equal.cast(target))])
}

#[test]
fn boolean_to_f32_cast_renders_a_float_conditional() {
    let code =
        render_linearized(&boolean_cast_sink(DType::Float32), "bool_to_f32").expect("render boolean-to-f32 cast").code;
    assert!(code.contains("((val0 == val1) ? 1.0f : 0.0f)"), "{code}");
    assert!(!code.contains("(float)(val0 == val1)"), "{code}");
}

#[test_case::test_case(DType::Int8, "int8_t"; "i8")]
#[test_case::test_case(DType::UInt8, "uint8_t"; "u8")]
#[test_case::test_case(DType::Int16, "int16_t"; "i16")]
#[test_case::test_case(DType::UInt16, "uint16_t"; "u16")]
#[test_case::test_case(DType::Int32, "int32_t"; "i32")]
#[test_case::test_case(DType::UInt32, "uint32_t"; "u32")]
#[test_case::test_case(DType::Int64, "int64_t"; "i64")]
#[test_case::test_case(DType::UInt64, "uint64_t"; "u64")]
fn boolean_to_integer_casts_render_typed_conditionals(target: DType, c_type: &str) {
    let code =
        render_linearized(&boolean_cast_sink(target), "bool_to_int").expect("render boolean-to-integer cast").code;
    let expected = format!("((val0 == val1) ? ({c_type})1 : ({c_type})0)");
    assert!(code.contains(&expected), "missing {expected}:\n{code}");
    assert!(!code.contains(&format!("({c_type})(val0 == val1)")), "{code}");
}

#[test]
fn numeric_to_boolean_cast_keeps_the_direct_conversion() {
    let input = UOp::load().index(at(UOp::param(1, 4, DType::Int32, None), 0)).call();
    let output = at(UOp::param(0, 4, DType::Bool, None), 0);
    let code = render_linearized(&UOp::sink(vec![output.store(input.cast(DType::Bool))]), "int_to_bool")
        .expect("render numeric-to-boolean cast")
        .code;
    assert!(code.contains("(bool)val0"), "{code}");
    assert!(!code.contains("val0 ?"), "{code}");
}

fn numeric_cast_sink(source: DType, target: DType) -> Arc<UOp> {
    let input = UOp::load().index(at(UOp::param(1, 4, source, None), 0)).call();
    let output = at(UOp::param(0, 4, target.clone(), None), 0);
    UOp::sink(vec![output.store(input.cast(target))])
}

#[test_case::test_case(DType::UInt8, "uint8_t"; "u8")]
#[test_case::test_case(DType::UInt16, "uint16_t"; "u16")]
#[test_case::test_case(DType::UInt32, "uint32_t"; "u32")]
fn float_to_unsigned_casts_route_through_signed_i64(target: DType, c_type: &str) {
    let code = render_linearized(&numeric_cast_sink(DType::Float32, target), "float_to_unsigned")
        .expect("render float-to-unsigned cast")
        .code;
    assert!(code.contains(&format!("({c_type})(int64_t)val0")), "{code}");
    assert!(!code.contains(&format!("({c_type})val0")), "{code}");
}

#[test]
fn large_float_to_u64_cast_uses_signed_safe_high_and_low_limbs() {
    let code = render_linearized(&numeric_cast_sink(DType::Float32, DType::UInt64), "float_to_u64")
        .expect("render large float-to-u64 cast")
        .code;
    for needle in [">= 2147483648.0f", "9.3132257e-10f", "<< 30", "1073741824.0f"] {
        assert!(code.contains(needle), "missing {needle}:\n{code}");
    }
    assert!(code.contains("(uint64_t)(int64_t)"), "{code}");
}

#[test_case::test_case(DType::UInt8; "u8")]
#[test_case::test_case(DType::UInt16; "u16")]
#[test_case::test_case(DType::UInt32; "u32")]
fn narrow_unsigned_to_float_casts_use_signed_widening(source: DType) {
    let code = render_linearized(&numeric_cast_sink(source, DType::Float32), "unsigned_to_float")
        .expect("render unsigned-to-float cast")
        .code;
    assert!(code.contains("(float)(int64_t)val0"), "{code}");
    assert!(!code.contains("(float)val0"), "{code}");
}

#[test]
fn float_bitcast_expression_to_u64_avoids_the_reported_forbidden_cast() {
    let input = UOp::load().index(at(UOp::param(1, 4, DType::Float32, None), 0)).call();
    let value = input.bitcast(DType::Int32).bitcast(DType::Float32).cast(DType::UInt64);
    let output = at(UOp::param(0, 4, DType::UInt64, None), 0);
    let code = render_linearized(&UOp::sink(vec![output.store(value)]), "bitcast_float_to_u64")
        .expect("render bitcast expression conversion")
        .code;
    assert!(code.contains("(uint64_t)(int64_t)"), "{code}");
    assert!(!code.contains("(uint64_t)__builtin_bit_cast"), "{code}");
}

#[test]
fn scaled_float_to_u64_avoids_the_reported_forbidden_cast() {
    let input = UOp::load().index(at(UOp::param(1, 4, DType::Float32, None), 0)).call();
    let scale = UOp::const_(DType::Float32, ConstValue::Float(4_294_967_296.0));
    let value = input.try_mul(&scale).unwrap().cast(DType::UInt64);
    let output = at(UOp::param(0, 4, DType::UInt64, None), 0);
    let code = render_linearized(&UOp::sink(vec![output.store(value)]), "scaled_float_to_u64")
        .expect("render scaled float conversion")
        .code;
    assert!(code.contains("(uint64_t)(int64_t)"), "{code}");
    assert!(code.contains("4294967296.0f"), "{code}");
    assert!(!code.contains("(uint64_t)(val0 *"), "{code}");
}

#[test]
fn masked_u64_to_float_uses_signed_low_bits_and_a_high_bit_offset() {
    let input = UOp::load().index(at(UOp::param(1, 4, DType::UInt64, None), 0)).call();
    let mask = UOp::const_(DType::UInt64, ConstValue::UInt(0x3fff_ffff_ffff_ffff));
    let value = input.and_(&mask).cast(DType::Float32);
    let output = at(UOp::param(0, 4, DType::Float32, None), 0);
    let code = render_linearized(&UOp::sink(vec![output.store(value)]), "masked_u64_to_float")
        .expect("render masked u64 conversion")
        .code;
    for needle in [">> 63", "9223372036854775807ULL", "9223372036854775808.0f", "(float)(int64_t)"] {
        assert!(code.contains(needle), "missing {needle}:\n{code}");
    }
    assert!(!code.contains("(float)(val0 &"), "{code}");
}

#[test]
fn bitcasts_do_not_use_numeric_cast_lowering() {
    let input = UOp::load().index(at(UOp::param(1, 4, DType::Float32, None), 0)).call();
    let output = at(UOp::param(0, 4, DType::UInt32, None), 0);
    let code = render_linearized(&UOp::sink(vec![output.store(input.bitcast(DType::UInt32))]), "keep_bitcast")
        .expect("render bitcast")
        .code;
    assert!(code.contains("__builtin_bit_cast(uint32_t"), "{code}");
    assert!(!code.contains("(uint32_t)(int64_t)val0"), "{code}");
}

fn reduce_sink(op: ReduceOp) -> Arc<UOp> {
    let end = UOp::const_(DType::Int32, ConstValue::Int(4));
    let range = UOp::new(
        Op::Range(ops::Range {
            end,
            axis_id: AxisId::Renumbered(0),
            axis_type: AxisType::Reduce,
            deps: SmallVec::new(),
        }),
        DType::Int32,
    );
    let input = element(UOp::param(1, 4, DType::Float32, None), range.clone());
    let value = UOp::load().index(input).call();
    let reduce = value.reduce(smallvec![range.clone()], op);
    let output = at(UOp::param(0, 1, DType::Float32, None), 0).store(reduce.clone());
    UOp::sink(vec![reduce.end(smallvec![range]), output])
}

#[test_case::test_case(ReduceOp::Add, "0.0f", "+="; "sum")]
#[test_case::test_case(ReduceOp::Mul, "1.0f", "*="; "product")]
#[test_case::test_case(ReduceOp::Max, "-__builtin_inff()", ">"; "maximum")]
#[test_case::test_case(ReduceOp::Min, "__builtin_inff()", "<"; "minimum")]
fn reductions_render_accumulator_loop_and_final_store(op: ReduceOp, identity: &str, update: &str) {
    let code = render_linearized(&reduce_sink(op), "reduce").expect("render reduction").code;
    assert!(code.contains(&format!("= {identity};")), "{code}");
    assert!(code.contains("for (int32_t ridx0 = 0; ridx0 < 4; ridx0++) {"), "{code}");
    assert!(code.contains("*(data1_ptr + ridx0)"), "{code}");
    assert!(code.contains(update), "{code}");
    let close = code.rfind("\n  }\n").expect("loop close");
    let store = code.find("*(data0_ptr + 0)").expect("final store");
    assert!(close < store, "final reduction store must follow the loop:\n{code}");
}

#[test]
fn argument_descriptors_follow_mixed_param_slots_and_append_widths() {
    let sink = UOp::sink(vec![
        slotted_var("high", 3),
        UOp::param(2, 1, DType::Float32, None),
        slotted_var("low", 1),
        UOp::param(0, 1, DType::Float32, None),
    ]);
    let rendered = render_linearized(&sink, "mixed_abi").expect("render mixed ABI");
    assert_eq!(rendered.var_names, vec!["low", "high"]);
    assert!(
        rendered.code.contains("mixed_abi(GM_ADDR data0, const int32_t data1, GM_ADDR data2, const int32_t data3)"),
        "{}",
        rendered.code
    );

    let args = ascend_kernel_args(&rendered.abi).expect("CANN argument metadata");
    assert_eq!(args.iter().map(|arg| arg.slot).collect::<Vec<_>>(), vec![0, 1, 2, 3]);
    assert_eq!(
        args.iter().map(|arg| arg.source_name.as_str()).collect::<Vec<_>>(),
        vec!["data0", "data1", "data2", "data3"]
    );
    assert_eq!(
        args.iter().map(|arg| arg.kind).collect::<Vec<_>>(),
        vec![
            AscendKernelArgKind::DevicePointer,
            AscendKernelArgKind::Scalar,
            AscendKernelArgKind::DevicePointer,
            AscendKernelArgKind::Scalar,
        ]
    );
    assert_eq!(
        args.iter().map(|arg| arg.append_size).collect::<Vec<_>>(),
        vec![std::mem::size_of::<usize>(), DType::Int32.bytes(), std::mem::size_of::<usize>(), DType::Int32.bytes(),]
    );
}

#[test]
fn scalar_argument_width_comes_from_its_actual_dtype() {
    let abi = vec![
        AbiParamDescriptor { slot: 0, kind: AbiParamKind::Scalar, dtype: DType::Int16, name: Some("a".into()) },
        AbiParamDescriptor { slot: 1, kind: AbiParamKind::Scalar, dtype: DType::Float32, name: Some("b".into()) },
        AbiParamDescriptor { slot: 2, kind: AbiParamKind::Scalar, dtype: DType::Index, name: Some("c".into()) },
    ];
    let args = ascend_kernel_args(&abi).expect("scalar widths");
    assert_eq!(args.iter().map(|arg| arg.append_size).collect::<Vec<_>>(), vec![2, 4, 8]);
}

#[test]
fn device_renderer_publishes_program_spec_geometry_and_buffer_metadata() {
    let renderer = AscendRenderer::for_device(2);
    let linear = linear_of(&add_sink());
    let spec = DeviceRenderer::render(&renderer, &linear, Some("add_f32")).expect("ProgramSpec");
    assert_eq!(spec.device, DeviceSpec::Ascend { device_id: 2 });
    assert_eq!(spec.name, "add_f32");
    assert_eq!(spec.globals, vec![0, 1, 2]);
    assert_eq!(spec.outs, vec![0]);
    assert_eq!(spec.ins, vec![1, 2]);
    assert_eq!(spec.buf_count, 3);
    assert_eq!(spec.global_size[0].vmax(), &ConstValue::Int(8));
    assert_eq!(spec.local_size, None);
    assert_eq!(renderer.gpu_arch(), Some(svod_dtype::GpuArch::Ascend(svod_dtype::AscendArch::Ascend910B)));
}

#[test]
fn staged_program_preserves_ascend_source_and_abi() {
    let renderer = AscendRenderer::new();
    let program = crate::program_pipeline::program_from_sink_with_renderer(commit_dtypes(&add_sink()), &renderer)
        .expect("PROGRAM");
    let (_program, spec) = crate::program_pipeline::do_render(&program, &renderer).expect("SOURCE");
    assert_eq!(spec.device, DeviceSpec::Ascend { device_id: 0 });
    assert_eq!(spec.abi.len(), 3);
    assert!(spec.src.contains("extern \"C\" __global__ __vector__"), "{}", spec.src);
    assert_eq!(spec.global_size[0].vmax(), &ConstValue::Int(8));
}

#[test]
fn launch_geometry_is_checked_for_cann() {
    assert_eq!(ascend_num_blocks([8, 1, 1], None).unwrap(), 8);
    assert_eq!(ascend_num_blocks([8, 1, 1], Some([1, 1, 1])).unwrap(), 8);
    assert_eq!(ascend_num_blocks([ASCEND_MAX_NUM_BLOCKS as usize, 1, 1], None).unwrap(), ASCEND_MAX_NUM_BLOCKS);
    for (global, local) in [
        ([0, 1, 1], None),
        ([ASCEND_MAX_NUM_BLOCKS as usize + 1, 1, 1], None),
        ([8, 2, 1], None),
        ([8, 1, 2], None),
        ([8, 1, 1], Some([2, 1, 1])),
    ] {
        assert!(ascend_num_blocks(global, local).is_err(), "accepted {global:?} {local:?}");
    }
}

#[test]
fn operation_table_excludes_operations_requiring_decomposition() {
    let ops = ascend_supported_ops();
    for op in [BinaryOp::FloorDiv, BinaryOp::FloorMod, BinaryOp::Pow, BinaryOp::Threefry] {
        assert!(!ops.supports_binary(op), "{op:?} must not be native");
    }
    for op in [UnaryOp::Sin, UnaryOp::Exp, UnaryOp::Exp2, UnaryOp::Log, UnaryOp::Log2, UnaryOp::Sqrt, UnaryOp::Erf] {
        assert!(!ops.supports_unary(op), "{op:?} must not be native");
    }
    assert!(ops.supports_binary(BinaryOp::Add));
    assert!(ops.supports_unary(UnaryOp::Reciprocal));
    assert!(crate::Renderer::decompositor(&AscendRenderer::new()).is_some());
}

#[test_case::test_case(|value: &Arc<UOp>| value.try_sin().unwrap(); "sine")]
#[test_case::test_case(|value: &Arc<UOp>| value.try_rsqrt().unwrap(); "reciprocal square root")]
fn scheduler_decomposition_produces_renderable_transcendental_source(build: fn(&Arc<UOp>) -> Arc<UOp>) {
    let input = UOp::load().index(at(UOp::param(1, 4, DType::Float32, None), 0)).call();
    let value = build(&input);
    let output = at(UOp::param(0, 4, DType::Float32, None), 0);
    let sink = UOp::sink(vec![output.store(value)]);
    let renderer = AscendRenderer::new();
    let optimizer = svod_schedule::OptimizerRenderer::ascend_910b().with_codegen_renderer(&renderer);
    let lowered = svod_schedule::apply_post_optimization_with_renderer(sink, &optimizer).expect("Ascend decomposition");
    let code = render_linearized(&lowered, "decomposed_sin").expect("render decomposed Sin").code;
    assert!(code.contains("extern \"C\" __global__ __vector__"), "{code}");
    assert!(code.contains("*(data0_ptr + 0) ="), "{code}");
}

#[test]
fn large_angle_sin_generated_source_is_bounded_and_matches_host_libm() {
    let input = UOp::load().index(at(UOp::param(1, 4, DType::Float32, None), 0)).call();
    let output = at(UOp::param(0, 4, DType::Float32, None), 0);
    let sink = UOp::sink(vec![output.store(input.try_sin().unwrap())]);
    let renderer = AscendRenderer::new();
    let optimizer = svod_schedule::OptimizerRenderer::ascend_910b().with_codegen_renderer(&renderer);
    let lowered =
        svod_schedule::apply_post_optimization_with_renderer(sink, &optimizer).expect("Ascend Sin decomposition");
    let code = render_linearized(&lowered, "decomposed_sin").expect("render large-angle Sin").code;
    assert!(code.len() < 32_768, "large-angle Sin expanded to {} bytes", code.len());
    assert!(code.contains("9.3132257e-10f"), "{code}");
    assert_host_sin_matches_libm(&code);
}

fn assert_host_sin_matches_libm(code: &str) {
    use std::io::Write;
    use std::process::{Command, Stdio};

    let source =
        code.replace("#include \"kernel_operator.h\"", "").replace("__global__ __vector__ ", "").replace("__gm__ ", "");
    let source = format!(
        "#include <cstdint>\n#define GM_ADDR void*\nnamespace AscendC {{ uint32_t GetBlockIdx() {{ return 0; }} uint32_t GetBlockNum() {{ return 1; }} }}\n{source}\nint main() {{\n  float inputs[2] = {{1000000.0f, -1000000.0f}};\n  float expected[2] = {{-0.34999350217129294f, 0.34999350217129294f}};\n  for (int i = 0; i < 2; ++i) {{\n    float actual = 0.0f;\n    decomposed_sin(&actual, &inputs[i]);\n    if (__builtin_fabsf(actual - expected[i]) > 2e-6f) return i + 1;\n  }}\n  return 0;\n}}\n"
    );
    let executable = std::env::temp_dir().join(format!("svod-ascend-large-sin-{}", std::process::id()));
    let Ok(mut child) = Command::new("clang++")
        .args(["-std=c++20", "-O0", "-x", "c++", "-", "-o"])
        .arg(&executable)
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
    else {
        return;
    };
    child.stdin.take().unwrap().write_all(source.as_bytes()).expect("write host Ascend harness");
    let output = child.wait_with_output().expect("wait for host Ascend compilation");
    assert!(output.status.success(), "host rejected Ascend source:\n{}", String::from_utf8_lossy(&output.stderr));
    let result = Command::new(&executable).output().expect("run host Ascend harness");
    let _ = std::fs::remove_file(&executable);
    assert!(result.status.success(), "large-angle Ascend source diverged from libm: {result:?}");
}

#[test_case::test_case(UnaryOp::Round, UOp::round; "round half to even")]
#[test_case::test_case(UnaryOp::Floor, UOp::floor; "floor")]
#[test_case::test_case(UnaryOp::Ceil, UOp::ceil; "ceil")]
fn scalar_rounding_is_decomposed_into_bounded_renderable_ir(op: UnaryOp, build: fn(Arc<UOp>) -> Arc<UOp>) {
    let input = UOp::load().index(at(UOp::param(1, 4, DType::Float32, None), 0)).call();
    let output = at(UOp::param(0, 4, DType::Float32, None), 0);
    let sink = UOp::sink(vec![output.store(build(input))]);
    let renderer = AscendRenderer::new();
    let optimizer = svod_schedule::OptimizerRenderer::ascend_910b().with_codegen_renderer(&renderer);
    let lowered =
        svod_schedule::apply_post_optimization_with_renderer(sink, &optimizer).expect("Ascend rounding decomposition");
    assert!(
        !lowered.toposort().iter().any(|node| matches!(node.op(), Op::Unary(actual, _) if *actual == op)),
        "{op:?} survived decomposition"
    );
    let code = render_linearized(&lowered, "decomposed_rounding").expect("render decomposed rounding").code;
    assert!(code.len() < 16_384, "{op:?} expanded to {} bytes", code.len());
    assert!(code.contains("(int32_t)"), "{code}");
    assert!(code.contains("8388608.0f"), "{code}");
    assert!(code.contains("*(data0_ptr + 0) ="), "{code}");
    for forbidden in ["__builtin_floor", "__builtin_ceil", "__builtin_rint", "rint("] {
        assert!(!code.contains(forbidden), "unexpected {forbidden}:\n{code}");
    }
}

fn fold_rounding(op: UnaryOp, value: f32) -> f32 {
    let input = UOp::const_(DType::Float32, ConstValue::Float(value as f64));
    let root = UOp::new(Op::Unary(op, input), DType::Float32);
    let lowered = svod_ir::decompositions::decompose_with(&root, &crate::ascend::ascend_decomposition_patterns());
    let patterns = svod_schedule::symbolic::symbolic_simple() + svod_schedule::symbolic::pm_fold_cast_const();
    let folded = svod_schedule::graph_rewrite(&patterns, lowered, &mut ());
    let Op::Const(value) = folded.op() else { panic!("rounding did not constant-fold: {}", folded.tree()) };
    let ConstValue::Float(value) = value.0 else { panic!("rounding produced non-float {value:?}") };
    value as f32
}

#[test]
fn rounding_decomposition_preserves_numerical_edge_cases() {
    for (value, expected) in
        [(-1.5, -2.0), (-0.0, -0.0), (0.0, 0.0), (1.5, 1.0), (8_388_608.0, 8_388_608.0), (f32::INFINITY, f32::INFINITY)]
    {
        assert_eq!(fold_rounding(UnaryOp::Floor, value).to_bits(), expected.to_bits(), "floor({value})");
    }
    for (value, expected) in [
        (-1.5, -1.0),
        (-0.1, -0.0),
        (-0.0, -0.0),
        (0.1, 1.0),
        (1.5, 2.0),
        (-8_388_608.0, -8_388_608.0),
        (f32::NEG_INFINITY, f32::NEG_INFINITY),
    ] {
        assert_eq!(fold_rounding(UnaryOp::Ceil, value).to_bits(), expected.to_bits(), "ceil({value})");
    }
    for (value, expected) in [
        (-2.5f32, -2.0f32),
        (-1.5, -2.0),
        (-0.5, -0.0),
        (-0.1, -0.0),
        (0.5, 0.0),
        (1.5, 2.0),
        (2.5, 2.0),
        (8_388_608.0, 8_388_608.0),
    ] {
        assert_eq!(fold_rounding(UnaryOp::Round, value).to_bits(), expected.to_bits(), "round({value})");
    }
    for op in [UnaryOp::Round, UnaryOp::Floor, UnaryOp::Ceil] {
        assert!(fold_rounding(op, f32::NAN).is_nan(), "{op:?}(NaN)");
    }
}

#[test_case::test_case(DType::Float16, ConstValue::Float(1.0), "Float16"; "f16")]
#[test_case::test_case(DType::BFloat16, ConstValue::Float(1.0), "BFloat16"; "bf16")]
#[test_case::test_case(DType::Float64, ConstValue::Float(1.0), "Float64"; "f64")]
#[test_case::test_case(DType::FP8E4M3, ConstValue::Float(1.0), "FP8E4M3"; "fp8")]
fn unsupported_storage_dtypes_are_rejected(dtype: DType, value: ConstValue, message: &str) {
    let linear = UOp::linear(vec![UOp::const_(dtype, value)].into());
    let error = render(&linear, Some("bad_dtype")).expect_err("unsupported dtype");
    assert!(error.to_string().contains(message), "{error}");
}

#[test]
fn vector_local_thread_and_unlowered_math_ir_are_rejected() {
    let vector = UOp::vconst(vec![ConstValue::Float(1.0); 4], DType::Float32);
    assert!(render(&UOp::linear(vec![vector].into()), Some("vector")).is_err());

    let local = UOp::buffer(0, 4, DType::Float32, AddrSpace::Local, None);
    let store = at(local, 0).store(UOp::const_(DType::Float32, ConstValue::Float(1.0)));
    assert!(render_linearized(&UOp::sink(vec![store]), "local").is_err());

    let local_axis = UOp::special_dtype(UOp::native_const(4i32), "lidx0".into(), DType::Int32);
    let store = at(UOp::param(0, 4, DType::Int32, None), 0).store(local_axis);
    let error = render_linearized(&UOp::sink(vec![store]), "local_axis").expect_err("local axis");
    assert!(error.to_string().contains("1D SPMD"), "{error}");

    let value = UOp::load().index(at(UOp::param(0, 4, DType::Float32, None), 0)).call();
    let sin = value.try_sin().unwrap();
    let error = render_linearized(&UOp::sink(vec![sin]), "unlowered_sin").expect_err("unlowered Sin");
    assert!(error.to_string().contains("Sin"), "{error}");
}

#[test]
fn non_linear_input_is_rejected() {
    let sink = UOp::sink(vec![UOp::const_(DType::Float32, ConstValue::Float(1.0))]);
    let error = render(&sink, Some("not_linear")).expect_err("SINK must fail");
    assert!(error.to_string().contains("expects LINEAR input"), "{error}");
}
