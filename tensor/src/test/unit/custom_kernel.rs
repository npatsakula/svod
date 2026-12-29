use std::sync::Arc;

use smallvec::smallvec;
use svod_dtype::{DType, DeviceSpec};
use svod_ir::{CallInfo, ConstValue, KernelInfo, Op, SInt, UOp, shape::Shape};

use crate::{CpuBackend, PrepareConfig, Tensor, test::helpers::*};
use svod_ir::ops;

#[test]
fn test_tensor_custom_kernel_builds_after_call_outputs() {
    let a = Tensor::empty(&[4], DType::Float32);
    let b = Tensor::empty(&[4], DType::Float32);

    let outputs = a
        .custom_kernel(&[&b], |placeholders| {
            assert_eq!(placeholders.len(), 2);
            UOp::sink(vec![placeholders[0].clone(), placeholders[1].clone()])
        })
        .expect("custom kernel should build");

    assert_eq!(outputs.len(), 2);
    for out in outputs {
        match out.uop().op() {
            Op::After(ops::After { passthrough, deps }) => {
                assert!(passthrough.has_buffer_identity());
                assert_eq!(deps.len(), 1);
                match deps[0].op() {
                    Op::Call(ops::Call { body, args, info }) => {
                        assert!(matches!(body.op(), Op::Sink(..)));
                        assert_eq!(args.len(), 2);
                        assert_eq!(**info, CallInfo::default());
                    }
                    op => panic!("expected CALL dep, got {op:?}"),
                }
            }
            op => panic!("expected AFTER output, got {op:?}"),
        }
    }
}

#[test]
fn test_tensor_custom_kernel_with_call_info() {
    let a = Tensor::empty(&[4], DType::Float32);
    let info = CallInfo { grad_tag: Some("grad_tag".to_string()), ..CallInfo::default() };

    let outputs = a
        .custom_kernel_with(&[], info.clone(), |placeholders| UOp::sink(vec![placeholders[0].clone()]))
        .expect("custom kernel should build");

    assert_eq!(outputs.len(), 1);
    match outputs[0].uop().op() {
        Op::After(ops::After { deps, .. }) => {
            assert_eq!(deps.len(), 1);
            match deps[0].op() {
                Op::Call(ops::Call { info: call_info, .. }) => assert_eq!(**call_info, info),
                op => panic!("expected CALL dep, got {op:?}"),
            }
        }
        op => panic!("expected AFTER output, got {op:?}"),
    }
}

#[test]
fn test_tensor_custom_kernel_symbolic_placeholder_at_capacity() {
    // Tinygrad rejects symbolic inputs; svod hands the kernel a placeholder at
    // the dim's vmax (the buffer's allocated capacity), while the returned
    // tensor keeps the caller's symbolic shape.
    let n = UOp::define_var("N".to_string(), 1, 8);
    let buf = UOp::new_buffer(DeviceSpec::cpu(), 8, DType::Float32);
    let shaped = buf.try_reshape(&Shape::from_iter([SInt::from(n.clone())])).unwrap();
    let symbolic = Tensor::from_lazy(shaped);

    let mut seen = None;
    let outs = symbolic
        .custom_kernel(&[], |placeholders| {
            seen = placeholders[0].shape().unwrap().cloned();
            UOp::sink(vec![placeholders[0].clone()])
        })
        .expect("bounded symbolic input");
    assert_eq!(seen.expect("placeholder shape").to_vec(), vec![SInt::Const(8)]);
    assert_eq!(outs[0].shape().unwrap().to_vec(), vec![SInt::from(n)]);
}

#[test]
fn test_tensor_custom_kernel_placeholder_like_multi_shape() {
    let shard = UOp::new_buffer(DeviceSpec::cpu(), 6, DType::Float32)
        .try_reshape(&Shape::from_iter([SInt::Const(2), SInt::Const(3)]))
        .unwrap();
    let multi = Tensor::from_lazy(UOp::multi(shard, 0));

    let outputs = multi
        .custom_kernel(&[], |placeholders| {
            assert_eq!(placeholders.len(), 1);
            let shape = placeholders[0].shape().unwrap().cloned().expect("placeholder shape");
            assert_eq!(shape.iter().map(|d| d.as_const()).collect::<Vec<_>>(), vec![Some(2), Some(3)]);
            UOp::sink(vec![placeholders[0].clone()])
        })
        .expect("custom kernel should build for multi-device shard shape");

    assert_eq!(outputs.len(), 1);
}

crate::codegen_tests! {
    fn test_tensor_custom_kernel_numerical_results(config) {
        test_setup();

        let src = Tensor::from_slice([3.5f32]);
        let dst = Tensor::empty(&[1], DType::Float32);

        let mut outputs = dst
            .custom_kernel(&[&src], |placeholders| {
                assert_eq!(placeholders.len(), 2);
                let out_buf = placeholders[0].clone();
                let in_buf = placeholders[1].clone();

                let idx = UOp::index_const(0);
                let load_idx = UOp::index().buffer(in_buf.clone()).indices(vec![idx.clone()]).call().unwrap();
                let store_idx = UOp::index().buffer(out_buf.clone()).indices(vec![idx]).call().unwrap();

                let loaded = UOp::load().index(load_idx).call();
                let two = UOp::const_(DType::Float32, ConstValue::Float(2.0));
                let doubled = loaded.try_mul(&two).unwrap();
                let store = store_idx.store(doubled);
                UOp::sink(vec![store])
            })
            .expect("custom kernel should build");

        let out = outputs.remove(0);
        out.realize_with(&config).unwrap();

        let result = out.as_vec::<f32>().unwrap();
        assert_close_f32(&result, &[7.0], 1e-6);
    }
}

fn run_custom_op_numerical_test(backend: CpuBackend, mul_tpl: &str, add_tpl: &str) {
    test_setup();

    // Custom templates are backend-specific (C expressions for Clang, LLVM IR
    // instruction RHS for LLVM); pin all tensors to CPU regardless of
    // SVOD_DEVICE so we exercise the requested CPU backend.
    svod_dtype::default_device::with_default_device(svod_dtype::DeviceSpec::cpu(), || {
        let src = Tensor::from_slice([3.5f32]);
        let dst = Tensor::empty(&[1], DType::Float32);

        let mut outputs = dst
            .custom_kernel(&[&src], |placeholders| {
                assert_eq!(placeholders.len(), 2);
                let out_buf = placeholders[0].clone();
                let in_buf = placeholders[1].clone();

                let idx = UOp::index_const(0);
                let load_idx = UOp::index().buffer(in_buf.clone()).indices(vec![idx.clone()]).call().unwrap();
                let store_idx = UOp::index().buffer(out_buf.clone()).indices(vec![idx]).call().unwrap();

                let loaded = UOp::load().index(load_idx).call();
                let scaled = UOp::custom(smallvec![loaded], mul_tpl.to_string(), DType::Float32);
                let shifted = UOp::custom(smallvec![scaled], add_tpl.to_string(), DType::Float32);
                let store = store_idx.store(shifted);
                UOp::sink(vec![store])
            })
            .expect("custom kernel should build");

        let out = outputs.remove(0);
        let config = PrepareConfig::for_cpu_backend(backend);
        out.realize_with(&config).unwrap();

        let result = out.as_vec::<f32>().unwrap();
        assert_close_f32(&result, &[8.0], 1e-6);
    });
}

#[test]
fn test_tensor_custom_op_numerical_clang_backend() {
    // C backend template strings.
    run_custom_op_numerical_test(CpuBackend::Clang, "({0} * 2.0f)", "({0} + 1.0f)");
}

#[test]
fn test_tensor_custom_op_numerical_llvm_backend() {
    // LLVM templates render the instruction RHS of a typed CUSTOM
    // (`%vN = <rhs>`); the LLVM type lives in the RHS itself.
    run_custom_op_numerical_test(CpuBackend::Llvm, "fmul float {0}, 2.0", "fadd float {0}, 1.0");
}

/// Build a hand-ranged `out[i] = in[i] + 1` kernel body (manual RANGE +
/// STORE-with-ranges). Used to prove the schedule passes a custom_kernel body
/// through lowering WITHOUT re-rangeifying author-created loops — the core
/// precondition for any hand-ranged kernel body.
fn hand_ranged_add1_body(n: usize) -> impl FnOnce(Vec<Arc<UOp>>) -> Arc<UOp> {
    move |ph| {
        let out_buf = ph[0].clone();
        let in_buf = ph[1].clone();
        let i = UOp::range_const(n as i64, 0);
        let in_idx = UOp::index().buffer(in_buf.clone()).indices(vec![i.clone()]).call().unwrap();
        let loaded = UOp::load().index(in_idx).call();
        let one = UOp::const_(DType::Float32, ConstValue::Float(1.0));
        let val = loaded.try_add(&one).unwrap();
        let out_idx = UOp::index().buffer(out_buf).indices(vec![i.clone()]).call().unwrap();
        // Plain STORE, with the manual loop closed by an explicit END(range) —
        // the tinykittens `store(..).end(i)` pattern. (`store_with_ranges` is for
        // output-upcast UNROLL, not loop closing.)
        let store = out_idx.store(val).end(smallvec![i]);
        // opts_to_apply = Some(vec![]) — the tinygrad `()` analog: this SINK is
        // already in finished, hand-lowered form; the optimizer must apply zero
        // opts (no heuristic upcast/vectorize of the manual loop).
        UOp::sink_with_info(vec![store], KernelInfo { opts_to_apply: Some(vec![]), ..Default::default() })
    }
}

#[test]
fn test_custom_kernel_hand_ranged_loop_cpu() {
    test_setup();
    svod_dtype::default_device::with_default_device(svod_dtype::DeviceSpec::cpu(), || {
        let n = 8usize;
        let src = Tensor::from_slice([0.0f32, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]);
        let dst = Tensor::empty(&[n], DType::Float32);

        let mut outputs = dst.custom_kernel(&[&src], hand_ranged_add1_body(n)).expect("custom kernel should build");

        let out = outputs.remove(0);
        out.realize_with(&PrepareConfig::for_cpu_backend(CpuBackend::Clang)).unwrap();

        let result = out.as_vec::<f32>().unwrap();
        let expected: Vec<f32> = (0..n).map(|x| x as f32 + 1.0).collect();
        assert_close_f32(&result, &expected, 1e-6);
    });
}

/// A custom kernel's output is a realized buffer, so a graph op that asks for
/// it contiguous reads it in place: the plan holds the custom kernel and the
/// graph kernel, with no copy between them.
#[test]
fn a_contiguous_custom_kernel_output_is_not_copied() {
    test_setup();
    svod_dtype::default_device::with_default_device(svod_dtype::DeviceSpec::cpu(), || {
        let n = 8usize;
        let src = Tensor::from_slice([0.0f32, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]);
        let dst = Tensor::empty(&[n], DType::Float32);
        let mut outputs = dst.custom_kernel(&[&src], hand_ranged_add1_body(n)).expect("custom kernel should build");
        let out = outputs.remove(0).contiguous().try_reshape([2, 4]).unwrap().contiguous();
        let doubled = (&out * 2.0f32).unwrap();
        let plan = doubled.prepare_with(&PrepareConfig::for_cpu_backend(CpuBackend::Clang)).unwrap();
        assert_eq!(plan.kernels().count(), 2, "the custom kernel and the graph kernel, no copy");
        plan.execute().unwrap();
        let mut bytes = vec![0u8; n * 4];
        plan.output_buffer().unwrap().copyout_prefix(&mut bytes).unwrap();
        let got: Vec<f32> = bytes.chunks(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect();
        let expected: Vec<f32> = (0..n).map(|x| 2.0 * (x as f32 + 1.0)).collect();
        assert_close_f32(&got, &expected, 1e-6);
    });
}

/// A realized shaped input (a reshaped buffer) read by a graph kernel and by
/// the custom kernel: the graph kernel's indexed load of the shared node must
/// not replace the call's whole-buffer argument.
#[test]
fn test_custom_kernel_input_shared_with_a_graph_kernel() {
    test_setup();
    svod_dtype::default_device::with_default_device(svod_dtype::DeviceSpec::cpu(), || {
        let n = 8usize;
        let config = PrepareConfig::for_cpu_backend(CpuBackend::Clang);
        let src = Tensor::from_slice([0.0f32, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]).try_reshape([2, 4]).unwrap();
        src.realize_with(&config).unwrap();
        assert!(matches!(src.uop().op(), Op::Reshape(..)));
        let doubled = (&src * 2.0f32).unwrap();
        let dst = Tensor::empty(&[2, 4], DType::Float32);

        let mut outputs = dst
            .custom_kernel(&[&doubled, &src], move |ph| {
                let i = UOp::range_const(n as i64, 0);
                let load = |buf: &Arc<UOp>| {
                    UOp::load().index(UOp::index().buffer(buf.base()).indices(vec![i.clone()]).call().unwrap()).call()
                };
                let val = load(&ph[1]).try_add(&load(&ph[2])).unwrap();
                let out_idx = UOp::index().buffer(ph[0].base()).indices(vec![i.clone()]).call().unwrap();
                let store = out_idx.store(val).end(smallvec![i]);
                UOp::sink_with_info(vec![store], KernelInfo { opts_to_apply: Some(vec![]), ..Default::default() })
            })
            .expect("custom kernel should build");

        let out = outputs.remove(0);
        out.realize_with(&config).unwrap();
        let expected: Vec<f32> = (0..n).map(|x| 3.0 * x as f32).collect();
        assert_close_f32(&out.as_vec::<f32>().unwrap(), &expected, 1e-6);
    });
}

/// Hardware-gated: `SVOD_DEVICE=AMD:0 cargo test -p svod-tensor custom_kernel::test_custom_kernel_hand_ranged_loop_amd -- --ignored --nocapture`.
#[test]
#[ignore]
fn test_custom_kernel_hand_ranged_loop_amd() {
    test_setup();
    let n = 8usize;
    let src = Tensor::from_slice([0.0f32, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]);
    let dst = Tensor::empty(&[n], DType::Float32);

    let mut outputs = dst.custom_kernel(&[&src], hand_ranged_add1_body(n)).expect("custom kernel should build");

    let out = outputs.remove(0);
    out.realize_with(&PrepareConfig::from_env()).unwrap();

    let result = out.as_vec::<f32>().unwrap();
    let expected: Vec<f32> = (0..n).map(|x| x as f32 + 1.0).collect();
    assert_close_f32(&result, &expected, 1e-6);
}

/// Hardware-gated end-to-end raw-CUSTOM on the AMD/LLVM renderer:
/// `SVOD_DEVICE=AMD:0 cargo test -p svod-tensor custom_kernel::test_tensor_custom_op_amd_end_to_end -- --ignored --nocapture`.
#[test]
#[ignore]
fn test_tensor_custom_op_amd_end_to_end() {
    test_setup();

    // Tensors land on the default device (AMD under SVOD_DEVICE=AMD:0); the
    // kernel is rendered by the AMD LLVM renderer, compiled to an amdgcn ELF,
    // and dispatched on the GPU — exercising the CUSTOM path end to end.
    let src = Tensor::from_slice([3.5f32]);
    let dst = Tensor::empty(&[1], DType::Float32);

    let mut outputs = dst
        .custom_kernel(&[&src], |placeholders| {
            let out_buf = placeholders[0].clone();
            let in_buf = placeholders[1].clone();

            let idx = UOp::index_const(0);
            let load_idx = UOp::index().buffer(in_buf.clone()).indices(vec![idx.clone()]).call().unwrap();
            let store_idx = UOp::index().buffer(out_buf.clone()).indices(vec![idx]).call().unwrap();

            let loaded = UOp::load().index(load_idx).call();
            let custom = UOp::custom(smallvec![loaded], "fmul float {0}, 2.0".to_string(), DType::Float32);
            let store = store_idx.store(custom);
            UOp::sink(vec![store])
        })
        .expect("custom kernel should build");

    let out = outputs.remove(0);
    out.realize_with(&PrepareConfig::from_env()).unwrap();

    let result = out.as_vec::<f32>().unwrap();
    assert_close_f32(&result, &[7.0], 1e-6);
}

/// `empty_dynamic_spec` binds storage of the requested class up front, sized
/// to every symbolic dim's maximum; a custom kernel writes it and the host
/// reads it back through `copyout`.
#[test]
fn a_spec_bound_empty_is_a_custom_kernel_output() {
    test_setup();
    svod_dtype::default_device::with_default_device(svod_dtype::DeviceSpec::cpu(), || {
        let n = 8usize;
        let spec = svod_device::BufferSpec { cpu_access: false, ..Default::default() };
        let dst = Tensor::empty_dynamic_spec(&[SInt::Const(n)], DType::Float32, spec).unwrap();
        let bound = dst.buffer().expect("storage bound at construction");
        assert_eq!(bound.size(), n * 4);
        assert!(!bound.is_allocated(), "allocated when a plan first runs over it");

        let src = Tensor::from_slice([0.0f32, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]);
        let out = dst.custom_kernel(&[&src], hand_ranged_add1_body(n)).unwrap().remove(0);
        out.realize_with(&PrepareConfig::for_cpu_backend(CpuBackend::Clang)).unwrap();
        let expected: Vec<f32> = (0..n).map(|x| x as f32 + 1.0).collect();
        assert_close_f32(&out.as_vec::<f32>().unwrap(), &expected, 1e-6);
        assert_eq!(out.buffer().unwrap().id(), bound.id(), "the kernel wrote the bound storage");
    });
}

#[test]
fn a_spec_bound_empty_is_sized_to_its_variable_max() {
    let batch = crate::Variable::new("batch", 1, 8);
    let shape = [batch.as_sint(), SInt::Const(4)];
    let t = Tensor::empty_dynamic_spec(&shape, DType::Float32, Default::default()).unwrap();
    assert_eq!(t.buffer().unwrap().size(), 8 * 4 * 4);
    assert_eq!(t.shape().unwrap()[..], shape[..]);
}

#[test]
fn a_spec_bound_empty_of_no_elements_binds_nothing() {
    let t = Tensor::empty_dynamic_spec(&[SInt::Const(0), SInt::Const(3)], DType::Float32, Default::default()).unwrap();
    assert!(t.buffer().is_none());
}

/// A hand-ranged `out[i, j] = 1 + Σ in[i, j]` body over `[rows, cols]` operands.
fn hand_ranged_sum_plus1_body(rows: usize, cols: usize) -> impl FnOnce(Vec<Arc<UOp>>) -> Arc<UOp> {
    move |ph| {
        let (i, j) = (UOp::range_const(rows as i64, 0), UOp::range_const(cols as i64, 1));
        let at = |buf: &Arc<UOp>| UOp::index().buffer(buf.clone()).indices(vec![i.clone(), j.clone()]).call().unwrap();
        let val = ph[1..].iter().fold(UOp::const_(DType::Float32, ConstValue::Float(1.0)), |acc, input| {
            acc.try_add(&UOp::load().index(at(input)).call()).unwrap()
        });
        let store = at(&ph[0]).store(val).end(smallvec![i, j]);
        UOp::sink_with_info(vec![store], KernelInfo { opts_to_apply: Some(vec![]), ..Default::default() })
    }
}

/// A custom kernel's output read twice — by an elementwise graph op and whole,
/// as the next custom kernel's argument. The output's reshape is one node for
/// both readers, so indexing it for the elementwise op used to leave an INDEX as
/// the CALL argument, which the kernel graph rejects; the CALL must bind the
/// buffer.
#[test]
fn test_custom_kernel_output_shared_with_an_elementwise_reader() {
    test_setup();
    svod_dtype::default_device::with_default_device(svod_dtype::DeviceSpec::cpu(), || {
        let (rows, cols) = (4usize, 8usize);
        let x: Vec<f32> = (0..rows * cols).map(|v| v as f32 / 8.0).collect();
        let src = Tensor::from_slice(&x).try_reshape([rows as isize, cols as isize]).unwrap();
        let empty = || Tensor::empty(&[rows, cols], DType::Float32);

        let h = empty().custom_kernel(&[&src], hand_ranged_sum_plus1_body(rows, cols)).unwrap().remove(0);
        let squared = h.try_mul(&h).unwrap();
        let out = empty().custom_kernel(&[&squared, &h], hand_ranged_sum_plus1_body(rows, cols)).unwrap().remove(0);
        out.realize_with(&PrepareConfig::for_cpu_backend(CpuBackend::Clang)).unwrap();

        let expected: Vec<f32> = x.iter().map(|v| (v + 1.0) * (v + 1.0) + (v + 1.0) + 1.0).collect();
        assert_close_f32(&out.as_vec::<f32>().unwrap(), &expected, 1e-5);
    });
}

/// A two-output `out0[i] = out1[i] = in[i] + 1` body that also adds one to
/// its last argument's first element, counting its runs.
fn two_outputs_counting_body(n: usize) -> impl FnOnce(Vec<Arc<UOp>>) -> Arc<UOp> {
    move |ph| {
        let (out0, out1, input, runs) = (ph[0].clone(), ph[1].clone(), ph[2].clone(), ph[3].clone());
        let i = UOp::range_const(n as i64, 0);
        let loaded = UOp::load().index(UOp::index().buffer(input).indices(vec![i.clone()]).call().unwrap()).call();
        let one = UOp::const_(DType::Float32, ConstValue::Float(1.0));
        let val = loaded.try_add(&one).unwrap();
        let idx0 = UOp::index().buffer(out0).indices(vec![i.clone()]).call().unwrap();
        let idx1 = UOp::index().buffer(out1).indices(vec![i.clone()]).call().unwrap();
        let stores = UOp::group(vec![idx0.store(val.clone()), idx1.store(val)]).end(smallvec![i]);
        let at = UOp::index().buffer(runs).indices(vec![UOp::const_(DType::Int32, ConstValue::Int(0))]).call().unwrap();
        let count = UOp::load().index(at.clone()).call();
        let bumped = count.try_add(&UOp::const_(DType::Int32, ConstValue::Int(1))).unwrap();
        let bump = at.store(bumped);
        UOp::sink_with_info(vec![stores, bump], KernelInfo { opts_to_apply: Some(vec![]), ..Default::default() })
    }
}

fn counted_outputs() -> (Vec<Tensor>, Tensor) {
    let (a, b) = (Tensor::empty(&[4], DType::Float32), Tensor::empty(&[4], DType::Float32));
    let input = Tensor::from_slice([1.0f32, 2.0, 3.0, 4.0]);
    let runs = Tensor::from_slice([0i32]);
    input.realize().unwrap();
    runs.realize().unwrap();
    let outs = a.custom_kernel(&[&b, &input, &runs], two_outputs_counting_body(4)).unwrap();
    (outs, runs)
}

/// Realizing one output runs the kernel its sibling comes from: the sibling
/// reads what that run wrote, and a later realize of it runs nothing.
#[test]
fn realizing_one_output_resolves_its_sibling() {
    let config = PrepareConfig::for_cpu_backend(CpuBackend::Clang);
    let (outs, runs) = counted_outputs();
    outs[0].realize_with(&config).unwrap();
    assert!(outs[1].uop().has_buffer_identity());
    outs[1].realize_with(&config).unwrap();
    assert_eq!(runs.as_vec::<i32>().unwrap(), vec![1]);
    for out in &outs[..2] {
        assert_eq!(out.as_vec::<f32>().unwrap(), vec![2.0, 3.0, 4.0, 5.0]);
    }
}

/// A view over a sibling reads the run its other output came from.
#[test]
fn a_view_of_a_sibling_reads_the_same_run() {
    let config = PrepareConfig::for_cpu_backend(CpuBackend::Clang);
    let (outs, runs) = counted_outputs();
    let view = outs[1].try_shrink([(0, 2)]).unwrap();
    outs[0].realize_with(&config).unwrap();
    view.realize_with(&config).unwrap();
    assert_eq!(view.as_vec::<f32>().unwrap(), vec![2.0, 3.0]);
    assert_eq!(runs.as_vec::<i32>().unwrap(), vec![1]);
}

/// A sibling no tensor holds any more is simply not resolved.
#[test]
fn a_dropped_sibling_is_harmless() {
    let config = PrepareConfig::for_cpu_backend(CpuBackend::Clang);
    let (mut outs, runs) = counted_outputs();
    outs.truncate(1);
    outs[0].realize_with(&config).unwrap();
    assert_eq!(outs[0].as_vec::<f32>().unwrap(), vec![2.0, 3.0, 4.0, 5.0]);
    assert_eq!(runs.as_vec::<i32>().unwrap(), vec![1]);
}

/// A graph over both outputs runs the kernel once and leaves them resolved.
#[test]
fn a_graph_over_both_outputs_resolves_them() {
    let config = PrepareConfig::for_cpu_backend(CpuBackend::Clang);
    let (outs, runs) = counted_outputs();
    let sum = outs[0].try_add(&outs[1]).unwrap();
    sum.realize_with(&config).unwrap();
    assert_eq!(sum.as_vec::<f32>().unwrap(), vec![4.0, 6.0, 8.0, 10.0]);
    assert!(outs[1].uop().has_buffer_identity());
    outs[1].realize_with(&config).unwrap();
    assert_eq!(runs.as_vec::<i32>().unwrap(), vec![1]);
}

/// A batch resolves an output left out of it too.
#[test]
fn a_batch_resolves_an_output_left_out() {
    let (outs, runs) = counted_outputs();
    Tensor::realize_batch_with([&outs[0]], &PrepareConfig::for_cpu_backend(CpuBackend::Clang)).unwrap();
    assert!(outs[1].uop().has_buffer_identity());
    assert_eq!(outs[1].as_vec::<f32>().unwrap(), vec![2.0, 3.0, 4.0, 5.0]);
    assert_eq!(runs.as_vec::<i32>().unwrap(), vec![1]);
}

/// An output the plan packed away holds nothing in its own storage: its
/// sibling still reads the right values, by running the kernel again.
#[test]
fn an_unallocated_sibling_reads_right_values() {
    let config = PrepareConfig::for_cpu_backend(CpuBackend::Clang);
    let shape = [SInt::Const(4)];
    let a = Tensor::empty_dynamic_spec(&shape, DType::Float32, Default::default()).unwrap();
    let b = Tensor::empty_dynamic_spec(&shape, DType::Float32, Default::default()).unwrap();
    let input = Tensor::from_slice([1.0f32, 2.0, 3.0, 4.0]);
    let runs = Tensor::from_slice([0i32]);
    input.realize().unwrap();
    runs.realize().unwrap();
    let outs = a.custom_kernel(&[&b, &input, &runs], two_outputs_counting_body(4)).unwrap();
    outs[0].realize_with(&config).unwrap();
    outs[1].realize_with(&config).unwrap();
    for out in &outs[..2] {
        assert_eq!(out.as_vec::<f32>().unwrap(), vec![2.0, 3.0, 4.0, 5.0]);
    }
}

fn bump_body(n: usize, output: usize) -> impl FnOnce(Vec<Arc<UOp>>) -> Arc<UOp> {
    move |ph| {
        let i = UOp::range_const(n as i64, 0);
        let at = UOp::index().buffer(ph[output].clone()).indices(vec![i.clone()]).call().unwrap();
        let bumped = UOp::load().index(at.clone()).call().try_add(&UOp::const_(DType::Float32, ConstValue::Float(1.0)));
        let store = at.store(bumped.unwrap()).end(smallvec![i]);
        UOp::sink_with_info(vec![store], KernelInfo { opts_to_apply: Some(vec![]), ..Default::default() })
    }
}

/// A sibling over a kernel chain reads the chain's result once, however its
/// first output's run left the storage they share.
#[test]
fn a_sibling_after_a_chain_runs_each_kernel_once() {
    let (outs, _) = counted_outputs();
    let chained = outs[0].custom_kernel(&[&outs[1]], bump_body(4, 1)).unwrap();
    chained[0].realize().unwrap();
    chained[1].realize().unwrap();
    assert_eq!(chained[1].as_vec::<f32>().unwrap(), [3.0, 4.0, 5.0, 6.0]);
}

/// The last kernel of a chain, writing storage of its own, resolves its outputs
/// like any other: the chain before it runs once.
#[test]
fn a_chains_last_kernel_resolves_its_siblings() {
    let (outs, first_runs) = counted_outputs();
    let (c, d) = (Tensor::empty(&[4], DType::Float32), Tensor::empty(&[4], DType::Float32));
    let last_runs = Tensor::from_slice([0i32]);
    last_runs.realize().unwrap();
    let last = c.custom_kernel(&[&d, &outs[0], &last_runs], two_outputs_counting_body(4)).unwrap();
    last[0].realize().unwrap();
    assert!(last[1].uop().has_buffer_identity());
    last[1].realize().unwrap();
    assert_eq!(first_runs.as_vec::<i32>().unwrap(), [1]);
    assert_eq!(last_runs.as_vec::<i32>().unwrap(), [1]);
    assert_eq!(last[1].as_vec::<f32>().unwrap(), [3.0, 4.0, 5.0, 6.0]);
}

/// An output a later kernel overwrites in place keeps its own kernel's values.
#[test]
fn an_output_overwritten_in_place_keeps_its_values() {
    let (outs, _) = counted_outputs();
    let later = outs[0].custom_kernel(&[&outs[1]], bump_body(4, 0)).unwrap();
    later[0].realize().unwrap();
    assert_eq!(later[0].as_vec::<f32>().unwrap(), [3.0, 4.0, 5.0, 6.0]);
    outs[0].realize().unwrap();
    assert_eq!(outs[0].as_vec::<f32>().unwrap(), [2.0, 3.0, 4.0, 5.0]);
}
