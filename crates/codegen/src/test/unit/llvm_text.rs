use svod_dtype::{AddrSpace, DType};
use svod_ir::{AxisId, AxisType, BinaryOp, ConstValue, Op};

use super::*;
use crate::Renderer;
use crate::llvm::LlvmTextRenderer;
use svod_ir::ops;

fn slotted_var(name: &str, slot: usize) -> std::sync::Arc<UOp> {
    let var = UOp::variable(name.to_string(), 0, 16, DType::Int32);
    let Op::Param(ops::Param { shape, arg }) = var.op() else { unreachable!() };
    let mut arg = arg.clone();
    arg.slot = slot;
    UOp::new(Op::Param(ops::Param { shape: shape.clone(), arg }), DType::Int32)
}

fn render_linearized(root: std::sync::Arc<UOp>, name: &str) -> crate::RenderedKernel {
    let linear = UOp::linear(svod_schedule::linearize_with_cfg(root).into());
    render(&linear, Some(name)).expect("LLVM render")
}

#[test]
fn llvm_signature_uses_canonical_mixed_param_slot_order() {
    let sink = UOp::sink(vec![
        slotted_var("high", 3),
        UOp::param(2, 1, DType::Float32, None),
        slotted_var("low", 1),
        UOp::param(0, 1, DType::Float32, None),
    ]);
    let rendered = render_linearized(sink, "mixed_abi");
    assert_eq!(rendered.buffer_args.iter().map(|arg| arg.index).collect::<Vec<_>>(), vec![0, 2]);
    assert_eq!(rendered.var_names, vec!["low", "high"]);
    assert!(
        rendered.code.contains(
            "define void @mixed_abi(ptr noalias align 64 %data0, i32 %data1, ptr noalias align 64 %data2, i32 %data3)"
        ),
        "{}",
        rendered.code
    );
}

/// The alias contract the text claims, and nothing beyond it: every buffer
/// parameter is `ptr noalias align 32` — each a distinct buffer of the
/// launch — while the one runtime scalar carries nothing, and no access
/// carries `align`, `!alias.scope`/`!noalias` or `dereferenceable`. A rolled
/// loop's accesses are runtime-offset windows of one object, where a static
/// scope would be unsound across iterations, and per-access `align`
/// measured byte-identical objects on clang 22 and 23, nvptx and amdgcn
/// alike (gemm, attention d64/d128, nearest k1/k16/k64, norm; 2026-10-28),
/// so none is claimed. The buffers of a real program, one line each, are
/// pinned where the programs are built (`tk`'s `emit` tests).
#[test]
fn the_text_claims_exactly_the_aliasing_it_knows() {
    let buffer = |slot| UOp::param(slot, 1, DType::Float32, None);
    let at = |slot| UOp::index().buffer(buffer(slot)).indices(vec![slotted_var("row", 3)]).call().unwrap();
    let add = UOp::new(
        Op::Binary(BinaryOp::Add, UOp::load().index(at(0)).call(), UOp::load().index(at(2)).call()),
        DType::Float32,
    );
    let sink = UOp::sink(vec![at(1).store(add)]);
    let linear = UOp::linear(svod_schedule::linearize_with_cfg(sink).into());
    for (name, rendered) in [("cpu", render(&linear, Some("cpu_alias")).expect("CPU render"))] {
        let define = rendered
            .code
            .lines()
            .find(|l| l.starts_with("define "))
            .unwrap_or_else(|| panic!("{name}:\n{}", rendered.code));
        let params = define.split('(').nth(1).and_then(|p| p.split(')').next()).expect("parameters");
        let mut buffers = 0;
        for param in params.split(", ") {
            if param.starts_with("ptr noalias align 64 %data") {
                buffers += 1;
            } else {
                assert_eq!(param, "i32 %data3", "{name}'s runtime scalar alone is bare: {define}");
            }
        }
        assert_eq!(buffers, 3, "{name}: {define}");
        let accesses: Vec<&str> =
            rendered.code.lines().filter(|l| l.contains("load ") || l.contains("store ")).collect();
        assert!(accesses.len() >= 3, "{name} holds no accesses to check:\n{}", rendered.code);
        for line in accesses {
            let claimed = ["align", "!alias", "dereferenceable"].iter().filter(|meta| line.contains(*meta)).count();
            assert_eq!(claimed, 0, "{name} claims metadata nowhere justified: {line}");
        }
    }
}

#[test]
fn test_simple_add() {
    let idx = UOp::const_(DType::Int32, ConstValue::Int(0));
    let load = |slot| {
        let buffer = UOp::param(slot, 1, DType::Float32, None);
        UOp::load().index(UOp::index().buffer(buffer).indices(vec![idx.clone()]).call().unwrap()).call()
    };
    let out_idx =
        UOp::index().buffer(UOp::param(2, 1, DType::Float32, None)).indices(vec![idx.clone()]).call().unwrap();
    let add = UOp::new(Op::Binary(BinaryOp::Add, load(0), load(1)), DType::Float32);

    let result = render_linearized(UOp::sink(vec![out_idx.store(add)]), "test_add");

    for needle in ["define void @test_add(", "noalias align 64", "fadd", "load", "store"] {
        assert!(result.code.contains(needle), "missing {needle}:\n{}", result.code);
    }
    // The kernel is the entry point itself: no `_inner` wrapper, no packed args.
    assert!(!result.code.contains("_inner") && !result.code.contains("ptr %args"), "{}", result.code);
}

#[test]
fn llvm_float_comparisons_use_ordered_predicates_matching_c() {
    let lhs = UOp::param(0, 1, DType::Float32, None);
    let rhs = UOp::param(1, 1, DType::Float32, None);
    let index = UOp::const_(DType::Int32, ConstValue::Int(0));
    let lhs = UOp::load().index(UOp::index().buffer(lhs).indices(vec![index.clone()]).call().unwrap()).call();
    let rhs = UOp::load().index(UOp::index().buffer(rhs).indices(vec![index]).call().unwrap()).call();
    let sink = UOp::sink(vec![
        lhs.try_cmplt(&rhs).unwrap(),
        lhs.try_cmple(&rhs).unwrap(),
        lhs.try_cmpgt(&rhs).unwrap(),
        lhs.try_cmpge(&rhs).unwrap(),
        lhs.try_cmpeq(&rhs).unwrap(),
        lhs.try_cmpne(&rhs).unwrap(),
    ]);
    let linear = UOp::linear(svod_schedule::linearize_with_cfg(sink).into());

    for rendered in [render(&linear, Some("cpu_float_cmp")).expect("CPU LLVM render")] {
        let predicate = |name: &str| rendered.code.lines().any(|l| l.contains("fcmp ") && l.contains(name));
        for name in ["olt", "ole", "ogt", "oge", "oeq", "une"] {
            assert!(predicate(name), "{name}:\n{}", rendered.code);
        }
        for name in ["ult", "ule", "ugt", "uge", "ueq"] {
            assert!(!predicate(name), "unordered predicate {name}:\n{}", rendered.code);
        }
    }
}

fn unclosed_range_linear() -> std::sync::Arc<UOp> {
    let range = UOp::range_axis_dtype(
        UOp::const_(DType::Int32, ConstValue::Int(2)),
        AxisId::Renumbered(0),
        AxisType::Loop,
        DType::Int32,
    );
    UOp::linear(smallvec::smallvec![range.op().sources()[0].clone(), range])
}

fn end_of_non_innermost_range_linear() -> std::sync::Arc<UOp> {
    let bound = UOp::const_(DType::Int32, ConstValue::Int(2));
    let outer = UOp::range_axis_dtype(bound.clone(), AxisId::Renumbered(0), AxisType::Loop, DType::Int32);
    let inner = UOp::range_axis_dtype(bound, AxisId::Renumbered(1), AxisType::Loop, DType::Int32);
    let zero = UOp::native_const(0i32);
    let end_outer = zero.end(smallvec::smallvec![outer.clone()]);
    UOp::linear(smallvec::smallvec![outer.op().sources()[0].clone(), zero, outer, inner, end_outer])
}

#[test_case::test_case(unclosed_range_linear, "unclosed LLVM ranges"; "range never closed")]
#[test_case::test_case(end_of_non_innermost_range_linear, "innermost open range"; "end targets an outer range")]
fn llvm_rejects_malformed_range_nesting(build: fn() -> std::sync::Arc<UOp>, reason: &str) {
    let err = render(&build(), Some("bad_ranges")).expect_err("malformed range nesting must fail");
    assert!(format!("{err}").contains(reason), "unexpected error: {err}");
}

/// Two nested loops storing through the inner one's index.
fn nested_loops_linear() -> std::sync::Arc<UOp> {
    let bound = UOp::const_(DType::Int32, ConstValue::Int(24));
    let outer = UOp::range_axis_dtype(bound.clone(), AxisId::Renumbered(0), AxisType::Loop, DType::Int32);
    let inner = UOp::range_axis_dtype(bound, AxisId::Renumbered(1), AxisType::Loop, DType::Int32);
    let out = UOp::index().buffer(UOp::param(0, 24, DType::Float32, None)).indices(vec![inner.clone()]).call().unwrap();
    let store = out.store(UOp::const_(DType::Float32, ConstValue::Float(1.0)));
    let sink = UOp::sink(vec![store.end(smallvec::smallvec![inner]).end(smallvec::smallvec![outer])]);
    UOp::linear(svod_schedule::linearize_with_cfg(sink).into())
}

#[test]
fn cpu_loops_carry_no_unroll_hint() {
    let linear = nested_loops_linear();
    let cpu = render(&linear, Some("cpu_loops")).expect("CPU render").code;
    assert!(!cpu.contains("!llvm.loop"), "CPU loops carry no unroll hint:\n{cpu}");
}

// ── shape-carried lane counts ──────────────────────────────────────────────
//
// This branch keeps the lane count in the UOp shape (scalar dtype + shape `[N]`)
// and gives INDEX the element dtype. Every row below is a value whose LLVM type
// can only be derived from the shape; `llvm-as` is the oracle.

fn f32_param(slot: usize) -> std::sync::Arc<UOp> {
    UOp::param(slot, 8, DType::Float32, None)
}

fn shrink4(src: std::sync::Arc<UOp>, dtype: DType) -> std::sync::Arc<UOp> {
    UOp::new(Op::Shrink(ops::Shrink { src, offsets: UOp::native_const(0i32), sizes: UOp::native_const(4i32) }), dtype)
}

fn element(buffer: std::sync::Arc<UOp>, lane: i64) -> std::sync::Arc<UOp> {
    UOp::index().buffer(buffer).indices(vec![UOp::const_(DType::Index, ConstValue::Int(lane))]).call().unwrap()
}

/// STACK over LOAD(INDEX) lanes: the load is a node, not something the renderer
/// invents at the insertelement.
fn stack_of_loaded_index_lanes_row() -> std::sync::Arc<UOp> {
    let src = f32_param(1);
    let lanes = (0..4).map(|lane| UOp::load().index(element(src.clone(), lane)).call()).collect();
    let out = shrink4(f32_param(0), DType::Float32);
    UOp::sink(vec![out.store(UOp::stack(lanes).detach())])
}

/// CAST of a shape-`[4]` scalar-dtype value: both sides need the shaped type.
fn cast_of_shaped_stack_row() -> std::sync::Arc<UOp> {
    let src = UOp::param(1, 8, DType::UInt32, None);
    let lanes = (0..4).map(|lane| UOp::load().index(element(src.clone(), lane)).call()).collect();
    let out = shrink4(f32_param(0), DType::Float32);
    UOp::sink(vec![out.store(UOp::stack(lanes).cast(DType::Float32))])
}

/// INDEX into a SHRINK: the buffer carries an address space, so this is a GEP
/// over the element dtype, never an extractelement.
fn index_into_shrink_row() -> std::sync::Arc<UOp> {
    let index = element(shrink4(f32_param(1), DType::Float32), 2);
    UOp::sink(vec![element(f32_param(0), 0).store(UOp::load().index(index).call())])
}

/// Gated LOAD whose alt is a shape-`[4]` value: load, alt and phi share one type.
fn gated_load_with_shaped_alt_row() -> std::sync::Arc<UOp> {
    let gate = UOp::const_(DType::Bool, ConstValue::Bool(true));
    let alt = UOp::const_(DType::Float32, ConstValue::Float(7.0)).broadcast(4);
    let load = UOp::load().index(shrink4(f32_param(1), DType::Float32)).alt(alt).gate(gate).call();
    UOp::sink(vec![shrink4(f32_param(0), DType::Float32).store(load)])
}

/// Gated LOAD with a scalar alt behind a grouped load: the alt splats.
fn gated_load_with_scalar_alt_row() -> std::sync::Arc<UOp> {
    let gate = UOp::const_(DType::Bool, ConstValue::Bool(true));
    let alt = UOp::const_(DType::Float32, ConstValue::Float(7.0));
    let load = UOp::load().index(shrink4(f32_param(1), DType::Float32)).alt(alt).gate(gate).call();
    UOp::sink(vec![shrink4(f32_param(0), DType::Float32).store(load)])
}

/// INDEX with no indices is the buffer pointer itself — an alias, not a bitcast
/// of a pointer to a float.
fn index_without_indices_row() -> std::sync::Arc<UOp> {
    let base = UOp::index().buffer(f32_param(1)).indices(vec![]).call().unwrap();
    UOp::sink(vec![element(f32_param(0), 0).store(UOp::load().index(base).call())])
}

/// STORE of a 4-lane value through a scalar-width address.
fn store_vector_through_scalar_index_row() -> std::sync::Arc<UOp> {
    let value = UOp::vconst(vec![ConstValue::Float(1.0); 4], DType::Float32);
    UOp::sink(vec![element(f32_param(0), 0).store(value)])
}

#[test_case::test_case(stack_of_loaded_index_lanes_row; "stack of loaded index lanes")]
#[test_case::test_case(cast_of_shaped_stack_row; "cast of shaped stack")]
#[test_case::test_case(index_into_shrink_row; "index into shrink")]
#[test_case::test_case(gated_load_with_shaped_alt_row; "gated load with shaped alt")]
#[test_case::test_case(gated_load_with_scalar_alt_row; "gated load with scalar alt")]
#[test_case::test_case(index_without_indices_row; "index without indices")]
#[test_case::test_case(store_vector_through_scalar_index_row; "store vector through scalar index")]
fn llvm_shaped_values_assemble(build: fn() -> std::sync::Arc<UOp>) {
    assert_llvm_ir_assembles(&render_linearized(build(), "shaped_values").code);
}

/// Pipe `ir` through an `llvm-as` on PATH and assert it parses. Returns without
/// asserting when no usable `llvm-as` is installed.
fn assert_llvm_ir_assembles(ir: &str) {
    use std::io::Write;
    use std::process::{Command, Stdio};

    // Prefer the newest llvm-as available (versioned names first); a bare
    // `llvm-as` on PATH is often an old system build.
    let tool = ["llvm-as-20", "llvm-as-19", "llvm-as-18", "llvm-as-17", "llvm-as-16", "llvm-as-15", "llvm-as"]
        .into_iter()
        .find(|t| {
            Command::new(t)
                .arg("--version")
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .status()
                .map(|s| s.success())
                .unwrap_or(false)
        });
    let Some(tool) = tool else { return };

    let run = |src: &str| -> (bool, String) {
        let mut child = Command::new(tool)
            .args(["-o", "/dev/null", "-"])
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .spawn()
            .expect("spawn llvm-as");
        child.stdin.take().unwrap().write_all(src.as_bytes()).expect("write IR to llvm-as");
        let out = child.wait_with_output().expect("wait for llvm-as");
        (out.status.success(), String::from_utf8_lossy(&out.stderr).into_owned())
    };

    // Our IR uses opaque pointers (`ptr`), which LLVM defaults to from v15 on.
    // A tool that can't parse them natively is LLVM ≤ 14 — which also predates
    // the gfx94x/gfx950 MFMA + fp8-conversion intrinsics these tests exercise,
    // so its verdict is unreliable. Skip rather than emit a false failure.
    let probe = "define i32 @p(ptr %x) {\n  %v = load i32, ptr %x\n  ret i32 %v\n}\n";
    if !run(probe).0 {
        return;
    }

    let (ok, stderr) = run(ir);
    assert!(ok, "llvm-as rejected the emitted LLVM IR:\n{ir}\n--- llvm-as stderr ---\n{stderr}");
}

/// A typed CUSTOM renders the RHS of an SSA assignment (`%v = <rhs>`); a
/// CUSTOMI registers its formatted text as an operand and is inlined into its
/// consumer instead of getting an instruction of its own.
#[test]
fn custom_renders_an_ssa_rhs_and_customi_inlines_into_its_consumer() {
    let idx = UOp::const_(DType::Int32, ConstValue::Int(0));
    let address = |slot| {
        UOp::index().buffer(UOp::param(slot, 1, DType::Float32, None)).indices(vec![idx.clone()]).call().unwrap()
    };
    let load = UOp::load().index(address(0)).call();
    let custom = UOp::custom(smallvec::smallvec![load], "fmul float {0}, 2.0".to_string(), DType::Float32);
    let typed = render_linearized(UOp::sink(vec![address(1).store(custom)]), "custom_typed");
    assert!(typed.code.contains("= fmul float"), "typed CUSTOM should emit an fmul assignment:\n{}", typed.code);
    assert!(typed.code.contains(", 2.0"), "template literal should survive:\n{}", typed.code);

    let inline = UOp::customi(smallvec::SmallVec::new(), "4.0".to_string(), DType::Float32);
    let inlined = render_linearized(UOp::sink(vec![address(0).store(inline)]), "customi_inline");
    assert!(inlined.code.contains("store float 4.0"), "CUSTOMI text should be inlined:\n{}", inlined.code);
}

#[test]
fn custom_void_hoists_and_deduplicates_declares_into_the_module_prefix() {
    let idx = UOp::const_(DType::Int32, ConstValue::Int(0));
    let out_idx = UOp::index().buffer(UOp::param(0, 1, DType::Float32, None)).indices(vec![idx]).call().unwrap();
    let store = out_idx.store(UOp::const_(DType::Float32, ConstValue::Float(1.0)));
    let custom = UOp::custom(
        smallvec::SmallVec::new(),
        "declare void @llvm.trap()\ncall void @llvm.trap()".to_string(),
        DType::Void,
    );
    let result = render_linearized(UOp::sink(vec![store, custom]), "custom_void");

    assert_eq!(
        result.code.matches("declare void @llvm.trap()").count(),
        1,
        "the body's declare must be hoisted to the module prefix exactly once:\n{}",
        result.code
    );
    assert!(result.code.contains("call void @llvm.trap()"), "missing call body line:\n{}", result.code);
}

/// A module global a CUSTOM defines (`@name = ...`) is hoisted to the module
/// prefix once however many customs define it, its body left an instruction
/// that names it.
#[test]
fn custom_hoists_and_deduplicates_a_module_global() {
    let global = "@zeros = internal unnamed_addr constant [4 x i32] zeroinitializer, align 16";
    let code = format!("{global}\nload i32, ptr @zeros, align 16");
    let read = || UOp::custom(smallvec::SmallVec::new(), code.clone(), DType::Int32);
    let out = |slot: usize| {
        let idx = UOp::const_(DType::Int32, ConstValue::Int(slot as i64));
        UOp::index().buffer(UOp::param(0, 2, DType::Int32, None)).indices(vec![idx]).call().unwrap()
    };
    let sink = UOp::sink(vec![out(0).store(read()), out(1).store(read().try_add(&read()).unwrap())]);
    let result = render_linearized(sink, "custom_global");
    assert_eq!(result.code.matches(global).count(), 1, "the global must be hoisted exactly once:\n{}", result.code);
    let body = result.code.split("define ").nth(1).expect("a kernel body");
    assert!(body.contains("= load i32, ptr @zeros"), "missing the body's load:\n{}", result.code);
    assert_llvm_ir_assembles(&result.code);
}

/// GEP reads every index as signed, so an unsigned index narrower than 64 bits is
/// zero-extended first: a `u8` id of 200 addresses element 200, not -56.
#[test_case::test_case(DType::UInt8, Some("zext i8"); "u8")]
#[test_case::test_case(DType::UInt16, Some("zext i16"); "u16")]
#[test_case::test_case(DType::UInt32, Some("zext i32"); "u32")]
#[test_case::test_case(DType::Int8, None; "i8 keeps its signed reading")]
#[test_case::test_case(DType::UInt64, None; "u64 is pointer-wide already")]
fn an_unsigned_gep_index_is_zero_extended(index_dtype: DType, widened: Option<&str>) {
    let id = UOp::load().index(element(UOp::param(1, 4, index_dtype, None), 0)).call();
    let read = UOp::load().index(UOp::index().buffer(f32_param(2)).indices(vec![id]).call().unwrap()).call();
    let code = render_linearized(UOp::sink(vec![element(f32_param(0), 0).store(read)]), "lookup").code;
    let gep = code.lines().find(|line| line.contains("getelementptr") && line.contains("%data2")).expect("table GEP");
    match widened {
        Some(zext) => assert!(code.contains(zext) && gep.contains(", i64 "), "{code}"),
        None => assert!(!code.contains("zext"), "{code}"),
    }
}

/// A located render embeds its listing as `kernel.tk`'s DWARF 5 source, in
/// a directory of none: printable ASCII as is, every other byte, a quote
/// and a backslash escaped, so any listing parses and the text is the same
/// wherever it is rendered.
#[test]
fn a_located_render_embeds_its_listing() {
    let linear =
        UOp::linear(svod_schedule::linearize_with_cfg(UOp::sink(vec![UOp::param(0, 1, DType::Float32, None)])).into());
    let listing = "mma a·b [steady]\n  say \"hi\" \\ there\n";
    let renderer = LlvmTextRenderer::new().locations(Default::default(), listing.into());
    let ir = renderer.render(&linear, Some("listed")).expect("renders").code;
    let want = r#"!DIFile(filename: "kernel.tk", directory: "", source: "mma a\C2\B7b [steady]\0A  say \22hi\22 \5C there\0A")"#;
    assert!(ir.contains(want), "{ir}");
    assert!(!LlvmTextRenderer::new().render(&linear, Some("listed")).unwrap().code.contains("!DIFile"));
}

/// `count` loops one after another, each storing through its own counter:
/// one loop ID node apiece on AMD.
fn sequential_loops_linear(count: usize) -> std::sync::Arc<UOp> {
    let stores = (0..count)
        .map(|i| {
            let bound = UOp::const_(DType::Int32, ConstValue::Int(24));
            let range = UOp::range_axis_dtype(bound, AxisId::Renumbered(i), AxisType::Loop, DType::Int32);
            let out = UOp::index().buffer(UOp::param(0, 24, DType::Float32, None)).indices(vec![range.clone()]);
            let value = UOp::const_(DType::Float32, ConstValue::Float(i as f64));
            out.call().unwrap().store(value).end(smallvec::smallvec![range])
        })
        .collect();
    UOp::linear(svod_schedule::linearize_with_cfg(UOp::sink(stores)).into())
}

/// Every node `i` of `linear` located on line `i / 3 + 1`, in column 1
/// where `i` is odd and none where even (some share a location), the pairs
/// inserted in `order`.
fn every_node_located(
    linear: &std::sync::Arc<UOp>,
    order: impl Fn(Vec<(u64, crate::llvm::Location)>) -> Vec<(u64, crate::llvm::Location)>,
) -> std::collections::HashMap<u64, crate::llvm::Location> {
    let nodes = linear.op().sources();
    let at = nodes
        .iter()
        .enumerate()
        .map(|(i, u)| (u.id, crate::llvm::Location { line: i as u32 / 3 + 1, column: i as u32 % 2 }));
    order(at.collect()).into_iter().collect()
}

fn located_render(
    linear: &std::sync::Arc<UOp>,
    locations: std::collections::HashMap<u64, crate::llvm::Location>,
) -> crate::RenderedKernel {
    let rolled: Vec<u64> =
        linear.op().sources().iter().filter(|u| matches!(u.op(), Op::Range(..))).map(|u| u.id).collect();
    let renderer = LlvmTextRenderer::new().rolled(rolled).locations(locations, "listing\n".into());
    renderer.render(linear, Some("located")).expect("renders")
}

/// The numbered nodes a module defines, by id.
fn metadata_nodes(ir: &str) -> std::collections::HashMap<usize, &str> {
    let mut nodes = std::collections::HashMap::new();
    for line in ir.lines().filter(|l| l.starts_with('!')) {
        let Some((id, node)) = line[1..].split_once(" = ") else { continue };
        let Ok(id) = id.parse::<usize>() else { continue };
        assert!(nodes.insert(id, node).is_none(), "!{id} defined twice:\n{ir}");
    }
    nodes
}

/// Every instruction a located operation renders carries `!dbg` naming a
/// `!DILocation` of its line and column under the kernel's subprogram, and
/// nothing else does: no label, and no operation left unlocated.
#[test]
fn every_located_instruction_carries_its_location() {
    let linear = nested_loops_linear();
    let mut locations = every_node_located(&linear, |at| at);
    let unlocated = linear.op().sources().iter().find(|u| matches!(u.op(), Op::Store(_))).expect("a store").id;
    locations.remove(&unlocated);
    let rendered = located_render(&linear, locations.clone());
    let ir = &rendered.code;
    let nodes = metadata_nodes(ir);
    let define = ir.lines().find(|l| l.starts_with("define ")).expect("a define");
    let subprogram = define.rsplit_once(" !dbg !").and_then(|(_, sp)| sp.strip_suffix(" {")).expect("a subprogram");
    assert!(nodes[&subprogram.parse::<usize>().unwrap()].starts_with("distinct !DISubprogram("), "{ir}");
    let body: Vec<&str> = ir.lines().skip_while(|l| !l.starts_with("define ")).skip(1).collect();
    let mut seen = 0;
    for op in rendered.operations.iter().filter(|op| !op.lines.is_empty()) {
        for line in op.lines.iter().flat_map(|l| l.split('\n')) {
            let label = line.trim().is_empty() || line.ends_with(':');
            let found: Vec<&str> = body.iter().copied().filter(|l| l.starts_with(line)).collect();
            assert!(!found.is_empty(), "`{line}` not in\n{ir}");
            match locations.get(&op.uop_id) {
                Some(at) if !label => {
                    let want = format!("!DILocation(line: {}, column: {}, scope: !{subprogram})", at.line, at.column);
                    let located = found.iter().any(|l| {
                        l.strip_prefix(line)
                            .and_then(|rest| rest.strip_prefix(", !dbg !"))
                            .and_then(|id| nodes.get(&id.parse::<usize>().ok()?))
                            .is_some_and(|node| *node == want)
                    });
                    assert!(located, "`{line}` of {} not at {at:?}:\n{ir}", op.op);
                    seen += 1;
                }
                _ => assert!(found.iter().any(|l| !l.contains("!dbg")), "`{line}` of {} located:\n{ir}", op.op),
            }
        }
    }
    assert!(seen > 10, "{ir}");
    assert_llvm_ir_assembles(ir);
}

/// The debug nodes follow the renderer's own, however many loops number
/// those: every id is defined once, every reference resolves, and the
/// locations are one node per line and column.
#[test_case::test_case(1; "one loop")]
#[test_case::test_case(300; "three hundred loops")]
fn debug_metadata_never_meets_the_loop_metadata(loops: usize) {
    let linear = sequential_loops_linear(loops);
    let ir = located_render(&linear, every_node_located(&linear, |at| at)).code;
    let nodes = metadata_nodes(&ir);
    assert_eq!(nodes.values().filter(|n| n.starts_with("distinct !{")).count(), loops, "a loop ID a loop");
    let mut ids: Vec<usize> = nodes.keys().copied().collect();
    ids.sort_unstable();
    assert_eq!(ids, (0..ids.len()).collect::<Vec<_>>(), "numbered densely from !0");
    let first_debug = nodes.iter().filter(|(_, n)| n.contains("!DI")).map(|(id, _)| *id).min().unwrap();
    assert!(
        nodes.iter().filter(|(_, n)| !n.contains("!DI") && !n.contains("Version")).all(|(id, _)| *id < first_debug)
    );
    let references = ir.split('!').skip(1).filter_map(|s| {
        let digits: String = s.chars().take_while(char::is_ascii_digit).collect();
        digits.parse::<usize>().ok()
    });
    for id in references {
        assert!(nodes.contains_key(&id), "!{id} referenced, never defined");
    }
    let locations: Vec<&&str> = nodes.values().filter(|n| n.starts_with("!DILocation(")).collect();
    assert_eq!(
        locations.len(),
        locations.iter().collect::<std::collections::HashSet<_>>().len(),
        "one node a location"
    );
    assert_llvm_ir_assembles(&ir);
}

/// A located render is the same text whatever order its locations were
/// gathered in.
#[test]
fn a_located_render_is_deterministic() {
    let linear = sequential_loops_linear(8);
    let forward = located_render(&linear, every_node_located(&linear, |at| at)).code;
    for _ in 0..4 {
        let reversed = every_node_located(&linear, |mut at| {
            at.reverse();
            at
        });
        assert_eq!(located_render(&linear, reversed).code, forward);
    }
}

#[test_case::test_case("  %v1 = add i32 %v0, 1", true; "assignment")]
#[test_case::test_case("  br label %loop_latch_0, !llvm.loop !3", true; "back edge")]
#[test_case::test_case("  call void asm sideeffect \"s_nop 0 ; done:\", \"\"()", true; "asm with a colon")]
#[test_case::test_case("  store float 1.0, ptr %v2", true; "store")]
#[test_case::test_case("loop_body_0:", false; "loop label")]
#[test_case::test_case("v12_entry:", false; "block label")]
#[test_case::test_case("  ; a comment", false; "comment")]
#[test_case::test_case("", false; "blank")]
fn an_instruction_is_what_is_no_label_comment_or_blank(line: &str, instruction: bool) {
    assert_eq!(crate::llvm::text::is_instruction(line), instruction);
}

/// A void custom statement whose dep is directly a parameter's INDEX reads and
/// writes that parameter: the program's `outs` and `ins` hold it, and it counts
/// as an output.
#[test]
fn a_custom_statement_on_an_index_writes_its_parameter() {
    let buffer = |slot| UOp::param(slot, 4, DType::Int32, None);
    let at = |slot| UOp::index().buffer(buffer(slot)).indices(vec![slotted_var("row", 3)]).call().unwrap();
    let read = UOp::load().index(at(1)).call();
    let add = UOp::custom(
        smallvec::smallvec![at(0), read],
        "atomicrmw add ptr {0}, i32 {1} monotonic".to_string(),
        DType::Void,
    );
    let sink = UOp::sink(vec![add.clone()]);
    let info = svod_ir::ProgramInfo::from_sink(&sink, svod_dtype::DeviceSpec::cpu());
    assert_eq!(info.outs, vec![0]);
    assert_eq!(info.ins, vec![0, 1]);
    let nodes = sink.toposort();
    assert!(crate::common::is_output_buffer(&buffer(0), &nodes));
    assert!(!crate::common::is_output_buffer(&buffer(1), &nodes));
    let linear = UOp::linear(svod_schedule::linearize_with_cfg(sink).into());
    let rendered = LlvmTextRenderer::new().render(&linear, Some("adds")).unwrap();
    assert!(rendered.code.contains("atomicrmw add ptr"), "{}", rendered.code);
}

/// No other custom statement names memory: an address behind `specific_ptr`'s
/// cast, or a statement ordering itself after a load or a store.
#[test]
fn a_custom_statement_elsewhere_writes_nothing() {
    use crate::llvm::common::gpu::specific_ptr;
    let param = |slot| UOp::param(slot, 16, DType::Int32, None);
    let at = |buf: std::sync::Arc<UOp>| UOp::index().buffer(buf).indices(vec![slotted_var("row", 3)]).call().unwrap();
    let local = UOp::committed_buffer(0, 16, DType::Int32, AddrSpace::Local);
    let copy = UOp::custom(
        smallvec::smallvec![specific_ptr(&at(local), AddrSpace::Local), specific_ptr(&at(param(0)), AddrSpace::Global)],
        "call void @copy(ptr addrspace(3) {0}, ptr addrspace(1) {1})".to_string(),
        DType::Void,
    );
    let sink = UOp::sink(vec![copy]);
    let info = svod_ir::ProgramInfo::from_sink(&sink, svod_dtype::DeviceSpec::cpu());
    assert!(info.outs.is_empty(), "a copy's source is no output: {:?}", info.outs);

    let load = UOp::load().index(at(param(0))).call();
    let ordered = UOp::custom(smallvec::smallvec![load], "call void @after()".to_string(), DType::Void);
    let info = svod_ir::ProgramInfo::from_sink(&UOp::sink(vec![ordered]), svod_dtype::DeviceSpec::cpu());
    assert!(info.outs.is_empty(), "a statement after a load: {:?}", info.outs);

    let valued = UOp::custom(smallvec::smallvec![at(param(0))], "load i32, ptr {0}".to_string(), DType::Int32);
    let info = svod_ir::ProgramInfo::from_sink(&UOp::sink(vec![valued]), svod_dtype::DeviceSpec::cpu());
    assert!(info.outs.is_empty(), "a value is no statement: {:?}", info.outs);
}

#[test]
fn custom_hoists_declares_and_fn_attrs() {
    let param = UOp::param(0, 4, DType::Int32, None);
    let at = UOp::index().buffer(param).indices(vec![UOp::const_(DType::Int32, ConstValue::Int(0))]).call().unwrap();
    let c1 = UOp::custom(
        smallvec::smallvec![at.clone()],
        concat!(
            "declare void @svod.ext.op(ptr)\n",
            "; fn_attr: \"no-builtins\"\n",
            "; fn_attr: vscale_range(4,4)\n",
            "call void @svod.ext.op(ptr {0})",
        )
        .to_string(),
        DType::Void,
    );
    let c2 = UOp::custom(
        smallvec::smallvec![at],
        concat!("declare void @svod.ext.op(ptr)\n", "; fn_attr: \"no-builtins\"\n", "call void @svod.ext.op(ptr {0})",)
            .to_string(),
        DType::Void,
    );
    let rendered = render_linearized(UOp::sink(vec![c1, c2]), "custom_hoist");
    assert_eq!(rendered.code.matches("declare void @svod.ext.op(ptr)").count(), 1, "{}", rendered.code);
    assert!(rendered.code.contains("\"no-builtins\""), "{}", rendered.code);
    assert!(rendered.code.contains("vscale_range(4,4)"), "{}", rendered.code);
    assert!(!rendered.code.contains("; fn_attr:"), "{}", rendered.code);

    let at2 = UOp::index()
        .buffer(UOp::param(0, 4, DType::Int32, None))
        .indices(vec![UOp::const_(DType::Int32, ConstValue::Int(0))])
        .call()
        .unwrap();
    let helper = concat!(
        "; module_begin\n",
        "define internal void @svod.helper(ptr %p) noinline nounwind {{\n",
        "entry:\n",
        "  ret void\n",
        "}}\n",
        "; module_end\n",
        "call void @svod.helper(ptr {0})",
    );
    let m1 = UOp::custom(smallvec::smallvec![at2.clone()], helper.to_string(), DType::Void)
        .rtag(Some(smallvec::smallvec![1]));
    let m2 = UOp::custom(smallvec::smallvec![at2], helper.to_string(), DType::Void).rtag(Some(smallvec::smallvec![2]));
    let rendered_m = render_linearized(UOp::sink(vec![m1, m2]), "custom_module_hoist");
    assert_eq!(rendered_m.code.matches("define internal void @svod.helper(").count(), 1, "{}", rendered_m.code);
    assert_eq!(rendered_m.code.matches("call void @svod.helper(").count(), 2, "{}", rendered_m.code);
    assert!(!rendered_m.code.contains("; module_begin") && !rendered_m.code.contains("; module_end"));
}

#[test]
fn vector_integer_max_abs_neg_not_sign_emit_valid_vector_ir() {
    use svod_ir::UnaryOp;

    let a_buf = UOp::param(1, 8, DType::Int32, None);
    let b_buf = UOp::param(2, 8, DType::Int32, None);
    let a = UOp::load().index(shrink4(a_buf, DType::Int32)).call();
    let b = UOp::load().index(shrink4(b_buf, DType::Int32)).call();

    let max_v = UOp::new(Op::Binary(BinaryOp::Max, a.clone(), b), DType::Int32);
    let abs_v = UOp::new(Op::Unary(UnaryOp::Abs, a.clone()), DType::Int32);
    let neg_v = UOp::new(Op::Unary(UnaryOp::Neg, a.clone()), DType::Int32);
    let not_v = UOp::new(Op::Unary(UnaryOp::Not, a.clone()), DType::Int32);
    let sign_v = UOp::new(Op::Unary(UnaryOp::Sign, a), DType::Int32);

    let combined = UOp::new(
        Op::Binary(
            BinaryOp::Add,
            UOp::new(Op::Binary(BinaryOp::Add, max_v, abs_v), DType::Int32),
            UOp::new(
                Op::Binary(BinaryOp::Add, neg_v, UOp::new(Op::Binary(BinaryOp::Add, not_v, sign_v), DType::Int32)),
                DType::Int32,
            ),
        ),
        DType::Int32,
    );
    let out = shrink4(UOp::param(0, 8, DType::Int32, None), DType::Int32);
    let rendered = render_linearized(UOp::sink(vec![out.store(combined)]), "vec_int_ops");

    assert!(rendered.code.contains("select <4 x i1>"), "vector int Max must select on <4 x i1>:\n{}", rendered.code);
    assert!(
        rendered.code.contains("declare <4 x i32> @llvm.abs.v4i32(<4 x i32>, i1)"),
        "vector int Abs must declare @llvm.abs.v4i32:\n{}",
        rendered.code
    );
    assert!(
        rendered.code.contains("sub <4 x i32> zeroinitializer,"),
        "vector int Neg must subtract from zeroinitializer:\n{}",
        rendered.code
    );
    assert!(
        !rendered.code.contains("xor <4 x i32> %") || rendered.code.contains(".splat"),
        "vector int Not must xor with a splatted vector:\n{}",
        rendered.code
    );
    assert!(rendered.code.contains("zext <4 x i1>"), "vector int Sign must zext <4 x i1>:\n{}", rendered.code);
    assert_llvm_ir_assembles(&rendered.code);
}

#[test]
fn bf16_vector_mem_uses_i16_bitcast_on_cpu() {
    let src = UOp::param(1, 8, DType::BFloat16, None);
    let dst = UOp::param(0, 8, DType::BFloat16, None);
    let load = UOp::load().index(shrink4(src, DType::BFloat16)).call();
    let store = shrink4(dst, DType::BFloat16).store(load);
    let ir = render_linearized(UOp::sink(vec![store]), "bf16_mem").code;

    assert!(ir.contains("load <4 x i16>"), "bf16 vector load must use <4 x i16>:\n{ir}");
    assert!(ir.contains("bitcast <4 x i16>"), "bf16 vector load must bitcast <4 x i16>:\n{ir}");
    assert!(ir.contains("store <4 x i16>"), "bf16 vector store must use <4 x i16>:\n{ir}");
    assert_llvm_ir_assembles(&ir);
}

#[test]
fn cpu_postprocess_restores_reassoc_only_for_f32_and_f64_add_and_fmuladd() {
    use svod_ir::TernaryOp;

    let render_for = |dtype: DType| {
        let idx = UOp::const_(DType::Int32, ConstValue::Int(0));
        let load = |slot| {
            let p = UOp::param(slot, 1, dtype.clone(), None);
            UOp::load().index(UOp::index().buffer(p).indices(vec![idx.clone()]).call().unwrap()).call()
        };
        let a = load(1);
        let b = load(2);
        let c = load(3);
        let add = UOp::new(Op::Binary(BinaryOp::Add, a.clone(), b.clone()), dtype.clone());
        let mul = UOp::new(Op::Binary(BinaryOp::Mul, a.clone(), b.clone()), dtype.clone());
        let fma = UOp::new(Op::Ternary(TernaryOp::MulAcc, add, mul, c), dtype.clone());
        let out = UOp::index().buffer(UOp::param(0, 1, dtype, None)).indices(vec![idx]).call().unwrap();
        render_linearized(UOp::sink(vec![out.store(fma)]), "k").code
    };

    let f32_ir = render_for(DType::Float32);
    assert!(f32_ir.contains("fadd reassoc nsz arcp contract afn float"), "{f32_ir}");
    assert!(f32_ir.contains("call reassoc float @llvm.fmuladd.f32("), "{f32_ir}");
    assert!(f32_ir.contains("fmul nsz arcp contract afn float"), "fmul must stay non-reassoc:\n{f32_ir}");
    assert!(!f32_ir.contains("fmul reassoc"), "fmul must never get reassoc:\n{f32_ir}");
    assert_llvm_ir_assembles(&f32_ir);

    let f64_ir = render_for(DType::Float64);
    assert!(f64_ir.contains("fadd reassoc nsz arcp contract afn double"), "{f64_ir}");
    assert!(f64_ir.contains("call reassoc double @llvm.fmuladd.f64("), "{f64_ir}");
    assert!(!f64_ir.contains("fmul reassoc"), "{f64_ir}");

    let f16_ir = render_for(DType::Float16);
    assert!(!f16_ir.contains("reassoc"), "half must NEVER get reassoc:\n{f16_ir}");

    let bf16_ir = render_for(DType::BFloat16);
    assert!(!bf16_ir.contains("reassoc"), "bfloat must NEVER get reassoc:\n{bf16_ir}");
}
