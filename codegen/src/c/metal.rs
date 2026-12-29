//! Metal-only pieces of the C-family renderer: SPECIAL launch axes and the
//! simdgroup-matrix lowering of WMMA.

use std::collections::BTreeMap;
use std::sync::Arc;

use svod_dtype::{AddrSpace, DType, MetalFamily, ScalarDType};
use svod_ir::{Op, UOp, WmmaMetadata, ops};

use super::dialect::CDialectHooks;
use super::ops::CContext;
use super::types::MathFn;
use crate::common::{shaped_dtype, value_width};
use crate::{Error, Result};

/// Metal Shading Language dialect implementing [`CDialectHooks`].
#[derive(Debug, Clone, Copy, Default)]
pub struct MetalDialect {
    pub family: Option<MetalFamily>,
}

impl MetalDialect {
    pub const fn new() -> Self {
        Self { family: None }
    }

    pub const fn for_family(family: MetalFamily) -> Self {
        Self { family: Some(family) }
    }
}

/// MSL has no `double` and no fp8 storage type, and only 2/3/4-lane vectors.
pub fn reject_unsupported_metal_dtypes(nodes: &[Arc<UOp>]) -> Result<()> {
    for node in nodes {
        let dtype = node.dtype();
        let base = dtype.base();
        if base == ScalarDType::Float64 {
            return Err(Error::TypeError {
                reason: format!("Metal renderer does not support Float64 on uop {}; MSL has no double type", node.id),
            });
        }
        if base.is_fp8() {
            return Err(Error::TypeError {
                reason: format!("Metal renderer does not support {base:?} on uop {}; MSL has no fp8 type", node.id),
            });
        }
        // An empty STACK has width 0 and renders nothing.
        let width = value_width(node);
        if width > 4 {
            return Err(Error::TypeError {
                reason: format!(
                    "Metal renderer supports only 2-, 3- and 4-component vectors; got {width} lanes on uop {}",
                    node.id
                ),
            });
        }
    }
    Ok(())
}

impl CDialectHooks for MetalDialect {
    fn backend_name(&self) -> &str {
        "metal"
    }

    fn addr_qualifier(&self, addrspace: Option<AddrSpace>) -> &'static str {
        match addrspace {
            Some(AddrSpace::Global | AddrSpace::Swizzled { .. }) => "device ",
            Some(AddrSpace::Local) => "threadgroup ",
            Some(AddrSpace::Reg) | None => "thread ",
        }
    }

    fn scalar_type(&self, s: ScalarDType) -> &'static str {
        match s {
            ScalarDType::WeakInt | ScalarDType::WeakFloat => panic!("weak dtype reached MSL rendering"),
            ScalarDType::Bool => "bool",
            ScalarDType::Int8 => "char",
            ScalarDType::UInt8 => "uchar",
            ScalarDType::Int16 => "short",
            ScalarDType::UInt16 => "ushort",
            ScalarDType::Int32 => "int",
            ScalarDType::UInt32 => "uint",
            ScalarDType::Int64 | ScalarDType::Index => "long",
            ScalarDType::UInt64 => "ulong",
            ScalarDType::Float16 => "half",
            ScalarDType::BFloat16 => "bfloat",
            ScalarDType::Float32 => "float",
            ScalarDType::Void => "void",
            ScalarDType::Float64
            | ScalarDType::FP8E4M3
            | ScalarDType::FP8E5M2
            | ScalarDType::FP8E4M3FNUZ
            | ScalarDType::FP8E5M2FNUZ => {
                panic!("{s:?} reached MSL rendering; reject_unsupported_metal_dtypes must run first")
            }
        }
    }

    fn int64_suffixes(&self) -> (&'static str, &'static str) {
        ("L", "UL")
    }

    fn ptr_int_type(&self) -> &'static str {
        "long"
    }

    fn nan_literal(&self, base: ScalarDType) -> String {
        match base {
            ScalarDType::Float16 => "((half)NAN)".to_string(),
            ScalarDType::BFloat16 => "((bfloat)NAN)".to_string(),
            _ => "NAN".to_string(),
        }
    }

    fn inf_literal(&self, base: ScalarDType, negative: bool) -> String {
        let sign = if negative { "-" } else { "" };
        match base {
            ScalarDType::Float16 => format!("((half){sign}INFINITY)"),
            ScalarDType::BFloat16 => format!("((bfloat){sign}INFINITY)"),
            _ => format!("{sign}INFINITY"),
        }
    }

    fn reduce_inf_literal(&self, _dtype: &DType) -> String {
        "INFINITY".to_string()
    }

    fn vector_literal(&self, vector_type: &str, elements: &str) -> String {
        format!("{vector_type}({elements})")
    }

    fn math_fn(&self, f: MathFn, _dtype: &DType) -> String {
        if f == MathFn::Sin { "precise::sin".to_string() } else { f.stem().to_string() }
    }

    fn bitcast_expr(&self, to_type: &str, from_type: &str, src: &str) -> String {
        format!("as_type<{to_type}>(({from_type})({src}))")
    }

    fn promote_bf16_math_arg(&self) -> bool {
        true
    }

    fn int_pow_fn(&self) -> (&'static str, &'static str) {
        ("float", "pow")
    }

    fn validate_nodes(&self, nodes: &[Arc<UOp>]) -> Result<()> {
        crate::common::reject_unsupported_fnuz(nodes, "Metal")?;
        reject_unsupported_metal_dtypes(nodes)
    }

    fn emit_prefix(&self, nodes: &[Arc<UOp>], code_lines: &mut Vec<String>) {
        code_lines.push("#include <metal_stdlib>".to_string());
        code_lines.push("using namespace metal;".to_string());
        code_lines.push(String::new());
        for helper in wmma_helper_prefix(nodes) {
            code_lines.push(helper);
            code_lines.push(String::new());
        }
    }

    fn format_buffer_param(&self, volatile: bool, elem_type: &str, name: &str) -> String {
        let volatile = if volatile { "volatile " } else { "" };
        format!("{volatile}device {elem_type}* {name}")
    }

    fn format_scalar_param(&self, scalar_type: &str, name: &str) -> String {
        format!("constant {scalar_type}& {name}")
    }

    fn format_kernel_signature(&self, kernel_name: &str, params: &mut Vec<String>) -> String {
        // Launch ids are not ABI params: appended after the PARAM list so
        // positional buffer indices stay equal to slots.
        params.push("uint3 gid [[threadgroup_position_in_grid]]".to_string());
        params.push("uint3 lid [[thread_position_in_threadgroup]]".to_string());
        format!("kernel void {kernel_name}({}) {{", params.join(", "))
    }

    fn format_local_buffer(&self, base_type: &str, name: &str, size: usize) -> String {
        format!("  threadgroup __attribute__((aligned(16))) {base_type} {name}[{size}];")
    }

    fn render_special(&self, uop: &Arc<UOp>, name: &str, ctx: &mut CContext, kernel: &mut Vec<String>) -> Option<()> {
        render_special(uop, name, ctx, kernel)
    }

    fn render_barrier(&self, uop: &Arc<UOp>, ctx: &mut CContext, kernel: &mut Vec<String>) -> Option<()> {
        let indent = ctx.indent();
        kernel.push(format!("{indent}threadgroup_barrier(mem_flags::mem_threadgroup);"));
        ctx.register(uop.id, String::new());
        Some(())
    }

    fn render_wmma(
        &self,
        uop: &Arc<UOp>,
        a: &Arc<UOp>,
        b: &Arc<UOp>,
        c: &Arc<UOp>,
        metadata: &WmmaMetadata,
        ctx: &mut CContext,
        kernel: &mut Vec<String>,
    ) -> Option<()> {
        render_wmma(uop, a, b, c, metadata, ctx, kernel)
    }

    fn target_arch(&self) -> Option<String> {
        self.family.map(|family| family.to_string())
    }

    fn optimizer_spec(&self) -> Option<svod_device::OptimizerSpec> {
        let renderer = match self.family {
            Some(family) => svod_schedule::OptimizerRenderer::for_metal_family(family),
            None => svod_schedule::OptimizerRenderer::metal(),
        };
        Some(renderer.to_spec(true))
    }
}

/// Parse a SPECIAL axis name: `'g'/'l'/'i'` prefix + 0/1/2 axis suffix. Same
/// grammar as `crate::llvm::amd`; the producer is `ProgramSpec::special_launch_axis`.
fn parse_special_axis(name: &str) -> Option<(char, u8)> {
    let prefix = name.chars().next()?;
    if !matches!(prefix, 'g' | 'l' | 'i') {
        return None;
    }
    let suffix_start = name.rfind(|c: char| !c.is_ascii_digit()).map(|i| i + 1).unwrap_or(0);
    if suffix_start == name.len() {
        return None;
    }
    let axis: u8 = name[suffix_start..].parse().ok()?;
    (axis < 3).then_some((prefix, axis))
}

const AXIS_LETTERS: [char; 3] = ['x', 'y', 'z'];

/// `gidx*` reads the threadgroup position, `lidx*` the thread position in the
/// threadgroup. `idx*` (NOLOCALS) also reads the threadgroup position:
/// `ProgramInfo::from_sink` drops `local_size` for the `i` prefix and the
/// runtime dispatches one thread per threadgroup, so the group index is the
/// flat global index (same lowering as AMD). The value is declared with the IR
/// dtype so index arithmetic stays signed — `gid`/`lid` are `uint3`.
pub(super) fn render_special(uop: &Arc<UOp>, name: &str, ctx: &mut CContext, kernel: &mut Vec<String>) -> Option<()> {
    let Some((kind, axis)) = parse_special_axis(name) else {
        ctx.set_invalid_graph(format!("Metal renderer: malformed SPECIAL axis name {name:?}"));
        return None;
    };
    let dim = AXIS_LETTERS[axis as usize];
    let expr = if kind == 'l' { format!("lid.{dim}") } else { format!("gid.{dim}") };
    ctx.emit_named(uop, expr, name.to_string(), &uop.dtype(), kernel);
    Some(())
}

const SIMDGROUP_DIMS: (usize, usize, usize) = (8, 8, 8);
const SIMDGROUP_THREADS: usize = 32;

/// `D = __WMMA_8_8_8_<in>_<out>(a, b, c)` over the helper from
/// [`wmma_helper_prefix`]; every operand is the 2-element per-thread fragment
/// of an 8x8 simdgroup matrix.
pub(super) fn render_wmma(
    uop: &Arc<UOp>,
    a: &Arc<UOp>,
    b: &Arc<UOp>,
    c: &Arc<UOp>,
    metadata: &WmmaMetadata,
    ctx: &mut CContext,
    kernel: &mut Vec<String>,
) -> Option<()> {
    if metadata.dims != SIMDGROUP_DIMS || metadata.threads != SIMDGROUP_THREADS {
        ctx.set_invalid_graph(format!(
            "Metal renderer: only the 8x8x8/32-thread simdgroup matrix exists; got dims={:?} threads={}",
            metadata.dims, metadata.threads
        ));
        return None;
    }
    for (label, operand) in [("a", a), ("b", b), ("c", c)] {
        let width = shaped_dtype(operand).vcount();
        if width != 2 {
            ctx.set_invalid_graph(format!(
                "Metal WMMA operand {label} on uop {} must be 2-wide (elements_per_thread=(2,2,2)), got {width}",
                uop.id
            ));
            return None;
        }
    }
    let expr = format!("__{}({}, {}, {})", metadata.name, ctx.get(a), ctx.get(b), ctx.get(c));
    let dtype = shaped_dtype(uop);
    ctx.emit_expr_dtype(uop, expr, "wmma", kernel, &dtype, false);
    Some(())
}

/// One helper per distinct WMMA shape/dtype pair, in name order.
pub(super) fn wmma_helper_prefix(nodes: &[Arc<UOp>]) -> Vec<String> {
    let mut helpers = BTreeMap::new();
    for node in nodes {
        if let Op::Wmma(ops::Wmma { metadata, .. }) = node.op() {
            helpers.entry(metadata.name.clone()).or_insert_with(|| wmma_helper(metadata));
        }
    }
    helpers.into_values().collect()
}

fn wmma_helper(metadata: &WmmaMetadata) -> String {
    let dialect = MetalDialect::new();
    let inp = dialect.scalar_type(metadata.dtype_in.base());
    let out = dialect.scalar_type(metadata.dtype_out.base());
    let name = &metadata.name;
    format!(
        "{out}2 __{name}({inp}2 a, {inp}2 b, {out}2 c){{\n\
         \x20 simdgroup_{inp}8x8 mat_a, mat_b; simdgroup_{out}8x8 mat_c;\n\
         \x20 mat_a.thread_elements()[0] = a[0]; mat_b.thread_elements()[0] = b[0]; mat_c.thread_elements()[0] = c[0];\n\
         \x20 mat_a.thread_elements()[1] = a[1]; mat_b.thread_elements()[1] = b[1]; mat_c.thread_elements()[1] = c[1];\n\
         \x20 simdgroup_multiply_accumulate(mat_c, mat_a, mat_b, mat_c);\n\
         \x20 return {out}2(mat_c.thread_elements()[0], mat_c.thread_elements()[1]);\n\
         }}"
    )
}

// ── Cross-lane builders ───────────────────────────────────────────────────────
//
// The MSL analog of `llvm::nvptx::ops::shfl_*`. MSL's `simd_*` are overloaded
// functions in `metal_stdlib` (already included by the prelude), so unlike the
// AMD `ds_bpermute` path there is no declaration to hoist, no i32 round-trip and
// no lane-address arithmetic — the whole lowering is the call text. These build
// `Op::Custom` (a typed SSA binding), never `Op::CustomI`: a `CustomI` is spliced
// once per consumer, and re-evaluating a cross-lane op per use is a convergence
// hazard, not just a redundant instruction.

/// MSL's `simd_*` overload set covers the 32-bit-and-narrower scalars and their
/// vectors; there is **no 64-bit overload** (`long`/`ulong` fail to compile,
/// verified on Apple9). NVPTX's `shfl` has the same width limit and splits a 64-bit
/// value through two 32-bit exchanges; nothing in tk shuffles 64 bits (reduces carry
/// f32 values and Int32 indices), so rather than carry an unexercised split this
/// rejects the width at the builder, turning an opaque MSL compile failure into a
/// precise one. A caller that needs it splits at the call site — the same place
/// NVPTX's would have to.
fn reject_64_bit(op: &str, dtype: &svod_dtype::DType) {
    assert!(
        dtype.bytes() <= 4,
        "Metal `{op}`: MSL has no 64-bit cross-lane overload, got {dtype:?} — split through two 32-bit halves"
    );
}

/// `simd_shuffle(value, lane)` — read `value` from `lane` of the SIMD group.
///
/// # Panics
/// Panics on a value wider than 32 bits (see `reject_64_bit`).
pub fn simd_shuffle(value: &Arc<UOp>, lane: &Arc<UOp>) -> Arc<UOp> {
    let dtype = value.dtype();
    reject_64_bit("simd_shuffle", &dtype);
    UOp::custom(smallvec::smallvec![value.clone(), lane.clone()], "simd_shuffle({0}, (ushort)({1}))".to_string(), dtype)
}

/// `simd_shuffle_xor(value, mask)` — the butterfly exchange with lane `L ^ mask`.
///
/// # Panics
/// Panics on a value wider than 32 bits (see `reject_64_bit`).
pub fn simd_shuffle_xor(value: &Arc<UOp>, mask: &Arc<UOp>) -> Arc<UOp> {
    let dtype = value.dtype();
    reject_64_bit("simd_shuffle_xor", &dtype);
    UOp::custom(
        smallvec::smallvec![value.clone(), mask.clone()],
        "simd_shuffle_xor({0}, (ushort)({1}))".to_string(),
        dtype,
    )
}

/// `simdgroup_barrier(mem_flags::mem_threadgroup)` — the SIMD-group-scoped fence,
/// cheaper than the threadgroup barrier `Op::Barrier` lowers to.
pub fn simdgroup_barrier(deps: smallvec::SmallVec<[Arc<UOp>; 4]>) -> Arc<UOp> {
    UOp::custom(deps, "simdgroup_barrier(mem_flags::mem_threadgroup)".to_string(), svod_dtype::DType::Void)
}
