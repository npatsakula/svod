//! C dialect selection and open extension hooks for the C-family renderer.
//!
//! [`CDialectHooks`] captures every point where a C-family language (clang C,
//! Metal Shading Language, or an out-of-tree C-like accelerator dialect)
//! diverges from the shared [`super::CRenderer`] emitter.

use std::sync::Arc;

use svod_dtype::{AddrSpace, DType, ScalarDType};
use svod_ir::{UOp, WmmaMetadata};

use super::ops::CContext;
use super::types::{MathFn, collect_vector_typedefs};
use crate::Result;

/// Open dialect hooks for [`super::CRenderer`].
///
/// Built-in [`ClangDialect`] and [`super::metal::MetalDialect`] implement this
/// trait, and external backend crates (e.g. an extracted `svod-metal` crate)
/// can supply their own C-family dialect via [`super::CRenderer::with_hooks`].
pub trait CDialectHooks: Send + Sync {
    /// Short backend name (e.g. `"clang"`, `"metal"`).
    fn backend_name(&self) -> &str;

    /// Pointer address-space qualifier prefix (e.g. `""` in C, `"device "` /
    /// `"threadgroup "` / `"thread "` in MSL).
    fn addr_qualifier(&self, _addrspace: Option<AddrSpace>) -> &'static str {
        ""
    }

    /// Scalar type spelling for `s`.
    fn scalar_type(&self, s: ScalarDType) -> &'static str;

    /// Space-free identifier base for vector type names (e.g. `uchar4`, `llong2`).
    fn vector_base_type(&self, s: ScalarDType) -> &'static str {
        self.scalar_type(s)
    }

    /// Signed and unsigned 64-bit integer literal suffixes (e.g. `("LL", "ULL")`
    /// in C, `("L", "UL")` in MSL).
    fn int64_suffixes(&self) -> (&'static str, &'static str) {
        ("LL", "ULL")
    }

    /// Pointer-width integer type name used for pointer-to-integer casts.
    fn ptr_int_type(&self) -> &'static str {
        "long long"
    }

    /// NaN float literal for `base`.
    fn nan_literal(&self, base: ScalarDType) -> String;

    /// Infinity float literal for `base` (negated when `negative` is true).
    fn inf_literal(&self, base: ScalarDType, negative: bool) -> String;

    /// Positive infinity expression used as float reduce identity (`Max`/`Min`).
    fn reduce_inf_literal(&self, dtype: &DType) -> String;

    /// Vector literal constructor (e.g. `(float4){a, b}` in C, `float4(a, b)` in MSL).
    fn vector_literal(&self, vector_type: &str, elements: &str) -> String;

    /// Math builtin/overload spelling for `f` at `dtype`.
    fn math_fn(&self, f: MathFn, dtype: &DType) -> String;

    /// Bitcast expression from `from_type` to `to_type`.
    fn bitcast_expr(&self, to_type: &str, from_type: &str, src: &str) -> String;

    /// Whether bf16 math arguments must be explicitly promoted to `(float)`.
    fn promote_bf16_math_arg(&self) -> bool {
        false
    }

    /// Wide float type and pow function used to evaluate integer `BinaryOp::Pow`.
    fn int_pow_fn(&self) -> (&'static str, &'static str) {
        ("double", "__builtin_pow")
    }

    /// Validate linearized nodes before emission (reject unsupported dtypes, etc.).
    fn validate_nodes(&self, nodes: &[Arc<UOp>]) -> Result<()>;

    /// Emit file-level includes, typedefs, and helper definitions before the kernel.
    fn emit_prefix(&self, nodes: &[Arc<UOp>], code_lines: &mut Vec<String>);

    /// Format a storage pointer kernel parameter.
    fn format_buffer_param(&self, volatile: bool, elem_type: &str, name: &str) -> String;

    /// Format a scalar kernel parameter.
    fn format_scalar_param(&self, scalar_type: &str, name: &str) -> String;

    /// Format the kernel entry-point signature line (may append dialect-specific
    /// implicit parameters such as launch-id attributes to `params`).
    fn format_kernel_signature(&self, kernel_name: &str, params: &mut Vec<String>) -> String;

    /// Format a local/workgroup buffer declaration inside the kernel.
    fn format_local_buffer(&self, base_type: &str, name: &str, size: usize) -> String;

    /// Render a `SPECIAL` launch-axis UOp. Defaults to reporting `UnsupportedOp`.
    fn render_special(&self, uop: &Arc<UOp>, _name: &str, ctx: &mut CContext, _kernel: &mut Vec<String>) -> Option<()> {
        ctx.set_unsupported_op(uop.op().as_ref());
        None
    }

    /// Render a `BARRIER` UOp. Defaults to a no-op (single-threaded C).
    fn render_barrier(&self, _uop: &Arc<UOp>, _ctx: &mut CContext, _kernel: &mut Vec<String>) -> Option<()> {
        None
    }

    /// Render a `WMMA` UOp. Defaults to reporting `UnsupportedOp`.
    #[allow(clippy::too_many_arguments)]
    fn render_wmma(
        &self,
        uop: &Arc<UOp>,
        _a: &Arc<UOp>,
        _b: &Arc<UOp>,
        _c: &Arc<UOp>,
        _metadata: &WmmaMetadata,
        ctx: &mut CContext,
        _kernel: &mut Vec<String>,
    ) -> Option<()> {
        ctx.set_unsupported_op(uop.op().as_ref());
        None
    }

    /// Opaque target architecture string for this dialect, if any.
    fn target_arch(&self) -> Option<String> {
        None
    }

    /// Pure-data optimizer specification for this dialect, if any.
    fn optimizer_spec(&self) -> Option<svod_device::OptimizerSpec> {
        None
    }
}

/// Clang C dialect (CPU).
#[derive(Debug, Clone, Copy, Default)]
pub struct ClangDialect;

fn clang_float_suffix(dtype: &DType) -> &'static str {
    if dtype.base() == ScalarDType::Float64 { "" } else { "f" }
}

impl CDialectHooks for ClangDialect {
    fn backend_name(&self) -> &str {
        "clang"
    }

    fn scalar_type(&self, s: ScalarDType) -> &'static str {
        match s {
            ScalarDType::WeakInt | ScalarDType::WeakFloat => panic!("weak dtype reached C rendering"),
            ScalarDType::Bool => "_Bool",
            ScalarDType::Int8 => "signed char",
            ScalarDType::UInt8 => "unsigned char",
            ScalarDType::Int16 => "short",
            ScalarDType::UInt16 => "unsigned short",
            ScalarDType::Int32 => "int",
            ScalarDType::UInt32 => "unsigned int",
            ScalarDType::Int64 | ScalarDType::Index => "long long",
            ScalarDType::UInt64 => "unsigned long long",
            ScalarDType::Float16 => "_Float16",
            ScalarDType::BFloat16 => "__bf16",
            ScalarDType::Float32 => "float",
            ScalarDType::Float64 => "double",
            ScalarDType::Void => "void",
            ScalarDType::FP8E4M3 | ScalarDType::FP8E5M2 => "unsigned char",
            ScalarDType::FP8E4M3FNUZ | ScalarDType::FP8E5M2FNUZ => panic!("FNUZ reached C rendering"),
        }
    }

    fn vector_base_type(&self, s: ScalarDType) -> &'static str {
        match s {
            ScalarDType::WeakInt | ScalarDType::WeakFloat => panic!("weak dtype reached C vector rendering"),
            ScalarDType::Bool => "bool",
            ScalarDType::Int8 => "schar",
            ScalarDType::UInt8 | ScalarDType::FP8E4M3 | ScalarDType::FP8E5M2 => "uchar",
            ScalarDType::FP8E4M3FNUZ | ScalarDType::FP8E5M2FNUZ => panic!("FNUZ reached C vector rendering"),
            ScalarDType::Int16 => "short",
            ScalarDType::UInt16 => "ushort",
            ScalarDType::Int32 => "int",
            ScalarDType::UInt32 => "uint",
            ScalarDType::Int64 | ScalarDType::Index => "llong",
            ScalarDType::UInt64 => "ullong",
            ScalarDType::Float16 => "half",
            ScalarDType::BFloat16 => "bhalf",
            ScalarDType::Float32 => "float",
            ScalarDType::Float64 => "double",
            ScalarDType::Void => "void",
        }
    }

    fn nan_literal(&self, base: ScalarDType) -> String {
        match base {
            ScalarDType::Float64 => "__builtin_nan(\"\")".to_string(),
            ScalarDType::Float16 => "((_Float16)__builtin_nanf(\"\"))".to_string(),
            _ => "__builtin_nanf(\"\")".to_string(),
        }
    }

    fn inf_literal(&self, base: ScalarDType, negative: bool) -> String {
        let sign = if negative { "-" } else { "" };
        match base {
            ScalarDType::Float64 => format!("{sign}__builtin_inf()"),
            ScalarDType::Float16 => format!("((_Float16){sign}__builtin_inff())"),
            _ => format!("{sign}__builtin_inff()"),
        }
    }

    fn reduce_inf_literal(&self, dtype: &DType) -> String {
        format!("__builtin_inf{}()", clang_float_suffix(dtype))
    }

    fn vector_literal(&self, vector_type: &str, elements: &str) -> String {
        format!("({vector_type}){{{elements}}}")
    }

    fn math_fn(&self, f: MathFn, dtype: &DType) -> String {
        format!("__builtin_{}{}", f.stem(), clang_float_suffix(dtype))
    }

    fn bitcast_expr(&self, to_type: &str, from_type: &str, src: &str) -> String {
        format!("__builtin_bit_cast({to_type}, ({from_type})({src}))")
    }

    fn validate_nodes(&self, nodes: &[Arc<UOp>]) -> Result<()> {
        crate::common::reject_unsupported_fnuz(nodes, "C")
    }

    fn emit_prefix(&self, nodes: &[Arc<UOp>], code_lines: &mut Vec<String>) {
        code_lines.push("#include <stdbool.h>".to_string());
        code_lines.push(String::new());

        let typedefs = collect_vector_typedefs(nodes);
        for td in &typedefs {
            code_lines.push(td.clone());
        }
        if !typedefs.is_empty() {
            code_lines.push(String::new());
        }
    }

    fn format_buffer_param(&self, volatile: bool, elem_type: &str, name: &str) -> String {
        let volatile = if volatile { "volatile " } else { "" };
        format!("{volatile}{elem_type}* restrict {name}")
    }

    fn format_scalar_param(&self, scalar_type: &str, name: &str) -> String {
        format!("const {scalar_type} {name}")
    }

    fn format_kernel_signature(&self, kernel_name: &str, params: &mut Vec<String>) -> String {
        format!("void {kernel_name}({}) {{", params.join(", "))
    }

    fn format_local_buffer(&self, base_type: &str, name: &str, size: usize) -> String {
        format!("  {base_type} {name}[{size}];")
    }

    fn optimizer_spec(&self) -> Option<svod_device::OptimizerSpec> {
        Some(svod_schedule::OptimizerRenderer::cpu().to_spec(false))
    }
}

/// Built-in C-family dialect selector (convenience enum forwarding to [`CDialectHooks`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum CDialect {
    #[default]
    Clang,
    Metal,
}

impl CDialect {
    pub fn is_metal(self) -> bool {
        matches!(self, Self::Metal)
    }

    /// Convert this built-in dialect into an open [`CDialectHooks`] object.
    pub fn into_hooks(self) -> Arc<dyn CDialectHooks> {
        match self {
            Self::Clang => Arc::new(ClangDialect),
            Self::Metal => Arc::new(super::metal::MetalDialect::new()),
        }
    }

    fn as_hooks(&self) -> &dyn CDialectHooks {
        static CLANG: ClangDialect = ClangDialect;
        static METAL: super::metal::MetalDialect = super::metal::MetalDialect::new();
        match self {
            Self::Clang => &CLANG,
            Self::Metal => &METAL,
        }
    }
}

impl CDialectHooks for CDialect {
    fn backend_name(&self) -> &str {
        self.as_hooks().backend_name()
    }
    fn addr_qualifier(&self, addrspace: Option<AddrSpace>) -> &'static str {
        self.as_hooks().addr_qualifier(addrspace)
    }
    fn scalar_type(&self, s: ScalarDType) -> &'static str {
        self.as_hooks().scalar_type(s)
    }
    fn vector_base_type(&self, s: ScalarDType) -> &'static str {
        self.as_hooks().vector_base_type(s)
    }
    fn int64_suffixes(&self) -> (&'static str, &'static str) {
        self.as_hooks().int64_suffixes()
    }
    fn ptr_int_type(&self) -> &'static str {
        self.as_hooks().ptr_int_type()
    }
    fn nan_literal(&self, base: ScalarDType) -> String {
        self.as_hooks().nan_literal(base)
    }
    fn inf_literal(&self, base: ScalarDType, negative: bool) -> String {
        self.as_hooks().inf_literal(base, negative)
    }
    fn reduce_inf_literal(&self, dtype: &DType) -> String {
        self.as_hooks().reduce_inf_literal(dtype)
    }
    fn vector_literal(&self, vector_type: &str, elements: &str) -> String {
        self.as_hooks().vector_literal(vector_type, elements)
    }
    fn math_fn(&self, f: MathFn, dtype: &DType) -> String {
        self.as_hooks().math_fn(f, dtype)
    }
    fn bitcast_expr(&self, to_type: &str, from_type: &str, src: &str) -> String {
        self.as_hooks().bitcast_expr(to_type, from_type, src)
    }
    fn promote_bf16_math_arg(&self) -> bool {
        self.as_hooks().promote_bf16_math_arg()
    }
    fn int_pow_fn(&self) -> (&'static str, &'static str) {
        self.as_hooks().int_pow_fn()
    }
    fn validate_nodes(&self, nodes: &[Arc<UOp>]) -> Result<()> {
        self.as_hooks().validate_nodes(nodes)
    }
    fn emit_prefix(&self, nodes: &[Arc<UOp>], code_lines: &mut Vec<String>) {
        self.as_hooks().emit_prefix(nodes, code_lines);
    }
    fn format_buffer_param(&self, volatile: bool, elem_type: &str, name: &str) -> String {
        self.as_hooks().format_buffer_param(volatile, elem_type, name)
    }
    fn format_scalar_param(&self, scalar_type: &str, name: &str) -> String {
        self.as_hooks().format_scalar_param(scalar_type, name)
    }
    fn format_kernel_signature(&self, kernel_name: &str, params: &mut Vec<String>) -> String {
        self.as_hooks().format_kernel_signature(kernel_name, params)
    }
    fn format_local_buffer(&self, base_type: &str, name: &str, size: usize) -> String {
        self.as_hooks().format_local_buffer(base_type, name, size)
    }
    fn render_special(&self, uop: &Arc<UOp>, name: &str, ctx: &mut CContext, kernel: &mut Vec<String>) -> Option<()> {
        self.as_hooks().render_special(uop, name, ctx, kernel)
    }
    fn render_barrier(&self, uop: &Arc<UOp>, ctx: &mut CContext, kernel: &mut Vec<String>) -> Option<()> {
        self.as_hooks().render_barrier(uop, ctx, kernel)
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
        self.as_hooks().render_wmma(uop, a, b, c, metadata, ctx, kernel)
    }
    fn target_arch(&self) -> Option<String> {
        self.as_hooks().target_arch()
    }
    fn optimizer_spec(&self) -> Option<svod_device::OptimizerSpec> {
        self.as_hooks().optimizer_spec()
    }
}

/// MSL pointer types carry their address space; C pointer types do not.
/// Returns `""` for Clang so every emitted C string is unchanged.
pub fn addr_qualifier(dialect: CDialect, addrspace: Option<AddrSpace>) -> &'static str {
    dialect.addr_qualifier(addrspace)
}
