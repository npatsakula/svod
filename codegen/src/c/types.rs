//! C type mapping and constant rendering for the C-family codegen backend.
//!
//! Dialect-specific spellings are delegated to [`CDialectHooks`]; the legacy
//! [`CDialect`]-accepting helpers forward through `CDialect: CDialectHooks`.

use std::collections::BTreeSet;
use std::sync::Arc;

use svod_dtype::{AddrSpace, DType, ScalarDType, cast::committed_float_bits};

use super::dialect::{CDialect, CDialectHooks, ClangDialect};
pub use super::metal::reject_unsupported_metal_dtypes;
use crate::common::value_width;
use svod_ir::{ConstValue, UOp};

/// Convert a scalar dtype to its C / MSL type name.
pub fn c_scalar(s: ScalarDType, dialect: CDialect) -> &'static str {
    dialect.scalar_type(s)
}

/// Convert a DType to its C type string using open dialect hooks.
pub fn c_dtype_with(dtype: &DType, dialect: &dyn CDialectHooks) -> String {
    match dtype {
        DType::Scalar(s) => dialect.scalar_type(*s).to_string(),
        DType::Vector { scalar, count } => format!("{}{}", dialect.vector_base_type(*scalar), count),
        DType::Ptr { base, .. } => format!("{}*", c_dtype_with(base, dialect)),
        DType::Image { .. } => "void*".to_string(),
    }
}

/// Convert a DType to its C type string.
///
/// For vectors, returns the vector type name (e.g. `float4`). For pointers,
/// returns the unqualified `T*`; use [`pointer_type`] where the address space
/// matters.
pub fn c_dtype(dtype: &DType, dialect: CDialect) -> String {
    c_dtype_with(dtype, &dialect)
}

/// Pointer type to `elem` in `addrspace` using open dialect hooks.
pub fn pointer_type_with(elem: &DType, addrspace: Option<AddrSpace>, dialect: &dyn CDialectHooks) -> String {
    format!("{}{}*", dialect.addr_qualifier(addrspace), c_dtype_with(elem, dialect))
}

/// Pointer type to `elem` in `addrspace`: `T*` for C, `device T*` etc. for MSL.
pub fn pointer_type(elem: &DType, addrspace: Option<AddrSpace>, dialect: CDialect) -> String {
    pointer_type_with(elem, addrspace, &dialect)
}

/// Render a constant value as a C literal using open dialect hooks.
pub fn c_const_with(val: &ConstValue, dtype: &DType, dialect: &dyn CDialectHooks) -> String {
    let (ll, ull) = dialect.int64_suffixes();
    match val {
        ConstValue::Invalid => panic!("Invalid reached C constant rendering"),
        ConstValue::Bool(b) => if *b { "1" } else { "0" }.to_string(),
        ConstValue::Int(i) => match dtype.base() {
            ScalarDType::Int64 | ScalarDType::Index => format!("{i}{ll}"),
            ScalarDType::UInt64 => format!("{}{ull}", *i as u64),
            _ => i.to_string(),
        },
        ConstValue::UInt(u) => match dtype.base() {
            ScalarDType::UInt64 => format!("{u}{ull}"),
            ScalarDType::UInt32 => format!("{u}u"),
            _ => u.to_string(),
        },
        ConstValue::Float(f) => c_float(*f, dtype, dialect),
    }
}

/// Render a constant value as a C literal.
pub fn c_const(val: &ConstValue, dtype: &DType, dialect: CDialect) -> String {
    c_const_with(val, dtype, &dialect)
}

/// Render a float constant as a C literal.
fn c_float(f: f64, dtype: &DType, dialect: &dyn CDialectHooks) -> String {
    let base = dtype.base();

    if base.is_fp8() {
        return committed_float_bits(f, base).expect("FP8 constant was committed by IR construction").to_string();
    }

    if f.is_nan() {
        return dialect.nan_literal(base);
    }

    if f.is_infinite() {
        return dialect.inf_literal(base, f.is_sign_negative());
    }

    match base {
        ScalarDType::Float32 => {
            let f32_val = f as f32;
            if f32_val == 0.0 && f.is_sign_negative() {
                "-0.0f".to_string()
            } else if f32_val.fract() == 0.0 && f32_val.abs() < 1e15 {
                format!("{:.1}f", f32_val)
            } else {
                format!("{:e}f", f32_val)
            }
        }
        ScalarDType::Float64 => {
            if f == 0.0 && f.is_sign_negative() {
                "-0.0".to_string()
            } else if f.fract() == 0.0 && f.abs() < 1e15 {
                format!("{:.1}", f)
            } else {
                format!("{:e}", f)
            }
        }
        ScalarDType::Float16 | ScalarDType::BFloat16 => {
            format!("(({}){}f)", dialect.scalar_type(base), format_f32_literal(f as f32))
        }
        _ => format!("{:e}f", f as f32),
    }
}

/// Format an f32 value as a simple literal.
fn format_f32_literal(f: f32) -> String {
    if f.fract() == 0.0 && f.abs() < 1e15 { format!("{:.1}", f) } else { format!("{:e}", f) }
}

/// Render a vector constant using open dialect hooks.
pub fn c_vconst_with(values: &[ConstValue], dtype: &DType, dialect: &dyn CDialectHooks) -> String {
    let scalar_dtype = dtype.scalar_dtype();
    let elements: Vec<String> = values.iter().map(|v| c_const_with(v, &scalar_dtype, dialect)).collect();
    dialect.vector_literal(&c_dtype_with(dtype, dialect), &elements.join(", "))
}

/// Render a vector constant: a C compound literal or an MSL constructor call.
pub fn c_vconst(values: &[ConstValue], dtype: &DType, dialect: CDialect) -> String {
    c_vconst_with(values, dtype, &dialect)
}

/// `(float4){a, b}` in C; `float4(a, b)` in MSL.
pub fn vector_literal(vector_type: &str, elements: &str, dialect: CDialect) -> String {
    dialect.vector_literal(vector_type, elements)
}

/// Collect all vector types used in the linearized instruction stream
/// and return the necessary clang typedef declarations (MSL vectors are
/// native, so this is Clang-only).
pub fn collect_vector_typedefs(nodes: &[Arc<UOp>]) -> Vec<String> {
    let dialect = ClangDialect;
    let mut seen = BTreeSet::new();

    for node in nodes {
        collect_vec_dtype(&node.dtype(), &mut seen);
        // Grouped memory keeps a scalar dtype and carries its lane count in
        // shape. Only LOAD and STACK synthesize a shape-derived C vector type
        // after devectorization; probing control-flow shapes can recurse
        // through RANGE/END dependencies.
        let count = value_width(node);
        if count > 1 && node.dtype().base() != ScalarDType::Void && !matches!(node.dtype(), DType::Ptr { .. }) {
            seen.insert((node.dtype().base(), count));
        }
        // Also check child dtypes for cases where vectors appear as operands
        for child in node.op().children() {
            collect_vec_dtype(&child.dtype(), &mut seen);
        }
    }

    seen.into_iter()
        .map(|(scalar, count)| {
            // Bool can't be used as ext_vector_type base; store as unsigned char
            let storage_scalar =
                if scalar == ScalarDType::Bool { "unsigned char" } else { dialect.scalar_type(scalar) };
            let vec_name = format!("{}{}", dialect.vector_base_type(scalar), count);
            let bytes = scalar.bytes() * count;
            let alignment = if scalar == ScalarDType::Bool { 1 } else { 1usize << bytes.ilog2() };
            format!(
                "typedef {storage_scalar} {vec_name} __attribute__((aligned({alignment}),ext_vector_type({count})));",
            )
        })
        .collect()
}

fn collect_vec_dtype(dtype: &DType, seen: &mut BTreeSet<(ScalarDType, usize)>) {
    match dtype {
        DType::Vector { scalar, count } => {
            seen.insert((*scalar, *count));
        }
        DType::Ptr { base, .. } => collect_vec_dtype(base, seen),
        _ => {}
    }
}

/// Math builtins with a C-family spelling in both dialects.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MathFn {
    Sqrt,
    Fma,
    Fmod,
    Fmax,
    Fmin,
    Pow,
    Fabs,
    Exp,
    Exp2,
    Log,
    Log2,
    Sin,
    Cos,
    Tan,
    Floor,
    Ceil,
    Trunc,
    Rint,
    Erf,
}

impl MathFn {
    pub fn stem(self) -> &'static str {
        match self {
            MathFn::Sqrt => "sqrt",
            MathFn::Fma => "fma",
            MathFn::Fmod => "fmod",
            MathFn::Fmax => "fmax",
            MathFn::Fmin => "fmin",
            MathFn::Pow => "pow",
            MathFn::Fabs => "fabs",
            MathFn::Exp => "exp",
            MathFn::Exp2 => "exp2",
            MathFn::Log => "log",
            MathFn::Log2 => "log2",
            MathFn::Sin => "sin",
            MathFn::Cos => "cos",
            MathFn::Tan => "tan",
            MathFn::Floor => "floor",
            MathFn::Ceil => "ceil",
            MathFn::Trunc => "trunc",
            MathFn::Rint => "rint",
            MathFn::Erf => "erf",
        }
    }
}

/// `__builtin_{stem}f` (f32/half/bfloat) or `__builtin_{stem}` (f64) for
/// clang; the overloaded `metal::` function for MSL, where only `sin` takes the
/// `precise::` spelling (tinygrad parity; everything else is IEEE under
/// `-fno-fast-math`).
pub fn math_fn(f: MathFn, dtype: &DType, dialect: CDialect) -> String {
    dialect.math_fn(f, dtype)
}

/// Get the identity element for a reduce operation as a C literal using open dialect hooks.
pub fn c_reduce_identity_with(op: svod_ir::ReduceOp, dtype: &DType, dialect: &dyn CDialectHooks) -> String {
    use svod_ir::ReduceOp;
    let is_f64 = matches!(dtype.base(), ScalarDType::Float64);
    let inf = dialect.reduce_inf_literal(dtype);
    let (ll, ull) = dialect.int64_suffixes();
    match op {
        ReduceOp::Add => {
            if dtype.is_float() {
                if is_f64 { "0.0" } else { "0.0f" }.to_string()
            } else {
                "0".to_string()
            }
        }
        ReduceOp::Mul => {
            if dtype.is_float() {
                if is_f64 { "1.0" } else { "1.0f" }.to_string()
            } else {
                "1".to_string()
            }
        }
        ReduceOp::Max => {
            if dtype.is_float() {
                format!("-{inf}")
            } else if dtype.is_signed() {
                match dtype.base() {
                    ScalarDType::Int64 | ScalarDType::Index => format!("{}{ll}", i64::MIN),
                    ScalarDType::Int32 => format!("{}", i32::MIN),
                    ScalarDType::Int16 => format!("{}", i16::MIN),
                    ScalarDType::Int8 => format!("{}", i8::MIN),
                    _ => "0".to_string(),
                }
            } else {
                "0".to_string()
            }
        }
        ReduceOp::Min => {
            if dtype.is_float() {
                inf
            } else if dtype.is_signed() {
                match dtype.base() {
                    ScalarDType::Int64 | ScalarDType::Index => format!("{}{ll}", i64::MAX),
                    ScalarDType::Int32 => format!("{}", i32::MAX),
                    ScalarDType::Int16 => format!("{}", i16::MAX),
                    ScalarDType::Int8 => format!("{}", i8::MAX),
                    _ => "0".to_string(),
                }
            } else {
                match dtype.base() {
                    ScalarDType::UInt64 => format!("{}{ull}", u64::MAX),
                    ScalarDType::UInt32 => format!("{}u", u32::MAX),
                    ScalarDType::UInt16 => format!("{}", u16::MAX),
                    ScalarDType::UInt8 => format!("{}", u8::MAX),
                    _ => "0".to_string(),
                }
            }
        }
    }
}

/// Get the identity element for a reduce operation as a C literal.
pub fn c_reduce_identity(op: svod_ir::ReduceOp, dtype: &DType, dialect: CDialect) -> String {
    c_reduce_identity_with(op, dtype, &dialect)
}

/// Get the C cast expression for converting between types using open dialect hooks.
pub fn c_cast_with(val: &str, from: &DType, to: &DType, dialect: &dyn CDialectHooks) -> String {
    let to_str = c_dtype_with(to, dialect);
    // Pointer-to-integer casts go through the pointer-width integer type.
    if matches!(from, DType::Ptr { .. }) && !matches!(to, DType::Ptr { .. }) {
        let word = dialect.ptr_int_type();
        return format!("({to_str})({word}){val}");
    }
    format!("({to_str}){val}")
}

/// Get the C cast expression for converting between types.
pub fn c_cast(val: &str, from: &DType, to: &DType, dialect: CDialect) -> String {
    c_cast_with(val, from, to, &dialect)
}
