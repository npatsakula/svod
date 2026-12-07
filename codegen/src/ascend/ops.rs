//! Scalar Ascend C operation rendering.
//!
//! This is also the fallback for every kernel the vector planner does not
//! recognize, and it renders the scalar arithmetic around a recognized tile
//! loop (`codegen/src/ascend/plan.rs`).

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use svod_dtype::{DType, ScalarDType};
use svod_ir::{BinaryOp, Op, ReduceOp, TernaryOp, UOp, UnaryOp, ops};

use super::types::{ascend_dtype, pointer_type, reduce_identity};
use crate::common::shaped_dtype;

pub struct AscendContext {
    names: HashMap<u64, String>,
    ref_counts: HashMap<u64, usize>,
    counter: usize,
    depth: usize,
    pending_reduces: HashMap<u64, String>,
    scope_escaping: HashSet<u64>,
    pub hoisted_declarations: Vec<String>,
    pending_error: Option<crate::Error>,
}

impl AscendContext {
    pub fn new(ref_counts: HashMap<u64, usize>, scope_escaping: HashSet<u64>) -> Self {
        Self {
            names: HashMap::new(),
            ref_counts,
            counter: 0,
            depth: 1,
            pending_reduces: HashMap::new(),
            scope_escaping,
            hoisted_declarations: Vec::new(),
            pending_error: None,
        }
    }

    pub fn get(&self, uop: &Arc<UOp>) -> &str {
        self.names
            .get(&uop.id)
            .map(String::as_str)
            .unwrap_or_else(|| panic!("UOp {} ({}) not in Ascend context", uop.id, uop.op().as_ref()))
    }

    pub fn register(&mut self, id: u64, expression: String) {
        self.names.insert(id, expression);
    }

    pub fn take_error(&mut self) -> Option<crate::Error> {
        self.pending_error.take()
    }

    fn set_invalid_graph(&mut self, reason: impl Into<String>) {
        if self.pending_error.is_none() {
            self.pending_error = Some(crate::Error::InvalidGraph { reason: reason.into() });
        }
    }

    fn set_unsupported_op(&mut self, op: impl Into<String>) {
        if self.pending_error.is_none() {
            self.pending_error = Some(crate::Error::UnsupportedOp { op: op.into() });
        }
    }

    fn should_inline(&self, id: u64) -> bool {
        self.ref_counts.get(&id).copied().unwrap_or(0) <= 1
    }

    fn next_name(&mut self, prefix: &str) -> String {
        let name = format!("{}{}", prefix, self.counter);
        self.counter += 1;
        name
    }

    pub(super) fn indent(&self) -> String {
        "  ".repeat(self.depth)
    }

    pub(super) fn push_indent(&mut self) {
        self.depth += 1;
    }

    pub(super) fn pop_indent(&mut self) {
        self.depth = self.depth.saturating_sub(1);
    }

    fn emit_expr(&mut self, uop: &Arc<UOp>, expression: String, prefix: &str, kernel: &mut Vec<String>) {
        if self.should_inline(uop.id) {
            self.register(uop.id, expression);
        } else {
            let dtype = shaped_dtype(uop);
            let name = self.next_name(prefix);
            self.emit_named(uop, expression, name, &dtype, kernel);
        }
    }

    fn emit_materialized(
        &mut self,
        uop: &Arc<UOp>,
        expression: String,
        prefix: &str,
        kernel: &mut Vec<String>,
        allow_inline: bool,
    ) {
        if allow_inline && self.should_inline(uop.id) {
            self.register(uop.id, expression);
        } else {
            let dtype = shaped_dtype(uop);
            let name = self.next_name(prefix);
            self.emit_named(uop, expression, name, &dtype, kernel);
        }
    }

    fn emit_named(
        &mut self,
        uop: &Arc<UOp>,
        expression: String,
        name: String,
        dtype: &DType,
        kernel: &mut Vec<String>,
    ) {
        let dtype = ascend_dtype(dtype).expect("validated Ascend scalar dtype");
        let indent = self.indent();
        if self.scope_escaping.contains(&uop.id) {
            self.hoisted_declarations.push(format!("  {dtype} {name};"));
            kernel.push(format!("{indent}{name} = {expression};"));
        } else {
            kernel.push(format!("{indent}{dtype} {name} = {expression};"));
        }
        self.register(uop.id, name);
    }

    fn emit_address(&mut self, uop: &Arc<UOp>, expression: String, kernel: &mut Vec<String>) {
        if !self.scope_escaping.contains(&uop.id) {
            self.register(uop.id, expression);
            return;
        }
        let dtype = uop.dtype();
        let element = match &dtype {
            DType::Ptr { base, .. } => base.as_ref(),
            other => other,
        };
        let declared = pointer_type(element, uop.addrspace()).expect("validated Ascend address");
        let name = self.next_name("bidx");
        let indent = self.indent();
        self.hoisted_declarations.push(format!("  {declared} {name};"));
        kernel.push(format!("{indent}{name} = {expression};"));
        self.register(uop.id, name);
    }
}

pub fn render_uop(uop: &Arc<UOp>, ctx: &mut AscendContext, kernel: &mut Vec<String>) -> Option<()> {
    match uop.op() {
        Op::Const(_)
        | Op::Param(..)
        | Op::DefineVar(..)
        | Op::Noop
        | Op::Sink(..)
        | Op::Group(..)
        | Op::Unique(_)
        | Op::Call(..) => None,

        Op::Special(ops::Special { name, .. }) => {
            if !matches!(name.as_str(), "gidx0" | "idx0") {
                ctx.set_invalid_graph(format!(
                    "Ascend renderer supports only SPECIAL gidx0/idx0 for 1D SPMD, got {name:?}"
                ));
                return None;
            }
            let dtype = uop.dtype();
            ctx.emit_named(uop, "(int32_t)block_idx".into(), name.clone(), &dtype, kernel);
            Some(())
        }

        Op::Buffer(ops::Buffer { arg, .. }) if arg.addrspace == Some(svod_ir::AddrSpace::Reg) => {
            let dtype = ascend_dtype(&arg.dtype).expect("validated register buffer dtype");
            let size = uop.buffer_size().unwrap_or(1);
            let name = ctx.next_name("reg");
            let indent = ctx.indent();
            kernel.push(format!("{indent}{dtype} {name}[{size}];"));
            ctx.register(uop.id, name);
            Some(())
        }
        Op::Buffer(..) => None,

        Op::Index(ops::Index { buffer, indices, .. }) => {
            let buffer_name = ctx.get(buffer).to_string();
            if indices.is_empty() {
                ctx.emit_address(uop, buffer_name, kernel);
                return Some(());
            }
            if indices.len() != 1 {
                ctx.set_invalid_graph(format!(
                    "Ascend renderer requires linearized INDEX (single-axis), found {} indices on uop {}",
                    indices.len(),
                    uop.id
                ));
                return None;
            }
            let index = ctx.get(&indices[0]);
            let expression = if buffer.addrspace().is_none() {
                format!("({buffer_name})[{index}]")
            } else {
                format!("{buffer_name} + {index}")
            };
            ctx.emit_address(uop, expression, kernel);
            Some(())
        }

        Op::Shrink(ops::Shrink { src, offsets, .. }) => {
            let expression = format!("{} + {}", ctx.get(src), ctx.get(offsets));
            ctx.emit_address(uop, expression, kernel);
            Some(())
        }

        Op::Load(ops::Load { index, alt, gate }) => {
            if alt.is_some() != gate.is_some() {
                ctx.set_invalid_graph(format!("LOAD on uop {} must have either neither or both alt and gate", uop.id));
                return None;
            }
            if let (Some(alt), Some(gate)) = (alt, gate)
                && (gate.dtype() != DType::Bool || alt.dtype() != uop.dtype())
            {
                ctx.set_invalid_graph(format!("gated LOAD on uop {} has incompatible alt/gate dtypes", uop.id));
                return None;
            }
            let address = ctx.get(index).to_string();
            let dereference = format!("*({address})");
            let expression = match (alt, gate) {
                (None, None) => dereference,
                (Some(alt), Some(gate)) => format!("({} ? {dereference} : {})", ctx.get(gate), ctx.get(alt)),
                _ => unreachable!(),
            };
            ctx.emit_materialized(uop, expression, "val", kernel, index.addrspace() == Some(svod_ir::AddrSpace::Reg));
            Some(())
        }

        Op::Store(ops::Store { index, value, gate }) => {
            if gate.is_some() {
                ctx.set_invalid_graph(format!(
                    "gated STORE on uop {} reached Ascend codegen; linear cleanup must rewrite it to IF/STORE/ENDIF",
                    uop.id
                ));
                return None;
            }
            let indent = ctx.indent();
            kernel.push(format!("{indent}*({}) = {};", ctx.get(index), ctx.get(value)));
            Some(())
        }

        Op::Binary(op, lhs, rhs) => {
            let left = ctx.get(lhs).to_string();
            let right = ctx.get(rhs).to_string();
            let Some(expression) = render_binary(*op, &left, &right, &lhs.dtype()) else {
                ctx.set_unsupported_op(format!("Ascend {op:?}"));
                return None;
            };
            if *op == BinaryOp::Max && lhs.dtype().is_float() {
                ctx.emit_materialized(uop, expression, "alu", kernel, false);
            } else {
                ctx.emit_expr(uop, expression, "alu", kernel);
            }
            Some(())
        }

        Op::Unary(op, src) => {
            let source = ctx.get(src).to_string();
            let Some(expression) = render_unary(*op, &source, &src.dtype()) else {
                ctx.set_unsupported_op(format!("Ascend {op:?}; apply the renderer decomposition first"));
                return None;
            };
            ctx.emit_expr(uop, expression, "alu", kernel);
            Some(())
        }

        Op::Ternary(TernaryOp::Where, condition, true_value, false_value) => {
            let expression = format!("({} ? {} : {})", ctx.get(condition), ctx.get(true_value), ctx.get(false_value));
            ctx.emit_materialized(uop, expression, "alu", kernel, false);
            Some(())
        }

        Op::Ternary(TernaryOp::MulAcc, a, b, c) => {
            let expression = narrow_int(format!("(({} * {}) + {})", ctx.get(a), ctx.get(b), ctx.get(c)), &a.dtype());
            ctx.emit_expr(uop, expression, "alu", kernel);
            Some(())
        }

        Op::Cast(ops::Cast { src, dtype }) => {
            let source = ctx.get(src).to_string();
            if is_address_value(src) {
                let element = match dtype {
                    DType::Ptr { base, .. } => base.as_ref(),
                    other => other,
                };
                let pointer = pointer_type(element, uop.addrspace()).expect("validated Ascend pointer cast");
                ctx.emit_address(uop, format!("(({pointer})({source}))"), kernel);
                return Some(());
            }
            let target = ascend_dtype(dtype).expect("validated Ascend cast dtype");
            let expression = if src.dtype() == DType::Bool && (dtype.is_int() || dtype.is_float()) {
                if dtype.base() == ScalarDType::Float32 {
                    format!("({source} ? 1.0f : 0.0f)")
                } else {
                    format!("({source} ? ({target})1 : ({target})0)")
                }
            } else if src.dtype().is_float() && dtype.base() == ScalarDType::UInt64 {
                let high = format!("(int64_t)({source} * 9.3132257e-10f)");
                format!(
                    "(({source} >= 2147483648.0f) ? (((uint64_t){high} << 30) + (uint64_t)(int64_t)({source} - ((float){high} * 1073741824.0f))) : (uint64_t)(int64_t){source})"
                )
            } else if src.dtype().is_float() && dtype.is_unsigned() {
                format!("({target})(int64_t){source}")
            } else if src.dtype().base() == ScalarDType::UInt64 && dtype.is_float() {
                format!(
                    "((({source} >> 63) != 0) ? ((float)(int64_t)({source} & 9223372036854775807ULL) + 9223372036854775808.0f) : (float)(int64_t){source})"
                )
            } else if src.dtype().is_unsigned() && dtype.is_float() {
                format!("(float)(int64_t){source}")
            } else {
                format!("({target}){source}")
            };
            ctx.emit_materialized(uop, expression, "cast", kernel, true);
            Some(())
        }

        Op::BitCast(ops::BitCast { src, dtype }) => {
            let source = ctx.get(src).to_string();
            let from = ascend_dtype(&src.dtype()).expect("validated Ascend bitcast source");
            let to = ascend_dtype(dtype).expect("validated Ascend bitcast target");
            if from == to {
                ctx.register(uop.id, source);
            } else {
                ctx.emit_expr(uop, format!("__builtin_bit_cast({to}, ({from})({source}))"), "cast", kernel);
            }
            Some(())
        }

        Op::Stack(ops::Stack { sources }) => {
            if sources.is_empty() || uop.dtype() == DType::Void {
                ctx.register(uop.id, String::new());
                return None;
            }
            let source = ctx.get(&sources[0]).to_string();
            if matches!(uop.dtype(), DType::Ptr { .. }) {
                ctx.emit_address(uop, source, kernel);
            } else {
                ctx.register(uop.id, source);
            }
            Some(())
        }

        Op::Reshape(ops::Reshape { src, .. }) | Op::Detach(ops::Detach { src }) | Op::Precast(ops::Precast { src }) => {
            let source = ctx.get(src).to_string();
            ctx.register(uop.id, source);
            Some(())
        }

        Op::Range(ops::Range { end, axis_id, .. }) => {
            let end = ctx.get(end).to_string();
            let name = format!("ridx{}", axis_id.name());
            let dtype = ascend_dtype(&uop.dtype()).expect("validated Ascend range dtype");
            let indent = ctx.indent();
            kernel.push(format!("{indent}for ({dtype} {name} = 0; {name} < {end}; {name}++) {{"));
            ctx.register(uop.id, name);
            ctx.push_indent();
            Some(())
        }

        Op::End(ops::End { ranges, .. }) => {
            for range in ranges {
                if matches!(range.op(), Op::Range(..)) {
                    ctx.pop_indent();
                    kernel.push(format!("{}}}", ctx.indent()));
                }
            }
            for (reduce_id, accumulator) in std::mem::take(&mut ctx.pending_reduces) {
                ctx.register(reduce_id, accumulator);
            }
            Some(())
        }

        Op::Reduce(ops::Reduce { src, ranges, reduce_op, .. }) => {
            let source = ctx.get(src).to_string();
            if ranges.is_empty() {
                ctx.register(uop.id, source);
                return Some(());
            }
            let accumulator = ctx.get(uop).to_string();
            let indent = ctx.indent();
            let statement = match reduce_op {
                ReduceOp::Add => format!("{accumulator} += {source};"),
                ReduceOp::Mul => format!("{accumulator} *= {source};"),
                ReduceOp::Max => {
                    format!("{accumulator} = {};", extreme_value(&accumulator, &source, &uop.dtype(), true))
                }
                ReduceOp::Min => {
                    format!("{accumulator} = {};", extreme_value(&accumulator, &source, &uop.dtype(), false))
                }
            };
            kernel.push(format!("{indent}{statement}"));
            ctx.pending_reduces.insert(uop.id, accumulator);
            Some(())
        }

        Op::After(ops::After { passthrough, .. }) => {
            let source = ctx.get(passthrough).to_string();
            ctx.register(uop.id, source);
            None
        }

        Op::Bind(ops::Bind { var, value }) => {
            let value = ctx.get(value).to_string();
            ctx.register(var.id, value);
            None
        }

        Op::If(ops::If { condition, .. }) => {
            let condition = ctx.get(condition).to_string();
            kernel.push(format!("{}if ({condition}) {{", ctx.indent()));
            ctx.push_indent();
            Some(())
        }

        Op::EndIf(..) => {
            ctx.pop_indent();
            kernel.push(format!("{}}}", ctx.indent()));
            Some(())
        }

        op => {
            ctx.set_unsupported_op(format!("Ascend {}", op.as_ref()));
            None
        }
    }
}

fn extreme_value(left: &str, right: &str, dtype: &DType, maximum: bool) -> String {
    let comparison = if maximum { ">" } else { "<" };
    let select = format!("({left} {comparison} {right} ? {left} : {right})");
    if dtype.base() == ScalarDType::Float32 {
        format!("({right} != {right} ? {left} : ({left} != {left} ? {right} : {select}))")
    } else {
        select
    }
}

fn render_binary(op: BinaryOp, left: &str, right: &str, dtype: &DType) -> Option<String> {
    let expression = match op {
        BinaryOp::Add => narrow_int(format!("({left} + {right})"), dtype),
        BinaryOp::Sub => narrow_int(format!("({left} - {right})"), dtype),
        BinaryOp::Mul => narrow_int(format!("({left} * {right})"), dtype),
        BinaryOp::Fdiv => format!("({left} / {right})"),
        BinaryOp::CDiv if !dtype.is_float() => narrow_int(format!("({left} / {right})"), dtype),
        BinaryOp::CMod if !dtype.is_float() => narrow_int(format!("({left} % {right})"), dtype),
        BinaryOp::Max => narrow_int(extreme_value(left, right, dtype, true), dtype),
        BinaryOp::Lt => format!("({left} < {right})"),
        BinaryOp::Le => format!("({left} <= {right})"),
        BinaryOp::Gt => format!("({left} > {right})"),
        BinaryOp::Ge => format!("({left} >= {right})"),
        BinaryOp::Eq => format!("({left} == {right})"),
        BinaryOp::Ne => format!("({left} != {right})"),
        BinaryOp::And => narrow_int(format!("({left} & {right})"), dtype),
        BinaryOp::Or => narrow_int(format!("({left} | {right})"), dtype),
        BinaryOp::Xor => narrow_int(format!("({left} ^ {right})"), dtype),
        BinaryOp::Shl => narrow_int(format!("({left} << {right})"), dtype),
        BinaryOp::Shr => narrow_int(format!("({left} >> {right})"), dtype),
        BinaryOp::FloorDiv
        | BinaryOp::FloorMod
        | BinaryOp::CDiv
        | BinaryOp::CMod
        | BinaryOp::Pow
        | BinaryOp::Threefry => return None,
    };
    Some(expression)
}

fn render_unary(op: UnaryOp, source: &str, dtype: &DType) -> Option<String> {
    let float = dtype.base() == ScalarDType::Float32;
    let zero = if float { "0.0f" } else { "0" };
    let expression = match op {
        UnaryOp::Neg => narrow_int(format!("(-{source})"), dtype),
        UnaryOp::Not if dtype.is_bool() => format!("(!{source})"),
        UnaryOp::Not if dtype.is_int() => narrow_int(format!("(~{source})"), dtype),
        UnaryOp::Abs => narrow_int(format!("({source} < {zero} ? -{source} : {source})"), dtype),
        UnaryOp::Reciprocal if float => format!("(1.0f / {source})"),
        UnaryOp::Sign if float => format!("(({source} > 0.0f) - ({source} < 0.0f))"),
        UnaryOp::Sign if dtype.is_int() => format!("(({source} > 0) - ({source} < 0))"),
        UnaryOp::Square => narrow_int(format!("({source} * {source})"), dtype),
        _ => return None,
    };
    Some(expression)
}

fn narrow_int(expression: String, dtype: &DType) -> String {
    if matches!(dtype.base(), ScalarDType::Int8 | ScalarDType::UInt8 | ScalarDType::Int16 | ScalarDType::UInt16) {
        format!("(({}){expression})", ascend_dtype(dtype).expect("validated narrow integer dtype"))
    } else {
        expression
    }
}

fn is_address_value(uop: &Arc<UOp>) -> bool {
    match uop.op() {
        Op::Param(ops::Param { arg, .. }) | Op::Buffer(ops::Buffer { arg, .. }) => arg.addrspace.is_some(),
        Op::Slice(..) => true,
        Op::Index(ops::Index { buffer, .. }) => is_address_value(buffer),
        Op::Shrink(ops::Shrink { src, .. })
        | Op::Cast(ops::Cast { src, .. })
        | Op::After(ops::After { passthrough: src, .. })
        | Op::Precast(ops::Precast { src }) => is_address_value(src),
        _ => false,
    }
}

pub fn reduce_declaration(uop: &Arc<UOp>, reduce_op: ReduceOp) -> crate::Result<String> {
    let dtype = uop.dtype();
    Ok(format!("  {} acc{} = {};", ascend_dtype(&dtype)?, uop.id, reduce_identity(reduce_op, &dtype)?))
}
