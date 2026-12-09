//! Vector f32 elementwise regions: Ascend C for one recognized [`TiledRegion`].
//!
//! Every tile of the region runs the single-buffered dataflow
//!
//! ```text
//! MTE2: GM -> UB inputs      VECIN EnQue sets MTE2_V
//! V:    fused expression     DeQue waits MTE2_V; VECOUT EnQue sets V_MTE3
//! MTE3: UB output -> GM      DeQue waits V_MTE3; FreeTensor releases the slots
//! ```
//!
//! Non-root expression results use explicitly counted `TBuf` UB tiles. Vector
//! instructions in one pipe retain their program order, so those temporaries do
//! not need cross-pipe events. Ordinary `DataCopy` moves whole 32-byte blocks
//! only; the sub-32-byte tail is scalar and waits for the body's MTE3 drain.

use std::collections::HashMap;
use std::sync::Arc;

use svod_ir::{BinaryOp, Op, UOp, ops};

use super::ops::AscendContext;
use super::plan::{TileBase, TiledRegion, VECTOR_ALIGN, VectorOperation};

const ELEMENT: &str = "float";

fn input_queue(index: usize) -> String {
    format!("in_queue_{index}")
}

fn input_global(index: usize) -> String {
    format!("gm_input_{index}")
}

/// Kernel-scope declarations and the one-time UB allocation for `region`.
pub fn preamble(region: &TiledRegion) -> Vec<String> {
    let tile_bytes = region.plan.tile_elements as usize * std::mem::size_of::<f32>();
    let mut lines = vec![format!("  // svod-ascend-plan: {}", region.plan.identity())];
    for index in 0..region.inputs.len() {
        lines.push(format!("  AscendC::TQue<AscendC::QuePosition::VECIN, 1> {};", input_queue(index)));
    }
    lines.push("  AscendC::TQue<AscendC::QuePosition::VECOUT, 1> out_queue;".into());
    for index in 0..region.plan.operations.len() - 1 {
        lines.push(format!("  AscendC::TBuf<AscendC::TPosition::VECCALC> temp_buffer_{index};"));
    }
    for index in 0..region.inputs.len() {
        lines.push(format!("  AscendC::GlobalTensor<{ELEMENT}> {};", input_global(index)));
    }
    lines.push(format!("  AscendC::GlobalTensor<{ELEMENT}> gm_out;"));
    lines.push("  AscendC::TPipe pipe;".into());
    for index in 0..region.inputs.len() {
        lines.push(format!("  pipe.InitBuffer({}, 1, {tile_bytes});", input_queue(index)));
    }
    lines.push(format!("  pipe.InitBuffer(out_queue, 1, {tile_bytes});"));
    for index in 0..region.plan.operations.len() - 1 {
        lines.push(format!("  pipe.InitBuffer(temp_buffer_{index}, {tile_bytes});"));
    }
    lines
}

/// Replace the element loop of `region` with the UB tile loop.
pub fn emit(region: &TiledRegion, ctx: &mut AscendContext, kernel: &mut Vec<String>) {
    let mut out = Emitter { kernel };
    let inputs = region.inputs.iter().map(|input| ctx.get(input).to_string()).collect::<Vec<_>>();
    let dst = ctx.get(&region.out).to_string();
    let base = match &region.base {
        None => "0".into(),
        Some(TileBase::Expr(base)) => ctx.get(base).to_string(),
        Some(TileBase::Product(lhs, rhs)) => format!("({} * {})", ctx.get(lhs), ctx.get(rhs)),
    };
    let count = ctx.get(&region.count).to_string();
    let tile = region.plan.tile_elements;
    assert!(
        tile > 0 && i64::from(tile) % VECTOR_ALIGN == 0,
        "tile {tile} must be a positive multiple of {VECTOR_ALIGN}"
    );

    out.line(ctx, format!("const int32_t tile_count = {count};"));
    out.open(ctx, "if (tile_count > 0) {");
    out.line(ctx, format!("const int32_t tile_base = {base};"));
    for (index, input) in inputs.iter().enumerate() {
        out.line(ctx, format!("{}.SetGlobalBuffer({input} + tile_base, tile_count);", input_global(index)));
    }
    out.line(ctx, format!("gm_out.SetGlobalBuffer({dst} + tile_base, tile_count);"));
    out.open(ctx, format!("for (int32_t tile_offset = 0; tile_offset < tile_count; tile_offset += {tile}) {{"));
    out.line(
        ctx,
        format!(
            "const int32_t tile_valid = (tile_count - tile_offset) < {tile} ? (tile_count - tile_offset) : {tile};"
        ),
    );
    out.line(ctx, format!("const int32_t tile_aligned = tile_valid & ~{};", VECTOR_ALIGN - 1));
    out.line(ctx, "const int32_t tile_tail = tile_valid - tile_aligned;");
    copy_compute(region, ctx, &mut out);
    if region.plan.operations.as_slice() == [VectorOperation::Silu] {
        scalar_silu_tail(ctx, &mut out, &dst, &inputs[0]);
    } else {
        let expression = scalar_expression(&region.value, region, &inputs);
        scalar_tail(ctx, &mut out, &dst, &expression);
    }
    out.close(ctx);
    out.close(ctx);
}

/// Aligned body: GM -> UB -> fused elementwise expression -> UB -> GM.
fn copy_compute(region: &TiledRegion, ctx: &mut AscendContext, out: &mut Emitter<'_>) {
    out.open(ctx, "if (tile_aligned > 0) {");
    for index in 0..region.inputs.len() {
        out.line(
            ctx,
            format!(
                "AscendC::LocalTensor<{ELEMENT}> input_{index}_local = {}.AllocTensor<{ELEMENT}>();",
                input_queue(index)
            ),
        );
        out.line(
            ctx,
            format!("AscendC::DataCopy(input_{index}_local, {}[tile_offset], tile_aligned);", input_global(index)),
        );
        out.line(ctx, format!("{}.EnQue(input_{index}_local);", input_queue(index)));
    }
    for index in 0..region.inputs.len() {
        out.line(
            ctx,
            format!("AscendC::LocalTensor<{ELEMENT}> input_{index} = {}.DeQue<{ELEMENT}>();", input_queue(index)),
        );
    }
    out.line(ctx, format!("AscendC::LocalTensor<{ELEMENT}> out_local = out_queue.AllocTensor<{ELEMENT}>();"));
    for index in 0..region.plan.operations.len() - 1 {
        out.line(
            ctx,
            format!("AscendC::LocalTensor<{ELEMENT}> temp_{index} = temp_buffer_{index}.AllocTensor<{ELEMENT}>();"),
        );
    }
    let mut expression = ExpressionEmitter { region, out, next_temporary: 0, emitted: HashMap::new() };
    expression.emit(ctx, &region.value);
    out.line(ctx, "out_queue.EnQue(out_local);");
    for index in 0..region.inputs.len() {
        out.line(ctx, format!("{}.FreeTensor(input_{index});", input_queue(index)));
    }
    for index in 0..region.plan.operations.len() - 1 {
        out.line(ctx, format!("temp_buffer_{index}.FreeTensor(temp_{index});"));
    }
    out.line(ctx, format!("AscendC::LocalTensor<{ELEMENT}> out_in = out_queue.DeQue<{ELEMENT}>();"));
    out.line(ctx, "AscendC::DataCopy(gm_out[tile_offset], out_in, tile_aligned);");
    out.line(ctx, "out_queue.FreeTensor(out_in);");
    out.close(ctx);
}

struct ExpressionEmitter<'region, 'out, 'kernel> {
    region: &'region TiledRegion,
    out: &'out mut Emitter<'kernel>,
    next_temporary: usize,
    emitted: HashMap<u64, String>,
}

impl ExpressionEmitter<'_, '_, '_> {
    fn emit(&mut self, ctx: &AscendContext, node: &Arc<UOp>) -> String {
        if let Some(existing) = self.emitted.get(&node.id) {
            return existing.clone();
        }
        if self.region.plan.operations.as_slice() == [VectorOperation::Silu] {
            assert!(Arc::ptr_eq(node, &self.region.value), "SiLU must be the region root");
            self.out.line(ctx, "AscendC::Silu(out_local, input_0, tile_aligned);");
            self.emitted.insert(node.id, "out_local".into());
            return "out_local".into();
        }
        match node.op() {
            Op::Load(ops::Load { index, alt: None, gate: None }) => {
                let Op::Index(ops::Index { buffer, .. }) = index.op() else { unreachable!("recognized load INDEX") };
                let index = self
                    .region
                    .inputs
                    .iter()
                    .position(|input| Arc::ptr_eq(input, buffer))
                    .expect("recognized input PARAM");
                format!("input_{index}")
            }
            Op::Binary(op @ (BinaryOp::Add | BinaryOp::Mul), lhs, rhs) => {
                let lhs = self.emit(ctx, lhs);
                let rhs = self.emit(ctx, rhs);
                let destination = if Arc::ptr_eq(node, &self.region.value) {
                    "out_local".to_string()
                } else {
                    let index = self.next_temporary;
                    self.next_temporary += 1;
                    format!("temp_{index}")
                };
                let function = match op {
                    BinaryOp::Add => "Add",
                    BinaryOp::Mul => "Mul",
                    _ => unreachable!(),
                };
                self.out.line(ctx, format!("AscendC::{function}({destination}, {lhs}, {rhs}, tile_aligned);"));
                self.emitted.insert(node.id, destination.clone());
                destination
            }
            _ => unreachable!("recognized Add/Mul expression"),
        }
    }
}

fn scalar_expression(node: &Arc<UOp>, region: &TiledRegion, inputs: &[String]) -> String {
    match node.op() {
        Op::Load(ops::Load { index, alt: None, gate: None }) => {
            let Op::Index(ops::Index { buffer, .. }) = index.op() else { unreachable!("recognized load INDEX") };
            let index =
                region.inputs.iter().position(|input| Arc::ptr_eq(input, buffer)).expect("recognized input PARAM");
            format!("*({} + (tile_base + tail_i))", inputs[index])
        }
        Op::Binary(op @ (BinaryOp::Add | BinaryOp::Mul), lhs, rhs) => {
            let lhs = scalar_expression(lhs, region, inputs);
            let rhs = scalar_expression(rhs, region, inputs);
            let operator = match op {
                BinaryOp::Add => '+',
                BinaryOp::Mul => '*',
                _ => unreachable!(),
            };
            format!("({lhs} {operator} {rhs})")
        }
        _ => unreachable!("recognized Add/Mul expression"),
    }
}

/// SiLU tail with the same `xexp2` decomposition as the ordinary Ascend path.
fn scalar_silu_tail(ctx: &mut AscendContext, out: &mut Emitter<'_>, dst: &str, input: &str) {
    out.open(ctx, "if (tile_tail > 0) {");
    out.open(ctx, "if (tile_aligned > 0) {");
    out.line(ctx, "const AscendC::TEventID drain_event = pipe.FetchEventID(AscendC::HardEvent::MTE3_S);");
    out.line(ctx, "AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(drain_event);");
    out.line(ctx, "AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(drain_event);");
    out.line(ctx, "pipe.ReleaseEventID<AscendC::HardEvent::MTE3_S>(drain_event);");
    out.close(ctx);
    out.open(ctx, "for (int32_t tail_i = tile_offset + tile_aligned; tail_i < tile_offset + tile_valid; ++tail_i) {");
    out.line(ctx, format!("const float tail_x = *({input} + (tile_base + tail_i));"));
    out.line(ctx, "const float tail_scaled = tail_x * -1.4426950216293335f;");
    out.line(ctx, "const bool tail_nan = (tail_scaled != tail_scaled);");
    out.line(ctx, "const float tail_no_neg_inf = (tail_scaled != -__builtin_inff()) ? tail_scaled : 0.0f;");
    out.line(ctx, "const float tail_no_nan = tail_nan ? 0.0f : tail_no_neg_inf;");
    out.line(ctx, "const float tail_bounded = (tail_scaled != __builtin_inff()) ? tail_no_nan : 0.0f;");
    out.line(ctx, "const float tail_adjust = (tail_bounded < 0.0f) ? -0.5f : 0.5f;");
    out.line(ctx, "const int32_t tail_q = (int32_t)(tail_bounded + tail_adjust);");
    out.line(ctx, "const int32_t tail_q_half = tail_q >> 1;");
    out.line(ctx, "const float tail_fraction = tail_bounded - (float)tail_q;");
    out.line(ctx, "float tail_poly = 0.0f;");
    for coefficient in
        ["1.5359209e-4", "1.3392627e-3", "9.618385e-3", "5.5503473e-2", "2.4022645e-1", "6.931472e-1", "1.0"]
    {
        out.line(ctx, format!("tail_poly = tail_poly * tail_fraction + {coefficient}f;"));
    }
    out.line(
        ctx,
        "const float tail_exp2 = (tail_scaled >= 128.0f) ? __builtin_inff() : (tail_poly * __builtin_bit_cast(float, (int32_t)((tail_q_half + 127) << 23)) * __builtin_bit_cast(float, (int32_t)(((tail_q - tail_q_half) + 127) << 23)));",
    );
    out.line(ctx, "const float tail_limited = (tail_scaled < -150.0f) ? 0.0f : tail_exp2;");
    out.line(ctx, "const float tail_exp2_special = tail_nan ? __builtin_nanf(\"\") : tail_limited;");
    out.line(ctx, format!("*({dst} + (tile_base + tail_i)) = tail_x * (1.0f / (1.0f + tail_exp2_special));"));
    out.close(ctx);
    out.close(ctx);
}

/// Sub-32-byte tail by scalar GM accesses, after the body's MTE3 drain.
fn scalar_tail(ctx: &mut AscendContext, out: &mut Emitter<'_>, dst: &str, expression: &str) {
    out.open(ctx, "if (tile_tail > 0) {");
    out.open(ctx, "if (tile_aligned > 0) {");
    out.line(ctx, "const AscendC::TEventID drain_event = pipe.FetchEventID(AscendC::HardEvent::MTE3_S);");
    out.line(ctx, "AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(drain_event);");
    out.line(ctx, "AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(drain_event);");
    out.line(ctx, "pipe.ReleaseEventID<AscendC::HardEvent::MTE3_S>(drain_event);");
    out.close(ctx);
    out.open(ctx, "for (int32_t tail_i = tile_offset + tile_aligned; tail_i < tile_offset + tile_valid; ++tail_i) {");
    out.line(ctx, format!("*({dst} + (tile_base + tail_i)) = {expression};"));
    out.close(ctx);
    out.close(ctx);
}

struct Emitter<'a> {
    kernel: &'a mut Vec<String>,
}

impl Emitter<'_> {
    fn line(&mut self, ctx: &AscendContext, text: impl AsRef<str>) {
        self.kernel.push(format!("{}{}", ctx.indent(), text.as_ref()));
    }

    fn open(&mut self, ctx: &mut AscendContext, text: impl AsRef<str>) {
        self.line(ctx, text);
        ctx.push_indent();
    }

    fn close(&mut self, ctx: &mut AscendContext) {
        ctx.pop_indent();
        self.line(ctx, "}");
    }
}
