//! Vector f32 addition: Ascend C for one recognized [`TiledRegion`].
//!
//! Every tile of the region runs the single-buffered dataflow
//!
//! ```text
//! MTE2: GM -> UB inputs      VECIN EnQue sets MTE2_V
//! V:    Add over UB          DeQue waits MTE2_V; VECOUT EnQue sets V_MTE3
//! MTE3: UB output -> GM      DeQue waits V_MTE3; FreeTensor releases the slots
//! ```
//!
//! Ordinary `DataCopy` moves whole 32-byte blocks only, so a tile is split
//! into an aligned body (`tile_aligned` elements, through UB) and a tail of
//! fewer than eight elements done by scalar GM accesses. The tail never shares
//! a 32-byte block with the body, but it can share an L2 line, so it waits for
//! the body's MTE3 drain through an MTE3_S event before it writes.

use super::ops::AscendContext;
use super::plan::{TileBase, TiledRegion, VECTOR_ALIGN};

const ELEMENT: &str = "float";
const INPUT_QUEUES: [&str; 2] = ["in_queue_lhs", "in_queue_rhs"];

/// Kernel-scope declarations and the one-time UB allocation for `region`.
///
/// `TPipe` and its queues live at kernel scope: `InitBuffer` takes UB from the
/// pipe's pool on every call, so it runs once, not once per tile.
pub fn preamble(region: &TiledRegion) -> Vec<String> {
    let tile_bytes = region.plan.tile_elements as usize * std::mem::size_of::<f32>();
    let mut lines = vec![format!("  // svod-ascend-plan: {}", region.plan.identity())];
    for queue in INPUT_QUEUES {
        lines.push(format!("  AscendC::TQue<AscendC::QuePosition::VECIN, 1> {queue};"));
    }
    lines.push("  AscendC::TQue<AscendC::QuePosition::VECOUT, 1> out_queue;".into());
    for name in ["gm_lhs", "gm_rhs", "gm_out"] {
        lines.push(format!("  AscendC::GlobalTensor<{ELEMENT}> {name};"));
    }
    lines.push("  AscendC::TPipe pipe;".into());
    for queue in INPUT_QUEUES.into_iter().chain(["out_queue"]) {
        lines.push(format!("  pipe.InitBuffer({queue}, 1, {tile_bytes});"));
    }
    lines
}

/// Replace the element loop of `region` with the UB tile loop. `base` and
/// `count` are the scalar renderer's expressions for the block's first element
/// and its valid length; the loop tolerates any non-negative count, so the
/// clamped IR expression stays opaque here.
pub fn emit(region: &TiledRegion, ctx: &mut AscendContext, kernel: &mut Vec<String>) {
    let mut out = Emitter { kernel };
    let lhs = ctx.get(&region.lhs).to_string();
    let rhs = ctx.get(&region.rhs).to_string();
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
    out.line(ctx, format!("gm_lhs.SetGlobalBuffer({lhs} + tile_base, tile_count);"));
    out.line(ctx, format!("gm_rhs.SetGlobalBuffer({rhs} + tile_base, tile_count);"));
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
    copy_compute(ctx, &mut out);
    scalar_tail(ctx, &mut out, [&dst, &lhs, &rhs]);
    out.close(ctx);
    out.close(ctx);
}

/// Aligned body: GM -> UB -> Add -> UB -> GM through the three queues.
fn copy_compute(ctx: &mut AscendContext, out: &mut Emitter<'_>) {
    out.open(ctx, "if (tile_aligned > 0) {");
    for name in ["lhs", "rhs"] {
        out.line(
            ctx,
            format!("AscendC::LocalTensor<{ELEMENT}> {name}_local = in_queue_{name}.AllocTensor<{ELEMENT}>();"),
        );
    }
    out.line(ctx, "AscendC::DataCopy(lhs_local, gm_lhs[tile_offset], tile_aligned);");
    out.line(ctx, "AscendC::DataCopy(rhs_local, gm_rhs[tile_offset], tile_aligned);");
    out.line(ctx, "in_queue_lhs.EnQue(lhs_local);");
    out.line(ctx, "in_queue_rhs.EnQue(rhs_local);");
    out.line(ctx, format!("AscendC::LocalTensor<{ELEMENT}> lhs_in = in_queue_lhs.DeQue<{ELEMENT}>();"));
    out.line(ctx, format!("AscendC::LocalTensor<{ELEMENT}> rhs_in = in_queue_rhs.DeQue<{ELEMENT}>();"));
    out.line(ctx, format!("AscendC::LocalTensor<{ELEMENT}> out_local = out_queue.AllocTensor<{ELEMENT}>();"));
    out.line(ctx, "AscendC::Add(out_local, lhs_in, rhs_in, tile_aligned);");
    out.line(ctx, "out_queue.EnQue(out_local);");
    out.line(ctx, "in_queue_lhs.FreeTensor(lhs_in);");
    out.line(ctx, "in_queue_rhs.FreeTensor(rhs_in);");
    out.line(ctx, format!("AscendC::LocalTensor<{ELEMENT}> out_in = out_queue.DeQue<{ELEMENT}>();"));
    out.line(ctx, "AscendC::DataCopy(gm_out[tile_offset], out_in, tile_aligned);");
    out.line(ctx, "out_queue.FreeTensor(out_in);");
    out.close(ctx);
}

/// Sub-32-byte tail by scalar GM accesses, after the body's MTE3 drain.
fn scalar_tail(ctx: &mut AscendContext, out: &mut Emitter<'_>, [dst, lhs, rhs]: [&str; 3]) {
    out.open(ctx, "if (tile_tail > 0) {");
    out.open(ctx, "if (tile_aligned > 0) {");
    out.line(ctx, "const AscendC::TEventID drain_event = pipe.FetchEventID(AscendC::HardEvent::MTE3_S);");
    out.line(ctx, "AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(drain_event);");
    out.line(ctx, "AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(drain_event);");
    out.line(ctx, "pipe.ReleaseEventID<AscendC::HardEvent::MTE3_S>(drain_event);");
    out.close(ctx);
    out.open(ctx, "for (int32_t tail_i = tile_offset + tile_aligned; tail_i < tile_offset + tile_valid; ++tail_i) {");
    out.line(
        ctx,
        format!("*({dst} + (tile_base + tail_i)) = *({lhs} + (tile_base + tail_i)) + *({rhs} + (tile_base + tail_i));"),
    );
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
