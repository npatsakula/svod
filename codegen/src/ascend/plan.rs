//! Ascend physical execution plans for the 910B vector engine.
//!
//! A plan is an Ascend-internal lowering representation. It is derived from a
//! recognized kernel shape and the target capabilities, it owns the launch
//! geometry and the UB tile, and the Ascend C emitter renders exactly what it
//! describes. Plans never change the kernel argument ABI.
//!
//! Plans cover flattened contiguous f32 Add/Mul regions such as
//! `out[i] = (a[i] + b[i]) * c[i]`:
//!
//! ```text
//! block b owns tile(s) with first element base = (tile * B + b) * T
//! for each tile: GM -> UB inputs -> fused Vector expression -> UB output -> GM
//! ```
//!
//! The final renderer matcher lowers an eligible kernel into a block-tile loop
//! whose scalar rendering is itself a correct block-parallel kernel, so the
//! vector emitter is an instruction selection over that loop: anything it
//! cannot prove falls back to the scalar rendering of the same IR.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use svod_dtype::{AddrSpace, AscendArch, DType, ScalarDType};
use svod_ir::ops;
use svod_ir::{AxisId, AxisType, BinaryOp, ConstValue, KernelInfo, Op, UOp, UOpKey, UnaryOp};

use crate::{Error, Result};

/// Version of the generated physical-plan contract. Bump it whenever the
/// emitted dataflow, tile mapping or synchronization changes: it joins the
/// Ascend compiler identity so cached fatbins never mix contracts.
pub const PHYSICAL_PLAN_VERSION: u32 = 4;

/// Elements one ordinary `DataCopy` of f32 moves at least: 32 bytes.
pub const VECTOR_ALIGN: i64 = 8;
const MIN_TILE: i64 = 128;
const MAX_TILE: i64 = 4096;
const MIN_UB_BUFFERS: usize = 3;
const BLOCK_INDEX: &str = "gidx0";
/// Every index the lowered kernel computes is int32: tile bases, the clamped
/// count and `base + T - n` must all stay within `i32::MAX`.
const INDEX_LIMIT: i64 = i32::MAX as i64;
const INDEX_DTYPE: DType = DType::Scalar(ScalarDType::Int32);

/// Static target capabilities a plan is calibrated against.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct AscendTarget {
    /// Vector cores (AIVs) that execute one wave of `__vector__` blocks.
    pub aiv_cores: u32,
    /// Normal UB bytes one AIV can hand to `TPipe::InitBuffer`.
    pub ub_normal_bytes: usize,
}

impl AscendTarget {
    /// The values measured on the CANNLab 910B3 (`ascend_hardware_notes.md`).
    /// They are properties of this SoC, not universal Ascend constants.
    pub fn for_arch(arch: AscendArch) -> Self {
        match arch {
            AscendArch::Ascend910B => Self { aiv_cores: 40, ub_normal_bytes: 184 * 1024 },
        }
    }

    fn validate(&self) -> Result<()> {
        if self.aiv_cores == 0 {
            return Err(Error::AscendPlan { reason: "the target has no vector cores".into() });
        }
        if self.ub_normal_bytes < ub_bytes(MIN_TILE as u32, MIN_UB_BUFFERS - 1, 1) {
            return Err(Error::AscendPlan {
                reason: format!(
                    "the target has {} normal UB bytes, below the {} one tile needs",
                    self.ub_normal_bytes,
                    ub_bytes(MIN_TILE as u32, MIN_UB_BUFFERS - 1, 1)
                ),
            });
        }
        Ok(())
    }
}

/// Which engine executes the plan.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Engine {
    Vector,
}

/// How blocks map onto tiles.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TileLoop {
    /// Each block owns exactly one tile.
    Single,
    /// Blocks stride the tiles: `cdiv(N, blocks * tile)` iterations per block.
    Persistent,
}

/// Operations with a direct f32 Vector lowering in an elementwise region.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum VectorOperation {
    Add,
    Mul,
    Silu,
}

impl VectorOperation {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Add => "Add",
            Self::Mul => "Mul",
            Self::Silu => "Silu",
        }
    }
}

/// GM -> UB -> fused f32 expression -> UB -> GM over one contiguous region.
///
/// Single-buffered: one UB tile per distinct input, one per expression result,
/// and every tile ordered CopyIn (MTE2) -> Vector -> CopyOut (MTE3). Non-root
/// expression results use `TBuf`; input and output transitions use `TQue`.
/// The sub-32-byte tail is scalar and ordered after the tile's MTE3 drain.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct VectorPlan {
    pub engine: Engine,
    pub tile_loop: TileLoop,
    /// Launch `numBlocks`, the extent of `gidx0`.
    pub blocks: u32,
    /// Elements one UB tile holds per operand; a multiple of [`VECTOR_ALIGN`].
    pub tile_elements: u32,
    /// The element count is a kernel scalar rather than a constant.
    pub dynamic_length: bool,
    pub input_buffers: usize,
    /// Expression operations in topological order, including the root.
    pub operations: Vec<VectorOperation>,
    /// 32-byte-rounded UB tiles for inputs, temporaries and the output.
    pub ub_bytes: usize,
}

impl VectorPlan {
    /// Plan an Add/Mul region for `n` elements, or for a runtime length when
    /// `None`. A constant length is spread over one wave when its tiles allow;
    /// a runtime length keeps the default tile and a persistent loop.
    pub fn for_region(
        length: Option<u64>,
        input_buffers: usize,
        operations: Vec<VectorOperation>,
        target: &AscendTarget,
    ) -> Result<Self> {
        target.validate()?;
        let tile_elements = tile_elements(length, target);
        let blocks = block_count(length, tile_elements, target);
        let tile_loop = match length {
            Some(length) if length <= blocks as u64 * tile_elements as u64 => TileLoop::Single,
            _ => TileLoop::Persistent,
        };
        let plan = Self {
            engine: Engine::Vector,
            tile_loop,
            blocks,
            tile_elements,
            dynamic_length: length.is_none(),
            ub_bytes: ub_bytes(tile_elements, input_buffers, operations.len()),
            input_buffers,
            operations,
        };
        plan.validate(target)?;
        Ok(plan)
    }

    /// The plan is one this target can execute: a tile the planner could pick,
    /// one block per AIV at most, supported operations, and UB within normal capacity.
    pub fn validate(&self, target: &AscendTarget) -> Result<()> {
        target.validate()?;
        if planner_tile(self.tile_elements as i64) != Some(self.tile_elements) {
            return Err(Error::AscendPlan {
                reason: format!("{} is not a planner tile of [{MIN_TILE}, {MAX_TILE}] f32", self.tile_elements),
            });
        }
        if self.blocks == 0 || self.blocks > target.aiv_cores {
            return Err(Error::AscendPlan { reason: format!("{} blocks exceed the target's wave", self.blocks) });
        }
        if self.input_buffers == 0
            || self.operations.is_empty()
            || !self
                .operations
                .iter()
                .all(|op| matches!(op, VectorOperation::Add | VectorOperation::Mul | VectorOperation::Silu))
            || self.operations.contains(&VectorOperation::Silu) && self.operations.len() != 1
        {
            return Err(Error::AscendPlan { reason: "Vector regions need inputs and supported operations".into() });
        }
        let required = ub_bytes(self.tile_elements, self.input_buffers, self.operations.len());
        if self.ub_bytes != required || self.ub_bytes > target.ub_normal_bytes {
            return Err(Error::AscendPlan {
                reason: format!(
                    "a {}-element f32 region with {} inputs and {} operations needs {required} UB bytes, above the {} normal bytes or inconsistent with the plan",
                    self.tile_elements,
                    self.input_buffers,
                    self.operations.len(),
                    target.ub_normal_bytes
                ),
            });
        }
        Ok(())
    }

    /// The block stride in elements: what `gidx0` scales to.
    pub fn stride(&self) -> i64 {
        match self.tile_loop {
            TileLoop::Single => self.tile_elements as i64,
            TileLoop::Persistent => self.blocks as i64 * self.tile_elements as i64,
        }
    }

    /// Deterministic text identity of every plan choice that shapes the binary.
    pub fn identity(&self) -> String {
        let operations = self.operations.iter().map(|op| op.as_str()).collect::<Vec<_>>().join(",");
        format!(
            "vector-region-v{PHYSICAL_PLAN_VERSION};engine=vector;loop={:?};blocks={};tile={};length={};inputs={};ops={operations};ub={};sync=tque-single;tail=scalar-mte3s",
            self.tile_loop,
            self.blocks,
            self.tile_elements,
            if self.dynamic_length { "dynamic" } else { "const" },
            self.input_buffers,
            self.ub_bytes,
        )
    }
}

/// Tile length for `length`: a constant length gets a wave-sized tile, clamped
/// to the DMA-friendly range; a runtime length keeps the default tile.
pub(crate) fn tile_elements(length: Option<u64>, target: &AscendTarget) -> u32 {
    let Some(length) = length else { return MAX_TILE as u32 };
    let per_block = length.div_ceil(target.aiv_cores as u64).clamp(MIN_TILE as u64, MAX_TILE as u64);
    round_up(per_block as usize, VECTOR_ALIGN as usize) as u32
}

/// Blocks to launch for `length` elements of `tile` elements each: one block
/// per tile up to a wave, or a full wave striding the tiles of an unknown length.
pub(crate) fn block_count(length: Option<u64>, tile: u32, target: &AscendTarget) -> u32 {
    match length {
        Some(length) => length.div_ceil(tile as u64).clamp(1, target.aiv_cores as u64) as u32,
        None => target.aiv_cores,
    }
}

/// Whether a tile is one the planner itself could choose.
fn planner_tile(tile: i64) -> Option<u32> {
    (MIN_TILE..=MAX_TILE).contains(&tile).then(|| u32::try_from(tile).ok()).flatten()
}

/// UB bytes for distinct input tiles and one result tile per operation.
pub fn ub_bytes(tile: u32, inputs: usize, operations: usize) -> usize {
    (inputs + operations) * round_up(tile as usize * std::mem::size_of::<f32>(), 32)
}

pub(crate) fn round_up(value: usize, alignment: usize) -> usize {
    value.div_ceil(alignment) * alignment
}

/// The provable contiguous f32 elementwise region a [`VectorPlan`] lowers.
#[derive(Debug, Clone)]
pub struct ContiguousRegion {
    pub out: Arc<UOp>,
    /// Distinct global input PARAMs in topological order.
    pub inputs: Vec<Arc<UOp>>,
    pub value: Arc<UOp>,
    pub operations: Vec<VectorOperation>,
    /// Element count: the single RANGE's end, a constant or a kernel scalar.
    pub length: Arc<UOp>,
    pub axis: AxisId,
    pub info: Option<Box<KernelInfo>>,
}

/// The declared `[min, max]` of a length: a constant, or the bounds of a
/// kernel scalar. Anything else is unknown.
fn length_bounds(length: &Arc<UOp>) -> Option<(i64, i64)> {
    match length.op() {
        Op::Const(value) => value.0.try_int().map(|value| (value, value)),
        Op::Param(ops::Param { arg, .. }) => {
            let (min, max) = arg.vmin_vmax.as_ref()?;
            Some((min.0.try_int()?, max.0.try_int()?))
        }
        Op::Cast(ops::Cast { src, .. }) => length_bounds(src),
        _ => None,
    }
}

/// Whether the int32 index arithmetic of the lowered loop is exact for every
/// length in `[lower, upper]`. The loop needs a non-negative length (`n - 1`
/// must not wrap, and a negative `n` is an empty region the scalar loop
/// already handles), and the largest block base stays below `upper + stride`
/// while the clamped count adds `T - n` on top, so `upper + stride` must fit.
fn index_arithmetic_fits(lower: i64, upper: i64, stride: i64) -> bool {
    lower >= 0 && upper <= INDEX_LIMIT - stride
}

fn global_f32_slot(param: &Arc<UOp>) -> Option<usize> {
    let Op::Param(ops::Param { arg, .. }) = param.op() else { return None };
    (arg.addrspace == Some(AddrSpace::Global)
        && arg.tensor_map.is_none()
        && !arg.volatile
        && arg.dtype == DType::Float32
        && param.dtype() == DType::Float32)
        .then_some(arg.slot)
}

/// The output and every input are global f32 PARAMs; output aliases are refused.
fn eligible_operands(out: &Arc<UOp>, inputs: &[Arc<UOp>]) -> bool {
    let Some(out) = global_f32_slot(out) else { return false };
    !inputs.is_empty() && inputs.iter().all(|input| global_f32_slot(input).is_some_and(|slot| slot != out))
}

#[derive(Debug, Clone)]
struct ElementwiseExpression {
    inputs: Vec<Arc<UOp>>,
    operations: Vec<VectorOperation>,
    index_count: usize,
}

fn float_constant(node: &Arc<UOp>) -> Option<f64> {
    let Op::Const(value) = node.op() else { return None };
    value.0.try_float()
}

/// The two occurrences of x in Svod's exact SiLU decomposition.
fn silu_sources(value: &Arc<UOp>) -> Option<[Arc<UOp>; 2]> {
    let Op::Binary(BinaryOp::Mul, lhs, rhs) = value.op() else { return None };
    let (x, reciprocal) = match (lhs.op(), rhs.op()) {
        (_, Op::Unary(UnaryOp::Reciprocal, ..)) => (lhs, rhs),
        (Op::Unary(UnaryOp::Reciprocal, ..), _) => (rhs, lhs),
        _ => return None,
    };
    let Op::Unary(UnaryOp::Reciprocal, denominator) = reciprocal.op() else { unreachable!() };
    let Op::Binary(BinaryOp::Add, lhs, rhs) = denominator.op() else { return None };
    let exp2 = if float_constant(&lhs) == Some(1.0) {
        rhs
    } else if float_constant(&rhs) == Some(1.0) {
        lhs
    } else {
        return None;
    };
    let Op::Unary(UnaryOp::Exp2, scaled) = exp2.op() else { return None };
    let Op::Binary(BinaryOp::Mul, lhs, rhs) = scaled.op() else { return None };
    let scale = (-1.0 / std::f64::consts::LN_2) as f32 as f64;
    let scaled_x = if float_constant(&lhs) == Some(scale) {
        rhs
    } else if float_constant(&rhs) == Some(scale) {
        lhs
    } else {
        return None;
    };
    if [value, reciprocal, denominator, exp2, scaled].iter().any(|node| node.dtype() != DType::Float32) {
        return None;
    }
    Some([x.clone(), scaled_x.clone()])
}

/// The single shared value feeding both sides of exact SiLU.
pub(crate) fn silu_input(value: &Arc<UOp>) -> Option<Arc<UOp>> {
    let [x, scaled_x] = silu_sources(value)?;
    Arc::ptr_eq(&x, &scaled_x).then_some(x)
}

/// The two reads of x in Svod's exact SiLU decomposition.
fn silu_operands(value: &Arc<UOp>) -> Option<[Arc<UOp>; 2]> {
    let [x, scaled_x] = silu_sources(value)?;
    if !matches!(x.op(), Op::Load(..)) || !matches!(scaled_x.op(), Op::Load(..)) {
        return None;
    }
    Some([x, scaled_x])
}

fn silu_expression(value: &Arc<UOp>, range: &Arc<UOp>) -> Option<ElementwiseExpression> {
    let loads = silu_operands(value)?;
    let input = load_of(&loads[0], range)?;
    let scaled_input = load_of(&loads[1], range)?;
    if global_f32_slot(&input)? != global_f32_slot(&scaled_input)? {
        return None;
    }
    let index_count = loads
        .iter()
        .map(|load| match load.op() {
            Op::Load(ops::Load { index, .. }) => index.id,
            _ => unreachable!(),
        })
        .collect::<HashSet<_>>()
        .len();
    Some(ElementwiseExpression { inputs: vec![input], operations: vec![VectorOperation::Silu], index_count })
}

/// Only loads at the region index and f32 Add/Mul nodes belong to the expression.
/// Constants/PARAMs/RANGEs are permitted only as infrastructure of those exact
/// indices; arithmetic in an index or any other value operation declines.
fn elementwise_expression(value: &Arc<UOp>, range: &Arc<UOp>) -> Option<ElementwiseExpression> {
    if let Some(silu) = silu_expression(value, range) {
        return Some(silu);
    }
    if !matches!(value.op(), Op::Binary(BinaryOp::Add | BinaryOp::Mul, ..)) || value.dtype() != DType::Float32 {
        return None;
    }
    let topo = value.toposort();
    let mut inputs: Vec<Arc<UOp>> = Vec::new();
    let mut operations = Vec::new();
    let mut index_count = 0;
    for node in &topo {
        match node.op() {
            Op::Load(ops::Load { alt: None, gate: None, .. }) => {
                let input = load_of(node, range)?;
                index_count += 1;
                let slot = global_f32_slot(&input)?;
                if !inputs.iter().any(|existing| global_f32_slot(existing) == Some(slot)) {
                    inputs.push(input);
                }
            }
            Op::Binary(op @ (BinaryOp::Add | BinaryOp::Mul), ..) if node.dtype() == DType::Float32 => {
                operations.push(match op {
                    BinaryOp::Add => VectorOperation::Add,
                    BinaryOp::Mul => VectorOperation::Mul,
                    _ => unreachable!(),
                });
            }
            Op::Index(..) | Op::Param(..) | Op::Const(_) | Op::Range(..) | Op::Stack(..) => {}
            _ => return None,
        }
    }
    inputs.sort_by_key(|input| global_f32_slot(input).expect("validated input slot"));
    (!operations.is_empty() && !inputs.is_empty()).then_some(ElementwiseExpression { inputs, operations, index_count })
}

/// Whether `sink` is one flattened f32 Add/Mul region with identity indexing.
/// Views, strides, broadcasts, gates, other dtypes, reductions, hardware indices
/// and control flow do not match.
pub fn recognize_contiguous_region(sink: &Arc<UOp>) -> Option<ContiguousRegion> {
    let Op::Sink(ops::Sink { sources, info, .. }) = sink.op() else { return None };
    let [end] = sources.as_slice() else { return None };
    let Op::End(ops::End { computation: store, ranges }) = end.op() else { return None };
    let [range] = ranges.as_slice() else { return None };
    let Op::Range(ops::Range { end: length, axis_id, axis_type, .. }) = range.op() else { return None };
    if !matches!(axis_type, AxisType::Weak | AxisType::Loop) || length.dtype().base() != ScalarDType::Int32 {
        return None;
    }
    let Op::Store(ops::Store { index: out_index, value, gate: None }) = store.op() else { return None };
    let out = element_of(out_index, range)?;
    let expression = elementwise_expression(value, range)?;
    if !eligible_operands(&out, &expression.inputs) {
        return None;
    }
    let topo = sink.toposort();
    if topo.iter().any(|node| matches!(node.op(), Op::Special(..) | Op::If(..) | Op::EndIf(..))) {
        return None;
    }
    // The range feeds the END, output INDEX and exactly the expression's loads.
    let range_users =
        topo.iter().filter(|node| node.op().sources().iter().any(|source| Arc::ptr_eq(source, range))).count();
    (range_users == expression.index_count + 2).then_some(ContiguousRegion {
        out,
        inputs: expression.inputs,
        value: value.clone(),
        operations: expression.operations,
        length: length.clone(),
        axis: axis_id.clone(),
        info: info.clone(),
    })
}

/// Claim SiLU before the generic Exp2 decomposition destroys its graph shape.
pub fn lower_contiguous_silu(sink: &Arc<UOp>, target: &AscendTarget) -> Option<Arc<UOp>> {
    let region = recognize_contiguous_region(sink)?;
    if region.operations.as_slice() != [VectorOperation::Silu] {
        return None;
    }
    lower_region(region, target)
}

/// The final-matcher entry: plan a provable contiguous f32 region as a
/// block-tile loop, otherwise leave it to the scalar path.
pub fn lower_contiguous_region(sink: &Arc<UOp>, target: &AscendTarget) -> Option<Arc<UOp>> {
    lower_region(recognize_contiguous_region(sink)?, target)
}

fn plan_region(region: &ContiguousRegion, target: &AscendTarget) -> Option<VectorPlan> {
    let (lower, upper) = length_bounds(&region.length)?;
    let length = match region.length.op() {
        Op::Const(value) => Some(u64::try_from(value.0.try_int()?).ok()?),
        _ => None,
    };
    let plan = match VectorPlan::for_region(length, region.inputs.len(), region.operations.clone(), target) {
        Ok(plan) => plan,
        Err(error) => {
            tracing::warn!(%error, "Ascend vector region plan rejected; keeping the scalar path");
            return None;
        }
    };
    if !index_arithmetic_fits(lower, upper, plan.stride()) {
        tracing::warn!(
            lower,
            upper,
            stride = plan.stride(),
            "Ascend vector region index arithmetic is not exact in int32 over the length's range; keeping the scalar path"
        );
        return None;
    }
    Some(plan)
}

pub(crate) fn plan_contiguous_silu(sink: &Arc<UOp>, target: &AscendTarget) -> Option<VectorPlan> {
    let region = recognize_contiguous_region(sink)?;
    if region.operations.as_slice() != [VectorOperation::Silu] {
        return None;
    }
    plan_region(&region, target)
}

fn lower_region(region: ContiguousRegion, target: &AscendTarget) -> Option<Arc<UOp>> {
    let plan = plan_region(&region, target)?;
    Some(tiled_loop(&region, &plan, region.info.clone()))
}

/// Rewrite the recognized expression for `r in [0, N)` into the per-block tile
/// loop the plan describes, preserving its operation graph:
///
/// ```text
/// gidx0 = block index; base = (tile * B + gidx0) * T   (or gidx0 * T)
/// count = max(0, T - max(0, base + T - N))
/// for r in [0, count): out[base + r] = a[base + r] + b[base + r]
/// ```
///
/// `count` is clamped to `[0, T]`: a block past the data does nothing and the
/// last tile is exact. All index arithmetic is int32; the caller proved it
/// exact over the length's declared range ([`index_arithmetic_fits`]), and a
/// zero length runs one tile iteration whose count is zero.
fn tiled_loop(region: &ContiguousRegion, plan: &VectorPlan, info: Option<Box<KernelInfo>>) -> Arc<UOp> {
    let dtype = DType::Int32;
    let constant = |value: i64| UOp::const_(dtype.clone(), ConstValue::Int(value));
    let tile = constant(plan.tile_elements as i64);
    let zero = constant(0);
    let blocks = constant(plan.blocks as i64);
    let length = region.length.cast(dtype.clone());
    let gidx = UOp::special_dtype(blocks.clone(), BLOCK_INDEX.into(), dtype.clone());

    let (outer, block) = match plan.tile_loop {
        TileLoop::Single => (None, gidx),
        TileLoop::Persistent => {
            let stride = blocks.mul(&tile);
            // `1 + (n - 1) / stride` for a positive n, 0 otherwise: neither
            // `(n + stride - 1)` nor a negative n can overflow or wrap.
            let positive = length.try_cmpgt(&zero).expect("int32 comparison");
            let tiles =
                UOp::try_where(positive, constant(1).add(&length.sub(&constant(1)).cdiv(&stride)), zero.clone())
                    .expect("int32 tile count");
            let outer = UOp::range_axis_dtype(tiles, region.axis.child(0), AxisType::Loop, dtype.clone());
            let block = outer.mul(&blocks).add(&gidx);
            (Some(outer), block)
        }
    };
    let base = block.mul(&tile);
    let count = zero.max(&tile.sub(&zero.max(&base.add(&tile).sub(&length))));
    let inner = UOp::range_axis_dtype(count, region.axis.child(1), AxisType::Loop, dtype.clone());
    let index = base.add(&inner);
    let element =
        |param: &Arc<UOp>| UOp::index().buffer(param.clone()).indices(vec![index.clone()]).call().expect("INDEX");
    let mut replacements = HashMap::new();
    for node in region.value.toposort() {
        let Op::Load(ops::Load { index: load_index, .. }) = node.op() else { continue };
        let Op::Index(ops::Index { buffer, .. }) = load_index.op() else { unreachable!("recognized load INDEX") };
        let load = UOp::load().index(element(buffer)).call();
        replacements.insert(UOpKey(node), load);
    }
    let value = if region.operations.as_slice() == [VectorOperation::Silu] {
        let loads = silu_operands(&region.value).expect("recognized SiLU operands");
        let x = replacements.get(&UOpKey(loads[0].clone())).expect("SiLU input replacement").clone();
        UOp::custom(vec![x].into(), "svod.ascend.vector.silu".into(), DType::Float32)
    } else {
        region.value.substitute(&replacements)
    };
    let store = element(&region.out).store(value);
    // One END listing both ranges: the final `pm_split_ends` nests them with
    // the element loop (axis `0_1`) innermost.
    let computation = store.end([Some(inner), outer].into_iter().flatten().collect());
    match info {
        Some(info) => UOp::sink_with_info(vec![computation], info),
        None => UOp::sink(vec![computation]),
    }
}

/// The first element of a block's tile, as the scalar renderer spells it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TileBase {
    /// One scalar-rendered node.
    Expr(Arc<UOp>),
    /// `a * b` of two scalar-rendered nodes: the simplifier fuses
    /// `x * T + r` into a multiply-accumulate, leaving no node for `x * T`.
    Product(Arc<UOp>, Arc<UOp>),
}

/// A lowered tile loop found in a LINEAR list, ready for the vector emitter.
#[derive(Debug, Clone)]
pub struct TiledRegion {
    pub plan: VectorPlan,
    /// The element RANGE; the emitter replaces it and every node in `skip`.
    pub trigger: Arc<UOp>,
    /// The optional tile RANGE, rendered as a scalar loop around the region.
    pub outer: Option<Arc<UOp>>,
    /// Nodes the emitter owns instead of the scalar renderer: the loop body,
    /// the element RANGE and the END closing it (and the outer END, if any).
    pub skip: HashSet<u64>,
    pub out: Arc<UOp>,
    /// Distinct global input PARAMs and the expression over their local tiles.
    pub inputs: Vec<Arc<UOp>>,
    pub value: Arc<UOp>,
    /// First element of the block's tile, a multiple of [`VECTOR_ALIGN`];
    /// `None` is element zero.
    pub base: Option<TileBase>,
    /// Valid elements of the tile: at most one tile.
    pub count: Arc<UOp>,
}

/// Find the single tile loop [`lower_contiguous_region`] produces in a LINEAR
/// list, after the final symbolic rewrites. The scalar arithmetic around the
/// loop (`gidx0`, tile strides, the clamped count) stays opaque: the emitter
/// reuses the scalar renderer's expressions for `base` and `count`. Only the
/// block base must still be recognizable as `x * T` or `x << k`.
pub fn recognize_tiled_region(nodes: &[Arc<UOp>], target: &AscendTarget) -> Option<TiledRegion> {
    let mut regions = nodes.iter().filter_map(|inner| tiled_region_at(nodes, inner, target));
    let region = regions.next()?;
    regions.next().is_none().then_some(region)
}

fn tiled_region_at(nodes: &[Arc<UOp>], inner: &Arc<UOp>, target: &AscendTarget) -> Option<TiledRegion> {
    let Op::Range(ops::Range { end: count, .. }) = inner.op() else { return None };
    if inner.dtype() != INDEX_DTYPE || count.dtype() != INDEX_DTYPE {
        return None;
    }
    let start = nodes.iter().position(|node| Arc::ptr_eq(node, inner))?;
    let end_offset = nodes[start + 1..].iter().position(|node| matches!(node.op(), Op::End(..)))? + 1;
    let end = &nodes[start + end_offset];
    let Op::End(ops::End { computation: store, ranges }) = end.op() else { unreachable!() };
    let [closed] = ranges.as_slice() else { return None };
    if !Arc::ptr_eq(closed, inner) {
        return None;
    }
    let body = &nodes[start + 1..start + end_offset];
    let TileBody { out, inputs, value, operations, base } = tile_body(store, body, inner)?;
    // A loop straight over its own index is the one-block tile loop (block
    // index folded away, or no block split at all): base zero, default tile.
    let tile_elements = match &base {
        Some(base) => tile_of(base)?,
        None => MAX_TILE,
    };
    let tile_elements = planner_tile(tile_elements)?;
    let (outer, outer_end) = match nodes.get(start + end_offset + 1) {
        Some(outer_end) => match outer_end.op() {
            Op::End(ops::End { computation, ranges }) => {
                let [closed] = ranges.as_slice() else { return None };
                if !Arc::ptr_eq(computation, end) || !nodes[..start].contains(closed) {
                    return None;
                }
                (Some(closed.clone()), Some(outer_end.clone()))
            }
            _ => (None, None),
        },
        None => (None, None),
    };
    let tile_loop = if outer.is_some() { TileLoop::Persistent } else { TileLoop::Single };
    let blocks = match &base {
        // Only a block split produces a hardware index; its extent is the plan's.
        Some(_) => nodes
            .iter()
            .find_map(|node| match node.op() {
                Op::Special(ops::Special { end, name }) if name == BLOCK_INDEX && node.dtype() == INDEX_DTYPE => {
                    Some(constant(end)?)
                }
                _ => None,
            })
            .unwrap_or(1),
        None => 1,
    };
    let plan = VectorPlan {
        engine: Engine::Vector,
        tile_loop,
        blocks: u32::try_from(blocks).ok().filter(|blocks| (1..=target.aiv_cores).contains(blocks))?,
        tile_elements,
        // A runtime length is whatever scalar the clamped count reads.
        dynamic_length: length_scalars(count).next().is_some(),
        input_buffers: inputs.len(),
        ub_bytes: ub_bytes(tile_elements, inputs.len(), operations.len()),
        operations,
    };
    plan.validate(target).ok()?;
    // Every index the loop computes must be exact int32 over the lengths the
    // count can take: a loop straight over its own index still strides its
    // emitter tiles up to the length itself, so the length must leave room
    // for one more tile; a lowered region's count reads the length scalar.
    let fits = |(lower, upper): (i64, i64)| index_arithmetic_fits(lower, upper, plan.stride());
    let exact = match length_bounds(count) {
        Some(bounds) => fits(bounds),
        None => length_scalars(count).all(fits),
    };
    if !exact {
        return None;
    }
    let mut skip: HashSet<u64> = body.iter().map(|node| node.id).collect();
    skip.insert(inner.id);
    skip.insert(end.id);
    skip.extend(outer_end.iter().map(|node| node.id));
    Some(TiledRegion { plan, trigger: inner.clone(), outer, skip, out, inputs, value, base, count: count.clone() })
}

/// The declared `[min, max]` of every kernel scalar the clamped count reads.
fn length_scalars(count: &Arc<UOp>) -> impl Iterator<Item = (i64, i64)> + '_ {
    count.toposort().into_iter().filter_map(|node| match node.op() {
        Op::Param(..) => length_bounds(&node),
        _ => None,
    })
}

/// The operands, expression and block base of a recognized loop body.
#[derive(Debug, Clone)]
struct TileBody {
    out: Arc<UOp>,
    inputs: Vec<Arc<UOp>>,
    value: Arc<UOp>,
    operations: Vec<VectorOperation>,
    base: Option<TileBase>,
}

/// The loop body is one supported f32 expression at `I = base + r`, with the
/// same int32 base for output and every input and unit stride in `r`.
fn tile_body(store: &Arc<UOp>, body: &[Arc<UOp>], inner: &Arc<UOp>) -> Option<TileBody> {
    let code: Vec<&Arc<UOp>> = body.iter().filter(|node| !matches!(node.op(), Op::Const(_) | Op::Param(..))).collect();
    let Op::Store(ops::Store { index: out_index, value, gate: None }) = store.op() else { return None };
    let silu = silu_operands(value).is_some()
        || matches!(value.op(), Op::Custom(ops::Custom { code, .. }) if code == "svod.ascend.vector.silu");
    if !silu
        && (!matches!(value.op(), Op::Binary(BinaryOp::Add | BinaryOp::Mul, ..)) || value.dtype() != DType::Float32)
    {
        return None;
    }
    let Op::Index(ops::Index { buffer: out, indices }) = out_index.op() else { return None };
    let [out_position] = indices.as_slice() else { return None };
    let base = split_index(out_position, inner)?;

    let mut inputs: Vec<Arc<UOp>> = Vec::new();
    let mut expression_nodes = HashSet::new();
    let mut stack = vec![value.clone()];
    while let Some(node) = stack.pop() {
        if !expression_nodes.insert(node.id) {
            continue;
        }
        match node.op() {
            Op::Binary(BinaryOp::Add | BinaryOp::Mul, lhs, rhs) if node.dtype() == DType::Float32 => {
                stack.push(lhs.clone());
                stack.push(rhs.clone());
            }
            Op::Unary(UnaryOp::Exp2 | UnaryOp::Reciprocal, src) if silu && node.dtype() == DType::Float32 => {
                stack.push(src.clone());
            }
            Op::Const(_) if silu => {}
            Op::Custom(ops::Custom { deps, code }) if code == "svod.ascend.vector.silu" && deps.len() == 1 => {
                stack.push(deps[0].clone());
            }
            Op::Load(ops::Load { index, alt: None, gate: None }) => {
                let Op::Index(ops::Index { buffer, indices }) = index.op() else { return None };
                let [position] = indices.as_slice() else { return None };
                if position.dtype() != INDEX_DTYPE || split_index(position, inner)? != base {
                    return None;
                }
                let slot = global_f32_slot(buffer)?;
                if !inputs.iter().any(|existing| global_f32_slot(existing) == Some(slot)) {
                    inputs.push(buffer.clone());
                }
            }
            _ => return None,
        }
    }
    inputs.sort_by_key(|input| global_f32_slot(input).expect("validated input slot"));
    let operations = if silu {
        vec![VectorOperation::Silu]
    } else {
        value
            .toposort()
            .into_iter()
            .filter_map(|node| match node.op() {
                Op::Binary(BinaryOp::Add | BinaryOp::Mul, ..) if expression_nodes.contains(&node.id) => {
                    Some(if matches!(node.op(), Op::Binary(BinaryOp::Add, ..)) {
                        VectorOperation::Add
                    } else {
                        VectorOperation::Mul
                    })
                }
                _ => None,
            })
            .collect::<Vec<_>>()
    };
    if operations.is_empty() || !eligible_operands(out, &inputs) {
        return None;
    }

    // Every non-constant body node is part of the store, expression or its indices.
    let mut allowed = value.toposort().into_iter().map(|node| node.id).collect::<HashSet<_>>();
    allowed.extend(out_index.toposort().into_iter().map(|node| node.id));
    allowed.insert(store.id);
    let exact = expression_nodes.iter().all(|id| code.iter().any(|node| node.id == *id))
        && code.contains(&out_index)
        && code.contains(&store)
        && code.iter().all(|node| allowed.contains(&node.id));
    exact.then(|| TileBody { out: out.clone(), inputs, value: value.clone(), operations, base })
}

/// `I = base + r` with `base` independent of the loop variable `r`: the operand
/// that depends on `r` must be `r` itself, so the loop strides one element per
/// iteration exactly as the emitter assumes. The loop variable on its own is
/// the one-block base of zero.
fn split_index(index: &Arc<UOp>, inner: &Arc<UOp>) -> Option<Option<TileBase>> {
    if Arc::ptr_eq(index, inner) {
        return Some(None);
    }
    let is_inner = |node: &Arc<UOp>| Arc::ptr_eq(node, inner);
    let base = match index.op() {
        Op::Binary(BinaryOp::Add, lhs, rhs) => match (is_inner(lhs), is_inner(rhs)) {
            (false, true) if !depends_on(lhs, inner) => TileBase::Expr(lhs.clone()),
            (true, false) if !depends_on(rhs, inner) => TileBase::Expr(rhs.clone()),
            _ => return None,
        },
        Op::Ternary(svod_ir::TernaryOp::MulAcc, lhs, rhs, acc) => {
            if !is_inner(acc) || depends_on(lhs, inner) || depends_on(rhs, inner) {
                return None;
            }
            TileBase::Product(lhs.clone(), rhs.clone())
        }
        _ => return None,
    };
    if !base_is_int32(&base) {
        return None;
    }
    Some(Some(base))
}

fn base_is_int32(base: &TileBase) -> bool {
    match base {
        TileBase::Expr(node) => node.dtype() == INDEX_DTYPE,
        TileBase::Product(lhs, rhs) => lhs.dtype() == INDEX_DTYPE && rhs.dtype() == INDEX_DTYPE,
    }
}

/// The tile length of a block base `x * T` or `x << k`, when it is a positive
/// multiple of [`VECTOR_ALIGN`] so every tile start is 32-byte aligned.
fn tile_of(base: &TileBase) -> Option<i64> {
    let tile = match base {
        TileBase::Product(lhs, rhs) => constant(lhs).or_else(|| constant(rhs))?,
        TileBase::Expr(base) => match base.op() {
            Op::Binary(BinaryOp::Mul, lhs, rhs) => constant(lhs).or_else(|| constant(rhs))?,
            Op::Binary(BinaryOp::Shl, _, rhs) => 1i64.checked_shl(u32::try_from(constant(rhs)?).ok()?)?,
            _ => return None,
        },
    };
    (tile >= VECTOR_ALIGN && tile % VECTOR_ALIGN == 0).then_some(tile)
}

fn depends_on(node: &Arc<UOp>, dependency: &Arc<UOp>) -> bool {
    node.toposort().iter().any(|source| Arc::ptr_eq(source, dependency))
}

fn constant(node: &Arc<UOp>) -> Option<i64> {
    match node.op() {
        Op::Const(value) => value.0.try_int(),
        Op::Cast(ops::Cast { src, .. }) if matches!(src.dtype().base(), ScalarDType::Int32 | ScalarDType::Index) => {
            constant(src)
        }
        _ => None,
    }
}

fn element_of(index: &Arc<UOp>, range: &Arc<UOp>) -> Option<Arc<UOp>> {
    let Op::Index(ops::Index { buffer, indices }) = index.op() else { return None };
    let [position] = indices.as_slice() else { return None };
    Arc::ptr_eq(position, range).then(|| buffer.clone())
}

fn load_of(load: &Arc<UOp>, range: &Arc<UOp>) -> Option<Arc<UOp>> {
    let Op::Load(ops::Load { index, alt: None, gate: None }) = load.op() else { return None };
    element_of(index, range)
}
