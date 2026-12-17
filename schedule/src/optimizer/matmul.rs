//! Target-neutral recognition of matrix multiplication candidates.
//!
//! Analysis is pure and valid only for the supplied graph snapshot. Candidates
//! retain original linked UOps and carry no target layout or plan identity.

use std::cmp::Reverse;
use std::collections::HashMap;
use std::sync::Arc;

use svod_dtype::DType;
use svod_ir::{AxisId, BinaryOp, Op, ReduceOp, UOp, ops};

use super::tc::matmul_operands;

#[derive(Debug, Clone)]
pub struct AxisBinding {
    pub axis: AxisId,
    /// The original RANGE node, retained for exact graph identity.
    pub range: Arc<UOp>,
    /// The original RANGE bound, not a copied expression.
    pub end: Arc<UOp>,
}

#[derive(Debug, Clone)]
pub struct MatmulAxes {
    /// Output order, outermost to innermost.
    pub batch: Vec<AxisBinding>,
    /// Output order, outermost to innermost.
    pub m: Vec<AxisBinding>,
    /// Output order, outermost to innermost.
    pub n: Vec<AxisBinding>,
    /// Original REDUCE source order, outermost to innermost.
    pub k: Vec<AxisBinding>,
}

#[derive(Debug, Clone)]
pub enum OperandAxis {
    Axis(AxisBinding),
    Broadcast { extent: Arc<UOp> },
}

#[derive(Debug, Clone)]
pub struct OperandMap {
    /// The peeled operand value root. Its original graph remains linked through the candidate.
    pub value: Arc<UOp>,
    /// Semantic coordinates, not a physical buffer layout: A uses batch/M/K,
    /// B uses batch/K/N, and C uses batch/M/N.
    pub dims: Vec<OperandAxis>,
    /// Original index/load/view/cast roots retained in deterministic walk order.
    pub provenance: Vec<Arc<UOp>>,
}

#[derive(Debug, Clone)]
pub struct OperandMaps {
    pub a: OperandMap,
    pub b: OperandMap,
    pub c: Option<OperandMap>,
}

#[derive(Debug, Clone)]
pub enum OutputAxis {
    Batch(AxisBinding),
    M(AxisBinding),
    N(AxisBinding),
}

#[derive(Debug, Clone)]
pub struct OutputMap {
    /// Authoritative output order taken from direct sink or END RANGE sources.
    pub dims: Vec<OutputAxis>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AccumulatorInitialization {
    Zero,
    PostAdd,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MatmulReduceOp {
    Sum,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Reassociation {
    SourceOrdered,
    DeterministicTargetOrder,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MatmulReduction {
    pub op: MatmulReduceOp,
    pub reassociation: Reassociation,
}

#[derive(Debug, Clone)]
pub struct MatmulSpec {
    pub axes: MatmulAxes,
    pub operands: OperandMaps,
    pub output: OutputMap,
    pub product_dtype: DType,
    pub accumulator_dtype: DType,
    pub initialization: AccumulatorInitialization,
    pub reduction: MatmulReduction,
    /// The original MUL, before target rewriting or operand commutation.
    pub mul: Arc<UOp>,
    /// Direct and exchanged M/N role choices for the existing NVIDIA trials.
    /// This does not alter the authoritative semantic output order above.
    pub axis_choices: Vec<MatmulAxisChoice>,
}

#[derive(Debug, Clone)]
pub struct MatmulAxisChoice {
    pub n: Arc<UOp>,
    pub m: Arc<UOp>,
    pub k: Arc<UOp>,
}

/// A transient candidate for one unchanged graph snapshot.
#[derive(Debug, Clone)]
pub struct MatmulCandidate {
    /// The REDUCE for Zero, or the whole outer ADD for PostAdd.
    pub root: Arc<UOp>,
    /// The exact original REDUCE node in the input graph.
    pub reduce: Arc<UOp>,
    pub spec: MatmulSpec,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NotMatmulReason {
    NotAdd,
    MissingMul,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MatmulHazard {
    MissingMRange,
    MissingNRange,
    ReduceRangeMissingFromOperand { range: Arc<UOp> },
    RepeatedOperandRange { range: Arc<UOp> },
    RepeatedReduceRange { range: Arc<UOp> },
    ConflictingAxisRole { axis: AxisId },
    ConflictingAxisBounds { axis: AxisId },
    UnsupportedDtype { dtype: DType },
    UnsupportedCast,
    UnsupportedOperand { operand: Arc<UOp> },
    GatedOperand { operand: Arc<UOp> },
    UnprovenOutputMapping,
    MissingOutputRange { range: Arc<UOp> },
    UnassignedOutputRange { range: Arc<UOp> },
    RepeatedOutputRange { range: Arc<UOp> },
    AliasedOutput { output: Arc<UOp>, input: Arc<UOp> },
    PostAddCDependsOnK { range: Arc<UOp> },
    PostAddCDtypeMismatch,
    PostAddBroadcastUnsupported,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MatmulDeclineReason {
    NoReduce,
    NotMatmul(NotMatmulReason),
    CandidateHazard(MatmulHazard),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MatmulDecline {
    pub op: Arc<UOp>,
    pub reason: MatmulDeclineReason,
}

#[derive(Debug, Clone)]
pub struct MatmulAnalysis {
    pub candidates: Vec<MatmulCandidate>,
    pub declines: Vec<MatmulDecline>,
}

/// Enumerate matmul candidates in deterministic sink toposort order.
///
/// Ordinary declines are reported, not returned as errors. Output order comes
/// only from direct sink or END RANGE sources; simple consuming STOREs must use
/// exactly the same output axes and may not alias an input. Other output
/// mappings conservatively decline rather than inferring an order from shape or
/// a flattened address.
pub fn analyze_matmul(sink: &Arc<UOp>) -> MatmulAnalysis {
    let nodes = sink.toposort();
    let mut users: HashMap<u64, Vec<Arc<UOp>>> = HashMap::new();
    for node in &nodes {
        for child in node.op().children() {
            users.entry(child.id).or_default().push(node.clone());
        }
    }

    let mut candidates = Vec::new();
    let mut declines = Vec::new();
    let mut reduce_count = 0usize;
    for reduce in nodes.iter().filter(|node| matches!(node.op(), Op::Reduce(..))) {
        reduce_count += 1;
        match analyze_reduce(reduce, sink, &nodes, &users) {
            Ok(candidate) => candidates.push(candidate),
            Err(reason) => {
                let op = match &reason {
                    MatmulDeclineReason::CandidateHazard(
                        MatmulHazard::PostAddCDependsOnK { .. }
                        | MatmulHazard::PostAddCDtypeMismatch
                        | MatmulHazard::PostAddBroadcastUnsupported,
                    ) => {
                        users.get(&reduce.id).and_then(|users| users.first()).cloned().unwrap_or_else(|| reduce.clone())
                    }
                    _ => reduce.clone(),
                };
                declines.push(MatmulDecline { op, reason });
            }
        }
    }

    if reduce_count == 0 {
        declines.push(MatmulDecline { op: sink.clone(), reason: MatmulDeclineReason::NoReduce });
    }
    MatmulAnalysis { candidates, declines }
}

fn analyze_reduce(
    reduce: &Arc<UOp>,
    sink: &Arc<UOp>,
    nodes: &[Arc<UOp>],
    users: &HashMap<u64, Vec<Arc<UOp>>>,
) -> Result<MatmulCandidate, MatmulDeclineReason> {
    let Op::Reduce(ops::Reduce { reduce_op, src, ranges, .. }) = reduce.op() else {
        unreachable!("filtered to REDUCE nodes");
    };
    if *reduce_op != ReduceOp::Add {
        return Err(MatmulDeclineReason::NotMatmul(NotMatmulReason::NotAdd));
    }
    let (mul, cast_count) = peeled_mul(src);
    if cast_count > 1 {
        return Err(hazard(MatmulHazard::UnsupportedCast));
    }
    let Some((a, b)) = matmul_operands(reduce) else {
        return Err(MatmulDeclineReason::NotMatmul(NotMatmulReason::MissingMul));
    };
    for value in [&a, &b, &mul, reduce] {
        if value.dtype().is_image() || value.dtype().scalar().is_none() {
            return Err(hazard(MatmulHazard::UnsupportedDtype { dtype: value.dtype() }));
        }
    }
    if cast_count == 0 && mul.dtype() != reduce.dtype() {
        return Err(hazard(MatmulHazard::UnsupportedDtype { dtype: reduce.dtype() }));
    }

    let a = OperandUses::analyze(&a).map_err(hazard)?;
    let b = OperandUses::analyze(&b).map_err(hazard)?;
    for operand in [&a, &b] {
        if let Some(range) = operand.repeated_range() {
            return Err(hazard(MatmulHazard::RepeatedOperandRange { range }));
        }
    }

    let k_ranges: Vec<_> = ranges.iter().cloned().collect();
    let mut seen_k = Vec::new();
    for range in &k_ranges {
        if seen_k.iter().any(|other| axis_id(other) == axis_id(range)) {
            return Err(hazard(MatmulHazard::RepeatedReduceRange { range: range.clone() }));
        }
        seen_k.push(range.clone());
    }
    check_conflicts(a.ranges.iter().chain(b.ranges.iter()).chain(k_ranges.iter()))?;

    for range in &k_ranges {
        if (a.count(range) == 0 || b.count(range) == 0) && !crate::rangeify::indexing::is_unit_axis(range) {
            return Err(hazard(MatmulHazard::ReduceRangeMissingFromOperand { range: range.clone() }));
        }
    }

    let mut shared: Vec<_> = a
        .ranges
        .iter()
        .filter(|range| !k_ranges.iter().any(|k| Arc::ptr_eq(range, k)))
        .filter(|range| b.ranges.iter().any(|other| Arc::ptr_eq(range, other)))
        .cloned()
        .collect();
    let mut m: Vec<_> = a
        .ranges
        .iter()
        .filter(|range| !k_ranges.iter().any(|k| Arc::ptr_eq(range, k)))
        .filter(|range| !b.ranges.iter().any(|other| Arc::ptr_eq(range, other)))
        .cloned()
        .collect();
    let mut n: Vec<_> = b
        .ranges
        .iter()
        .filter(|range| !k_ranges.iter().any(|k| Arc::ptr_eq(range, k)))
        .filter(|range| !a.ranges.iter().any(|other| Arc::ptr_eq(range, other)))
        .cloned()
        .collect();
    let Op::Sink(ops::Sink { sources: sink_sources, .. }) = sink.op() else {
        return Err(hazard(MatmulHazard::UnprovenOutputMapping));
    };
    let declared_output_sources: Vec<_> = sink_sources
        .iter()
        .flat_map(|node| match node.op() {
            Op::Range(..) => vec![node.clone()],
            Op::End(ops::End { ranges, .. }) => ranges.to_vec(),
            _ => vec![],
        })
        .collect();
    let canonical_tail = declared_output_sources.len() >= 2 && {
        let split = declared_output_sources.len() - 2;
        let (m_output, n_output) = (&declared_output_sources[split], &declared_output_sources[split + 1]);
        (m.iter().any(|range| Arc::ptr_eq(range, m_output))
            || m.is_empty() && crate::rangeify::indexing::is_unit_axis(m_output))
            && (n.iter().any(|range| Arc::ptr_eq(range, n_output))
                || n.is_empty() && crate::rangeify::indexing::is_unit_axis(n_output))
    };
    if declared_output_sources.len() >= 3 && canonical_tail {
        let split = declared_output_sources.len() - 2;
        let (batch_output, mn_output) = declared_output_sources.split_at(split);
        for range in batch_output {
            if k_ranges.iter().any(|k| Arc::ptr_eq(range, k)) {
                return Err(hazard(MatmulHazard::ConflictingAxisRole { axis: axis_id(range) }));
            }
            if a.count(range) == 0 && b.count(range) == 0 {
                if used_by_other_store(range, reduce, nodes) {
                    continue;
                }
                if !crate::rangeify::indexing::is_unit_axis(range) {
                    return Err(hazard(MatmulHazard::UnassignedOutputRange { range: range.clone() }));
                }
            }
            m.retain(|other| !Arc::ptr_eq(other, range));
            n.retain(|other| !Arc::ptr_eq(other, range));
            if !shared.iter().any(|other| Arc::ptr_eq(other, range)) {
                shared.push(range.clone());
            }
        }
        if m.is_empty() && crate::rangeify::indexing::is_unit_axis(&mn_output[0]) {
            m.push(mn_output[0].clone());
        }
        if n.is_empty() && crate::rangeify::indexing::is_unit_axis(&mn_output[1]) {
            n.push(mn_output[1].clone());
        }
    } else if shared.is_empty() && declared_output_sources.len() == 2 && (m.is_empty() || n.is_empty()) {
        let first = &declared_output_sources[0];
        let second = &declared_output_sources[1];
        match (m.is_empty(), n.is_empty()) {
            (true, false)
                if crate::rangeify::indexing::is_unit_axis(first) && Arc::ptr_eq(second, &n[0]) && n.len() == 1 =>
            {
                m.push(first.clone());
            }
            (false, true)
                if crate::rangeify::indexing::is_unit_axis(second) && Arc::ptr_eq(first, &m[0]) && m.len() == 1 =>
            {
                n.push(second.clone());
            }
            (true, true)
                if crate::rangeify::indexing::is_unit_axis(first)
                    && crate::rangeify::indexing::is_unit_axis(second) =>
            {
                m.push(first.clone());
                n.push(second.clone());
            }
            _ => {}
        }
    }
    if m.is_empty() {
        return Err(hazard(MatmulHazard::MissingMRange));
    }
    if n.is_empty() {
        return Err(hazard(MatmulHazard::MissingNRange));
    }
    let output_ranges: Vec<_> = shared.iter().chain(m.iter()).chain(n.iter()).cloned().collect();
    check_conflicts(output_ranges.iter().chain(
        declared_output_sources.iter().filter(|range| output_ranges.iter().any(|used| axis_id(used) == axis_id(range))),
    ))?;
    for range in &output_ranges {
        if !declared_output_sources.iter().any(|other| Arc::ptr_eq(range, other)) {
            return Err(hazard(MatmulHazard::MissingOutputRange { range: range.clone() }));
        }
    }
    for range in declared_output_sources.iter().filter(|range| !output_ranges.iter().any(|out| Arc::ptr_eq(range, out)))
    {
        if !used_by_other_store(range, reduce, nodes) {
            return Err(hazard(MatmulHazard::UnassignedOutputRange { range: range.clone() }));
        }
    }
    let output_sources: Vec<_> = declared_output_sources
        .iter()
        .filter(|range| output_ranges.iter().any(|out| Arc::ptr_eq(range, out)))
        .cloned()
        .collect();

    let batch = ordered_bindings(&shared, &output_sources);
    let m = ordered_bindings(&m, &output_sources);
    let n = ordered_bindings(&n, &output_sources);
    let k = bindings(&k_ranges);
    let mut output = OutputMap { dims: Vec::with_capacity(output_sources.len()) };
    for range in &output_sources {
        if output_sources.iter().filter(|other| Arc::ptr_eq(other, range)).count() != 1 {
            return Err(hazard(MatmulHazard::RepeatedOutputRange { range: range.clone() }));
        }
        let Some(axis) = output_axis(range, &batch, &m, &n) else {
            return Err(hazard(MatmulHazard::UnassignedOutputRange { range: range.clone() }));
        };
        output.dims.push(axis);
    }

    let a_map = operand_map(a.value.clone(), &batch, &m, &k, &[], &a, a.provenance.clone());
    let b_map = operand_map(b.value.clone(), &batch, &[], &k, &n, &b, b.provenance.clone());
    let mut spec = MatmulSpec {
        axes: MatmulAxes { batch, m, n, k },
        operands: OperandMaps { a: a_map, b: b_map, c: None },
        output,
        product_dtype: mul.dtype(),
        accumulator_dtype: reduce.dtype(),
        initialization: AccumulatorInitialization::Zero,
        reduction: MatmulReduction { op: MatmulReduceOp::Sum, reassociation: Reassociation::SourceOrdered },
        mul,
        axis_choices: Vec::new(),
    };

    let mut claim_root = reduce.clone();
    let reduce_users = users.get(&reduce.id).map_or(&[][..], Vec::as_slice);
    if let [root] = reduce_users
        && let Some(c) = post_add_operand(root, reduce)
    {
        add_post_add(&mut spec, root, reduce, &c)?;
        claim_root = root.clone();
    }

    validate_output_stores(reduce, nodes, &output_ranges, &spec)?;
    spec.axis_choices = axis_choices(&spec.axes);
    Ok(MatmulCandidate { root: claim_root, reduce: reduce.clone(), spec })
}

fn peeled_mul(src: &Arc<UOp>) -> (Arc<UOp>, usize) {
    let mut mul = src.clone();
    let mut casts = 0;
    while let Op::Cast(ops::Cast { src, .. }) = mul.op() {
        mul = src.clone();
        casts += 1;
    }
    (mul, casts)
}

fn post_add_operand(root: &Arc<UOp>, reduce: &Arc<UOp>) -> Option<Arc<UOp>> {
    let Op::Binary(BinaryOp::Add, lhs, rhs) = root.op() else { return None };
    let c = if Arc::ptr_eq(lhs, reduce) {
        rhs
    } else if Arc::ptr_eq(rhs, reduce) {
        lhs
    } else {
        return None;
    };
    if matches!(c.op(), Op::Reduce(..)) {
        return None;
    }
    Some(c.clone())
}

fn add_post_add(
    spec: &mut MatmulSpec,
    root: &Arc<UOp>,
    reduce: &Arc<UOp>,
    c: &Arc<UOp>,
) -> Result<(), MatmulDeclineReason> {
    let c_uses = OperandUses::analyze(c).map_err(hazard)?;
    if let Some(range) = c_uses.repeated_range() {
        return Err(hazard(MatmulHazard::RepeatedOperandRange { range }));
    }
    if c.dtype() != reduce.dtype() {
        return Err(hazard(MatmulHazard::PostAddCDtypeMismatch));
    }
    let output_ranges: Vec<_> = spec
        .axes
        .batch
        .iter()
        .chain(spec.axes.m.iter())
        .chain(spec.axes.n.iter())
        .map(|binding| binding.range.clone())
        .collect();
    for range in spec.axes.k.iter().map(|binding| &binding.range) {
        if c_uses.count(range) != 0 {
            return Err(hazard(MatmulHazard::PostAddCDependsOnK { range: range.clone() }));
        }
    }
    if let Some(range) = c_uses.ranges.iter().find(|range| !output_ranges.iter().any(|out| Arc::ptr_eq(range, out))) {
        return Err(hazard(MatmulHazard::UnassignedOutputRange { range: range.clone() }));
    }
    if output_ranges.iter().any(|range| c_uses.count(range) != 1) {
        return Err(hazard(MatmulHazard::PostAddBroadcastUnsupported));
    }
    check_conflicts(c_uses.ranges.iter().chain(output_ranges.iter()))?;
    spec.operands.c = Some(operand_map(
        c.clone(),
        &spec.axes.batch,
        &spec.axes.m,
        &[],
        &spec.axes.n,
        &c_uses,
        c_uses.provenance.clone(),
    ));
    spec.initialization = AccumulatorInitialization::PostAdd;
    spec.accumulator_dtype = root.dtype();
    Ok(())
}

fn used_by_other_store(range: &Arc<UOp>, reduce: &Arc<UOp>, nodes: &[Arc<UOp>]) -> bool {
    nodes.iter().any(|node| {
        let Op::Store(ops::Store { index, value, .. }) = node.op() else { return false };
        !value.toposort().iter().any(|value| Arc::ptr_eq(value, reduce))
            && index.backward_slice().iter().any(|node| Arc::ptr_eq(node, range))
    })
}

fn validate_output_stores(
    reduce: &Arc<UOp>,
    nodes: &[Arc<UOp>],
    output_ranges: &[Arc<UOp>],
    spec: &MatmulSpec,
) -> Result<(), MatmulDeclineReason> {
    let inputs = [&spec.operands.a, &spec.operands.b];
    for node in nodes {
        let Op::Store(ops::Store { index, value, gate }) = node.op() else { continue };
        if !value.toposort().iter().any(|value| Arc::ptr_eq(value, reduce)) {
            continue;
        }
        if let Some(gate) = gate {
            return Err(hazard(MatmulHazard::GatedOperand { operand: gate.clone() }));
        }
        let output = OperandUses::analyze(index).map_err(hazard)?;
        if let Some(range) = output.repeated_range() {
            return Err(hazard(MatmulHazard::UnassignedOutputRange { range }));
        }
        for range in output_ranges {
            if output.count(range) == 0 && !crate::rangeify::indexing::is_unit_axis(range) {
                return Err(hazard(MatmulHazard::MissingOutputRange { range: range.clone() }));
            }
        }
        if let Some(range) = output.ranges.iter().find(|range| !output_ranges.iter().any(|out| Arc::ptr_eq(range, out)))
        {
            return Err(hazard(MatmulHazard::UnassignedOutputRange { range: range.clone() }));
        }

        let output_storage = storage_roots(index);
        for input in inputs.into_iter().chain(spec.operands.c.as_ref()) {
            if let Some(input_storage) = storage_roots(&input.value)
                .into_iter()
                .find(|input| output_storage.iter().any(|output| Arc::ptr_eq(output, input)))
            {
                return Err(hazard(MatmulHazard::AliasedOutput { output: index.clone(), input: input_storage }));
            }
        }
    }
    Ok(())
}

fn storage_roots(value: &Arc<UOp>) -> Vec<Arc<UOp>> {
    value
        .backward_slice()
        .into_iter()
        .filter(|node| matches!(node.op(), Op::Buffer(..) | Op::Param(..) | Op::MSelect(..) | Op::MStack(..)))
        .collect()
}

fn operand_map(
    value: Arc<UOp>,
    batch: &[AxisBinding],
    m: &[AxisBinding],
    k: &[AxisBinding],
    n: &[AxisBinding],
    uses: &OperandUses,
    provenance: Vec<Arc<UOp>>,
) -> OperandMap {
    let mut dims = Vec::new();
    for binding in batch {
        if uses.count(&binding.range) == 0 {
            dims.push(OperandAxis::Broadcast { extent: binding.end.clone() });
        } else {
            dims.push(OperandAxis::Axis(binding.clone()));
        }
    }
    for binding in m.iter().chain(k.iter()).chain(n.iter()) {
        dims.push(OperandAxis::Axis(binding.clone()));
    }
    OperandMap { value, dims, provenance }
}

fn ordered_bindings(ranges: &[Arc<UOp>], output: &[Arc<UOp>]) -> Vec<AxisBinding> {
    output.iter().filter_map(|range| ranges.iter().find(|other| Arc::ptr_eq(range, other))).map(binding).collect()
}

fn bindings(ranges: &[Arc<UOp>]) -> Vec<AxisBinding> {
    ranges.iter().map(binding).collect()
}

fn binding(range: &Arc<UOp>) -> AxisBinding {
    let Op::Range(ops::Range { axis_id, end, .. }) = range.op() else { unreachable!("RANGE list") };
    AxisBinding { axis: axis_id.clone(), range: range.clone(), end: end.clone() }
}

fn output_axis(range: &Arc<UOp>, batch: &[AxisBinding], m: &[AxisBinding], n: &[AxisBinding]) -> Option<OutputAxis> {
    let binding = binding(range);
    if batch.iter().any(|other| Arc::ptr_eq(&other.range, range)) {
        Some(OutputAxis::Batch(binding))
    } else if m.iter().any(|other| Arc::ptr_eq(&other.range, range)) {
        Some(OutputAxis::M(binding))
    } else if n.iter().any(|other| Arc::ptr_eq(&other.range, range)) {
        Some(OutputAxis::N(binding))
    } else {
        None
    }
}

struct OperandUses {
    value: Arc<UOp>,
    ranges: Vec<Arc<UOp>>,
    counts: HashMap<u64, usize>,
    provenance: Vec<Arc<UOp>>,
}

impl OperandUses {
    fn analyze(value: &Arc<UOp>) -> Result<Self, MatmulHazard> {
        let mut nodes = Vec::new();
        let mut seen = std::collections::HashSet::new();
        let mut provenance = Vec::new();
        collect_value_nodes(value, &mut nodes, &mut seen, &mut provenance)?;
        let address_nodes: std::collections::HashSet<u64> = nodes
            .iter()
            .filter_map(|node| match node.op() {
                Op::Index(ops::Index { indices, .. }) => Some(indices),
                _ => None,
            })
            .flat_map(|indices| indices.iter().flat_map(|index| index.backward_slice()))
            .map(|node| node.id)
            .collect();
        let mut ranges = Vec::new();
        let mut node_counts: HashMap<u64, HashMap<u64, usize>> = HashMap::new();
        for node in &nodes {
            if matches!(node.op(), Op::Range(..)) {
                ranges.push(node.clone());
                node_counts.insert(node.id, HashMap::from([(node.id, 1)]));
                continue;
            }
            let address = address_nodes.contains(&node.id);
            let mut merged = HashMap::new();
            for child in value_edges(node)? {
                for (id, count) in node_counts.get(&child.id).into_iter().flat_map(|counts| counts.iter()) {
                    let entry = merged.entry(*id).or_insert(0);
                    *entry = if address { (*entry + count).min(2) } else { (*entry).max(*count) };
                }
            }
            node_counts.insert(node.id, merged);
        }
        let counts = node_counts.remove(&value.id).unwrap_or_default();
        Ok(Self { value: value.clone(), ranges, counts, provenance })
    }

    fn count(&self, range: &Arc<UOp>) -> usize {
        self.counts.get(&range.id).copied().unwrap_or(0)
    }

    fn repeated_range(&self) -> Option<Arc<UOp>> {
        self.ranges.iter().find(|range| self.count(range) > 1).cloned()
    }
}

fn collect_value_nodes(
    node: &Arc<UOp>,
    nodes: &mut Vec<Arc<UOp>>,
    seen: &mut std::collections::HashSet<u64>,
    provenance: &mut Vec<Arc<UOp>>,
) -> Result<(), MatmulHazard> {
    if !seen.insert(node.id) {
        return Ok(());
    }
    if is_provenance(node) {
        provenance.push(node.clone());
    }
    for child in value_edges(node)? {
        collect_value_nodes(&child, nodes, seen, provenance)?;
    }
    nodes.push(node.clone());
    Ok(())
}

fn value_edges(node: &Arc<UOp>) -> Result<Vec<Arc<UOp>>, MatmulHazard> {
    Ok(match node.op() {
        Op::Const(_) | Op::Unique(_) | Op::LUnique(_) | Op::Noop | Op::VConst(_) | Op::DefineVar(..) => vec![],
        Op::Buffer(..) | Op::Param(..) => vec![],
        Op::Range(..) => vec![],
        Op::Unary(_, src) => vec![src.clone()],
        Op::Binary(_, a, b) => vec![a.clone(), b.clone()],
        Op::Ternary(_, a, b, c) => vec![a.clone(), b.clone(), c.clone()],
        Op::Cast(ops::Cast { src, .. }) | Op::BitCast(ops::BitCast { src, .. }) => vec![src.clone()],
        Op::MSelect(ops::MSelect { buffer, .. }) => vec![buffer.clone()],
        Op::Slice(ops::Slice { buffer, offset, .. }) => vec![buffer.clone(), offset.clone()],
        Op::Index(ops::Index { buffer, indices }) => {
            std::iter::once(buffer.clone()).chain(indices.iter().cloned()).collect()
        }
        Op::Load(ops::Load { index, alt, gate }) => {
            if alt.is_some() || gate.is_some() {
                return Err(MatmulHazard::GatedOperand { operand: node.clone() });
            }
            vec![index.clone()]
        }
        Op::Copy(ops::Copy { src, .. })
        | Op::Permute(ops::Permute { src, .. })
        | Op::Flip(ops::Flip { src, .. })
        | Op::Detach(ops::Detach { src })
        | Op::Contiguous(ops::Contiguous { src, .. })
        | Op::ContiguousBackward(ops::ContiguousBackward { src })
        | Op::Precast(ops::Precast { src }) => vec![src.clone()],
        Op::Reshape(ops::Reshape { src, .. })
        | Op::Expand(ops::Expand { src, .. })
        | Op::Pad(ops::Pad { src, .. })
        | Op::Shrink(ops::Shrink { src, .. })
        | Op::Multi(ops::Multi { src, .. }) => vec![src.clone()],
        Op::Bind(ops::Bind { var, value }) => vec![var.clone(), value.clone()],
        _ => return Err(MatmulHazard::UnsupportedOperand { operand: node.clone() }),
    })
}

fn is_provenance(node: &Arc<UOp>) -> bool {
    matches!(
        node.op(),
        Op::Index(..)
            | Op::Load(..)
            | Op::Slice(..)
            | Op::MSelect(..)
            | Op::Cast(..)
            | Op::BitCast(..)
            | Op::Reshape(..)
            | Op::Permute(..)
            | Op::Expand(..)
            | Op::Pad(..)
            | Op::Shrink(..)
            | Op::Flip(..)
            | Op::Copy(..)
            | Op::Detach(..)
            | Op::Contiguous(..)
            | Op::ContiguousBackward(..)
            | Op::Precast(..)
    )
}

fn check_conflicts<'a>(ranges: impl IntoIterator<Item = &'a Arc<UOp>>) -> Result<(), MatmulDeclineReason> {
    let mut seen: HashMap<AxisId, (Arc<UOp>, Arc<UOp>)> = HashMap::new();
    for range in ranges {
        let axis = axis_id(range);
        if let Some((other, other_end)) = seen.get(&axis) {
            if !Arc::ptr_eq(other_end, range_end(range)) {
                return Err(hazard(MatmulHazard::ConflictingAxisBounds { axis }));
            }
            if !Arc::ptr_eq(other, range) {
                return Err(hazard(MatmulHazard::ConflictingAxisRole { axis }));
            }
        } else {
            seen.insert(axis, (range.clone(), range_end(range).clone()));
        }
    }
    Ok(())
}

fn axis_choices(axes: &MatmulAxes) -> Vec<MatmulAxisChoice> {
    if axes
        .m
        .iter()
        .chain(&axes.n)
        .chain(&axes.k)
        .any(|binding| crate::rangeify::indexing::is_unit_axis(&binding.range))
    {
        return Vec::new();
    }
    // Existing TC trials use descending axis IDs; axes.k retains semantic source order.
    let mut m: Vec<_> = axes.m.iter().map(|binding| binding.range.clone()).collect();
    let mut n: Vec<_> = axes.n.iter().map(|binding| binding.range.clone()).collect();
    m.sort_by_key(|range| Reverse(axis_id(range)));
    n.sort_by_key(|range| Reverse(axis_id(range)));
    let mut k: Vec<_> = axes.k.iter().map(|binding| binding.range.clone()).collect();
    k.sort_by_key(|range| Reverse(axis_id(range)));
    let mut choices = Vec::with_capacity(2 * m.len() * n.len() * k.len());
    for (n_side, m_side) in [(&n, &m), (&m, &n)] {
        for n in n_side {
            for m in m_side {
                for k in &k {
                    choices.push(MatmulAxisChoice { n: n.clone(), m: m.clone(), k: k.clone() });
                }
            }
        }
    }
    choices
}

fn axis_id(range: &Arc<UOp>) -> AxisId {
    let Op::Range(ops::Range { axis_id, .. }) = range.op() else { unreachable!("RANGE list") };
    axis_id.clone()
}

fn range_end(range: &Arc<UOp>) -> &Arc<UOp> {
    let Op::Range(ops::Range { end, .. }) = range.op() else { unreachable!("RANGE list") };
    end
}

fn hazard(reason: MatmulHazard) -> MatmulDeclineReason {
    MatmulDeclineReason::CandidateHazard(reason)
}
