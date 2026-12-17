use std::sync::Arc;

use smallvec::smallvec;
use svod_dtype::{DType, DeviceSpec};
use svod_ir::ops;
use svod_ir::{
    AxisId, AxisType, BackendId, ConstValue, LaunchProjection, Op, PhysicalBufferBinding, PhysicalPlan,
    PhysicalProgramPlan, PhysicalProgramSequence, PhysicalSequenceStep, PhysicalTemporary, PhysicalTemporaryAccess,
    PlanIdentity, ProgramInfo, StageDigest, UOp,
};

use super::cube::{CubePlan, CubePlanDecision, CubeTarget, plan_kernel_detailed};
use super::plan::{self, AscendTarget, VectorPlan};
use crate::{Error, Result};

pub const COMPOSITE_PLAN_SCHEMA_VERSION: u32 = 1;
const CUBE_MARKER: &str = "svod.ascend.sequence.v1:cube";
const VECTOR_MARKER: &str = "svod.ascend.sequence.v1:vector";

#[derive(Debug)]
pub struct VectorExecutionPlan {
    original: Arc<UOp>,
    pub plan: VectorPlan,
    identity: PlanIdentity,
}

impl VectorExecutionPlan {
    fn new(original: Arc<UOp>, plan: VectorPlan, identity: PlanIdentity) -> Self {
        Self { original, plan, identity }
    }

    fn projection(&self, post: &Arc<UOp>) -> Result<LaunchProjection> {
        let blocks = post
            .toposort()
            .into_iter()
            .find_map(|node| match node.op() {
                Op::Special(ops::Special { end, name }) if name == "gidx0" => Some(end.clone()),
                _ => None,
            })
            .unwrap_or_else(|| UOp::index_const(self.plan.blocks as i64));
        Ok(LaunchProjection { global_size: [blocks, UOp::index_const(1), UOp::index_const(1)], local_size: None })
    }

    fn finalize_execution(&self, post: Arc<UOp>, target: &AscendTarget) -> Result<PhysicalProgramPlan> {
        let linear = svod_schedule::linearize(post.clone());
        let region = plan::recognize_tiled_region(&linear, target).ok_or_else(|| Error::AscendPlan {
            reason: "accepted Vector SiLU lost its tiled region after post passes".into(),
        })?;
        if region.plan != self.plan {
            return Err(Error::AscendPlan {
                reason: format!(
                    "accepted Vector SiLU changed its physical tile plan: expected {:?}, got {:?}",
                    self.plan, region.plan
                ),
            });
        }
        let launch = self.projection(&post)?;
        let choices = StageDigest::sha256(
            format!("ascend-vector-sequence-v1;{};original={}", self.plan.identity(), self.original.content_hash)
                .as_bytes(),
        );
        let identity = PlanIdentity::for_program(&post, &launch, BackendId::new("ascend"), 1, choices)
            .map_err(|error| Error::AscendPlan { reason: format!("cannot identify Vector child: {error}") })?;
        Ok(PhysicalProgramPlan {
            identity: identity.clone(),
            program: post,
            launch,
            physical: Arc::new(Self { original: self.original.clone(), plan: self.plan.clone(), identity }),
        })
    }
}

impl PhysicalPlan for VectorExecutionPlan {
    fn identity(&self) -> &PlanIdentity {
        &self.identity
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

#[derive(Debug)]
pub struct CompositePlan {
    original: Arc<UOp>,
    cube: CubePlan,
    vector: VectorPlan,
    vector_original: Arc<UOp>,
    target: AscendTarget,
    device: DeviceSpec,
    elements: usize,
    identity: PlanIdentity,
}

impl CompositePlan {
    pub fn plan(
        sink: &Arc<UOp>,
        target: &AscendTarget,
        cube_target: &CubeTarget,
    ) -> Option<(Arc<UOp>, Arc<dyn PhysicalPlan>)> {
        let Op::Sink(ops::Sink { sources, info }) = sink.op() else { return None };
        let [end] = sources.as_slice() else { return None };
        let Op::End(ops::End { computation: store, ranges }) = end.op() else { return None };
        let Op::Store(ops::Store { index: output, value, gate: None }) = store.op() else { return None };
        let reduce = plan::silu_input(value)?;
        if !matches!(reduce.op(), Op::Reduce(..)) {
            return None;
        }
        let Op::Index(ops::Index { buffer: output_buffer, indices }) = output.op() else { return None };
        let Op::Param(ops::Param { arg, .. }) = output_buffer.op() else { return None };
        if arg.slot != 0 || output_buffer.dtype() != DType::Float32 {
            return None;
        }
        let device = arg.device.clone()?;
        let elements = output_buffer
            .shape()
            .ok()
            .flatten()?
            .iter()
            .try_fold(1usize, |product, dim| dim.as_const().and_then(|dim| product.checked_mul(dim)))?;

        let cube_output = UOp::param(0, elements, DType::Float32, Some(device.clone()));
        let cube_index = UOp::index().buffer(cube_output).indices(indices.clone()).call().ok()?;
        let cube_sink = UOp::sink(vec![cube_index.store(reduce.clone()).end(ranges.clone())]);
        let CubePlanDecision::Claimed(cube_claim) = plan_kernel_detailed(&cube_sink, cube_target) else {
            return None;
        };

        let vector_input = UOp::param(1, elements, DType::Float32, Some(device.clone()));
        let flat = UOp::range_axis_dtype(
            UOp::const_(DType::Int32, ConstValue::Int(elements as i64)),
            AxisId::Renumbered(0),
            AxisType::Weak,
            DType::Int32,
        );
        let flat = if elements == 1 { flat.with_tag(smallvec![svod_ir::uop::canonical::TAG_UNIT_AXIS]) } else { flat };
        let element = |buffer: &Arc<UOp>| UOp::index().buffer(buffer.clone()).indices(vec![flat.clone()]).call().ok();
        let x = UOp::load().index(element(&vector_input)?).call();
        let scale = UOp::const_(DType::Float32, ConstValue::Float(-1.0 / std::f64::consts::LN_2));
        let exp2 = x.try_mul(&scale).ok()?.try_exp2().ok()?;
        let one = UOp::const_(DType::Float32, ConstValue::Float(1.0));
        let sigmoid = UOp::try_reciprocal(&one.try_add(&exp2).ok()?).ok()?;
        let vector_value = x.try_mul(&sigmoid).ok()?;
        let vector_sink = UOp::sink(vec![element(output_buffer)?.store(vector_value).end(smallvec![flat])]);
        let vector = plan::plan_contiguous_silu(&vector_sink, target)?;

        let choices = StageDigest::sha256(composite_choices(sink, &cube_claim.pending, &vector, elements).as_slice());
        let identity = PlanIdentity {
            backend: BackendId::new("ascend"),
            schema: COMPOSITE_PLAN_SCHEMA_VERSION,
            choices,
            planned_program: StageDigest::sha256(&sink.content_hash.to_be_bytes()),
            launch: cube_claim.pending.identity().launch,
        };
        let pending = Arc::new(Self {
            original: sink.clone(),
            cube: cube_claim.pending.as_ref().clone(),
            vector: vector.clone(),
            vector_original: vector_sink.clone(),
            target: *target,
            device,
            elements,
            identity,
        });
        let cube_marker = UOp::custom(smallvec![cube_claim.sink], CUBE_MARKER.into(), DType::Void);
        let vector_marker = UOp::custom(smallvec![vector_sink], VECTOR_MARKER.into(), DType::Void);
        let claimed = match info {
            Some(info) => UOp::sink_with_info(vec![cube_marker, vector_marker], info.clone()),
            None => UOp::sink(vec![cube_marker, vector_marker]),
        };
        Some((claimed, pending))
    }

    fn child(post: &Arc<UOp>, marker: &str) -> Result<Arc<UOp>> {
        let mut matches = post.toposort().into_iter().filter_map(|node| match node.op() {
            Op::Custom(ops::Custom { deps, code })
                if code == marker && deps.len() == 1 && matches!(deps[0].op(), Op::Sink(..)) =>
            {
                Some(deps[0].clone())
            }
            _ => None,
        });
        let child =
            matches.next().ok_or_else(|| Error::AscendPlan { reason: format!("composite lost child {marker}") })?;
        if matches.next().is_some() {
            return Err(Error::AscendPlan { reason: format!("composite has duplicate child {marker}") });
        }
        Ok(child)
    }

    pub fn finalize_execution(&self, post: Arc<UOp>) -> Result<PhysicalProgramSequence> {
        let cube_post = Self::child(&post, CUBE_MARKER)?;
        let vector_post = Self::child(&post, VECTOR_MARKER)?;
        let cube = Arc::new(self.cube.finalize_execution(cube_post)?);
        let vector_pending =
            VectorExecutionPlan::new(self.vector_original.clone(), self.vector.clone(), self.identity.clone());
        let vector = Arc::new(vector_pending.finalize_execution(vector_post, &self.target)?);
        let vector_launch = vector.launch.clone();

        let choices = StageDigest::sha256(&composite_choices(&self.original, &self.cube, &self.vector, self.elements));
        let outer = ProgramInfo::from_sink(&self.original, self.device.clone());
        if !outer.vars.is_empty() {
            return Err(Error::AscendPlan { reason: "composite SiLU does not support dynamic scalars".into() });
        }
        PhysicalProgramSequence::new(
            &post,
            &vector_launch,
            BackendId::new("ascend"),
            COMPOSITE_PLAN_SCHEMA_VERSION,
            choices,
            vec![
                PhysicalSequenceStep {
                    program: cube,
                    buffers: vec![
                        PhysicalBufferBinding::Temporary { index: 0, access: PhysicalTemporaryAccess::Write },
                        PhysicalBufferBinding::External(1),
                        PhysicalBufferBinding::External(2),
                    ],
                    variables: vec![],
                },
                PhysicalSequenceStep {
                    program: vector,
                    buffers: vec![
                        PhysicalBufferBinding::External(0),
                        PhysicalBufferBinding::Temporary { index: 0, access: PhysicalTemporaryAccess::Read },
                    ],
                    variables: vec![],
                },
            ],
            vec![PhysicalTemporary { dtype: DType::Float32, elements: self.elements }],
            outer.globals,
            outer.outs,
            outer.ins,
            vec![],
        )
        .map_err(|error| Error::AscendPlan { reason: error.to_string() })
    }
}

impl PhysicalPlan for CompositePlan {
    fn identity(&self) -> &PlanIdentity {
        &self.identity
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

fn composite_choices(original: &Arc<UOp>, cube: &CubePlan, vector: &VectorPlan, elements: usize) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(&COMPOSITE_PLAN_SCHEMA_VERSION.to_be_bytes());
    out.extend_from_slice(b"ascend-cube-vector-silu-linear-v1");
    out.extend_from_slice(&original.content_hash.to_be_bytes());
    out.extend_from_slice(&cube.choices_encoding());
    out.extend_from_slice(vector.identity().as_bytes());
    out.extend_from_slice(&(elements as u64).to_be_bytes());
    out.extend_from_slice(b"temporary=0:f32;producer=0;consumer=1;bindings=cube[t0,e1,e2],vector[e0,t0]");
    out
}
