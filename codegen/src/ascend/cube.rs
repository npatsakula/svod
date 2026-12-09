//! Restricted f32 Cube planning and Ascend C emission for Atlas A2.
//!
//! The supported computation is one static, aligned, row-major
//! `C[M,N] = A[M,K] * B[K,N]` with Zero initialization. Planning is pure: an
//! unsupported graph is returned unchanged to the ordinary optimizer. A claim
//! carries the intermediate SINK and the physical choices through post passes;
//! [`CubePlan::validate_post`] must succeed before launch or source emission.

use std::sync::Arc;

use smallvec::smallvec;
use svod_dtype::{DType, DeviceSpec};
use svod_ir::ops;
use svod_ir::{
    BackendId, BinaryOp, ConstValue, LaunchProjection, Op, PhysicalPlan, PhysicalProgramPlan, PlanIdentity,
    StageDigest, TernaryOp, UOp,
};
use svod_schedule::optimizer::matmul::{
    AccumulatorInitialization, MatmulReduceOp, OutputAxis, Reassociation, analyze_matmul,
};

use crate::{Error, Result};

pub const CUBE_PLAN_SCHEMA_VERSION: u32 = 1;
pub const CUBE_BLOCK: usize = 16;
pub const CUBE_TILE_K: usize = 8;
pub const CUBE_F32_C0: usize = 8;
const MAX_AIC_BLOCKS: u32 = 65_535;
const STAGES: [&str; 5] = [
    "svod.ascend.cube.v1:gm-l1",
    "svod.ascend.cube.v1:l1-l0",
    "svod.ascend.cube.v1:l0c-zero",
    "svod.ascend.cube.v1:mmad",
    "svod.ascend.cube.v1:fixpipe",
];

/// Exact target and resources required by the initial Cube slice.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct CubeTarget {
    pub architecture: String,
    pub soc: String,
    pub os: String,
    pub cann: String,
    pub compiler: String,
    pub driver: String,
    pub aic_cores: u32,
    pub l1_effective_bytes: usize,
    pub l0a_bytes: usize,
    pub l0b_bytes: usize,
    pub l0c_bytes: usize,
}

impl CubeTarget {
    pub fn ascend_910b3() -> Self {
        Self {
            architecture: "dav-2201".into(),
            soc: "Ascend910B3".into(),
            os: "aarch64 Ubuntu 20.04".into(),
            cann: "9.1.0".into(),
            compiler: "BiSheng/Clang 15.0.5".into(),
            driver: "25.5.0".into(),
            aic_cores: 20,
            l1_effective_bytes: 512 * 1024 - 128,
            l0a_bytes: 64 * 1024,
            l0b_bytes: 64 * 1024,
            l0c_bytes: 128 * 1024,
        }
    }

    fn validate(&self) -> Result<()> {
        let supported = self.architecture == "dav-2201"
            && self.soc == "Ascend910B3"
            && self.os == "aarch64 Ubuntu 20.04"
            && self.cann == "9.1.0"
            && self.compiler == "BiSheng/Clang 15.0.5"
            && self.driver == "25.5.0";
        if !supported {
            return Err(Error::AscendPlan { reason: format!("unproven Cube target {:?}", self) });
        }
        if self.aic_cores == 0 {
            return Err(Error::AscendPlan { reason: "the target has no AIC cores".into() });
        }
        let input_tile_bytes = CUBE_BLOCK * CUBE_TILE_K * std::mem::size_of::<f32>();
        let output_tile_bytes = CUBE_BLOCK * CUBE_BLOCK * std::mem::size_of::<f32>();
        for (resource, available, required) in [
            ("L1", self.l1_effective_bytes, 2 * input_tile_bytes),
            ("L0A", self.l0a_bytes, input_tile_bytes),
            ("L0B", self.l0b_bytes, input_tile_bytes),
            ("L0C", self.l0c_bytes, output_tile_bytes),
        ] {
            if available < required {
                return Err(Error::AscendPlan {
                    reason: format!("{resource} has {available} bytes, below the {required}-byte f32 tile requirement"),
                });
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CubeShape {
    pub m: u32,
    pub n: u32,
    pub k: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CubeTile {
    pub m: u32,
    pub n: u32,
    pub k: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CubeLayout {
    RowMajorNd,
    Nz { c0: usize },
    Zz { c0: usize },
    Zn { c0: usize },
    Nz2Nd,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CubeLayouts {
    pub gm_a: CubeLayout,
    pub gm_b: CubeLayout,
    pub gm_c: CubeLayout,
    pub l1_a: CubeLayout,
    pub l1_b: CubeLayout,
    pub l0a: CubeLayout,
    pub l0b: CubeLayout,
    pub l0c: CubeLayout,
    pub fixpipe: CubeLayout,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CubeBufferLifetime {
    OneOutputTileWholeKernel,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CubeMemory {
    pub l1_a_offset: usize,
    pub l1_b_offset: usize,
    pub l0a_offset: usize,
    pub l0b_offset: usize,
    pub l0c_offset: usize,
    pub l1_a_bytes: usize,
    pub l1_b_bytes: usize,
    pub l0a_bytes: usize,
    pub l0b_bytes: usize,
    pub l0c_bytes: usize,
    pub lifetime: CubeBufferLifetime,
    pub pipeline_depth: u32,
    pub double_buffering: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CubeSyncStep {
    Mte2ToMte1,
    Mte1ToM,
    MToMte1,
    Mte1ToMte2,
    MToFix,
    PipeAll,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CubeSync {
    pub event_ids: &'static str,
    pub per_k_tile: [CubeSyncStep; 4],
    pub final_drain: [CubeSyncStep; 2],
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CubeNumericPolicy {
    pub product_rounding: &'static str,
    pub accumulator_rounding: &'static str,
    pub k_order: &'static str,
    pub reassociation: &'static str,
    pub hf32: bool,
    pub atomics: bool,
    pub special_values: &'static str,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CubeBlockMapping {
    OneBlockPerOutputTileNFastest,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CubeKOrder {
    AscendingFromZero,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CubeDecline {
    NoCandidate,
    MultipleCandidates,
    CandidateHazard(svod_schedule::optimizer::matmul::MatmulDeclineReason),
    NotSingleStoredGemm,
    UnexpectedGraph,
    UnsupportedDtype(DType),
    PostAdd,
    BatchedOrSplitAxes,
    DynamicDimension,
    EmptyDimension,
    Tail,
    UnsupportedLayout(&'static str),
    UnalignedBaseView,
    AliasedOutput,
    IndexOverflow,
    TooManyBlocks,
    TargetUnsupported,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CubePlanDecision {
    Declined(CubeDecline),
    Claimed(CubeClaim),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CubeClaim {
    pub sink: Arc<UOp>,
    pub pending: Arc<CubePlan>,
}

#[derive(Debug, Clone)]
pub struct CubeLaunch {
    pub global_size: [Arc<UOp>; 3],
    pub local_size: Option<[Arc<UOp>; 3]>,
}

impl CubeLaunch {
    pub fn blocks(&self) -> u32 {
        match self.global_size[0].op() {
            Op::Const(value) => match value.0 {
                ConstValue::Int(value) => u32::try_from(value).expect("validated AIC block count"),
                _ => panic!("Cube launch must have a constant AIC block count"),
            },
            _ => panic!("Cube launch must have a constant AIC block count"),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct CubeBindings {
    a: Arc<UOp>,
    b: Arc<UOp>,
    mul: Arc<UOp>,
    output_index: Arc<UOp>,
    m_range: Arc<UOp>,
    n_range: Arc<UOp>,
    k_range: Arc<UOp>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CubePlan {
    pub(crate) target: CubeTarget,
    pub(crate) shape: CubeShape,
    pub(crate) tile: CubeTile,
    pub(crate) blocks: u32,
    pub(crate) block_mapping: CubeBlockMapping,
    pub(crate) k_order: CubeKOrder,
    pub(crate) layouts: CubeLayouts,
    pub(crate) memory: CubeMemory,
    pub(crate) sync: CubeSync,
    pub(crate) numeric: CubeNumericPolicy,
    original: Arc<UOp>,
    claimed: Arc<UOp>,
    physical: Vec<Arc<UOp>>,
    bindings: CubeBindings,
    launch_blocks: Arc<UOp>,
    launch_one: Arc<UOp>,
    identity: PlanIdentity,
}

impl CubePlan {
    pub fn target(&self) -> &CubeTarget {
        &self.target
    }

    pub fn shape(&self) -> CubeShape {
        self.shape
    }

    pub fn tile(&self) -> CubeTile {
        self.tile
    }

    pub fn blocks(&self) -> u32 {
        self.blocks
    }

    pub fn memory(&self) -> CubeMemory {
        self.memory
    }

    pub fn layouts(&self) -> CubeLayouts {
        self.layouts
    }

    pub fn sync(&self) -> CubeSync {
        self.sync
    }

    pub fn numeric(&self) -> CubeNumericPolicy {
        self.numeric
    }

    pub fn original(&self) -> &Arc<UOp> {
        &self.original
    }

    pub fn claimed(&self) -> &Arc<UOp> {
        &self.claimed
    }

    pub fn physical(&self) -> &[Arc<UOp>] {
        &self.physical
    }

    fn validate(&self) -> Result<()> {
        self.target.validate()?;
        if self.identity.schema != CUBE_PLAN_SCHEMA_VERSION || self.identity.backend.as_str() != "ascend" {
            return Err(Error::AscendPlan { reason: "Cube plan identity schema or backend changed".into() });
        }
        if self.tile != (CubeTile { m: CUBE_BLOCK as u32, n: CUBE_BLOCK as u32, k: CUBE_TILE_K as u32 }) {
            return Err(Error::AscendPlan { reason: "the f32 Cube slice requires a 16x16x8 physical tile".into() });
        }
        let expected_blocks = output_tiles(self.shape)?[0];
        if self.blocks != expected_blocks || self.blocks == 0 || self.blocks > MAX_AIC_BLOCKS {
            return Err(Error::AscendPlan { reason: "AIC blocks do not equal the output tile count".into() });
        }
        let input_bytes = CUBE_BLOCK * CUBE_TILE_K * std::mem::size_of::<f32>();
        let output_bytes = CUBE_BLOCK * CUBE_BLOCK * std::mem::size_of::<f32>();
        let memory = self.memory;
        if memory.l1_a_offset != 0
            || memory.l1_b_offset != input_bytes
            || memory.l0a_offset != 0
            || memory.l0b_offset != 0
            || memory.l0c_offset != 0
            || [memory.l1_a_bytes, memory.l1_b_bytes, memory.l0a_bytes, memory.l0b_bytes, memory.l0c_bytes]
                != [input_bytes, input_bytes, input_bytes, input_bytes, output_bytes]
            || memory.lifetime != CubeBufferLifetime::OneOutputTileWholeKernel
            || memory.pipeline_depth != 1
            || memory.double_buffering
        {
            return Err(Error::AscendPlan { reason: "Cube memory lifetimes, offsets, or capacities changed".into() });
        }
        if self.sync
            != (CubeSync {
                event_ids: "tpipe-fetch-release-v1",
                per_k_tile: [
                    CubeSyncStep::Mte2ToMte1,
                    CubeSyncStep::Mte1ToM,
                    CubeSyncStep::MToMte1,
                    CubeSyncStep::Mte1ToMte2,
                ],
                final_drain: [CubeSyncStep::MToFix, CubeSyncStep::PipeAll],
            })
        {
            return Err(Error::AscendPlan { reason: "Cube synchronization order changed".into() });
        }
        if self.block_mapping != CubeBlockMapping::OneBlockPerOutputTileNFastest
            || self.k_order != CubeKOrder::AscendingFromZero
            || self.numeric
                != (CubeNumericPolicy {
                    product_rounding: "cann-native-f32-unverified",
                    accumulator_rounding: "cann-native-f32-unverified",
                    k_order: "ascending-k0",
                    reassociation: "ascending-k0-tiles-with-cann-mmad-order-unverified",
                    hf32: false,
                    atomics: false,
                    special_values: "cann-native-unverified",
                })
        {
            return Err(Error::AscendPlan { reason: "Cube mapping or numeric policy changed".into() });
        }
        if self.layouts
            != (CubeLayouts {
                gm_a: CubeLayout::RowMajorNd,
                gm_b: CubeLayout::RowMajorNd,
                gm_c: CubeLayout::RowMajorNd,
                l1_a: CubeLayout::Nz { c0: CUBE_F32_C0 },
                l1_b: CubeLayout::Nz { c0: CUBE_F32_C0 },
                l0a: CubeLayout::Zz { c0: CUBE_F32_C0 },
                l0b: CubeLayout::Zn { c0: CUBE_F32_C0 },
                l0c: CubeLayout::Nz { c0: CUBE_BLOCK },
                fixpipe: CubeLayout::Nz2Nd,
            })
        {
            return Err(Error::AscendPlan { reason: "Cube ND/NZ/ZZ/ZN layouts changed".into() });
        }
        Ok(())
    }

    fn check_launch_bindings(&self, post: &Arc<UOp>) -> Result<()> {
        let nodes = post.toposort();
        if !nodes.iter().any(|node| Arc::ptr_eq(node, &self.launch_blocks))
            || !nodes.iter().any(|node| Arc::ptr_eq(node, &self.launch_one))
        {
            return Err(Error::AscendPlan {
                reason: "Cube launch constants are outside the claimed-post graph".into(),
            });
        }
        let blocks = match self.launch_blocks.op() {
            Op::Const(value) => value.0.try_int(),
            _ => None,
        };
        let one = match self.launch_one.op() {
            Op::Const(value) => value.0.try_int(),
            _ => None,
        };
        if blocks == Some(i64::from(self.blocks)) && one == Some(1) {
            Ok(())
        } else {
            Err(Error::AscendPlan { reason: "Cube launch constants changed".into() })
        }
    }

    /// Validate the post-pass invariants of the ordered physical region.
    pub fn validate_post(&self, post: &Arc<UOp>) -> Result<()> {
        self.validate()?;
        let nodes = post.toposort();
        if nodes.iter().any(|node| matches!(node.op(), Op::Reduce(..))) {
            return Err(Error::AscendPlan { reason: "post passes reintroduced a REDUCE into the Cube kernel".into() });
        }
        if !nodes.iter().any(|node| node.content_hash == self.bindings.k_range.content_hash) {
            return Err(Error::AscendPlan { reason: "Cube K binding changed or disappeared".into() });
        }
        let physical: Vec<_> = nodes
            .iter()
            .filter(|node| {
                matches!(node.op(), Op::Custom(ops::Custom { code, .. }) if code.starts_with("svod.ascend.cube.v1:"))
            })
            .collect();
        if physical.len() != STAGES.len() {
            return Err(Error::AscendPlan {
                reason: format!("post passes changed the Cube region to {} physical nodes", physical.len()),
            });
        }
        let content = |node: &Arc<UOp>| node.content_hash;
        for (index, (actual, expected)) in physical.iter().zip(&self.physical).enumerate() {
            let Op::Custom(ops::Custom { code, deps }) = actual.op() else { unreachable!("filtered Cube CUSTOM") };
            if code != STAGES[index] || deps.len() != expected.op().children().len() {
                return Err(Error::AscendPlan { reason: format!("Cube stage {index} changed its opcode or arity") });
            }
            match index {
                0 => {
                    if constant_int(&deps[0]) != Some(i64::from(self.blocks)) || constant_int(&deps[1]) != Some(1) {
                        return Err(Error::AscendPlan { reason: "Cube launch constants changed".into() });
                    }
                    let Op::Binary(BinaryOp::Mul, lhs, rhs) = deps[2].op() else {
                        return Err(Error::AscendPlan { reason: "Cube original MUL binding changed".into() });
                    };
                    if !Arc::ptr_eq(lhs, &deps[3]) || !Arc::ptr_eq(rhs, &deps[4]) {
                        return Err(Error::AscendPlan { reason: "Cube MUL operands no longer match its loads".into() });
                    }
                    let a_index = operand_index(&deps[3])
                        .ok_or_else(|| Error::AscendPlan { reason: "Cube A LOAD changed".into() })?;
                    let b_index = operand_index(&deps[4])
                        .ok_or_else(|| Error::AscendPlan { reason: "Cube B LOAD changed".into() })?;
                    let a = whole_param(
                        &a_index.0,
                        Some(u64::from(self.shape.m) * u64::from(self.shape.k)),
                        DType::Float32,
                    )
                    .ok_or_else(|| Error::AscendPlan { reason: "Cube A PARAM changed".into() })?;
                    let b = whole_param(
                        &b_index.0,
                        Some(u64::from(self.shape.k) * u64::from(self.shape.n)),
                        DType::Float32,
                    )
                    .ok_or_else(|| Error::AscendPlan { reason: "Cube B PARAM changed".into() })?;
                    if [param_slot(&a), param_slot(&b)] != [Some(1), Some(2)] {
                        return Err(Error::AscendPlan { reason: "Cube A/B PARAM slots changed".into() });
                    }
                    let ranges = [&self.bindings.m_range, &self.bindings.n_range, &self.bindings.k_range];
                    if affine(&a_index.1, &ranges) != Some([i128::from(self.shape.k), 0, 1, 0])
                        || affine(&b_index.1, &ranges) != Some([0, 1, i128::from(self.shape.n), 0])
                    {
                        return Err(Error::AscendPlan { reason: "Cube A/B row-major addresses changed".into() });
                    }
                }
                4 => {
                    if content(&deps[0]) != content(physical[3]) {
                        return Err(Error::AscendPlan { reason: "Fixpipe accumulator order changed".into() });
                    }
                    let output = index_of(&deps[1])
                        .ok_or_else(|| Error::AscendPlan { reason: "Cube output INDEX changed".into() })?;
                    let c =
                        whole_param(&output.0, Some(u64::from(self.shape.m) * u64::from(self.shape.n)), DType::Float32)
                            .ok_or_else(|| Error::AscendPlan { reason: "Cube output PARAM changed".into() })?;
                    if param_slot(&c) != Some(0)
                        || affine(&output.1, &[&self.bindings.m_range, &self.bindings.n_range, &self.bindings.k_range])
                            != Some([i128::from(self.shape.n), 1, 0, 0])
                    {
                        return Err(Error::AscendPlan {
                            reason: "Cube output slot or row-major address changed".into(),
                        });
                    }
                }
                _ => {
                    if content(&deps[0]) != content(physical[index - 1]) {
                        return Err(Error::AscendPlan { reason: format!("Cube stage {index} lost its predecessor") });
                    }
                }
            }
        }
        let ends: Vec<_> = nodes.iter().filter(|node| matches!(node.op(), Op::End(..))).collect();
        if ends.is_empty() || ends.len() > 2 {
            return Err(Error::AscendPlan { reason: "post passes changed the Cube END structure".into() });
        }
        let mut closed = Vec::new();
        let mut terminal_ends = 0;
        let mut nested_ends = 0;
        for end in &ends {
            let Op::End(ops::End { computation, ranges }) = end.op() else { unreachable!("filtered END") };
            closed.extend(ranges.iter().map(|range| range.content_hash));
            match computation.op() {
                Op::End(..) if ends.iter().any(|other| Arc::ptr_eq(other, computation)) => nested_ends += 1,
                Op::Custom(..) if computation.content_hash == physical[4].content_hash => terminal_ends += 1,
                _ => return Err(Error::AscendPlan { reason: "Cube END chain changed".into() }),
            }
        }
        let direct = [self.bindings.m_range.content_hash, self.bindings.n_range.content_hash];
        let split = [self.bindings.n_range.content_hash, self.bindings.m_range.content_hash];
        if terminal_ends != 1 || nested_ends + 1 != ends.len() || closed != direct && closed != split {
            return Err(Error::AscendPlan { reason: "Cube output ranges or region order changed".into() });
        }
        self.check_launch_bindings(post)
    }

    /// The planned AIC launch, validated against the claimed-post graph.
    pub fn launch_for_post(&self, post: &Arc<UOp>) -> Result<CubeLaunch> {
        self.validate_post(post)?;
        Ok(self.launch())
    }

    pub fn launch(&self) -> CubeLaunch {
        CubeLaunch {
            global_size: [self.launch_blocks.clone(), self.launch_one.clone(), self.launch_one.clone()],
            local_size: None,
        }
    }

    fn projection(&self) -> LaunchProjection {
        LaunchProjection {
            global_size: [self.launch_blocks.clone(), self.launch_one.clone(), self.launch_one.clone()],
            local_size: None,
        }
    }

    fn identity_for_program(&self, program: &Arc<UOp>) -> Result<PlanIdentity> {
        PlanIdentity::for_program(
            program,
            &self.projection(),
            BackendId::new("ascend"),
            CUBE_PLAN_SCHEMA_VERSION,
            StageDigest::sha256(&self.choices_encoding()),
        )
        .map_err(|error| Error::AscendPlan { reason: format!("cannot encode Cube plan identity: {error}") })
    }

    /// Finalize the immutable claimed-post program and its target execution artifact.
    pub fn finalize_execution(&self, post: Arc<UOp>) -> Result<PhysicalProgramPlan> {
        self.validate_post(&post)?;
        let mut physical = self.clone();
        physical.identity = physical.identity_for_program(&post)?;
        let identity = physical.identity.clone();
        let launch = physical.projection();
        Ok(PhysicalProgramPlan { identity, program: post, launch, physical: Arc::new(physical) })
    }

    /// Deterministic length-prefixed encoding suitable for a SHA-256 choices digest.
    pub fn choices_encoding(&self) -> Vec<u8> {
        let mut out = Vec::new();
        field(&mut out, "schema", CUBE_PLAN_SCHEMA_VERSION.to_be_bytes());
        field(&mut out, "backend", b"svod-ascend-cube");
        field(&mut out, "architecture", self.target.architecture.as_bytes());
        field(&mut out, "soc", self.target.soc.as_bytes());
        field(&mut out, "os", self.target.os.as_bytes());
        field(&mut out, "cann", self.target.cann.as_bytes());
        field(&mut out, "compiler", self.target.compiler.as_bytes());
        field(&mut out, "driver", self.target.driver.as_bytes());
        field(&mut out, "aic-cores", self.target.aic_cores.to_be_bytes());
        field(&mut out, "l1-effective", (self.target.l1_effective_bytes as u64).to_be_bytes());
        field(&mut out, "l0a", (self.target.l0a_bytes as u64).to_be_bytes());
        field(&mut out, "l0b", (self.target.l0b_bytes as u64).to_be_bytes());
        field(&mut out, "l0c", (self.target.l0c_bytes as u64).to_be_bytes());
        field(&mut out, "semantic-content", self.original.content_hash.to_be_bytes());
        field(&mut out, "shape", [self.shape.m, self.shape.n, self.shape.k].map(u32::to_be_bytes).concat());
        field(&mut out, "tile", [self.tile.m, self.tile.n, self.tile.k].map(u32::to_be_bytes).concat());
        field(&mut out, "blocks", self.blocks.to_be_bytes());
        field(&mut out, "block-mapping", [0]);
        field(&mut out, "k-order", [0]);
        encode_layouts(&mut out, &self.layouts);
        encode_memory(&mut out, &self.memory);
        encode_sync(&mut out, &self.sync);
        encode_numeric(&mut out, &self.numeric);
        field(&mut out, "launch", "global=[blocks,1,1];local=none");
        field(&mut out, "workspace", "none");
        out
    }

    /// Complete choices plus the claimed-post program digest and launch digest.
    pub fn identity_encoding(&self, post: &Arc<UOp>) -> Result<Vec<u8>> {
        self.validate_post(post)?;
        let mut out = self.choices_encoding();
        field(&mut out, "planned-program", post.content_hash.to_be_bytes());
        field(&mut out, "launch-digest", self.launch_encoding());
        Ok(out)
    }

    fn launch_encoding(&self) -> Vec<u8> {
        let mut out = Vec::new();
        field(&mut out, "blocks", self.blocks.to_be_bytes());
        field(&mut out, "global-tail", [1u32, 1].map(u32::to_be_bytes).concat());
        field(&mut out, "local", b"none");
        field(&mut out, "entry", b"extern-c-global-cube-aic-only");
        out
    }

    /// Emit the exact synchronous AIC-only source selected by this plan.
    pub fn emit_source(&self, post: &Arc<UOp>, kernel_name: &str) -> Result<String> {
        self.validate_post(post)?;
        if kernel_name.is_empty()
            || !kernel_name.as_bytes()[0].is_ascii_alphabetic() && kernel_name.as_bytes()[0] != b'_'
            || !kernel_name.bytes().all(|byte| byte.is_ascii_alphanumeric() || byte == b'_')
        {
            return Err(Error::InvalidConfig { reason: "invalid Ascend Cube kernel name".into() });
        }
        let mut params: Vec<_> = post
            .toposort()
            .into_iter()
            .filter_map(|node| match node.op() {
                Op::Param(ops::Param { arg, .. }) => Some(arg.slot),
                _ => None,
            })
            .collect();
        params.sort_unstable();
        if params != [0, 1, 2] {
            return Err(Error::InvalidGraph { reason: "Cube source requires exactly PARAM slots 0, 1, and 2".into() });
        }
        let signature = params.iter().map(|slot| format!("GM_ADDR data{slot}")).collect::<Vec<_>>().join(", ");
        let (m, n, k) = (self.shape.m, self.shape.n, self.shape.k);
        let mut lines = Vec::new();
        lines.push("#include \"kernel_operator.h\"".into());
        lines.push(String::new());
        lines.push(format!(
            "// svod-ascend-plan: cube-v{};engine=aic;blocks={};tile=16x16x8;layout=nd-nz;sync=single",
            CUBE_PLAN_SCHEMA_VERSION, self.blocks
        ));
        lines.push(format!("extern \"C\" __global__ __cube__ void {kernel_name}({signature}) {{"));
        lines.push("  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);".into());
        lines.push(format!("  constexpr uint32_t M = {m}, N = {n}, K = {k};"));
        lines.push(format!("  constexpr uint32_t BLOCKS = {}, TILES_N = N / 16;", self.blocks));
        lines.push("  AscendC::GlobalTensor<float> gm_a, gm_b, gm_c;".into());
        lines.push("  gm_a.SetGlobalBuffer((__gm__ float*)data1, (uint64_t)M * K);".into());
        lines.push("  gm_b.SetGlobalBuffer((__gm__ float*)data2, (uint64_t)K * N);".into());
        lines.push("  gm_c.SetGlobalBuffer((__gm__ float*)data0, (uint64_t)M * N);".into());
        lines.push("  AscendC::LocalMemAllocator<AscendC::Hardware::L1> l1_allocator;".into());
        lines.push("  AscendC::LocalMemAllocator<AscendC::Hardware::L0A> l0a_allocator;".into());
        lines.push("  AscendC::LocalMemAllocator<AscendC::Hardware::L0B> l0b_allocator;".into());
        lines.push("  AscendC::LocalMemAllocator<AscendC::Hardware::L0C> l0c_allocator;".into());
        lines.push("  auto a1 = l1_allocator.Alloc<AscendC::TPosition::A1, float>(16 * 8);".into());
        lines.push("  auto b1 = l1_allocator.Alloc<AscendC::TPosition::B1, float>(16 * 8);".into());
        lines.push("  auto a2 = l0a_allocator.Alloc<AscendC::TPosition::A2, float>(16 * 8);".into());
        lines.push("  auto b2 = l0b_allocator.Alloc<AscendC::TPosition::B2, float>(16 * 8);".into());
        lines.push("  auto c0 = l0c_allocator.Alloc<AscendC::TPosition::CO1, float>(16 * 16);".into());
        lines.push("  AscendC::TPipe pipe;".into());
        for (name, event) in [
            ("mte2_mte1", "MTE2_MTE1"),
            ("mte1_m", "MTE1_M"),
            ("m_mte1", "M_MTE1"),
            ("mte1_mte2", "MTE1_MTE2"),
            ("m_fix", "M_FIX"),
        ] {
            lines.push(format!("  const AscendC::TEventID {name} = pipe.FetchEventID(AscendC::HardEvent::{event});"));
        }
        lines.push("  const uint32_t tile_id = AscendC::GetBlockIdx();".into());
        lines.push("  if (tile_id >= BLOCKS) { return; }".into());
        lines.push("  const uint32_t tile_m = tile_id / TILES_N;".into());
        lines.push("  const uint32_t tile_n = tile_id % TILES_N;".into());
        lines.push("  const uint64_t m0 = (uint64_t)tile_m * 16;".into());
        lines.push("  const uint64_t n0 = (uint64_t)tile_n * 16;".into());
        lines.push("  for (uint32_t k0 = 0; k0 < K; k0 += 8) {".into());
        lines.push("    const uint32_t k1 = (K - k0) < 8 ? (K - k0) : 8;".into());
        lines.push(
            "    AscendC::DataCopy(a1, gm_a[m0 * K + k0], AscendC::Nd2NzParams{1, 16, k1, 0, K, 16, 1, 0});".into(),
        );
        lines.push(
            "    AscendC::DataCopy(b1, gm_b[(uint64_t)k0 * N + n0], AscendC::Nd2NzParams{1, k1, 16, 0, N, k1, 1, 0});"
                .into(),
        );
        lines.push("    AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(mte2_mte1);".into());
        lines.push("    AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(mte2_mte1);".into());
        lines.push("    AscendC::LoadData(a2, a1, AscendC::LoadData2DParams{0, 1, 1, 0, 0, false, 0});".into());
        lines.push("    AscendC::LoadData(b2, b1, AscendC::LoadData2DParams{0, 1, 1, 0, 0, true, 0});".into());
        lines.push("    AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(mte1_m);".into());
        lines.push("    AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(mte1_m);".into());
        lines.push("    AscendC::Mmad(c0, a2, b2, AscendC::MmadParams{16, 16, k1, 0, false, k0 == 0});".into());
        lines.push("    AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(m_mte1);".into());
        lines.push("    AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(m_mte1);".into());
        lines.push("    AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(mte1_mte2);".into());
        lines.push("    AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(mte1_mte2);".into());
        lines.push("  }".into());
        lines.push("  AscendC::SetFlag<AscendC::HardEvent::M_FIX>(m_fix);".into());
        lines.push("  AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(m_fix);".into());
        lines.push("  AscendC::FixpipeParamsV220 fixpipe;".into());
        lines.push("  fixpipe.nSize = 16;".into());
        lines.push("  fixpipe.mSize = 16;".into());
        lines.push("  fixpipe.srcStride = 16;".into());
        lines.push("  fixpipe.dstStride = N;".into());
        lines.push("  fixpipe.quantPre = AscendC::QuantMode_t::NoQuant;".into());
        lines.push("  fixpipe.deqScalar = 0;".into());
        lines.push("  fixpipe.reluEn = false;".into());
        lines.push("  fixpipe.unitFlag = 0;".into());
        lines.push("  fixpipe.ndNum = 1;".into());
        lines.push("  fixpipe.srcNdStride = 0;".into());
        lines.push("  fixpipe.dstNdStride = 0;".into());
        lines.push("  AscendC::Fixpipe(gm_c[m0 * N + n0], c0, fixpipe);".into());
        lines.push("  AscendC::PipeBarrier<PIPE_ALL>();".into());
        for (name, event) in [
            ("mte2_mte1", "MTE2_MTE1"),
            ("mte1_m", "MTE1_M"),
            ("m_mte1", "M_MTE1"),
            ("mte1_mte2", "MTE1_MTE2"),
            ("m_fix", "M_FIX"),
        ] {
            lines.push(format!("  pipe.ReleaseEventID<AscendC::HardEvent::{event}>({name});"));
        }
        lines.push("}".into());
        lines.push(String::new());
        Ok(lines.join("\n"))
    }
}

impl PhysicalPlan for CubePlan {
    fn identity(&self) -> &PlanIdentity {
        &self.identity
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn validate_post_sink(&self, post_sink: &Arc<UOp>) -> svod_ir::Result<()> {
        self.validate_post(post_sink).map_err(|error| svod_ir::Error::CanonicalSerialization {
            detail: format!("Ascend Cube post validation: {error}"),
        })
    }
}

fn encode_layout(out: &mut Vec<u8>, name: &str, layout: CubeLayout) {
    let (tag, c0) = match layout {
        CubeLayout::RowMajorNd => (0, 0),
        CubeLayout::Nz { c0 } => (1, c0),
        CubeLayout::Zz { c0 } => (2, c0),
        CubeLayout::Zn { c0 } => (3, c0),
        CubeLayout::Nz2Nd => (4, 0),
    };
    let mut bytes = vec![tag];
    bytes.extend_from_slice(&(c0 as u64).to_be_bytes());
    field(out, name, bytes);
}

fn encode_layouts(out: &mut Vec<u8>, layouts: &CubeLayouts) {
    for (name, layout) in [
        ("layout-gm-a", layouts.gm_a),
        ("layout-gm-b", layouts.gm_b),
        ("layout-gm-c", layouts.gm_c),
        ("layout-l1-a", layouts.l1_a),
        ("layout-l1-b", layouts.l1_b),
        ("layout-l0-a", layouts.l0a),
        ("layout-l0-b", layouts.l0b),
        ("layout-l0-c", layouts.l0c),
        ("layout-fixpipe", layouts.fixpipe),
    ] {
        encode_layout(out, name, layout);
    }
}

fn encode_memory(out: &mut Vec<u8>, memory: &CubeMemory) {
    for (name, value) in [
        ("l1-a-offset", memory.l1_a_offset),
        ("l1-b-offset", memory.l1_b_offset),
        ("l0-a-offset", memory.l0a_offset),
        ("l0-b-offset", memory.l0b_offset),
        ("l0-c-offset", memory.l0c_offset),
        ("l1-a-bytes", memory.l1_a_bytes),
        ("l1-b-bytes", memory.l1_b_bytes),
        ("l0-a-bytes", memory.l0a_bytes),
        ("l0-b-bytes", memory.l0b_bytes),
        ("l0-c-bytes", memory.l0c_bytes),
    ] {
        field(out, name, (value as u64).to_be_bytes());
    }
    field(out, "buffer-lifetime", [0]);
    field(out, "pipeline-depth", memory.pipeline_depth.to_be_bytes());
    field(out, "double-buffering", [u8::from(memory.double_buffering)]);
}

fn sync_tag(step: CubeSyncStep) -> u8 {
    match step {
        CubeSyncStep::Mte2ToMte1 => 0,
        CubeSyncStep::Mte1ToM => 1,
        CubeSyncStep::MToMte1 => 2,
        CubeSyncStep::Mte1ToMte2 => 3,
        CubeSyncStep::MToFix => 4,
        CubeSyncStep::PipeAll => 5,
    }
}

fn encode_sync(out: &mut Vec<u8>, sync: &CubeSync) {
    field(out, "event-ids", sync.event_ids);
    field(out, "per-k-sync", sync.per_k_tile.map(sync_tag));
    field(out, "final-drain-sync", sync.final_drain.map(sync_tag));
}

fn encode_numeric(out: &mut Vec<u8>, numeric: &CubeNumericPolicy) {
    field(out, "product-rounding", numeric.product_rounding);
    field(out, "accumulator-rounding", numeric.accumulator_rounding);
    field(out, "numeric-k-order", numeric.k_order);
    field(out, "reassociation", numeric.reassociation);
    field(out, "hf32", [u8::from(numeric.hf32)]);
    field(out, "atomics", [u8::from(numeric.atomics)]);
    field(out, "special-values", numeric.special_values);
}

fn field(out: &mut Vec<u8>, name: &str, bytes: impl AsRef<[u8]>) {
    out.extend_from_slice(&(name.len() as u32).to_be_bytes());
    out.extend_from_slice(name.as_bytes());
    out.extend_from_slice(&(bytes.as_ref().len() as u64).to_be_bytes());
    out.extend_from_slice(bytes.as_ref());
}

fn output_tiles(shape: CubeShape) -> Result<[u32; 2]> {
    if shape.m == 0 || shape.n == 0 || !shape.m.is_multiple_of(16) || !shape.n.is_multiple_of(16) {
        return Err(Error::AscendPlan { reason: "Cube output shape is not positive and 16-aligned".into() });
    }
    let m_tiles = shape.m / 16;
    let n_tiles = shape.n / 16;
    let blocks = m_tiles
        .checked_mul(n_tiles)
        .filter(|blocks| *blocks > 0 && *blocks <= MAX_AIC_BLOCKS)
        .ok_or_else(|| Error::AscendPlan { reason: "Cube output tile count exceeds the AIC launch limit".into() })?;
    Ok([blocks, n_tiles])
}

/// Contract-shaped planning entry. A detailed decline is available from
/// [`plan_kernel_detailed`] when diagnostics are needed.
pub fn plan_kernel(sink: &Arc<UOp>, target: &CubeTarget) -> Result<Option<CubeClaim>, CubeDecline> {
    match plan_kernel_detailed(sink, target) {
        CubePlanDecision::Claimed(claim) => Ok(Some(claim)),
        CubePlanDecision::Declined(_) => Ok(None),
    }
}

pub fn plan_kernel_detailed(sink: &Arc<UOp>, target: &CubeTarget) -> CubePlanDecision {
    if target.validate().is_err() {
        return CubePlanDecision::Declined(CubeDecline::TargetUnsupported);
    }
    let analysis = analyze_matmul(sink);
    if let Some(decline) = analysis.declines.first() {
        return CubePlanDecision::Declined(match &decline.reason {
            svod_schedule::optimizer::matmul::MatmulDeclineReason::NoReduce => CubeDecline::NoCandidate,
            reason => CubeDecline::CandidateHazard(reason.clone()),
        });
    }
    let [candidate] = analysis.candidates.as_slice() else {
        return CubePlanDecision::Declined(if analysis.candidates.is_empty() {
            CubeDecline::NoCandidate
        } else {
            CubeDecline::MultipleCandidates
        });
    };
    if target.aic_cores == 0 {
        return CubePlanDecision::Declined(CubeDecline::TargetUnsupported);
    }
    let spec = &candidate.spec;
    if spec.initialization != AccumulatorInitialization::Zero {
        return CubePlanDecision::Declined(CubeDecline::PostAdd);
    }
    if spec.reduction.op != MatmulReduceOp::Sum || spec.reduction.reassociation != Reassociation::SourceOrdered {
        return CubePlanDecision::Declined(CubeDecline::UnexpectedGraph);
    }
    if spec.product_dtype != DType::Float32 || spec.accumulator_dtype != DType::Float32 {
        return CubePlanDecision::Declined(CubeDecline::UnsupportedDtype(spec.product_dtype.clone()));
    }
    if !spec.axes.batch.is_empty() || spec.axes.m.len() != 1 || spec.axes.n.len() != 1 || spec.axes.k.len() != 1 {
        return CubePlanDecision::Declined(CubeDecline::BatchedOrSplitAxes);
    }
    let [OutputAxis::M(m), OutputAxis::N(n)] = spec.output.dims.as_slice() else {
        return CubePlanDecision::Declined(CubeDecline::UnsupportedLayout("output-order"));
    };
    if !Arc::ptr_eq(&m.range, &spec.axes.m[0].range) || !Arc::ptr_eq(&n.range, &spec.axes.n[0].range) {
        return CubePlanDecision::Declined(CubeDecline::UnexpectedGraph);
    }
    let (m_extent, n_extent, k_extent) =
        match (static_extent(&m.end), static_extent(&n.end), static_extent(&spec.axes.k[0].end)) {
            (Some(m), Some(n), Some(k)) => (m, n, k),
            _ => return CubePlanDecision::Declined(CubeDecline::DynamicDimension),
        };
    if m_extent == 0 || n_extent == 0 || k_extent == 0 {
        return CubePlanDecision::Declined(CubeDecline::EmptyDimension);
    }
    if m_extent % 16 != 0 || n_extent % 16 != 0 || (k_extent != 1 && k_extent % CUBE_TILE_K as u64 != 0) {
        return CubePlanDecision::Declined(CubeDecline::Tail);
    }
    if [m_extent, n_extent, k_extent].into_iter().any(|extent| extent > i32::MAX as u64) {
        return CubePlanDecision::Declined(CubeDecline::IndexOverflow);
    }
    let Some(shape) = u32_shape(m_extent, n_extent, k_extent) else {
        return CubePlanDecision::Declined(CubeDecline::IndexOverflow);
    };
    let Ok([blocks, _]) = output_tiles(shape) else {
        return CubePlanDecision::Declined(CubeDecline::TooManyBlocks);
    };
    let Op::Sink(ops::Sink { sources, info }) = sink.op() else {
        return CubePlanDecision::Declined(CubeDecline::NotSingleStoredGemm);
    };
    let ends: Vec<_> = sources.iter().filter(|node| matches!(node.op(), Op::End(..))).collect();
    let [end] = ends.as_slice() else {
        return CubePlanDecision::Declined(CubeDecline::NotSingleStoredGemm);
    };
    let Op::End(ops::End { computation: store, ranges }) = end.op() else { unreachable!("filtered END") };
    if ranges.len() != 2 || !Arc::ptr_eq(&ranges[0], &m.range) || !Arc::ptr_eq(&ranges[1], &n.range) {
        return CubePlanDecision::Declined(CubeDecline::UnsupportedLayout("output-end-ranges"));
    }
    let Op::Store(ops::Store { index: output_index, value, gate: None }) = store.op() else {
        return CubePlanDecision::Declined(CubeDecline::NotSingleStoredGemm);
    };
    if !Arc::ptr_eq(value, &candidate.root)
        || sink.toposort().iter().filter(|node| matches!(node.op(), Op::Store(..))).count() != 1
    {
        return CubePlanDecision::Declined(CubeDecline::NotSingleStoredGemm);
    }
    let nodes = sink.toposort();
    if nodes.iter().any(|node| {
        matches!(
            node.op(),
            Op::Special(..) | Op::If(..) | Op::EndIf(..) | Op::Barrier(..) | Op::Call(..) | Op::Function(..)
        )
    }) {
        return CubePlanDecision::Declined(CubeDecline::UnexpectedGraph);
    }
    let params: Vec<_> = nodes.iter().filter(|node| matches!(node.op(), Op::Param(..))).cloned().collect();
    if params.len() != 3 {
        return CubePlanDecision::Declined(CubeDecline::NotSingleStoredGemm);
    }
    let (a_index, b_index, c_index) =
        match (operand_index(&spec.operands.a.value), operand_index(&spec.operands.b.value), index_of(output_index)) {
            (Some(a), Some(b), Some(c)) => (a, b, c),
            _ => return CubePlanDecision::Declined(CubeDecline::UnsupportedLayout("direct-single-index")),
        };
    let a_buffer = whole_param(&a_index.0, m_extent.checked_mul(k_extent), DType::Float32);
    let b_buffer = whole_param(&b_index.0, k_extent.checked_mul(n_extent), DType::Float32);
    let c_buffer = whole_param(&c_index.0, m_extent.checked_mul(n_extent), DType::Float32);
    let (a_buffer, b_buffer, c_buffer) = match (a_buffer, b_buffer, c_buffer) {
        (Some(a), Some(b), Some(c)) => (a, b, c),
        _ => return CubePlanDecision::Declined(CubeDecline::UnalignedBaseView),
    };
    if a_buffer.id == c_buffer.id || b_buffer.id == c_buffer.id {
        return CubePlanDecision::Declined(CubeDecline::AliasedOutput);
    }
    let slots = [&a_buffer, &b_buffer, &c_buffer].map(|buffer| match buffer.op() {
        Op::Param(ops::Param { arg, .. }) => arg.slot,
        _ => unreachable!("validated whole PARAM"),
    });
    if slots != [1, 2, 0] {
        return CubePlanDecision::Declined(CubeDecline::UnsupportedLayout("a-b-c-param-slots"));
    }
    let a_affine = affine(&a_index.1, &[&m.range, &n.range, &spec.axes.k[0].range]);
    let b_affine = affine(&b_index.1, &[&m.range, &n.range, &spec.axes.k[0].range]);
    let c_affine = affine(&c_index.1, &[&m.range, &n.range, &spec.axes.k[0].range]);
    let expected_a = [i128::from(k_extent), 0, 1, 0];
    let expected_b = [0, 1, i128::from(n_extent), 0];
    let expected_c = [i128::from(n_extent), 1, 0, 0];
    if a_affine != Some(expected_a) || b_affine != Some(expected_b) || c_affine != Some(expected_c) {
        return CubePlanDecision::Declined(CubeDecline::UnsupportedLayout("row-major-affine-address"));
    }
    let bindings = CubeBindings {
        a: spec.operands.a.value.clone(),
        b: spec.operands.b.value.clone(),
        mul: spec.mul.clone(),
        output_index: output_index.clone(),
        m_range: m.range.clone(),
        n_range: n.range.clone(),
        k_range: spec.axes.k[0].range.clone(),
    };
    let launch_blocks = UOp::const_(DType::Int32, ConstValue::Int(i64::from(blocks)));
    let launch_one = UOp::const_(DType::Int32, ConstValue::Int(1));
    let mut physical = Vec::with_capacity(STAGES.len());
    let first = UOp::custom(
        smallvec![
            launch_blocks.clone(),
            launch_one.clone(),
            spec.mul.clone(),
            spec.operands.a.value.clone(),
            spec.operands.b.value.clone()
        ],
        STAGES[0].into(),
        DType::Void,
    );
    physical.push(first.clone());
    for stage in &STAGES[1..4] {
        physical.push(UOp::custom(smallvec![physical.last().unwrap().clone()], (*stage).into(), DType::Void));
    }
    let fixpipe =
        UOp::custom(smallvec![physical.last().unwrap().clone(), output_index.clone()], STAGES[4].into(), DType::Void);
    physical.push(fixpipe.clone());
    let claimed_end = fixpipe.end(smallvec![m.range.clone(), n.range.clone()]);
    let mut claimed_sources = Vec::with_capacity(sources.len());
    let mut replaced = false;
    for source in sources {
        if Arc::ptr_eq(source, end) {
            claimed_sources.push(claimed_end.clone());
            replaced = true;
        } else if Arc::ptr_eq(source, &m.range) || Arc::ptr_eq(source, &n.range) {
            claimed_sources.push(source.clone());
        } else {
            return CubePlanDecision::Declined(CubeDecline::NotSingleStoredGemm);
        }
    }
    if !replaced {
        return CubePlanDecision::Declined(CubeDecline::NotSingleStoredGemm);
    }
    let claimed = match info {
        Some(info) => UOp::sink_with_info(claimed_sources, info.clone()),
        None => UOp::sink(claimed_sources),
    };
    let input_bytes = CUBE_BLOCK * CUBE_TILE_K * std::mem::size_of::<f32>();
    let output_bytes = CUBE_BLOCK * CUBE_BLOCK * std::mem::size_of::<f32>();
    let mut plan = CubePlan {
        target: target.clone(),
        shape,
        tile: CubeTile { m: 16, n: 16, k: 8 },
        blocks,
        block_mapping: CubeBlockMapping::OneBlockPerOutputTileNFastest,
        k_order: CubeKOrder::AscendingFromZero,
        layouts: CubeLayouts {
            gm_a: CubeLayout::RowMajorNd,
            gm_b: CubeLayout::RowMajorNd,
            gm_c: CubeLayout::RowMajorNd,
            l1_a: CubeLayout::Nz { c0: CUBE_F32_C0 },
            l1_b: CubeLayout::Nz { c0: CUBE_F32_C0 },
            l0a: CubeLayout::Zz { c0: CUBE_F32_C0 },
            l0b: CubeLayout::Zn { c0: CUBE_F32_C0 },
            l0c: CubeLayout::Nz { c0: CUBE_BLOCK },
            fixpipe: CubeLayout::Nz2Nd,
        },
        memory: CubeMemory {
            l1_a_offset: 0,
            l1_b_offset: input_bytes,
            l0a_offset: 0,
            l0b_offset: 0,
            l0c_offset: 0,
            l1_a_bytes: input_bytes,
            l1_b_bytes: input_bytes,
            l0a_bytes: input_bytes,
            l0b_bytes: input_bytes,
            l0c_bytes: output_bytes,
            lifetime: CubeBufferLifetime::OneOutputTileWholeKernel,
            pipeline_depth: 1,
            double_buffering: false,
        },
        sync: CubeSync {
            event_ids: "tpipe-fetch-release-v1",
            per_k_tile: [
                CubeSyncStep::Mte2ToMte1,
                CubeSyncStep::Mte1ToM,
                CubeSyncStep::MToMte1,
                CubeSyncStep::Mte1ToMte2,
            ],
            final_drain: [CubeSyncStep::MToFix, CubeSyncStep::PipeAll],
        },
        numeric: CubeNumericPolicy {
            product_rounding: "cann-native-f32-unverified",
            accumulator_rounding: "cann-native-f32-unverified",
            k_order: "ascending-k0",
            reassociation: "ascending-k0-tiles-with-cann-mmad-order-unverified",
            hf32: false,
            atomics: false,
            special_values: "cann-native-unverified",
        },
        original: sink.clone(),
        claimed: claimed.clone(),
        physical,
        bindings,
        launch_blocks,
        launch_one,
        identity: PlanIdentity {
            backend: BackendId::new("ascend"),
            schema: CUBE_PLAN_SCHEMA_VERSION,
            choices: StageDigest([0; 32]),
            planned_program: StageDigest([0; 32]),
            launch: StageDigest([0; 32]),
        },
    };
    if plan.validate_post(&claimed).is_err() {
        return CubePlanDecision::Declined(CubeDecline::UnexpectedGraph);
    }
    let Ok(identity) = plan.identity_for_program(&claimed) else {
        return CubePlanDecision::Declined(CubeDecline::UnexpectedGraph);
    };
    plan.identity = identity;
    CubePlanDecision::Claimed(CubeClaim { sink: claimed, pending: Arc::new(plan) })
}

fn static_extent(end: &Arc<UOp>) -> Option<u64> {
    match end.op() {
        Op::Const(value) => match value.0 {
            ConstValue::Int(value) => u64::try_from(value).ok(),
            ConstValue::UInt(value) => Some(value),
            _ => None,
        },
        Op::Cast(ops::Cast { src, .. }) => static_extent(src),
        _ => None,
    }
}

fn u32_shape(m: u64, n: u64, k: u64) -> Option<CubeShape> {
    Some(CubeShape { m: u32::try_from(m).ok()?, n: u32::try_from(n).ok()?, k: u32::try_from(k).ok()? })
}

fn index_of(index: &Arc<UOp>) -> Option<(Arc<UOp>, Arc<UOp>)> {
    let Op::Index(ops::Index { buffer, indices }) = index.op() else { return None };
    let [position] = indices.as_slice() else { return None };
    Some((buffer.clone(), position.clone()))
}

fn operand_index(load: &Arc<UOp>) -> Option<(Arc<UOp>, Arc<UOp>)> {
    let Op::Load(ops::Load { index, alt: None, gate: None }) = load.op() else { return None };
    index_of(index)
}

fn whole_param(buffer: &Arc<UOp>, elements: Option<u64>, dtype: DType) -> Option<Arc<UOp>> {
    let Op::Param(ops::Param { arg, .. }) = buffer.op() else { return None };
    let device_supported = arg.device.as_ref().is_none_or(|device| matches!(device, DeviceSpec::Ascend { .. }));
    let size = buffer.buffer_size().and_then(|size| u64::try_from(size).ok());
    (arg.addrspace == Some(svod_dtype::AddrSpace::Global)
        && device_supported
        && arg.dtype == dtype
        && buffer.dtype() == dtype
        && !arg.volatile
        && arg.tensor_map.is_none()
        && size == elements)
        .then(|| buffer.clone())
}

fn constant_int(node: &Arc<UOp>) -> Option<i64> {
    match node.op() {
        Op::Const(value) => value.0.try_int(),
        _ => None,
    }
}

fn param_slot(node: &Arc<UOp>) -> Option<usize> {
    match node.op() {
        Op::Param(ops::Param { arg, .. }) => Some(arg.slot),
        _ => None,
    }
}

fn affine(node: &Arc<UOp>, ranges: &[&Arc<UOp>; 3]) -> Option<[i128; 4]> {
    for (axis, range) in ranges.iter().enumerate() {
        if Arc::ptr_eq(node, range) {
            let mut value = [0; 4];
            value[axis] = 1;
            return Some(value);
        }
    }
    let value = match node.op() {
        Op::Const(value) => match value.0 {
            ConstValue::Int(value) => [0, 0, 0, i128::from(value)],
            ConstValue::UInt(value) => [0, 0, 0, i128::from(value)],
            _ => return None,
        },
        Op::Cast(ops::Cast { src, .. }) => affine(src, ranges)?,
        Op::Detach(ops::Detach { src }) => affine(src, ranges)?,
        Op::Noop => [0, 0, 0, 0],
        Op::Binary(BinaryOp::Add, lhs, rhs) => add(affine(lhs, ranges)?, affine(rhs, ranges)?)?,
        Op::Binary(BinaryOp::Sub, lhs, rhs) => add(affine(lhs, ranges)?, negate(affine(rhs, ranges)?)?)?,
        Op::Binary(BinaryOp::Mul, lhs, rhs) => {
            let a = affine(lhs, ranges)?;
            let b = affine(rhs, ranges)?;
            if a[..3] == [0, 0, 0] {
                scale(b, a[3])?
            } else if b[..3] == [0, 0, 0] {
                scale(a, b[3])?
            } else {
                return None;
            }
        }
        Op::Binary(BinaryOp::Shl, lhs, rhs) => {
            let shift = affine(rhs, ranges)?;
            if shift[..3] != [0, 0, 0] || !(0..=63).contains(&shift[3]) {
                return None;
            }
            scale(affine(lhs, ranges)?, 1i128 << shift[3])?
        }
        Op::Ternary(TernaryOp::MulAcc, lhs, rhs, acc) => {
            let a = affine(lhs, ranges)?;
            let b = affine(rhs, ranges)?;
            let product = if a[..3] == [0, 0, 0] {
                scale(b, a[3])?
            } else if b[..3] == [0, 0, 0] {
                scale(a, b[3])?
            } else {
                return None;
            };
            add(product, affine(acc, ranges)?)?
        }
        _ => return None,
    };
    Some(value)
}

fn add(lhs: [i128; 4], rhs: [i128; 4]) -> Option<[i128; 4]> {
    Some([
        lhs[0].checked_add(rhs[0])?,
        lhs[1].checked_add(rhs[1])?,
        lhs[2].checked_add(rhs[2])?,
        lhs[3].checked_add(rhs[3])?,
    ])
}

fn negate(value: [i128; 4]) -> Option<[i128; 4]> {
    Some([-value[0], -value[1], -value[2], value[3].checked_neg()?])
}

fn scale(mut value: [i128; 4], factor: i128) -> Option<[i128; 4]> {
    for component in &mut value {
        *component = component.checked_mul(factor)?;
    }
    Some(value)
}
