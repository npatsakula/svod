//! Restricted f32/f16/bf16 Cube planning and Ascend C emission for Atlas A2.
//!
//! The supported computation is a static, row-major `C[batch,M,N] = A[batch,M,K]
//! * B[batch,K,N]` with canonical broadcast and explicitly owned M/N output
//! regions. Zero initialization, logical/physical extents, affine strides and
//! padding are validated before claim. Planning is pure: an
//! unsupported graph is returned unchanged to the ordinary optimizer. A claim
//! carries the intermediate SINK and the physical choices through post passes;
//! [`CubePlan::validate_post`] must succeed before launch or source emission.

use std::sync::Arc;

use smallvec::smallvec;
use svod_dtype::{DType, DeviceSpec};
use svod_ir::ops;
use svod_ir::{
    AxisId, BackendId, BinaryOp, ConstValue, LaunchProjection, Op, PhysicalPlan, PhysicalProgramPlan, PlanIdentity,
    StageDigest, TernaryOp, UOp,
};
use svod_schedule::optimizer::matmul::{
    AccumulatorInitialization, AxisBinding, MatmulAxes, MatmulReduceOp, MatmulReduction, MatmulSpec, OperandAxis,
    OperandMap, OperandMaps, OutputAxis, OutputMap, Reassociation, analyze_matmul,
};

use crate::{Error, Result};

pub const CUBE_PLAN_SCHEMA_VERSION: u32 = 8;
pub const CUBE_BLOCK: usize = 16;
pub const CUBE_TILE_K: usize = 8;
pub const CUBE_F32_C0: usize = 8;
pub const CUBE_16BIT_C0: usize = 16;
pub const CUBE_16BIT_TILE_K: u32 = 16;
const MAX_AIC_BLOCKS: u32 = 65_535;
const STAGES: [&str; 5] = [
    "svod.ascend.cube.v1:gm-l1",
    "svod.ascend.cube.v1:l1-l0",
    "svod.ascend.cube.v1:l0c-zero",
    "svod.ascend.cube.v1:mmad",
    "svod.ascend.cube.v1:fixpipe",
];

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CubeShape {
    pub m: u32,
    pub n: u32,
    pub k: u32,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct CubeAddressing {
    pub batch_extents: Vec<u32>,
    pub a_batch_strides: Vec<u64>,
    pub b_batch_strides: Vec<u64>,
    pub c_batch_strides: Vec<u64>,
    pub lda: u32,
    pub ldb: u32,
    pub ldc: u32,
    pub m_origin: u32,
    pub n_origin: u32,
    pub parent_m: u32,
    pub parent_n: u32,
}

impl CubeAddressing {
    fn batches(&self) -> Result<u32> {
        self.batch_extents.iter().try_fold(1u32, |product, extent| {
            product
                .checked_mul(*extent)
                .filter(|product| *product > 0)
                .ok_or_else(|| Error::AscendPlan { reason: "Cube batch extent product overflows or is empty".into() })
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CubeTile {
    pub m: u32,
    pub n: u32,
    pub k: u32,
}

impl CubeTile {
    pub const BASELINE: Self = Self { m: 16, n: 16, k: CUBE_TILE_K as u32 };
    pub const SUPPORTED: [Self; 8] = [
        Self::BASELINE,
        Self { m: 16, n: 16, k: CUBE_16BIT_TILE_K },
        Self { m: 32, n: 32, k: CUBE_TILE_K as u32 },
        Self { m: 64, n: 32, k: CUBE_TILE_K as u32 },
        Self { m: 32, n: 64, k: CUBE_TILE_K as u32 },
        Self { m: 64, n: 64, k: CUBE_TILE_K as u32 },
        Self { m: 64, n: 64, k: 16 },
        Self { m: 64, n: 64, k: 32 },
    ];

    fn validate(self) -> Result<()> {
        if Self::SUPPORTED.contains(&self) {
            Ok(())
        } else {
            Err(Error::AscendPlan {
                reason: format!(
                    "unvalidated Cube tile {}x{}x{}; supported: 16x16x8, 16x16x16 (16-bit only), 32x32x8, 64x32x8, 32x64x8, 64x64x8, 64x64x16, 64x64x32",
                    self.m, self.n, self.k
                ),
            })
        }
    }
}

impl Default for CubeTile {
    fn default() -> Self {
        Self::BASELINE
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct CubeDtypes {
    pub input: DType,
    pub accumulator: DType,
    pub output: DType,
}

impl CubeDtypes {
    fn supported(input: DType, accumulator: DType, output: DType) -> Option<Self> {
        let supported = if input == DType::Float32 {
            accumulator == DType::Float32 && output == DType::Float32
        } else if input == DType::Float16 || input == DType::BFloat16 {
            accumulator == DType::Float32 && output == input
        } else {
            false
        };
        supported.then_some(Self { input, accumulator, output })
    }

    pub fn c0(&self) -> usize {
        32 / self.input.bytes()
    }

    fn input_kind(&self) -> u8 {
        if self.input == DType::Float32 {
            0
        } else if self.input == DType::Float16 {
            1
        } else if self.input == DType::BFloat16 {
            2
        } else {
            unreachable!("validated Cube dtype")
        }
    }
}

fn automatic_tile(shape: CubeShape, dtypes: &CubeDtypes) -> CubeTile {
    if dtypes.input != DType::Float32 {
        return CubeTile { m: 16, n: 16, k: CUBE_16BIT_TILE_K };
    }
    if shape.m == 1 || shape.n == 1 || shape.k == 1 {
        return CubeTile::BASELINE;
    }
    if !shape.n.is_multiple_of(CUBE_BLOCK as u32) || shape.k != 1 && !shape.k.is_multiple_of(CUBE_TILE_K as u32) {
        return CubeTile::BASELINE;
    }
    let work = u64::from(shape.m) * u64::from(shape.n) * u64::from(shape.k);
    if shape.n.is_multiple_of(64) && shape.k != 1 && shape.k.is_multiple_of(32) && shape.m % 64 != 1 {
        return CubeTile { m: 64, n: 64, k: 32 };
    }
    if shape.n.is_multiple_of(64) {
        let large_blocks = u64::from(shape.m.div_ceil(64)) * u64::from(shape.n / 64);
        if large_blocks >= 16 || work >= 8_388_608 {
            return CubeTile { m: 64, n: 64, k: 8 };
        }
        if shape.k <= 16 && work <= 262_144 {
            return CubeTile { m: 32, n: 64, k: 8 };
        }
        if work > 2_097_152 {
            return CubeTile { m: 64, n: 32, k: 8 };
        }
        return CubeTile { m: 32, n: 32, k: 8 };
    }
    if shape.n.is_multiple_of(32) {
        let large_blocks = u64::from(shape.m.div_ceil(64)) * u64::from(shape.n / 32);
        if large_blocks >= 16 {
            return CubeTile { m: 64, n: 32, k: 8 };
        }
        return CubeTile { m: 32, n: 32, k: 8 };
    }
    CubeTile::BASELINE
}

fn numeric_policy(dtypes: &CubeDtypes) -> CubeNumericPolicy {
    let (product, output) = if dtypes.input == DType::Float32 {
        ("cann-native-f32-unverified", "none-f32")
    } else if dtypes.input == DType::Float16 {
        ("cann-native-f16-input-f32-mmad", "fixpipe-f32-to-f16-rne")
    } else if dtypes.input == DType::BFloat16 {
        ("cann-native-bf16-input-f32-mmad", "fixpipe-f32-to-bf16-rne")
    } else {
        unreachable!("validated Cube dtype")
    };
    CubeNumericPolicy {
        product_rounding: product,
        accumulator_rounding: "cann-native-f32-unverified",
        output_conversion: output,
        k_order: "ascending-k0",
        reassociation: "ascending-k0-tiles-with-cann-mmad-order-unverified",
        hf32: false,
        atomics: false,
        special_values: "cann-native-unverified",
    }
}

impl std::str::FromStr for CubeTile {
    type Err = String;

    fn from_str(text: &str) -> std::result::Result<Self, Self::Err> {
        let dims = text
            .split('x')
            .map(str::parse::<u32>)
            .collect::<std::result::Result<Vec<_>, _>>()
            .map_err(|_| format!("SVOD_ASCEND_CUBE_TILE expects MxNxK, got {text:?}"))?;
        let [m, n, k] = dims.as_slice() else {
            return Err(format!("SVOD_ASCEND_CUBE_TILE expects MxNxK, got {text:?}"));
        };
        let tile = Self { m: *m, n: *n, k: *k };
        tile.validate().map_err(|error| error.to_string())?;
        Ok(tile)
    }
}

/// Exact target, tile and resources required by the restricted Cube slice.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct CubeTarget {
    pub architecture: String,
    pub soc: String,
    pub os: String,
    pub cann: String,
    pub compiler: String,
    pub driver: String,
    pub tile: CubeTile,
    pub automatic: bool,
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
            tile: CubeTile::BASELINE,
            automatic: true,
            aic_cores: 20,
            l1_effective_bytes: 512 * 1024 - 128,
            l0a_bytes: 64 * 1024,
            l0b_bytes: 64 * 1024,
            l0c_bytes: 128 * 1024,
        }
    }

    pub fn with_tile(mut self, tile: CubeTile) -> Self {
        self.tile = tile;
        self.automatic = false;
        self
    }

    pub fn with_automatic_tile(mut self) -> Self {
        self.tile = CubeTile::BASELINE;
        self.automatic = true;
        self
    }

    fn with_selected_tile(mut self, tile: CubeTile) -> Self {
        self.tile = tile;
        self
    }

    fn validate(&self) -> Result<()> {
        self.tile.validate()?;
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
        let f32_bytes = std::mem::size_of::<f32>();
        let a_bytes = self.tile.m as usize * self.tile.k as usize * f32_bytes;
        let b_bytes = self.tile.n as usize * self.tile.k as usize * f32_bytes;
        let l0b_bytes = CUBE_BLOCK * self.tile.k as usize * f32_bytes;
        let output_tile_bytes = self.tile.m as usize * self.tile.n as usize * f32_bytes;
        for (resource, available, required) in [
            ("L1", self.l1_effective_bytes, a_bytes + b_bytes),
            ("L0A", self.l0a_bytes, a_bytes),
            ("L0B", self.l0b_bytes, l0b_bytes),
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
    pub output_conversion: &'static str,
    pub k_order: &'static str,
    pub reassociation: &'static str,
    pub hf32: bool,
    pub atomics: bool,
    pub special_values: &'static str,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CubeTailPolicy {
    ValidMnExtentsZeroL1Padding,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CubeBlockMapping {
    BatchThenOutputTileNFastest,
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
    SplitOutputAxes,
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
    batch_ranges: Vec<Arc<UOp>>,
    m_range: Arc<UOp>,
    n_range: Arc<UOp>,
    k_ranges: Vec<Arc<UOp>>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CubePlan {
    pub(crate) target: CubeTarget,
    pub(crate) shape: CubeShape,
    pub(crate) addressing: CubeAddressing,
    pub(crate) tile: CubeTile,
    pub(crate) dtypes: CubeDtypes,
    pub(crate) blocks: u32,
    pub(crate) tail: CubeTailPolicy,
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

    pub fn addressing(&self) -> &CubeAddressing {
        &self.addressing
    }

    pub fn tile(&self) -> CubeTile {
        self.tile
    }

    pub fn dtypes(&self) -> &CubeDtypes {
        &self.dtypes
    }

    pub fn blocks(&self) -> u32 {
        self.blocks
    }

    pub fn tail_policy(&self) -> CubeTailPolicy {
        self.tail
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
        if CubeDtypes::supported(self.dtypes.input.clone(), self.dtypes.accumulator.clone(), self.dtypes.output.clone())
            != Some(self.dtypes.clone())
            || self.dtypes.input == DType::Float32 && self.tile == (CubeTile { m: 16, n: 16, k: 16 })
            || self.dtypes.input != DType::Float32 && self.tile != (CubeTile { m: 16, n: 16, k: 16 })
        {
            return Err(Error::AscendPlan {
                reason: "Cube dtype, accumulator, output, or tile contract changed".into(),
            });
        }
        if self.tile != self.target.tile
            || self.target.automatic && self.tile != automatic_tile(self.shape, &self.dtypes)
        {
            return Err(Error::AscendPlan {
                reason: "the Cube plan and target selected different physical tiles".into(),
            });
        }
        if self.tail != CubeTailPolicy::ValidMnExtentsZeroL1Padding
            || self.shape.k == 0
            || self.dtypes.input == DType::Float32
                && self.tile.k > 8
                && (self.shape.k == 1
                    || !self.shape.n.is_multiple_of(self.tile.n)
                    || !self.shape.k.is_multiple_of(self.tile.k)
                    || self.shape.m % self.tile.m == 1)
        {
            return Err(Error::AscendPlan {
                reason: "Cube logical extents or validated tail/padding policy changed".into(),
            });
        }
        let batches = self.addressing.batches()?;
        let [tiles_per_batch, n_tiles] = output_tiles(self.shape, self.tile)?;
        let expected_blocks =
            tiles_per_batch.checked_mul(batches).filter(|blocks| *blocks > 0 && *blocks <= MAX_AIC_BLOCKS).ok_or_else(
                || Error::AscendPlan { reason: "Cube batched output tile count exceeds the AIC launch limit".into() },
            )?;
        let m_tiles = self.shape.m.div_ceil(self.tile.m);
        let valid_m = self.shape.m - (m_tiles - 1) * self.tile.m;
        let valid_n = self.shape.n - (n_tiles - 1) * self.tile.n;
        if !(1..=self.tile.m).contains(&valid_m)
            || !(1..=self.tile.n).contains(&valid_n)
            || tiles_per_batch / n_tiles != m_tiles
        {
            return Err(Error::AscendPlan { reason: "Cube M/N-tail launch geometry changed".into() });
        }
        if self.blocks != expected_blocks || self.blocks == 0 || self.blocks > MAX_AIC_BLOCKS {
            return Err(Error::AscendPlan { reason: "AIC blocks do not equal the batched output tile count".into() });
        }
        validate_addressing(&self.addressing, self.shape)?;
        let input_bytes = self.dtypes.input.bytes();
        let a_bytes = self.tile.m as usize * self.tile.k as usize * input_bytes;
        let b_bytes = self.tile.n as usize * self.tile.k as usize * input_bytes;
        let l0b_bytes = CUBE_BLOCK * self.tile.k as usize * input_bytes;
        let output_bytes = self.tile.m as usize * self.tile.n as usize * self.dtypes.accumulator.bytes();
        let memory = self.memory;
        if memory.l1_a_offset != 0
            || memory.l1_b_offset != a_bytes
            || memory.l0a_offset != 0
            || memory.l0b_offset != 0
            || memory.l0c_offset != 0
            || [memory.l1_a_bytes, memory.l1_b_bytes, memory.l0a_bytes, memory.l0b_bytes, memory.l0c_bytes]
                != [a_bytes, b_bytes, a_bytes, l0b_bytes, output_bytes]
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
        if self.block_mapping != CubeBlockMapping::BatchThenOutputTileNFastest
            || self.k_order != CubeKOrder::AscendingFromZero
            || self.numeric != numeric_policy(&self.dtypes)
        {
            return Err(Error::AscendPlan { reason: "Cube mapping or numeric policy changed".into() });
        }
        if self.layouts
            != (CubeLayouts {
                gm_a: CubeLayout::RowMajorNd,
                gm_b: CubeLayout::RowMajorNd,
                gm_c: CubeLayout::RowMajorNd,
                l1_a: CubeLayout::Nz { c0: self.dtypes.c0() },
                l1_b: CubeLayout::Nz { c0: self.dtypes.c0() },
                l0a: CubeLayout::Zz { c0: self.dtypes.c0() },
                l0b: CubeLayout::Zn { c0: self.dtypes.c0() },
                l0c: CubeLayout::Nz { c0: CUBE_BLOCK },
                fixpipe: CubeLayout::Nz2Nd,
            })
        {
            return Err(Error::AscendPlan { reason: "Cube ND/NZ/ZZ/ZN layouts changed".into() });
        }
        Ok(())
    }

    fn check_launch_bindings(&self, _post: &Arc<UOp>) -> Result<()> {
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

    fn affine_ranges(&self) -> Vec<&Arc<UOp>> {
        affine_ranges(
            &self.bindings.batch_ranges,
            &self.bindings.m_range,
            &self.bindings.n_range,
            &self.bindings.k_ranges,
        )
    }

    fn expected_addresses(&self) -> (Vec<i128>, Vec<i128>, Vec<i128>) {
        expected_addresses(&self.addressing, self.bindings.k_ranges.len(), self.bindings.k_ranges.is_empty())
    }

    /// Validate the post-pass invariants of the ordered physical region.
    pub fn validate_post(&self, post: &Arc<UOp>) -> Result<()> {
        self.validate()?;
        let nodes = post.toposort();
        if nodes.iter().any(|node| matches!(node.op(), Op::Reduce(..))) {
            return Err(Error::AscendPlan { reason: "post passes reintroduced a REDUCE into the Cube kernel".into() });
        }
        for k_range in &self.bindings.k_ranges {
            let Op::Range(ops::Range { end, .. }) = k_range.op() else {
                return Err(Error::AscendPlan { reason: "Cube K binding is not a RANGE".into() });
            };
            if static_extent(end) != Some(1) && !nodes.iter().any(|node| same_range(node, k_range)) {
                return Err(Error::AscendPlan { reason: "Cube K binding changed or disappeared".into() });
            }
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
                    if self.dtypes.input == DType::Float32 {
                        let lhs = operand_root(lhs)
                            .ok_or_else(|| Error::AscendPlan { reason: "Cube left MUL operand changed".into() })?;
                        let rhs = operand_root(rhs)
                            .ok_or_else(|| Error::AscendPlan { reason: "Cube right MUL operand changed".into() })?;
                        let expected_lhs = operand_root(&deps[3])
                            .ok_or_else(|| Error::AscendPlan { reason: "Cube A operand binding changed".into() })?;
                        let expected_rhs = operand_root(&deps[4])
                            .ok_or_else(|| Error::AscendPlan { reason: "Cube B operand binding changed".into() })?;
                        if content(&lhs) != content(&expected_lhs) || content(&rhs) != content(&expected_rhs) {
                            return Err(Error::AscendPlan {
                                reason: "Cube MUL operands no longer match its loads".into(),
                            });
                        }
                    }
                    let a_index = operand_index(&deps[3])
                        .ok_or_else(|| Error::AscendPlan { reason: "Cube A LOAD changed".into() })?;
                    let b_index = operand_index(&deps[4])
                        .ok_or_else(|| Error::AscendPlan { reason: "Cube B LOAD changed".into() })?;
                    let a = whole_param(
                        &a_index.0,
                        buffer_elements(&self.addressing, CubeOperand::A),
                        self.dtypes.input.clone(),
                    )
                    .ok_or_else(|| Error::AscendPlan { reason: "Cube A PARAM changed".into() })?;
                    let b = whole_param(
                        &b_index.0,
                        buffer_elements(&self.addressing, CubeOperand::B),
                        self.dtypes.input.clone(),
                    )
                    .ok_or_else(|| Error::AscendPlan { reason: "Cube B PARAM changed".into() })?;
                    if [param_slot(&a), param_slot(&b)] != [Some(1), Some(2)] {
                        return Err(Error::AscendPlan { reason: "Cube A/B PARAM slots changed".into() });
                    }
                    let ranges = self.affine_ranges();
                    let (expected_a, expected_b, _) = self.expected_addresses();
                    if !affine_matches(&a_index.1, &ranges, expected_a)
                        || !affine_matches(&b_index.1, &ranges, expected_b)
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
                    let c = whole_param(
                        &output.0,
                        buffer_elements(&self.addressing, CubeOperand::C),
                        self.dtypes.output.clone(),
                    )
                    .ok_or_else(|| Error::AscendPlan { reason: "Cube output PARAM changed".into() })?;
                    let ranges = self.affine_ranges();
                    let (_, _, expected_c) = self.expected_addresses();
                    if param_slot(&c) != Some(0) || !affine_matches(&output.1, &ranges, expected_c) {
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
        if ends.is_empty() && self.shape.m == 1 && self.shape.n == 1 && self.dtypes.input != DType::Float32 {
            return self.check_launch_bindings(post);
        }
        if ends.is_empty() || ends.len() > self.bindings.batch_ranges.len() + 2 {
            return Err(Error::AscendPlan { reason: "post passes changed the Cube END structure".into() });
        }
        let mut closed = Vec::new();
        let mut terminal_ends = 0;
        let mut nested_ends = 0;
        for end in &ends {
            let Op::End(ops::End { computation, ranges }) = end.op() else { unreachable!("filtered END") };
            closed.extend(ranges.iter().map(range_axis));
            match computation.op() {
                Op::End(..) if ends.iter().any(|other| Arc::ptr_eq(other, computation)) => nested_ends += 1,
                Op::Custom(..) if computation.content_hash == physical[4].content_hash => terminal_ends += 1,
                _ => return Err(Error::AscendPlan { reason: "Cube END chain changed".into() }),
            }
        }
        let output_ranges: Vec<_> =
            self.bindings.batch_ranges.iter().chain([&self.bindings.m_range, &self.bindings.n_range]).collect();
        let full_direct: Vec<_> = output_ranges.iter().map(|range| range_axis(range)).collect();
        let direct: Vec<_> = output_ranges
            .into_iter()
            .filter(|range| {
                let Op::Range(ops::Range { end, .. }) = range.op() else { return false };
                static_extent(end) != Some(1)
            })
            .map(range_axis)
            .collect();
        let split = direct.iter().rev().cloned().collect::<Vec<_>>();
        let full_split = full_direct.iter().rev().cloned().collect::<Vec<_>>();
        let order_matches = closed == direct || closed == split || closed == full_direct || closed == full_split;
        if terminal_ends != 1 || nested_ends + 1 != ends.len() || !order_matches {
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
        field(&mut out, "kernel-implementation", include_bytes!("cube_kernel.cpp"));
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
        encode_addressing(&mut out, &self.addressing);
        field(&mut out, "input-dtype", format!("{:?}", self.dtypes.input));
        field(&mut out, "accumulator-dtype", format!("{:?}", self.dtypes.accumulator));
        field(&mut out, "output-dtype", format!("{:?}", self.dtypes.output));
        field(&mut out, "input-fractal-k", (self.dtypes.c0() as u64).to_be_bytes());
        field(&mut out, "tile", [self.tile.m, self.tile.n, self.tile.k].map(u32::to_be_bytes).concat());
        field(
            &mut out,
            "tile-selection",
            if self.target.automatic { b"automatic-v5".as_slice() } else { b"explicit".as_slice() },
        );
        field(&mut out, "blocks", self.blocks.to_be_bytes());
        field(&mut out, "tail-policy", "valid-mn-extents;zero-l1-k-tail-and-n-tail;aligned-path-unchanged");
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
        let (tile_m, tile_n, tile_k) = (self.tile.m, self.tile.n, self.tile.k);
        let aligned_nk = n.is_multiple_of(tile_n) && k.is_multiple_of(tile_k);
        let mut lines = Vec::new();
        lines.push(format!("#define CUBE_TILE_M {tile_m}\n#define CUBE_TILE_N {tile_n}\n#define CUBE_TILE_K {tile_k}"));
        lines.push(format!("#define CUBE_ALIGNED_NK {}", u8::from(aligned_nk)));
        lines.push(format!("#define CUBE_INPUT_KIND {}", self.dtypes.input_kind()));
        let emitted_batch_rank = if self.addressing.batches()? == 1 { 0 } else { self.addressing.batch_extents.len() };
        let general_addressing = emitted_batch_rank != 0
            || self.addressing.m_origin != 0
            || self.addressing.n_origin != 0
            || self.addressing.ldc != self.shape.n;
        lines.push(format!("#define CUBE_GENERAL_ADDRESSING {}", u8::from(general_addressing)));
        lines.push(format!("#define CUBE_BATCH_RANK {emitted_batch_rank}"));
        lines.push(format!("#define CUBE_BATCH_EXTENTS {{{}}}", join_constants(&self.addressing.batch_extents)));
        lines.push(format!("#define CUBE_A_BATCH_STRIDES {{{}}}", join_constants(&self.addressing.a_batch_strides)));
        lines.push(format!("#define CUBE_B_BATCH_STRIDES {{{}}}", join_constants(&self.addressing.b_batch_strides)));
        lines.push(format!("#define CUBE_C_BATCH_STRIDES {{{}}}", join_constants(&self.addressing.c_batch_strides)));
        lines.push(include_str!("cube_kernel.cpp").into());
        let selection = if self.target.automatic { "auto-v5" } else { "explicit" };
        lines.push(format!(
            "// svod-ascend-plan: cube-v{};engine=aic;blocks={};batches={};tile={}x{}x{};input={:?};accumulator={:?};output={:?};fractal-k={};conversion={};layout=nd-nz;owned={}x{};origin={}x{};ldc={};sync=single;tail=valid-mn-zero-l1-padding;selection={selection}",
            CUBE_PLAN_SCHEMA_VERSION,
            self.blocks,
            self.addressing.batches()?,
            tile_m,
            tile_n,
            tile_k,
            self.dtypes.input,
            self.dtypes.accumulator,
            self.dtypes.output,
            self.dtypes.c0(),
            self.numeric.output_conversion,
            self.shape.m,
            self.shape.n,
            self.addressing.m_origin,
            self.addressing.n_origin,
            self.addressing.ldc,
        ));
        lines.push(format!("extern \"C\" __global__ __cube__ void {kernel_name}({signature}) {{"));
        lines.push("  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);".into());
        lines.push("  AscendC::InitSocState();".into());
        lines.push(format!("  constexpr uint32_t M = {m}, N = {n}, K = {k};"));
        let cpp_type = if self.dtypes.input == DType::Float32 {
            "float"
        } else if self.dtypes.input == DType::Float16 {
            "half"
        } else if self.dtypes.input == DType::BFloat16 {
            "bfloat16_t"
        } else {
            unreachable!("validated Cube dtype")
        };
        if general_addressing {
            lines.push(format!(
                "  CubeMatmul<{cpp_type}, {cpp_type}> op(M, N, K, {}, {}, {}, {}, {}, {});",
                self.addressing.lda,
                self.addressing.ldb,
                self.addressing.ldc,
                self.addressing.m_origin,
                self.addressing.n_origin,
                self.addressing.batches()?,
            ));
        } else {
            lines.push(format!("  CubeMatmul<{cpp_type}, {cpp_type}> op(M, N, K, K, N);"));
        }
        lines.push("  op.Init(data1, data2, data0);".into());
        lines.push("  op.Process();".into());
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

fn encode_addressing(out: &mut Vec<u8>, addressing: &CubeAddressing) {
    field(out, "batch-extents", join_constants(&addressing.batch_extents));
    field(out, "batch-flattening", "row-major-output-order;n-fastest-within-batch");
    field(out, "a-batch-strides", join_constants(&addressing.a_batch_strides));
    field(out, "b-batch-strides", join_constants(&addressing.b_batch_strides));
    field(out, "c-batch-strides", join_constants(&addressing.c_batch_strides));
    field(out, "lda-ldb-ldc", [addressing.lda, addressing.ldb, addressing.ldc].map(u32::to_be_bytes).concat());
    field(out, "mn-origin", [addressing.m_origin, addressing.n_origin].map(u32::to_be_bytes).concat());
    field(out, "parent-mn", [addressing.parent_m, addressing.parent_n].map(u32::to_be_bytes).concat());
    field(out, "broadcast-policy", "analyzer-marked-operand-axis;zero-stride-only");
    field(out, "unit-batch-policy", "product-one-elided-from-device-addressing");
}

fn join_constants<T: ToString>(values: &[T]) -> String {
    if values.is_empty() { "1".into() } else { values.iter().map(ToString::to_string).collect::<Vec<_>>().join(",") }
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
    field(out, "output-conversion", numeric.output_conversion);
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

fn output_tiles(shape: CubeShape, tile: CubeTile) -> Result<[u32; 2]> {
    tile.validate()?;
    if shape.m == 0 || shape.n == 0 {
        return Err(Error::AscendPlan { reason: "Cube output shape requires positive M/N".into() });
    }
    let m_tiles = shape.m.div_ceil(tile.m);
    let n_tiles = shape.n.div_ceil(tile.n);
    let blocks = m_tiles
        .checked_mul(n_tiles)
        .filter(|blocks| *blocks > 0 && *blocks <= MAX_AIC_BLOCKS)
        .ok_or_else(|| Error::AscendPlan { reason: "Cube output tile count exceeds the AIC launch limit".into() })?;
    Ok([blocks, n_tiles])
}

fn outer_product_spec(sink: &Arc<UOp>) -> Option<MatmulSpec> {
    let Op::Sink(ops::Sink { sources, .. }) = sink.op() else { return None };
    let ends: Vec<_> = sources.iter().filter(|node| matches!(node.op(), Op::End(..))).collect();
    let [end] = ends.as_slice() else { return None };
    let Op::End(ops::End { computation: store, ranges }) = end.op() else { unreachable!() };
    let [m, n] = ranges.as_slice() else { return None };
    let Op::Store(ops::Store { index: _, value: mul, gate: None }) = store.op() else { return None };
    let Op::Binary(BinaryOp::Mul, a, b) = mul.op() else { return None };
    if ![DType::Float32, DType::Float16, DType::BFloat16].contains(&mul.dtype()) || a.id == b.id {
        return None;
    }
    if sink.toposort().iter().filter(|node| matches!(node.op(), Op::Range(..))).count() != 2 {
        return None;
    }
    let binding = |range: &Arc<UOp>| match range.op() {
        Op::Range(ops::Range { axis_id, end, .. }) => {
            Some(AxisBinding { axis: axis_id.clone(), range: range.clone(), end: end.clone() })
        }
        _ => None,
    };
    let (m, n) = (binding(m)?, binding(n)?);
    Some(MatmulSpec {
        axes: MatmulAxes { batch: vec![], m: vec![m.clone()], n: vec![n.clone()], k: vec![] },
        operands: OperandMaps {
            a: OperandMap { value: a.clone(), dims: vec![OperandAxis::Axis(m.clone())], provenance: vec![] },
            b: OperandMap { value: b.clone(), dims: vec![OperandAxis::Axis(n.clone())], provenance: vec![] },
            c: None,
        },
        output: OutputMap { dims: vec![OutputAxis::M(m.clone()), OutputAxis::N(n)] },
        product_dtype: mul.dtype(),
        accumulator_dtype: DType::Float32,
        initialization: AccumulatorInitialization::Zero,
        reduction: MatmulReduction { op: MatmulReduceOp::Sum, reassociation: Reassociation::SourceOrdered },
        mul: mul.clone(),
        axis_choices: vec![],
    })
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
    let direct_spec = analysis.candidates.is_empty().then(|| outer_product_spec(sink)).flatten();
    if let Some(decline) = analysis.declines.first()
        && direct_spec.is_none()
    {
        return CubePlanDecision::Declined(match &decline.reason {
            svod_schedule::optimizer::matmul::MatmulDeclineReason::NoReduce => CubeDecline::NoCandidate,
            reason => CubeDecline::CandidateHazard(reason.clone()),
        });
    }
    let spec = match (analysis.candidates.as_slice(), direct_spec.as_ref()) {
        ([candidate], _) => &candidate.spec,
        ([], Some(spec)) => spec,
        ([], None) => return CubePlanDecision::Declined(CubeDecline::NoCandidate),
        _ => return CubePlanDecision::Declined(CubeDecline::MultipleCandidates),
    };
    if target.aic_cores == 0 {
        return CubePlanDecision::Declined(CubeDecline::TargetUnsupported);
    }
    if spec.initialization != AccumulatorInitialization::Zero {
        return CubePlanDecision::Declined(CubeDecline::PostAdd);
    }
    if spec.reduction.op != MatmulReduceOp::Sum || spec.reduction.reassociation != Reassociation::SourceOrdered {
        return CubePlanDecision::Declined(CubeDecline::UnexpectedGraph);
    }
    let supported_input = [DType::Float32, DType::Float16, DType::BFloat16].contains(&spec.product_dtype)
        && spec.accumulator_dtype == DType::Float32;
    if !supported_input {
        return CubePlanDecision::Declined(CubeDecline::UnsupportedDtype(spec.product_dtype.clone()));
    }
    if spec.axes.m.len() != 1 || spec.axes.n.len() != 1 {
        return CubePlanDecision::Declined(CubeDecline::SplitOutputAxes);
    }
    if spec.output.dims.len() != spec.axes.batch.len() + 2 {
        return CubePlanDecision::Declined(CubeDecline::UnsupportedLayout("output-order"));
    }
    let output_split = spec.axes.batch.len();
    for (axis, expected) in spec.output.dims[..output_split].iter().zip(&spec.axes.batch) {
        let OutputAxis::Batch(axis) = axis else {
            return CubePlanDecision::Declined(CubeDecline::UnsupportedLayout("output-order"));
        };
        if !Arc::ptr_eq(&axis.range, &expected.range) {
            return CubePlanDecision::Declined(CubeDecline::UnexpectedGraph);
        }
    }
    let [OutputAxis::M(m), OutputAxis::N(n)] = &spec.output.dims[output_split..] else {
        return CubePlanDecision::Declined(CubeDecline::UnsupportedLayout("output-order"));
    };
    if !Arc::ptr_eq(&m.range, &spec.axes.m[0].range) || !Arc::ptr_eq(&n.range, &spec.axes.n[0].range) {
        return CubePlanDecision::Declined(CubeDecline::UnexpectedGraph);
    }
    let (Some(m_extent), Some(n_extent)) = (static_extent(&m.end), static_extent(&n.end)) else {
        return CubePlanDecision::Declined(CubeDecline::DynamicDimension);
    };
    let mut k_extent = 1u64;
    for binding in &spec.axes.k {
        let Some(extent) = static_extent(&binding.end) else {
            return CubePlanDecision::Declined(CubeDecline::DynamicDimension);
        };
        let Some(product) = k_extent.checked_mul(extent) else {
            return CubePlanDecision::Declined(CubeDecline::IndexOverflow);
        };
        k_extent = product;
    }
    let mut batch_extents = Vec::with_capacity(spec.axes.batch.len());
    let mut batch_product = 1u32;
    for binding in &spec.axes.batch {
        let Some(extent) = static_extent(&binding.end) else {
            return CubePlanDecision::Declined(CubeDecline::DynamicDimension);
        };
        if extent == 0 {
            return CubePlanDecision::Declined(CubeDecline::EmptyDimension);
        }
        let Ok(extent) = u32::try_from(extent) else {
            return CubePlanDecision::Declined(CubeDecline::IndexOverflow);
        };
        let Some(product) = batch_product.checked_mul(extent) else {
            return CubePlanDecision::Declined(CubeDecline::IndexOverflow);
        };
        batch_product = product;
        batch_extents.push(extent);
    }
    if m_extent == 0 || n_extent == 0 || k_extent == 0 {
        return CubePlanDecision::Declined(CubeDecline::EmptyDimension);
    }
    if [m_extent, n_extent, k_extent].into_iter().any(|extent| extent > i32::MAX as u64) {
        return CubePlanDecision::Declined(CubeDecline::IndexOverflow);
    }
    let Some(shape) = u32_shape(m_extent, n_extent, k_extent) else {
        return CubePlanDecision::Declined(CubeDecline::IndexOverflow);
    };
    let selection_dtypes = CubeDtypes {
        input: spec.product_dtype.clone(),
        accumulator: spec.accumulator_dtype.clone(),
        output: spec.product_dtype.clone(),
    };
    let selected_target = target.clone().with_selected_tile(if target.automatic {
        automatic_tile(shape, &selection_dtypes)
    } else {
        target.tile
    });
    let target = &selected_target;
    if target.validate().is_err() {
        return CubePlanDecision::Declined(CubeDecline::TargetUnsupported);
    }
    if spec.product_dtype == DType::Float32
        && target.tile.k > 8
        && (k_extent == 1
            || n_extent % u64::from(target.tile.n) != 0
            || k_extent % u64::from(target.tile.k) != 0
            || m_extent % u64::from(target.tile.m) == 1)
    {
        return CubePlanDecision::Declined(CubeDecline::Tail);
    }
    let Ok([tiles_per_batch, _]) = output_tiles(shape, target.tile) else {
        return CubePlanDecision::Declined(CubeDecline::TooManyBlocks);
    };
    let Some(blocks) = tiles_per_batch.checked_mul(batch_product).filter(|blocks| *blocks <= MAX_AIC_BLOCKS) else {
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
    if ranges.len() != output_split + 2
        || !ranges[..output_split].iter().zip(&spec.axes.batch).all(|(range, axis)| Arc::ptr_eq(range, &axis.range))
        || !Arc::ptr_eq(&ranges[output_split], &m.range)
        || !Arc::ptr_eq(&ranges[output_split + 1], &n.range)
    {
        return CubePlanDecision::Declined(CubeDecline::UnsupportedLayout("output-end-ranges"));
    }
    let Op::Store(ops::Store { index: output_index, value, gate: None }) = store.op() else {
        return CubePlanDecision::Declined(CubeDecline::NotSingleStoredGemm);
    };
    let stored_value = analysis.candidates.first().map(|candidate| &candidate.root).unwrap_or(&spec.mul);
    let output_dtype = index_of(output_index).map(|index| index.0.dtype());
    let output_conversion = match value.op() {
        Op::Cast(ops::Cast { src, .. }) => {
            Arc::ptr_eq(src, stored_value) && output_dtype.as_ref() == Some(&value.dtype())
        }
        _ => false,
    };
    if !Arc::ptr_eq(value, stored_value) && !output_conversion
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
    let k_ranges = spec.axes.k.iter().map(|binding| binding.range.clone()).collect::<Vec<_>>();
    let batch_ranges = spec.axes.batch.iter().map(|binding| binding.range.clone()).collect::<Vec<_>>();
    let ranges = affine_ranges(&batch_ranges, &m.range, &n.range, &k_ranges);
    let addressing =
        match plan_addressing(spec, &batch_extents, &a_index.1, &b_index.1, &c_index.0, &c_index.1, &ranges) {
            Ok(addressing) => addressing,
            Err(reason) => return CubePlanDecision::Declined(reason),
        };
    let a_buffer = whole_param(&a_index.0, buffer_elements(&addressing, CubeOperand::A), spec.product_dtype.clone());
    let b_buffer = whole_param(&b_index.0, buffer_elements(&addressing, CubeOperand::B), spec.product_dtype.clone());
    let output_dtype = c_index.0.dtype();
    let c_buffer = whole_param(&c_index.0, buffer_elements(&addressing, CubeOperand::C), output_dtype);
    let (a_buffer, b_buffer, c_buffer) = match (a_buffer, b_buffer, c_buffer) {
        (Some(a), Some(b), Some(c)) => (a, b, c),
        _ => return CubePlanDecision::Declined(CubeDecline::UnalignedBaseView),
    };
    let Some(dtypes) =
        CubeDtypes::supported(spec.product_dtype.clone(), spec.accumulator_dtype.clone(), c_buffer.dtype())
    else {
        return CubePlanDecision::Declined(CubeDecline::UnsupportedDtype(c_buffer.dtype()));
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
    let (expected_a, expected_b, expected_c) = expected_addresses(&addressing, k_ranges.len(), k_ranges.is_empty());
    if !affine_matches(&a_index.1, &ranges, expected_a)
        || !affine_matches(&b_index.1, &ranges, expected_b)
        || !affine_matches(&c_index.1, &ranges, expected_c)
    {
        return CubePlanDecision::Declined(CubeDecline::UnsupportedLayout("row-major-affine-address"));
    }
    let bindings = CubeBindings {
        a: spec.operands.a.value.clone(),
        b: spec.operands.b.value.clone(),
        mul: spec.mul.clone(),
        output_index: output_index.clone(),
        batch_ranges: batch_ranges.clone(),
        m_range: m.range.clone(),
        n_range: n.range.clone(),
        k_ranges,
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
    let mut claimed_ranges = batch_ranges.clone();
    claimed_ranges.extend([m.range.clone(), n.range.clone()]);
    let claimed_end = fixpipe.end(claimed_ranges.into());
    let mut claimed_sources = Vec::with_capacity(sources.len());
    let mut replaced = false;
    for source in sources {
        if Arc::ptr_eq(source, end) {
            claimed_sources.push(claimed_end.clone());
            replaced = true;
        } else if batch_ranges.iter().any(|range| Arc::ptr_eq(source, range))
            || Arc::ptr_eq(source, &m.range)
            || Arc::ptr_eq(source, &n.range)
        {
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
    let input_bytes = dtypes.input.bytes();
    let a_bytes = target.tile.m as usize * target.tile.k as usize * input_bytes;
    let b_bytes = target.tile.n as usize * target.tile.k as usize * input_bytes;
    let l0b_bytes = CUBE_BLOCK * target.tile.k as usize * input_bytes;
    let output_bytes = target.tile.m as usize * target.tile.n as usize * dtypes.accumulator.bytes();
    let mut plan = CubePlan {
        target: target.clone(),
        shape,
        addressing,
        tile: target.tile,
        dtypes: dtypes.clone(),
        blocks,
        tail: CubeTailPolicy::ValidMnExtentsZeroL1Padding,
        block_mapping: CubeBlockMapping::BatchThenOutputTileNFastest,
        k_order: CubeKOrder::AscendingFromZero,
        layouts: CubeLayouts {
            gm_a: CubeLayout::RowMajorNd,
            gm_b: CubeLayout::RowMajorNd,
            gm_c: CubeLayout::RowMajorNd,
            l1_a: CubeLayout::Nz { c0: dtypes.c0() },
            l1_b: CubeLayout::Nz { c0: dtypes.c0() },
            l0a: CubeLayout::Zz { c0: dtypes.c0() },
            l0b: CubeLayout::Zn { c0: dtypes.c0() },
            l0c: CubeLayout::Nz { c0: CUBE_BLOCK },
            fixpipe: CubeLayout::Nz2Nd,
        },
        memory: CubeMemory {
            l1_a_offset: 0,
            l1_b_offset: a_bytes,
            l0a_offset: 0,
            l0b_offset: 0,
            l0c_offset: 0,
            l1_a_bytes: a_bytes,
            l1_b_bytes: b_bytes,
            l0a_bytes: a_bytes,
            l0b_bytes: l0b_bytes,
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
        numeric: numeric_policy(&dtypes),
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

fn affine_ranges<'a>(batch: &'a [Arc<UOp>], m: &'a Arc<UOp>, n: &'a Arc<UOp>, k: &'a [Arc<UOp>]) -> Vec<&'a Arc<UOp>> {
    let mut ranges = Vec::with_capacity(batch.len() + k.len().max(1) + 2);
    ranges.extend(batch);
    ranges.push(m);
    ranges.push(n);
    if k.is_empty() {
        ranges.push(m);
    } else {
        ranges.extend(k);
    }
    ranges
}

#[derive(Clone, Copy)]
enum CubeOperand {
    A,
    B,
    C,
}

fn plan_addressing(
    spec: &MatmulSpec,
    batch_extents: &[u32],
    a_index: &Arc<UOp>,
    b_index: &Arc<UOp>,
    c_buffer: &Arc<UOp>,
    c_index: &Arc<UOp>,
    ranges: &[&Arc<UOp>],
) -> std::result::Result<CubeAddressing, CubeDecline> {
    let layout = || CubeDecline::UnsupportedLayout("batched-row-major-affine-address");
    let rank = batch_extents.len();
    let a = affine(a_index, ranges).ok_or_else(layout)?;
    let b = affine(b_index, ranges).ok_or_else(layout)?;
    let c = affine(c_index, ranges).ok_or_else(layout)?;
    let k_count = spec.axes.k.len().max(1);
    let constant = rank + k_count + 2;
    if a.len() != constant + 1 || b.len() != constant + 1 || c.len() != constant + 1 {
        return Err(layout());
    }
    let to_u32 = |value| u32::try_from(value).map_err(|_| CubeDecline::IndexOverflow);
    let to_u64 = |value| u64::try_from(value).map_err(|_| CubeDecline::IndexOverflow);
    let k_extent = spec.axes.k.iter().try_fold(1u32, |product, binding| {
        static_extent(&binding.end)
            .and_then(|extent| u32::try_from(extent).ok())
            .and_then(|extent| product.checked_mul(extent))
            .ok_or(CubeDecline::IndexOverflow)
    })?;
    let output_extent = |range: &Arc<UOp>| match range.op() {
        Op::Range(ops::Range { end, .. }) => static_extent(end).and_then(|extent| u32::try_from(extent).ok()),
        _ => None,
    };
    let m_extent = output_extent(ranges[rank]);
    let n_extent = output_extent(ranges[rank + 1]);
    let (Some(m_extent), Some(n_extent)) = (m_extent, n_extent) else {
        return Err(CubeDecline::DynamicDimension);
    };
    let mut ldc = to_u32(c[rank])?;
    if ldc == 0 && m_extent == 1 && c[constant] == 0 {
        ldc = n_extent;
    }
    let lda = k_extent;
    if ldc == 0 || c[constant] < 0 {
        return Err(layout());
    }
    let m_origin = to_u32(c[constant] / i128::from(ldc))?;
    let n_origin = to_u32(c[constant] % i128::from(ldc))?;
    if n_origin.checked_add(n_extent).is_none_or(|end| end > ldc) {
        return Err(CubeDecline::UnsupportedLayout("output-n-origin"));
    }

    let c_elements =
        c_buffer.buffer_size().and_then(|size| u64::try_from(size).ok()).ok_or(CubeDecline::UnalignedBaseView)?;
    let batch_product = batch_extents
        .iter()
        .try_fold(1u64, |product, extent| product.checked_mul(u64::from(*extent)).ok_or(CubeDecline::IndexOverflow))?;
    let c_rows = batch_product.checked_mul(u64::from(ldc)).ok_or(CubeDecline::IndexOverflow)?;
    if c_elements == 0 || c_elements % c_rows != 0 {
        return Err(CubeDecline::UnalignedBaseView);
    }
    let parent_m = u32::try_from(c_elements / c_rows).map_err(|_| CubeDecline::IndexOverflow)?;
    if parent_m < m_origin.checked_add(m_extent).ok_or(CubeDecline::IndexOverflow)? {
        return Err(CubeDecline::UnsupportedLayout("output-m-origin"));
    }
    let a_batch_strides = a[..rank].iter().map(|stride| to_u64(*stride)).collect::<std::result::Result<Vec<_>, _>>()?;
    let b_batch_strides = b[..rank].iter().map(|stride| to_u64(*stride)).collect::<std::result::Result<Vec<_>, _>>()?;
    for (axis, extent) in batch_extents.iter().enumerate() {
        for (map, strides) in [(&spec.operands.a, &a_batch_strides), (&spec.operands.b, &b_batch_strides)] {
            match (map.dims.get(axis), strides[axis]) {
                (Some(OperandAxis::Broadcast { .. }), 0) => {}
                (Some(OperandAxis::Axis(_)), 0) if *extent == 1 => {}
                (Some(OperandAxis::Axis(_)), _) => {}
                _ => return Err(CubeDecline::UnsupportedLayout("batch-broadcast-stride")),
            }
        }
    }

    let mut c_batch_strides = vec![0; rank];
    let mut stride = u64::from(parent_m).checked_mul(u64::from(ldc)).ok_or(CubeDecline::IndexOverflow)?;
    for axis in (0..rank).rev() {
        c_batch_strides[axis] = stride;
        stride = stride.checked_mul(u64::from(batch_extents[axis])).ok_or(CubeDecline::IndexOverflow)?;
    }
    let addressing = CubeAddressing {
        batch_extents: batch_extents.to_vec(),
        a_batch_strides,
        b_batch_strides,
        c_batch_strides,
        lda,
        ldb: ldc,
        ldc,
        m_origin,
        n_origin,
        parent_m,
        parent_n: ldc,
    };
    validate_addressing(&addressing, CubeShape { m: m_extent, n: n_extent, k: k_extent })
        .map_err(|_| CubeDecline::UnsupportedLayout("batch-or-owned-output-strides"))?;
    let (expected_a, expected_b, expected_c) =
        expected_addresses(&addressing, spec.axes.k.len(), spec.axes.k.is_empty());
    if !affine_matches(a_index, ranges, expected_a) {
        return Err(CubeDecline::UnsupportedLayout("batched-a-affine-address"));
    }
    if !affine_matches(b_index, ranges, expected_b) {
        return Err(CubeDecline::UnsupportedLayout("batched-b-affine-address"));
    }
    if !affine_matches(c_index, ranges, expected_c) {
        return Err(CubeDecline::UnsupportedLayout("batched-c-affine-address"));
    }
    Ok(addressing)
}

fn validate_addressing(addressing: &CubeAddressing, shape: CubeShape) -> Result<()> {
    let rank = addressing.batch_extents.len();
    if addressing.a_batch_strides.len() != rank
        || addressing.b_batch_strides.len() != rank
        || addressing.c_batch_strides.len() != rank
        || addressing.lda != shape.k
        || addressing.ldb != addressing.parent_n
        || addressing.ldc != addressing.parent_n
        || addressing.m_origin.checked_add(shape.m).is_none_or(|end| end > addressing.parent_m)
        || addressing.n_origin.checked_add(shape.n).is_none_or(|end| end > addressing.parent_n)
        || addressing.parent_m > i32::MAX as u32
        || addressing.parent_n > i32::MAX as u32
        || addressing.lda > u16::MAX as u32
        || addressing.ldb > u16::MAX as u32
        || addressing.ldc > u16::MAX as u32
    {
        return Err(Error::AscendPlan { reason: "Cube affine strides, origins, or parent extents changed".into() });
    }
    let mut c_stride = u64::from(addressing.parent_m)
        .checked_mul(u64::from(addressing.ldc))
        .ok_or_else(|| Error::AscendPlan { reason: "Cube C batch stride overflow".into() })?;
    let mut a_stride = u64::from(addressing.parent_m)
        .checked_mul(u64::from(shape.k))
        .ok_or_else(|| Error::AscendPlan { reason: "Cube A batch stride overflow".into() })?;
    let mut b_stride = u64::from(shape.k)
        .checked_mul(u64::from(addressing.parent_n))
        .ok_or_else(|| Error::AscendPlan { reason: "Cube B batch stride overflow".into() })?;
    for axis in (0..rank).rev() {
        if addressing.batch_extents[axis] == 0 || addressing.c_batch_strides[axis] != c_stride {
            return Err(Error::AscendPlan { reason: "Cube C batch flattening order changed".into() });
        }
        for (actual, canonical) in
            [(addressing.a_batch_strides[axis], a_stride), (addressing.b_batch_strides[axis], b_stride)]
        {
            if actual != 0 && actual != canonical {
                return Err(Error::AscendPlan {
                    reason: "Cube operand batch stride is not canonical or broadcast".into(),
                });
            }
        }
        if addressing.a_batch_strides[axis] != 0 {
            a_stride = a_stride
                .checked_mul(u64::from(addressing.batch_extents[axis]))
                .ok_or_else(|| Error::AscendPlan { reason: "Cube A batch size overflow".into() })?;
        }
        if addressing.b_batch_strides[axis] != 0 {
            b_stride = b_stride
                .checked_mul(u64::from(addressing.batch_extents[axis]))
                .ok_or_else(|| Error::AscendPlan { reason: "Cube B batch size overflow".into() })?;
        }
        c_stride = c_stride
            .checked_mul(u64::from(addressing.batch_extents[axis]))
            .ok_or_else(|| Error::AscendPlan { reason: "Cube C batch size overflow".into() })?;
    }
    buffer_elements(addressing, CubeOperand::A)
        .and_then(|_| buffer_elements(addressing, CubeOperand::B))
        .and_then(|_| buffer_elements(addressing, CubeOperand::C))
        .ok_or_else(|| Error::AscendPlan { reason: "Cube logical buffer extent overflow".into() })?;
    Ok(())
}

fn buffer_elements(addressing: &CubeAddressing, operand: CubeOperand) -> Option<u64> {
    let (strides, matrix) = match operand {
        CubeOperand::A => {
            (&addressing.a_batch_strides, u64::from(addressing.parent_m).checked_mul(u64::from(addressing.lda))?)
        }
        CubeOperand::B => {
            (&addressing.b_batch_strides, u64::from(addressing.lda).checked_mul(u64::from(addressing.ldb))?)
        }
        CubeOperand::C => {
            (&addressing.c_batch_strides, u64::from(addressing.parent_m).checked_mul(u64::from(addressing.ldc))?)
        }
    };
    addressing
        .batch_extents
        .iter()
        .zip(strides)
        .filter(|(_, stride)| **stride != 0)
        .try_fold(matrix, |elements, (extent, _)| elements.checked_mul(u64::from(*extent)))
}

fn expected_addresses(addressing: &CubeAddressing, k_count: usize, direct: bool) -> (Vec<i128>, Vec<i128>, Vec<i128>) {
    let rank = addressing.batch_extents.len();
    let len = rank + k_count.max(1) + 3;
    let k_index = i128::from(!direct);
    let mut a = vec![0; len];
    for (axis, stride) in addressing.a_batch_strides.iter().enumerate() {
        a[axis] = i128::from(*stride);
    }
    a[rank] = i128::from(addressing.lda);
    a[rank + 2..len - 1].fill(k_index);
    a[len - 1] = i128::from(addressing.m_origin) * i128::from(addressing.lda);
    let mut b = vec![0; len];
    for (axis, stride) in addressing.b_batch_strides.iter().enumerate() {
        b[axis] = i128::from(*stride);
    }
    b[rank + 1] = 1;
    b[rank + 2..len - 1].fill(i128::from(addressing.ldb) * k_index);
    b[len - 1] = i128::from(addressing.n_origin);
    let mut c = vec![0; len];
    for (axis, stride) in addressing.c_batch_strides.iter().enumerate() {
        c[axis] = i128::from(*stride);
    }
    c[rank] = i128::from(addressing.ldc);
    c[rank + 1] = 1;
    c[len - 1] = i128::from(addressing.m_origin) * i128::from(addressing.ldc) + i128::from(addressing.n_origin);
    (a, b, c)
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

fn operand_root(value: &Arc<UOp>) -> Option<Arc<UOp>> {
    match value.op() {
        Op::Index(..) => Some(value.clone()),
        Op::Load(ops::Load { index, alt: None, gate: None }) => Some(index.clone()),
        _ => None,
    }
}

fn operand_index(value: &Arc<UOp>) -> Option<(Arc<UOp>, Arc<UOp>)> {
    match value.op() {
        Op::Index(..) => return index_of(value),
        Op::Load(ops::Load { index, alt: None, gate: None }) => return index_of(index),
        _ => {}
    }
    let mut indices = value.toposort().into_iter().filter_map(|node| index_of(&node));
    let first = indices.next()?;
    indices
        .all(|index| index.0.content_hash == first.0.content_hash && index.1.content_hash == first.1.content_hash)
        .then_some(first)
}

fn whole_param(buffer: &Arc<UOp>, elements: Option<u64>, dtype: DType) -> Option<Arc<UOp>> {
    let Op::Param(ops::Param { arg, .. }) = buffer.op() else { return None };
    let device_supported = arg.device.as_ref().is_none_or(|device| matches!(device, DeviceSpec::Ascend { .. }));
    let size = buffer.buffer_size().and_then(|size| u64::try_from(size).ok());
    let storage_matches = |actual: DType| {
        actual == dtype || (dtype == DType::Float16 || dtype == DType::BFloat16) && actual == DType::UInt16
    };
    (arg.addrspace == Some(svod_dtype::AddrSpace::Global)
        && device_supported
        && storage_matches(arg.dtype.clone())
        && storage_matches(buffer.dtype())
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

fn range_axis(node: &Arc<UOp>) -> Option<AxisId> {
    match node.op() {
        Op::Range(ops::Range { axis_id, .. }) => Some(axis_id.clone()),
        _ => None,
    }
}

fn same_range(actual: &Arc<UOp>, expected: &Arc<UOp>) -> bool {
    match (actual.op(), expected.op()) {
        (
            Op::Range(ops::Range { axis_id, axis_type, end, .. }),
            Op::Range(ops::Range { axis_id: expected_id, axis_type: expected_type, end: expected_end, .. }),
        ) => axis_id == expected_id && axis_type == expected_type && constant_int(end) == constant_int(expected_end),
        _ => false,
    }
}

fn affine_matches(node: &Arc<UOp>, ranges: &[&Arc<UOp>], mut expected: Vec<i128>) -> bool {
    let Some(actual) = affine(node, ranges) else { return false };
    for (axis, range) in ranges.iter().enumerate() {
        let Op::Range(ops::Range { end, .. }) = range.op() else { return false };
        if static_extent(end) == Some(1) && actual[axis] == 0 {
            expected[axis] = 0;
        }
    }
    actual == expected
}

fn affine(node: &Arc<UOp>, ranges: &[&Arc<UOp>]) -> Option<Vec<i128>> {
    let constant = ranges.len();
    for (axis, range) in ranges.iter().enumerate() {
        if same_range(node, range) {
            let mut value = vec![0; constant + 1];
            value[axis] = 1;
            return Some(value);
        }
    }
    let value = match node.op() {
        Op::Const(value) => match value.0 {
            ConstValue::Int(value) => {
                let mut result = vec![0; constant + 1];
                result[constant] = i128::from(value);
                result
            }
            ConstValue::UInt(value) => {
                let mut result = vec![0; constant + 1];
                result[constant] = i128::from(value);
                result
            }
            _ => return None,
        },
        Op::Cast(ops::Cast { src, .. }) => affine(src, ranges)?,
        Op::Detach(ops::Detach { src }) => affine(src, ranges)?,
        Op::Noop => vec![0; constant + 1],
        Op::Binary(BinaryOp::Add, lhs, rhs) => add(affine(lhs, ranges)?, affine(rhs, ranges)?)?,
        Op::Binary(BinaryOp::Sub, lhs, rhs) => add(affine(lhs, ranges)?, negate(affine(rhs, ranges)?)?)?,
        Op::Binary(BinaryOp::Mul, lhs, rhs) => {
            let a = affine(lhs, ranges)?;
            let b = affine(rhs, ranges)?;
            if a[..constant] == vec![0; constant] {
                scale(b, a[constant])?
            } else if b[..constant] == vec![0; constant] {
                scale(a, b[constant])?
            } else {
                return None;
            }
        }
        Op::Binary(BinaryOp::Shl, lhs, rhs) => {
            let shift = affine(rhs, ranges)?;
            if shift[..constant] != vec![0; constant] || !(0..=63).contains(&shift[constant]) {
                return None;
            }
            scale(affine(lhs, ranges)?, 1i128 << shift[constant])?
        }
        Op::Ternary(TernaryOp::MulAcc, lhs, rhs, acc) => {
            let a = affine(lhs, ranges)?;
            let b = affine(rhs, ranges)?;
            let product = if a[..constant] == vec![0; constant] {
                scale(b, a[constant])?
            } else if b[..constant] == vec![0; constant] {
                scale(a, b[constant])?
            } else {
                return None;
            };
            add(product, affine(acc, ranges)?)?
        }
        _ => return None,
    };
    Some(value)
}

fn add(mut lhs: Vec<i128>, rhs: Vec<i128>) -> Option<Vec<i128>> {
    if lhs.len() != rhs.len() {
        return None;
    }
    for (lhs, rhs) in lhs.iter_mut().zip(rhs) {
        *lhs = lhs.checked_add(rhs)?;
    }
    Some(lhs)
}

fn negate(mut value: Vec<i128>) -> Option<Vec<i128>> {
    let constant = value.len() - 1;
    for component in &mut value[..constant] {
        *component = component.checked_neg()?;
    }
    value[constant] = value[constant].checked_neg()?;
    Some(value)
}

fn scale(mut value: Vec<i128>, factor: i128) -> Option<Vec<i128>> {
    for component in &mut value {
        *component = component.checked_mul(factor)?;
    }
    Some(value)
}
