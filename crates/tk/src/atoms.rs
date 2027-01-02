//! Hardware instructions as atoms that carry their own layouts. A kernel never
//! names one; the lowering picks atoms from the [`Target`] and the inference
//! propagates their layouts to the values around them.

use svod_device::cpu_profile::{CpuArchKind, CpuMatrixIsa, CpuNodeProfile};
use svod_dtype::{AmdArch, CudaArch, DType, GpuArch, MetalFamily, ScalarDType};
use svod_ir::{AxisId, RendererDevice, WmmaMetadata, WmmaUpcastAxes};
use svod_schedule::optimizer::{Renderer, TensorCore};

use crate::ir::Orient;
use crate::layout::{self as frag, Layout};
use crate::layouts::{Issue, WarpGrid};

/// Factual, OS-probed capabilities of a single CPU NUMA node (`CPU:k`), copied
/// from [`CpuNodeProfile`] so [`TargetArch`] stays compact and `Copy`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct CpuTargetInfo {
    pub numa_node: u32,
    pub arch: CpuArchKind,
    /// Native SIMD vector width in bytes (e.g. 16, 32, 64).
    pub simd_bytes: u16,
    /// Architectural SIMD vector register count (e.g. 16, 32).
    pub simd_regs: u16,
    pub l1d_bytes: u32,
    pub l2_bytes: u32,
    pub l2_shared_by: u16,
    pub l3_bytes: u32,
    pub p_cores: u16,
    pub clusters: u16,
    pub matrix_concurrency: usize,
    pub native_f16: bool,
    pub native_bf16: bool,
    pub dotprod_i8: bool,
    pub i8mm: bool,
    pub matrix: CpuMatrixIsa,
}

impl CpuTargetInfo {
    /// Extract factual capability descriptors from a probed [`CpuNodeProfile`].
    pub fn from_profile(profile: &CpuNodeProfile) -> Self {
        Self {
            numa_node: profile.numa_node,
            arch: profile.isa.arch,
            simd_bytes: profile.isa.simd_bytes.clamp(4, u16::MAX as usize) as u16,
            simd_regs: profile.isa.simd_regs.clamp(4, u16::MAX as usize) as u16,
            l1d_bytes: profile.l1d_bytes.min(u32::MAX as usize) as u32,
            l2_bytes: profile.l2_bytes.min(u32::MAX as usize) as u32,
            l2_shared_by: profile.l2_shared_by.min(u16::MAX as usize) as u16,
            l3_bytes: profile.l3_bytes.min(u32::MAX as usize) as u32,
            p_cores: profile.p_cores.len().clamp(1, u16::MAX as usize) as u16,
            clusters: profile.clusters.len().clamp(1, u16::MAX as usize) as u16,
            matrix_concurrency: profile.matrix_concurrency().max(1),
            native_f16: profile.isa.native_f16,
            native_bf16: profile.isa.native_bf16,
            dotprod_i8: profile.isa.dotprod_i8,
            i8mm: profile.isa.i8mm,
            matrix: profile.isa.matrix,
        }
    }

    /// Effective concurrency for matrix-tile kernels (`>= 1`).
    pub fn matrix_concurrency(&self) -> usize {
        self.matrix_concurrency.max(1)
    }

    /// Power-of-two f32 lanes fitting in one native SIMD vector register.
    pub const fn vec_lanes(self) -> u32 {
        let raw = (self.simd_bytes as u32) / 4;
        if raw == 0 { 1 } else { 1u32 << raw.ilog2() }
    }

    /// Whether this node has a 2D hardware matrix coprocessor / tile unit.
    pub const fn has_matrix(self) -> bool {
        !matches!(self.matrix, CpuMatrixIsa::None)
    }

    /// Whether this node's matrix unit supports 8-bit integer contractions.
    pub const fn has_i8_matrix(self) -> bool {
        matches!(
            self.matrix,
            CpuMatrixIsa::ArmSme { i8i32: true, .. }
                | CpuMatrixIsa::AppleAmx { .. }
                | CpuMatrixIsa::IntelAmx { int8: true, .. }
        )
    }

    /// Whether this node's matrix unit executes in streaming vector mode
    /// (ARM SME `pstate.sm`), where regular SIMD ops contend on the shared
    /// streaming vector unit. Apple AMX and Intel AMX do not use streaming mode.
    pub const fn uses_streaming_vec(self) -> bool {
        matches!(self.matrix, CpuMatrixIsa::ArmSme { .. })
    }
}

/// Architecture identity of a [`Target`]: either a GPU architecture or a
/// per-node CPU target whose capabilities were probed from the host OS.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TargetArch {
    Gpu(GpuArch),
    Cpu(CpuTargetInfo),
}

impl From<GpuArch> for TargetArch {
    fn from(arch: GpuArch) -> Self {
        Self::Gpu(arch)
    }
}

impl TargetArch {
    /// Stable human- and cache-key-friendly identifier for this target.
    pub fn target_name(self) -> String {
        match self {
            Self::Gpu(g) => g.target_name(),
            Self::Cpu(c) => {
                format!("cpu-{}-n{}-v{}x{}", c.arch.as_str(), c.numa_node, c.simd_bytes * 8, c.simd_regs)
            }
        }
    }

    pub const fn as_gpu(self) -> Option<GpuArch> {
        match self {
            Self::Gpu(g) => Some(g),
            Self::Cpu(_) => None,
        }
    }

    pub const fn as_cpu(self) -> Option<CpuTargetInfo> {
        match self {
            Self::Cpu(c) => Some(c),
            Self::Gpu(_) => None,
        }
    }

    pub const fn is_cpu(self) -> bool {
        matches!(self, Self::Cpu(_))
    }
}

/// How the lowering emits one [`MmaAtom`] contraction step.
#[derive(Clone, Debug, PartialEq)]
pub enum AtomEmit {
    /// GPU warp-level `Op::Wmma` carrying its renderer metadata.
    Wmma(Box<WmmaMetadata>),
    /// Portable CPU SIMD outer-product contraction using `vec_lanes`-wide f32
    /// Svod vector UOps (`UOp::try_mulacc`).
    CpuSimd { vec_lanes: u32 },
    /// ARM Scalable Matrix Extension (`fmopa` / `bfmopa`) over `svl_bytes`-wide
    /// ZA tiles (e.g. four `16×16` f32 tiles at SVL = 64 B).
    CpuArmSme { sme2: bool, svl_bytes: u32 },
    /// Apple Silicon legacy AMX coprocessor (M1–M3, `AMX_SET`..`fma`..`AMX_CLR`).
    CpuAppleAmx { version: u8 },
    /// Intel AMX (`tdpbf16ps` / `tdpfp16ps` / `tdpbssd` via `x86_amx` tile intrinsics).
    CpuIntelAmx,
}

impl AtomEmit {
    /// Whether this CPU hardware matrix atom consumes operands directly from
    /// L1d (`Place::Smem`) rather than materializing them into `Place::Reg`.
    pub const fn reads_smem(&self) -> bool {
        matches!(self, Self::CpuArmSme { .. } | Self::CpuAppleAmx { .. } | Self::CpuIntelAmx)
    }

    /// Whether this atom executes in streaming vector mode (ARM SME `pstate.sm`),
    /// sharing streaming vector throughput across cores in a cluster.
    pub const fn uses_streaming_vec(&self) -> bool {
        matches!(self, Self::CpuArmSme { .. })
    }

    /// Streaming vector width in bytes when this atom runs in streaming vector
    /// mode (`None` for non-streaming atoms).
    pub const fn streaming_vec_bytes(&self) -> Option<u32> {
        match *self {
            Self::CpuArmSme { svl_bytes, .. } => Some(svl_bytes),
            _ => None,
        }
    }

    /// Preferred contiguous memory access width in bytes for this CPU matrix
    /// atom (`None` to fall back to the node's native SIMD width).
    pub const fn access_bytes(&self) -> Option<u32> {
        match *self {
            Self::CpuArmSme { svl_bytes, .. } => Some(if svl_bytes < 16 {
                16
            } else if svl_bytes > 64 {
                64
            } else {
                svl_bytes
            }),
            Self::CpuAppleAmx { .. } | Self::CpuIntelAmx => Some(64),
            _ => None,
        }
    }

    /// Pre-packed panel contraction strategy preferred by this atom for dense
    /// matrix multiplications of input `dtype_in`, if any.
    pub const fn panel_pack(&self, dtype_in: ScalarDType) -> Option<PanelPackKind> {
        match *self {
            Self::CpuArmSme { svl_bytes, .. } => {
                let k_step = (4 / dtype_in.bytes()) as u32;
                Some(PanelPackKind::Outer { tile: svl_bytes / 4, row_bytes: svl_bytes, k_step })
            }
            Self::CpuAppleAmx { .. } => Some(PanelPackKind::Outer { tile: 16, row_bytes: 64, k_step: 1 }),
            Self::CpuSimd { vec_lanes } if vec_lanes >= 4 => Some(PanelPackKind::Vnni { vec_lanes }),
            _ => None,
        }
    }
}

/// Pre-packed tile-panel layout strategy for dense linear contractions,
/// parameterized strictly by panel geometry rather than vendor ISA.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PanelPackKind {
    /// Symmetric transposed `[K / k_step, panel, k_step]` panels with
    /// `row_bytes`-wide hardware tile chunks for outer-product matrix engines
    /// (ARM SME/SME2, Apple AMX, IBM Power MMA, RISC-V AME).
    Outer { tile: u32, row_bytes: u32, k_step: u32 },
    /// Asymmetric BLIS/VNNI panel layout for portable CPU SIMD and row-major ×
    /// VNNI matrix units (Intel AMX):
    /// - `A_pack`: `[M.div_ceil(bm), bm, K]` row-major contiguous panels (padded rows zeroed)
    /// - `B_pack`: `[halves * N.div_ceil(bn), K / k_step, bn, k_step]` linear VNNI/SIMD panels
    Vnni { vec_lanes: u32 },
}

/// Which matrix instruction a config's products issue on.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Core {
    /// The warp-level atom ([`MmaAtom`]): operands in registers.
    #[default]
    Warp,
    /// The wider, shallower warp-level atom ([`Target::wide_mma`]): the same
    /// products in half the instructions, each reading more registers.
    Wide,
    /// The warpgroup atom ([`GroupMmaAtom`]): a grid's rows are warpgroups
    /// of four warps, and shared operands are read through descriptors.
    Group,
}

/// One matrix-core instruction: `C[m, n] += A[m, k] · B[k, n]`, with the
/// register/lane layout of every operand over one wave.
#[derive(Clone, Debug, PartialEq)]
pub struct MmaAtom {
    pub m: u32,
    pub n: u32,
    pub k: u32,
    /// `Row = m, Col = k` over `(Reg, Lane)`.
    pub a: Layout,
    /// `Row = k, Col = n`.
    pub b: Layout,
    /// `Row = m, Col = n`.
    pub c: Layout,
    pub dtype_in: ScalarDType,
    pub dtype_out: ScalarDType,
    pub emit: AtomEmit,
}

impl MmaAtom {
    /// The GPU `WmmaMetadata`, when this atom lowers through `Op::Wmma`.
    pub fn wmma_meta(&self) -> Option<&WmmaMetadata> {
        match &self.emit {
            AtomEmit::Wmma(meta) => Some(meta),
            AtomEmit::CpuSimd { .. }
            | AtomEmit::CpuArmSme { .. }
            | AtomEmit::CpuAppleAmx { .. }
            | AtomEmit::CpuIntelAmx => None,
        }
    }

    /// Whether this atom reads its operands directly from `Place::Smem` (CPU
    /// 2D matrix units: ARM SME, Apple AMX, Intel AMX).
    pub const fn reads_smem(&self) -> bool {
        self.emit.reads_smem()
    }

    /// Whether this atom can directly consume pre-packed `Place::Global { packed: true, .. }`
    /// panel operands for a contraction of `c_shape` over reduction depth `k`
    /// without materializing them into `Place::Smem` or `Place::Reg`.
    pub fn reads_packed_global(
        &self,
        grid: WarpGrid,
        c_shape: crate::ir::Shape,
        k: usize,
        a_t: bool,
        b_t: bool,
    ) -> bool {
        if a_t || !b_t || grid.count() != 1 {
            return false;
        }
        match self.emit {
            AtomEmit::CpuArmSme { svl_bytes, .. } => {
                let tile = (svl_bytes / 4) as usize;
                let k_per_step = 4 / self.dtype_in.bytes();
                if tile == 0 || self.m as usize != tile || self.n as usize != tile {
                    return false;
                }
                if !c_shape.rows.is_multiple_of(tile)
                    || !c_shape.cols.is_multiple_of(tile)
                    || !k.is_multiple_of(tile * k_per_step)
                {
                    return false;
                }
                let rm = c_shape.rows / tile;
                let rn = c_shape.cols / tile;
                rm * rn <= 4
            }
            AtomEmit::CpuAppleAmx { .. } => {
                let tile = 16usize;
                let col_chunk = 64 / self.dtype_in.bytes();
                if self.m as usize != tile || self.n as usize != tile {
                    return false;
                }
                if !c_shape.rows.is_multiple_of(tile)
                    || !c_shape.cols.is_multiple_of(tile)
                    || !k.is_multiple_of(col_chunk)
                {
                    return false;
                }
                let (rm, rn) = (c_shape.rows / tile, c_shape.cols / tile);
                match self.dtype_in {
                    ScalarDType::Float32 => rm * rn <= 4,
                    ScalarDType::Float16 | ScalarDType::BFloat16 => rm <= 2 && rn <= 2,
                    ScalarDType::Int8 => rm <= 2 && rn <= 4,
                    _ => false,
                }
            }
            AtomEmit::CpuSimd { vec_lanes } if vec_lanes >= 4 => {
                let (am, an, ak) = (self.m as usize, self.n as usize, self.k as usize);
                am > 0
                    && an > 0
                    && ak > 0
                    && c_shape.rows.is_multiple_of(am)
                    && c_shape.cols.is_multiple_of(an)
                    && k.is_multiple_of(ak)
            }
            _ => false,
        }
    }

    /// Whether the atom can issue [`crate::ir::Orient::Swapped`]: a square
    /// GPU warp atom, whose `m` and `n` extents are interchangeable.
    pub fn swappable(&self) -> bool {
        self.m == self.n && matches!(self.emit, AtomEmit::Wmma(_))
    }

    /// The `[m, n]` product over `grid` ([`Self::issue`]) issued the way
    /// round that spreads a row of its result over the fewest lanes (its
    /// rows fold across the fewest masks,
    /// [`crate::layouts::TileLayout::row_fold_masks`]): where a row
    /// reduction folds cheapest, and where a deal of its rows
    /// ([`crate::ir::TileOp::Deal`]) into as many columns a lane renames
    /// registers ([`crate::layouts::TileLayout::dealt`]). Direct unless
    /// swapped spreads narrower: RDNA and CDNA hold a row in a lane
    /// swapped and over 16 lanes direct; CUDA's `m16n8k16` cannot swap.
    pub fn narrow(&self, grid: WarpGrid, m: usize, n: usize, k: usize) -> crate::layouts::Result<(Orient, Issue)> {
        let direct = self.issue(Orient::Direct, grid, m, n, k)?;
        if !self.swappable() {
            return Ok((Orient::Direct, direct));
        }
        let swapped = self.issue(Orient::Swapped, grid, m, n, k)?;
        let sharing = |issue: &Issue| issue.c.row_fold_masks().len();
        Ok(if sharing(&swapped) < sharing(&direct) { (Orient::Swapped, swapped) } else { (Orient::Direct, direct) })
    }
}

/// A warpgroup matrix instruction: four consecutive warps issue
/// `C[64, n] += A[64, 16] · B[16, n]` together (Hopper's `wgmma.mma_async`),
/// `n` a power of two up to `n_max`. `B` is read from shared memory through
/// a descriptor over the rows a fill leaves, K-major or MN-major (the
/// instruction transposing them), XOR-swizzled as the lowering swizzles them; `A` likewise, or from registers when it is a
/// register tile. The accumulator is spread over the warpgroup, each warp
/// holding its 16 rows in [`frag::wgmma_c`], so it feeds the next product's
/// register `A` ([`frag::wgmma_a`]) as it stands.
#[derive(Clone, Debug, PartialEq)]
pub struct GroupMmaAtom {
    pub n_max: u32,
    pub dtype_in: ScalarDType,
    pub dtype_out: ScalarDType,
    pub residence: AccResidence,
    pub scope: IssueScope,
    pub device: RendererDevice,
}

/// Where a warpgroup product's accumulator lives; only `Registers` is lowered.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AccResidence {
    /// Spread over the warpgroup's registers (Hopper).
    Registers,
    /// Tensor memory, read into registers on request (Blackwell).
    TensorMemory,
}

/// Which threads issue a warpgroup product; only `Warpgroup` is lowered.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IssueScope {
    /// Every thread of the warpgroup, aligned (Hopper).
    Warpgroup,
    /// One elected thread (Blackwell).
    Thread,
}

impl GroupMmaAtom {
    /// The rows of one instruction's product.
    pub const M: u32 = 64;
    /// The depth of one instruction over 16-bit inputs.
    pub const K: u32 = 16;
    /// The warps of a warpgroup.
    pub const WARPS: u32 = 4;

    /// The widest instruction `n` that tiles `cols`: the largest power of
    /// two up to `n_max` dividing it (a 96-wide tile issues three `n32`).
    pub fn n_for(&self, cols: u32) -> Option<u32> {
        (3..=self.n_max.trailing_zeros()).rev().map(|b| 1 << b).find(|n| cols.is_multiple_of(*n))
    }

    pub fn c(&self, n: u32) -> Layout {
        frag::wgmma_c(n)
    }

    pub fn a(&self) -> Layout {
        frag::wgmma_a()
    }
}

/// What an SM (compute unit) runs at once, per lane: its SIMDs, the
/// register file each gives its waves, and how many waves each schedules.
/// [`Target::for_arch`] fills in the architecture's facts; [`Target::for_device`]
/// replaces what the device reports (SIMDs and waves on AMD, the register
/// file and waves on CUDA).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Occupancy {
    pub simds: u32,
    /// 32-bit registers per lane in a SIMD's file, shared by its waves.
    pub file: u32,
    /// Waves a SIMD schedules at most.
    pub waves: u32,
    /// Registers one lane may hold; past it a kernel spills.
    pub registers: u32,
    /// Accumulator registers a lane holds beside `registers` where the
    /// matrix core has a file of its own (CDNA's AGPRs); 0 where accumulators
    /// take vector registers.
    pub acc_file: u32,
    /// Blocks an SM holds at once whatever their resources: CUDA's limit;
    /// on AMD a CU's barriers, which a block of one wave does not take
    /// ([`Target::blocks_per_sm`]).
    pub blocks: u32,
}

impl Occupancy {
    /// Whether a lane holds `acc` accumulators and `rest` other registers at once.
    pub fn holds(&self, acc: u32, rest: u32) -> bool {
        if self.acc_file > 0 { acc <= self.acc_file && rest <= self.registers } else { acc + rest <= self.registers }
    }
}

/// Shared memory as `count` banks of `bytes` each, selected by the low address
/// bits. A read keeps full bandwidth only while each `count` consecutive lanes
/// reach `count` banks, half of it when they reach half of them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SharedBanks {
    pub count: u32,
    pub bytes: u32,
}

/// Global memory through buffer descriptors with the cache-swizzle bit, which
/// spreads rows a stride would pile into one L1 set. The bit changes how L1 lays out a line's
/// 32-byte sectors: within one dispatch, a line read or stored under two
/// mappings (flat and swizzled, or two strides) reads the wrong sector, so a
/// kernel takes one mapping for all of them, whichever of its operands alias.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CacheSwizzle {
    /// Bytes of the narrowest row that gains: narrower ones already spread.
    pub min_row: usize,
    /// Bytes of the widest row that gains: wider ones stay piled up.
    pub max_row: usize,
    /// The widest stride, in bytes, that spreads rows.
    pub max_stride: usize,
}

/// What a target offers the lowering.
#[derive(Clone, Debug, PartialEq)]
pub struct Target {
    pub arch: TargetArch,
    pub wave: u32,
    pub mma: Vec<MmaAtom>,
    /// A warp-level core wider and shallower than [`Self::mma`]'s, over the
    /// same 16-bit inputs, where the target has one.
    pub wide_mma: Vec<MmaAtom>,
    /// Warpgroup matrix instructions over shared descriptors, where the
    /// target has them (Hopper).
    pub group_mma: Vec<GroupMmaAtom>,
    /// How global memory reaches a shared ring.
    pub fill: Fill,
    /// Warp-collective 8×8 b16 fragment loads from shared memory.
    pub ldmatrix: bool,
    /// Transposing 16-byte loads of 16×16 b16 blocks from global memory, a
    /// column run per lane (`global_load_tr_b128`): RDNA4.
    pub tr_load: bool,
    /// A bf16 pair's dot product accumulated in f32 (`v_dot2_f32_bf16`):
    /// RDNA3 on, and gfx950.
    pub dot2_bf16: bool,
    /// An `i32` and an `f32` add to global memory, each one instruction with
    /// no compare-and-swap loop.
    pub atomic_add: bool,
    /// Shared memory a block may use without special launch attributes.
    pub smem_bytes: usize,
    /// Streaming multiprocessors (compute units), when the device reports them.
    pub sms: Option<u32>,
    /// Bytes of device memory, when the device reports them: the share a
    /// planner's scratch may take scales with it.
    pub memory_bytes: Option<u64>,
    /// The driver's name for the card as the tune store spells it
    /// ([`model_of`]), where a driver names it: cards of one architecture and
    /// SM count (an H100 SXM and an H200) differ in what their probes measure
    /// and their tuner picks. CUDA's driver names its cards; AMD's KFD
    /// topology reports a PCI id and a family alone, so an AMD card is keyed
    /// by architecture and CU count (an MI300X and an MI325X share a file).
    pub model: Option<String>,
    /// Crews a block's warps may split into, one stream of clusters offset by
    /// a cluster so one crew's products overlap the other's loads: two where
    /// the matrix core runs beside the vector units and a lane's file holds
    /// two crews' accumulators (CDNA), one elsewhere
    /// ([`crate::ir::Schedule::PingPong`]).
    pub crews: u32,
    /// Dies a dispatch deals its blocks to round-robin, each with its own L2
    /// (CDNA3's XCDs): the lowering renumbers blocks so consecutive ones share
    /// a die, each die's share of a dispatch laid end to end. 1 where a device
    /// is one die.
    pub xcds: u32,
    /// How shared memory serves a wave, where its reads depend on the address
    /// ([`SharedBanks`]).
    pub shared_banks: Option<SharedBanks>,
    /// How global memory's rows spread over the L1 sets, where a descriptor
    /// can steer them ([`CacheSwizzle`]).
    pub cache_swizzle: Option<CacheSwizzle>,
    pub occupancy: Occupancy,
    /// What the semantic syncs a template places become.
    pub sync: SyncCaps,
    /// How a lane reads the register of lane `lane ^ mask`.
    pub lane_move: LaneMove,
    /// An f32 `exp2` is the hardware instruction alone, without the range
    /// reduction that keeps results below 2^-126 denormal (they flush to
    /// zero, which no kernel tells apart): AMD's `v_exp_f32`, NVIDIA's
    /// `ex2.approx.ftz.f32`.
    pub hardware_exp2: bool,
    /// The target's policy for every f32 quotient a kernel writes — not a
    /// site's choice: NVIDIA's `div.approx.f32`, a reciprocal and a product
    /// within 2 ulp, in place of the IEEE division's dozen instructions; AMD's
    /// IEEE division. A quotient that must round right is not written as `/`
    /// on a target with this.
    pub approx_div: bool,
}

/// How global memory reaches a shared ring.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Fill {
    /// Asynchronous 16-byte copies (`cp.async.cg`, sm_80+), landed by
    /// commit and wait groups, `stages - 1` steps ahead.
    CpAsync,
    /// Global → registers before a step's compute and registers → shared
    /// after it, one step ahead (RDNA and CDNA have no global → LDS copy):
    /// the chunks take registers, and a rolled ring recomputes its slot
    /// offsets every trip.
    Staged,
    /// Synchronous direct global → local copy into L1d (CPU targets): single
    /// stage, no register double-buffering and no GPU async copy queue.
    Direct,
}

impl Fill {
    /// The ring depth this fill runs for `stages` asked: any, one or two
    /// slots through registers, or one direct local slot on CPU.
    pub fn stages(self, stages: usize) -> usize {
        match self {
            Fill::CpAsync => stages,
            Fill::Staged => stages.clamp(1, 2),
            Fill::Direct => 1,
        }
    }

    /// The ring this fill runs `stages` deep, unrolled or not: any depth
    /// through `cp.async`, one or two slots through registers; `None` where
    /// it runs none, so a config holds only rings its template builds.
    pub fn ring(self, stages: usize, unroll: bool) -> Option<crate::ir::Schedule> {
        (stages >= 1 && self.stages(stages) == stages).then(|| crate::ir::Schedule::ring(stages, unroll))
    }

    /// Whether this fill runs `schedule`: a ring it builds ([`Self::ring`])
    /// that is never [`crate::ir::Schedule::Bulk`] unless `CpAsync`, or two
    /// crews, whose one slot any fill stages.
    pub fn runs(self, schedule: crate::ir::Schedule) -> bool {
        schedule
            .as_ring()
            .is_none_or(|(depth, _, bulk)| self.stages(depth) == depth && !(bulk && self != Fill::CpAsync))
    }
}

/// The semantic syncs ([`crate::ir::Sync`]) that are an instruction on a
/// target; each is nothing elsewhere.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SyncCaps {
    /// A warp's own barrier is `bar.warp.sync`: CUDA's lanes schedule
    /// independently, where an AMD wave issues its LDS accesses in order and
    /// waits on their counters.
    pub warp_barrier: bool,
    /// The machine scheduler moves a pipeline trip's global loads below its
    /// products, or its shared-memory commit above them, unless fenced
    /// (`Sync::Fence` → `sched_barrier`), leaving the block waiting on global
    /// memory with no product in flight: RDNA.
    pub commit_fence: bool,
    /// A wave's issue priority is settable (`Sync::Prio` → `s_setprio`): AMD.
    pub priority: bool,
    /// A block barrier's halves are apart (`Sync::Arrive` → `s_barrier_signal`,
    /// `Sync::Await` → `s_barrier_wait`): RDNA4. Elsewhere an arrive is
    /// nothing and an await the whole barrier.
    pub split_barrier: bool,
    /// A ring slot's fill completes on a barrier object of its own (the
    /// six `Sync::SlotInit`/`SlotArrive`/`SlotWait`/`SlotOpen`/`SlotLeave`/
    /// `SlotVacant` → `mbarrier`), and one thread fills or stores a slot
    /// whole (`cp.async.bulk.tensor`): Hopper — the bulk copy's sm_90, not
    /// `mbarrier`'s sm_80.
    pub slot_barrier: bool,
}

/// How a lane reads the register of lane `lane ^ mask`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LaneMove {
    /// Single-lane target (`wave == 1`, e.g. CPU): no cross-lane shuffles exist.
    None,
    /// `shfl.sync.bfly` (CUDA).
    Shuffle,
    /// `simd_shuffle_xor` (Metal).
    SimdShuffle,
    /// `ds_bpermute`, a trip through the LDS crossbar (CDNA).
    Permute,
    /// On the vector unit itself: DPP `row_xmask` within a row of 16 lanes and
    /// `permlanex16` between the two rows of a wave32 (RDNA); a mask past 31
    /// takes [`LaneMove::Permute`].
    Dpp,
}

impl LaneMove {
    /// The instructions moving a register from lane `lane ^ mask`: on RDNA a
    /// DPP `row_xmask` for the bits within a row of 16 and a `permlanex16`
    /// for the bit across them, one instruction elsewhere.
    pub fn issues(self, mask: u32) -> u32 {
        match self {
            LaneMove::Dpp if mask < 32 => u32::from(mask & 15 != 0) + u32::from(mask & 16 != 0),
            _ => 1,
        }
    }
}

/// What a device's primitives cost, measured on it by [`crate::probe::costs`]
/// or declared by a test. The throughput fields are ns of one SM's time per
/// unit with the device full (device time × SMs / units), so a ranking sums
/// them per block and per round; the relayout fields (`lane_move`,
/// `smem_trip`, `scatter`) are what one wave waits per element
/// on its dependent chain with one wave per SIMD, since a relayout sits
/// between two products; `latency` is absolute.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Costs {
    /// One byte of a wave's operand fragments read from shared memory.
    pub smem_byte: f64,
    /// One byte streamed from global memory into a block (its fill).
    pub global_byte: f64,
    /// One 16-bit element a wave reads from global memory scattered: a lane's
    /// run under 16 bytes that the next lane does not continue (a line per lane).
    /// Measured on lines in cache, so a bias read from DRAM costs more.
    pub scatter: f64,
    /// One 16×16×16 matrix-core step of a wave, the SM full of waves: the
    /// core's throughput.
    pub step: f64,
    /// The same step issued as part of a warpgroup product
    /// ([`GroupMmaAtom`]), 0 where the target has none.
    pub step_group: f64,
    /// The same step's elements through the wide core ([`Core::Wide`]), 0
    /// where the target has none.
    pub step_wide: f64,
    /// The same step's 16×16×16 products over 8-bit integers into i32
    /// ([`Target::geometry_of`]), the SM full of waves; 0 where the target
    /// has no such core.
    pub step_i8: f64,
    /// The same step of a wave alone on its SIMD: a dependent chain's
    /// latency, which `step_lone / step` waves a SIMD hide.
    pub step_lone: f64,
    /// The 8-bit step's chain alone on its SIMD: the waves an 8-bit
    /// product's chain hides with are `step_lone_i8 / step_i8`, not the
    /// 16-bit ratio (the chain's latency does not scale with its step's
    /// throughput). 0 where unmeasured: the 16-bit ratio then stands.
    pub step_lone_i8: f64,
    /// The warpgroup step of a group alone on its SM: the groups an SM
    /// hides a warpgroup product's chain with are `step_lone_group /
    /// step_group`, not the warp-level ratio (a group's instruction spans
    /// the accumulators a wave's chains pipeline over). 0 where unmeasured
    /// or the target has no such core: the warp-level ratio then stands.
    pub step_lone_group: f64,
    /// One score element's softmax vector work (scale, max, exp2, sum).
    pub score: f64,
    /// One pipeline trip's fixed overhead (barrier, ring bubble), unrolled,
    /// with the SM full of blocks: a block-trip's share of the SM's time
    /// once the others hide its waits ([`Self::trip_at`]).
    pub trip: f64,
    /// The same for a rolled ring (slot offsets recomputed per trip),
    /// register-staged: 0 where fills are `cp.async`, whose ring
    /// ([`Self::trip`]) never reads it.
    pub trip_rolled: f64,
    /// The same over a ring of one slot: its commit waits behind a
    /// block-wide barrier for every warp to leave the slot and is followed
    /// by another, both exposed every trip (a two-slot commit sits behind a
    /// fence); on a target with asynchronous copies, its single-stage
    /// expansion's wait and barriers.
    pub trip_one: f64,
    /// [`Self::trip`] of a block alone on its SM: the wall time its waits
    /// and barriers add to the block's trip, which other blocks' work hides
    /// ([`Self::trip_at`]).
    pub trip_lone: f64,
    /// [`Self::trip_one`] of a block alone on its SM.
    pub trip_one_lone: f64,
    /// One unit of an exchange's [`crate::layouts::Relayout::work`] (a lane
    /// move, or a select): averaged over the moves a half-wave exchange
    /// issues, on RDNA a `permlanex16` across the rows of 16 and a DPP
    /// `row_xmask` within them.
    pub lane_move: f64,
    /// One element's round trip through shared memory (store, barrier, load).
    pub smem_trip: f64,
    /// Global memory latency one trip of a two-slot ring waits unhidden, ns:
    /// what prefetching one trip ahead leaves.
    pub latency: f64,
    /// The same of a one-slot ring on a target with asynchronous copies, ns:
    /// its single-stage expansion prefetches nothing, so a trip waits out its
    /// whole load. 0 where fills are register-staged: a one-slot ring loads a
    /// trip ahead as two do ([`Self::latency`]).
    pub latency_one: f64,
    /// One byte streamed into a block from the cache in front of DRAM (L2),
    /// as `global_byte` from a footprint that stays in it: the ladder's
    /// smallest-footprint rate.
    pub l2_byte: f64,
    /// That cache's bytes: the most any footprint shows it answering
    /// ([`crate::probe::held`]). 0 where unmeasured: every fill byte is then
    /// priced at `global_byte`.
    pub l2_bytes: f64,
    /// The cache ladder itself: `(footprint bytes, ns a streamed byte)` at
    /// each footprint measured, smallest first, the rungs a probe could not
    /// measure left out and the rest zero. What a stream over a working set
    /// of any size costs is read from it ([`Self::rate`]); the two fields
    /// above are its reduced views.
    pub ladder: [(usize, f64); LADDER],
}

/// The footprints a device's cache ladder holds at most
/// ([`crate::probe`]'s grid).
pub const LADDER: usize = 9;

impl Costs {
    /// Every field a pair of programs measures, by name, in declaration
    /// order: all but the cache's, which a series of footprints measures.
    pub fn fields(&mut self) -> [(&'static str, &mut f64); 20] {
        let Costs {
            smem_byte,
            global_byte,
            scatter,
            step,
            step_group,
            step_wide,
            step_i8,
            step_lone,
            step_lone_i8,
            step_lone_group,
            score,
            trip,
            trip_rolled,
            trip_one,
            trip_lone,
            trip_one_lone,
            lane_move,
            smem_trip,
            latency,
            latency_one,
            l2_byte: _,
            l2_bytes: _,
            ladder: _,
        } = self;
        [
            ("smem_byte", smem_byte),
            ("global_byte", global_byte),
            ("scatter", scatter),
            ("step", step),
            ("step_group", step_group),
            ("step_wide", step_wide),
            ("step_i8", step_i8),
            ("step_lone", step_lone),
            ("step_lone_i8", step_lone_i8),
            ("step_lone_group", step_lone_group),
            ("score", score),
            ("trip", trip),
            ("trip_rolled", trip_rolled),
            ("trip_one", trip_one),
            ("trip_lone", trip_lone),
            ("trip_one_lone", trip_one_lone),
            ("lane_move", lane_move),
            ("smem_trip", smem_trip),
            ("latency", latency),
            ("latency_one", latency_one),
        ]
    }

    /// What a byte of a stream over `unique` distinct bytes costs: the
    /// ladder's rate at that working set, interpolated on the log of both
    /// axes between the footprints that bracket it, held at the smallest
    /// footprint's rate below them all and past the last one decaying with
    /// the working set — the last rung's answered share of its own footprint
    /// holds as its bytes' worth of any larger set, nothing new measured
    /// there. DRAM's rate where no ladder was measured.
    pub fn rate(&self, unique: f64) -> f64 {
        let (mut below, mut above) = ((0, 0.0), (0, 0.0));
        for &(footprint, rate) in &self.ladder {
            if footprint == 0 || rate <= 0.0 {
                continue;
            }
            if footprint as f64 <= unique {
                if footprint >= below.0 {
                    below = (footprint, rate);
                }
            } else if above.0 == 0 || footprint < above.0 {
                above = (footprint, rate);
            }
        }
        let answered = |share: f64| share * self.l2_byte + (1.0 - share) * self.global_byte;
        let rate = match (below.0, above.0) {
            (0, 0) => self.global_byte,
            (0, _) => above.1,
            (_, 0) => {
                let span = self.global_byte - self.l2_byte;
                let share =
                    if span <= 0.0 { 0.0 } else { (self.global_byte - below.1) / span * below.0 as f64 / unique };
                answered(share.min(1.0))
            }
            _ => {
                let t = (unique / below.0 as f64).ln() / (above.0 as f64 / below.0 as f64).ln();
                below.1 * (above.1 / below.1).powf(t)
            }
        };
        rate.clamp(self.l2_byte.min(self.global_byte), self.global_byte)
    }
}

impl Target {
    /// The most instructions a lowered program may emit for this target;
    /// past it the lowering refuses the program
    /// ([`crate::lower::Error::TooLarge`]) and the tuner rejects the config
    /// as one that fails to compile, before the backend's compiler is
    /// handed it. The bound sits above the largest kernels the planner ranks
    /// (deep nearest lists over 8-bit rows, their rings unrolled) and below
    /// the size at which the backend's compile time and memory make a tuning
    /// pool impractical; AMD's is the lower, as its compiler is the slower on
    /// such programs.
    pub fn most_instructions(&self) -> usize {
        match self.arch {
            TargetArch::Gpu(GpuArch::Amd(_)) => 1 << 18,
            TargetArch::Gpu(GpuArch::Cuda(_) | GpuArch::Metal(_)) | TargetArch::Cpu(_) => 1 << 19,
        }
    }

    /// Whether this target describes a host CPU node.
    pub fn is_cpu(&self) -> bool {
        self.arch.is_cpu()
    }

    /// Whether this target executes a single thread/lane per block (`wave == 1`,
    /// no SIMT warp shuffles, no shared-memory bank swizzle, one row per block
    /// for row kernels).
    pub const fn is_single_lane(&self) -> bool {
        self.wave == 1
    }

    /// Whether the target admits `dtype` on matrix-core ops (`linear`, `conv2d`,
    /// `attention`): 16-bit floats everywhere an atom exists, plus `f32` on
    /// single-lane targets that register an `f32 → f32` atom.
    pub fn supports_mma_dtype(&self, dtype: ScalarDType) -> bool {
        let allowed = matches!(dtype, ScalarDType::BFloat16 | ScalarDType::Float16)
            || (self.is_single_lane() && dtype == ScalarDType::Float32);
        allowed && self.mma(dtype, ScalarDType::Float32).is_some()
    }

    /// Whether the target admits `dtype` on row-wise ops (`norm`, `heads`).
    pub fn supports_row_dtype(&self, dtype: ScalarDType) -> bool {
        if self.is_single_lane() {
            matches!(dtype, ScalarDType::BFloat16 | ScalarDType::Float16 | ScalarDType::Float32)
        } else {
            matches!(dtype, ScalarDType::BFloat16 | ScalarDType::Float16)
                && self.mma(dtype, ScalarDType::Float32).is_some()
        }
    }

    /// Whether the target runs the nearest-neighbour kernel family.
    pub fn supports_nearest(&self) -> bool {
        !self.mma.is_empty()
    }

    /// Whether multi-block K-splits (tail-split GEMM and split-K conv) apply.
    pub const fn supports_split_k(&self) -> bool {
        !self.is_single_lane()
    }

    /// Whether shared-memory bank-conflict XOR swizzling is used on this target.
    pub const fn uses_smem_swizzle(&self) -> bool {
        !self.is_single_lane()
    }

    /// Whether this target's `core` atom prefers pre-packed panel buffers for
    /// dense linear contractions of `dtype_in → dtype_out`.
    pub fn panel_pack(&self, core: Core, dtype_in: ScalarDType, dtype_out: ScalarDType) -> Option<PanelPackKind> {
        self.mma_on(core, dtype_in, dtype_out).and_then(|a| a.emit.panel_pack(dtype_in))
    }

    /// Whether `core`'s geometry atom supports panel pre-packing
    /// (used by the target-level GEMM lattice and feasibility checks).
    pub fn has_panel_pack(&self, core: Core) -> bool {
        self.geometry_on(core).is_some_and(|a| a.emit.panel_pack(a.dtype_in).is_some())
    }

    /// Worst-case element size in bytes used to size GEMM scratch/L1d buffers.
    pub const fn gemm_smem_elem_bytes(&self) -> usize {
        if self.is_single_lane() { 4 } else { 2 }
    }

    /// Whether the accumulator file is physically separate from the per-lane
    /// vector register budget (e.g. hardware matrix tile registers on CPUs).
    pub const fn separate_acc_budget(&self) -> bool {
        self.is_single_lane() && self.occupancy.acc_file > 0
    }

    /// Live operand registers held concurrently during a GEMM contraction on
    /// `core`, returning `None` to fall back to standard SIMT fragment counting.
    pub fn single_lane_operand_regs(&self, core: Core, issue: &Issue, halves: u32) -> Option<u32> {
        if !self.is_single_lane() {
            return None;
        }
        let atom = self.geometry_on(core)?;
        if atom.reads_smem() {
            let vec_lanes = self.cpu_vec_lanes_on(core).unwrap_or(16);
            Some((issue.c.reps[0] + issue.c.reps[1] * halves) * vec_lanes)
        } else {
            let vec_lanes = self.cpu_vec_lanes_on(core).unwrap_or(4);
            let k_width = atom.k.min(vec_lanes);
            let b_regs = (issue.b.shape().cols as u32 * halves) * k_width;
            Some(b_regs.max(vec_lanes))
        }
    }

    /// Single-lane GEMM tile lattice `(core, [bm, bn, bk])`, returning `None`
    /// on SIMT targets that enumerate multi-warp GPU grids.
    pub fn single_lane_gemm_tiles(&self) -> Option<Vec<(Core, [usize; 3])>> {
        if !self.is_single_lane() {
            return None;
        }
        let mut out = vec![];
        for core in [Core::Warp, Core::Wide] {
            let Some(atom) = self.geometry_on(core) else { continue };
            let (am, an) = (atom.m as usize, atom.n as usize);
            let (max_reps, depths): (usize, &[usize]) =
                if atom.reads_smem() { (2, &[16, 32, 64, 128]) } else { (4, &[8, 16, 32, 64]) };
            for rm in 1..=max_reps {
                for rn in 1..=max_reps {
                    let (bm, bn) = (rm * am, rn * an);
                    for &bk in depths {
                        if self.issue(core, WarpGrid { rows: 1, cols: 1 }, bm, bn, bk).is_some() {
                            out.push((core, [bm, bn, bk]));
                        }
                    }
                }
            }
        }
        Some(out)
    }

    /// Single-lane attention tile lattice `(core, bq, bkv)`, returning `None`
    /// on SIMT targets that enumerate multi-warp GPU grids.
    pub fn single_lane_attention_tiles(&self) -> Option<Vec<(Core, usize, usize)>> {
        if !self.is_single_lane() {
            return None;
        }
        let mut out = vec![];
        for core in [Core::Warp, Core::Wide] {
            let Some(atom) = self.geometry_on(core) else { continue };
            let (q_blocks, kv_blocks): (&[usize], &[usize]) =
                if atom.reads_smem() { (&[16, 32], &[16, 32, 64]) } else { (&[8, 16], &[16, 32]) };
            for &bq in q_blocks {
                for &bkv in kv_blocks {
                    out.push((core, bq, bkv));
                }
            }
        }
        Some(out)
    }

    /// Working-set bytes required in L1d/shared memory for an attention tile
    /// `(bq, bkv, d)` given the base 16-bit ring size `smem_bytes`.
    pub const fn attention_smem_need(&self, smem_bytes: usize, bq: usize, bkv: usize, d: usize) -> usize {
        if self.is_single_lane() {
            // Worst-case f32 L1d footprint: K/V (and optional bias) ring slots
            // plus resident Q, O, S, P stack tiles.
            smem_bytes * 2 + (bq * d * 2 + bq * bkv * 2) * 4
        } else {
            smem_bytes
        }
    }

    /// Vector-unit contention multiplier for streaming softmax/elementwise ops
    /// on `core`, derived empirically from measured `costs.step / costs.step_lone`
    /// when `core` executes in streaming vector mode (ARM SME `pstate.sm`);
    /// `1.0` for Apple AMX, Intel AMX, private per-core SIMD, or GPUs.
    pub fn streaming_vec_contention(&self, core: Core, costs: &Costs) -> f64 {
        if self.atoms(core).iter().any(|a| a.emit.uses_streaming_vec()) {
            if costs.step_lone > 0.0 && costs.step > costs.step_lone { costs.step / costs.step_lone } else { 1.0 }
        } else {
            1.0
        }
    }

    /// Factual CPU node capabilities when this is a CPU target.
    pub fn cpu_info(&self) -> Option<CpuTargetInfo> {
        self.arch.as_cpu()
    }

    /// Streaming vector width in bytes for `core`, when `core` executes in
    /// streaming vector mode (`None` otherwise).
    pub fn cpu_streaming_vec_bytes_on(&self, core: Core) -> Option<u32> {
        self.atoms(core).iter().find_map(|a| a.emit.streaming_vec_bytes())
    }

    /// Native f32 vector lane count on a CPU target for `core` (uses streaming
    /// SVL on streaming-vector atoms and architectural SIMD width otherwise).
    pub fn cpu_vec_lanes_on(&self, core: Core) -> Option<u32> {
        if let Some(svl_bytes) = self.cpu_streaming_vec_bytes_on(core) {
            return Some((svl_bytes / 4).max(1));
        }
        self.cpu_info().map(CpuTargetInfo::vec_lanes)
    }

    /// Native f32 vector lane count on a CPU target (default `Core::Warp`).
    pub fn cpu_vec_lanes(&self) -> Option<u32> {
        self.cpu_vec_lanes_on(Core::Warp)
    }

    /// Preferred contiguous memory vector width in bytes on a CPU target for `core`.
    pub fn cpu_access_bytes_on(&self, core: Core) -> Option<u32> {
        if let Some(bytes) = self.atoms(core).iter().find_map(|a| a.emit.access_bytes()) {
            return Some(bytes);
        }
        self.cpu_info().map(|c| u32::from(c.simd_bytes).clamp(4, 64))
    }

    /// Preferred contiguous memory vector width in bytes on a CPU target.
    pub fn cpu_access_bytes(&self) -> Option<u32> {
        self.cpu_access_bytes_on(Core::Warp)
    }

    /// Whether this CPU target has any 2D hardware matrix atom registered.
    pub fn has_cpu_matrix(&self) -> bool {
        self.is_cpu() && self.mma.iter().any(MmaAtom::reads_smem)
    }

    pub fn for_arch(arch: GpuArch) -> Self {
        match arch {
            GpuArch::Cuda(c) => cuda(c),
            GpuArch::Amd(a) => amd(a),
            GpuArch::Metal(f) => metal(f),
        }
    }

    /// Construct a CPU [`Target`] directly from a probed [`CpuNodeProfile`],
    /// unconditionally registering all OS-detected capabilities (`Core::Warp`
    /// hardware matrix atoms plus `Core::Wide` portable SIMD, or `Core::Warp`
    /// portable SIMD when `profile.isa.matrix == CpuMatrixIsa::None`).
    pub fn for_cpu(profile: &CpuNodeProfile) -> Self {
        let info = CpuTargetInfo::from_profile(profile);
        let vec_lanes = info.vec_lanes();
        let simd_atom = |dtype_in: ScalarDType, dtype_out: ScalarDType| {
            let m = if info.simd_regs >= 8 { 4 } else { 1 };
            let n = vec_lanes;
            let k = 4u32;
            MmaAtom {
                m,
                n,
                k,
                a: frag::row_major_regs(m, k),
                b: frag::col_major_regs(k, n),
                c: frag::row_major_regs(m, n),
                dtype_in,
                dtype_out,
                emit: AtomEmit::CpuSimd { vec_lanes },
            }
        };

        let mut mma = Vec::new();
        let mut acc_file = 0u32;
        let mut vector_lanes = vec_lanes;
        let mut used_matrix = false;

        match info.matrix {
            CpuMatrixIsa::ArmSme { sme2, svl_bytes, f32f32, f16f32, b16f32, i8i32, .. }
                if svl_bytes >= 16 && svl_bytes.is_power_of_two() && (f32f32 || f16f32 || b16f32 || i8i32) =>
            {
                let tile = (svl_bytes / 4) as u32;
                let c = frag::row_major_regs(tile, tile);
                let emit = AtomEmit::CpuArmSme { sme2, svl_bytes: svl_bytes as u32 };
                for (dtype_in, dtype_out, supported) in [
                    (ScalarDType::Float32, ScalarDType::Float32, f32f32),
                    (ScalarDType::Float16, ScalarDType::Float32, f16f32),
                    (ScalarDType::BFloat16, ScalarDType::Float32, b16f32),
                    (ScalarDType::Int8, ScalarDType::Int32, i8i32),
                ] {
                    if supported {
                        // One ZA transpose block holds 16 32-bit words per
                        // row: k = 16 for f32 (matches C's 16×16 tile with
                        // zero relayout in attention), k = 32 for 16-bit,
                        // and k = 64 for 8-bit integer outer products.
                        let k = tile * (4 / dtype_in.bytes() as u32);
                        mma.push(MmaAtom {
                            m: tile,
                            n: tile,
                            k,
                            a: frag::row_major_regs(tile, k),
                            b: frag::col_major_regs(k, tile),
                            c: c.clone(),
                            dtype_in,
                            dtype_out,
                            emit: emit.clone(),
                        });
                    } else {
                        mma.push(simd_atom(dtype_in, dtype_out));
                    }
                }
                acc_file = 4 * tile * tile;
                vector_lanes = tile;
                used_matrix = true;
            }
            CpuMatrixIsa::AppleAmx { version } => {
                let tile = 16u32;
                let c = frag::row_major_regs(tile, tile);
                let emit = AtomEmit::CpuAppleAmx { version };
                for (dtype_in, dtype_out) in [
                    (ScalarDType::Float32, ScalarDType::Float32),
                    (ScalarDType::Float16, ScalarDType::Float32),
                    (ScalarDType::BFloat16, ScalarDType::Float32),
                    (ScalarDType::Int8, ScalarDType::Int32),
                ] {
                    // Each AMX Z-row is 64 bytes: k = 16 for f32, 32 for f16/bf16,
                    // 64 for i8 so `ldz` + `extrv` hardware transpose operates on
                    // whole 64-byte rows across every dtype.
                    let k = tile * (4 / dtype_in.bytes() as u32);
                    mma.push(MmaAtom {
                        m: tile,
                        n: tile,
                        k,
                        a: frag::row_major_regs(tile, k),
                        b: frag::col_major_regs(k, tile),
                        c: c.clone(),
                        dtype_in,
                        dtype_out,
                        emit: emit.clone(),
                    });
                }
                acc_file = 4 * tile * tile;
                used_matrix = true;
            }
            CpuMatrixIsa::IntelAmx { bf16, fp16, int8 } if bf16 || fp16 || int8 => {
                let tile = 16u32;
                let k16 = 32u32;
                let a16 = frag::row_major_regs(tile, k16);
                let b16 = frag::col_major_regs(k16, tile);
                let c16 = frag::row_major_regs(tile, tile);
                mma.push(simd_atom(ScalarDType::Float32, ScalarDType::Float32));
                // Push hardware AMX 16-bit atoms before any SIMD fallback so
                // `geometry_on(Core::Warp)` always resolves to the AMX atom
                // when either BF16 or FP16 is supported.
                let mut fallback_16 = Vec::new();
                for (dtype_in, supported) in [(ScalarDType::BFloat16, bf16), (ScalarDType::Float16, fp16)] {
                    if supported {
                        mma.push(MmaAtom {
                            m: tile,
                            n: tile,
                            k: k16,
                            a: a16.clone(),
                            b: b16.clone(),
                            c: c16.clone(),
                            dtype_in,
                            dtype_out: ScalarDType::Float32,
                            emit: AtomEmit::CpuIntelAmx,
                        });
                    } else {
                        fallback_16.push(simd_atom(dtype_in, ScalarDType::Float32));
                    }
                }
                mma.extend(fallback_16);
                if int8 {
                    let k8 = 64u32;
                    mma.push(MmaAtom {
                        m: tile,
                        n: tile,
                        k: k8,
                        a: frag::row_major_regs(tile, k8),
                        b: frag::col_major_regs(k8, tile),
                        c: c16,
                        dtype_in: ScalarDType::Int8,
                        dtype_out: ScalarDType::Int32,
                        emit: AtomEmit::CpuIntelAmx,
                    });
                } else {
                    mma.push(simd_atom(ScalarDType::Int8, ScalarDType::Int32));
                }
                acc_file = 4 * tile * tile;
                used_matrix = true;
            }
            _ => {}
        }

        let simd_all = || {
            [
                (ScalarDType::Float32, ScalarDType::Float32),
                (ScalarDType::Float16, ScalarDType::Float32),
                (ScalarDType::BFloat16, ScalarDType::Float32),
                (ScalarDType::Int8, ScalarDType::Int32),
            ]
            .into_iter()
            .map(|(di, do_)| simd_atom(di, do_))
            .collect()
        };
        let wide_mma = if used_matrix { simd_all() } else { vec![] };
        if mma.is_empty() {
            mma = simd_all();
        }

        let scalar_regs = u32::from(info.simd_regs).saturating_mul(vector_lanes);
        let threads = profile.effective_threads();
        let model = Some(info.matrix.cache_tag());
        Target {
            arch: TargetArch::Cpu(info),
            wave: 1,
            mma,
            wide_mma,
            group_mma: vec![],
            fill: Fill::Direct,
            ldmatrix: false,
            tr_load: false,
            dot2_bf16: false,
            atomic_add: false,
            smem_bytes: (info.l1d_bytes as usize).max(16 << 10),
            sms: Some(threads.max(1) as u32),
            memory_bytes: None,
            model,
            crews: 1,
            xcds: 1,
            shared_banks: None,
            cache_swizzle: None,
            occupancy: Occupancy { simds: 1, file: scalar_regs, waves: 1, registers: scalar_regs, acc_file, blocks: 1 },
            sync: SyncCaps::default(),
            lane_move: LaneMove::None,
            hardware_exp2: false,
            approx_div: false,
        }
    }

    /// The target of a card this machine has no device for: what
    /// [`Self::for_device`] reports for it, the architecture's facts with the
    /// card's SMs (CUs) and the dies its dispatch spreads blocks over.
    pub fn offline(arch: GpuArch, sms: u32, xcds: u32) -> Self {
        Self { sms: Some(sms), xcds, ..Self::for_arch(arch) }
    }

    /// The [`Self::offline`] target of a card of [`CARDS`] by name.
    pub fn card(name: &str) -> Option<Self> {
        let &(_, arch, sms, xcds, model) = CARDS.iter().find(|c| c.0 == name)?;
        Some(Self { model: model.map(str::to_string), ..Self::offline(arch, sms, xcds) })
    }

    /// The target behind a device, when the backend reports its architecture.
    pub fn for_device(spec: &svod_dtype::DeviceSpec) -> Option<Self> {
        if spec.is_cpu() {
            let node = spec.device_id().unwrap_or(0);
            let profile = svod_runtime::DEVICE_FACTORIES
                .device(spec, svod_device::registry::registry())
                .ok()
                .and_then(|d| d.cpu_profile().cloned())
                .or_else(|| CpuNodeProfile::probe(node).ok().map(std::sync::Arc::new))?;
            return Some(Self::for_cpu(&profile));
        }
        let mut limits = None;
        let arch = match (spec.base_type(), spec.device_id()) {
            ("CUDA", Some(device_id)) => {
                limits = svod_cuda::resolve_cuda_limits(device_id).ok();
                GpuArch::Cuda(svod_cuda::resolve_cuda_arch(device_id).ok()?)
            }
            ("AMD", Some(device_id)) => {
                let arch = svod_amd::resolve_amd_arch_from_topology(device_id).ok()?;
                let node = svod_amd::topology::enumerate().into_iter().nth(device_id);
                let mut target = Self::for_arch(GpuArch::Amd(arch));
                if let Some(node) = node {
                    if node.lds_size_in_kb > 0 {
                        target.smem_bytes = node.lds_size_in_kb as usize * 1024;
                    }
                    if let Some(sms) = node.simd_count.checked_div(node.simd_per_cu).filter(|&sms| sms > 0) {
                        target.sms = Some(sms);
                        target.occupancy.simds = node.simd_per_cu;
                    }
                    if node.max_waves_per_simd > 0 {
                        target.occupancy.waves = node.max_waves_per_simd;
                    }
                    target.xcds = node.num_xcc.max(1);
                    target.memory_bytes = (node.memory_bytes > 0).then_some(node.memory_bytes);
                }
                return Some(target);
            }
            ("METAL", Some(device_id)) => GpuArch::Metal(svod_metal::resolve_metal_family(device_id).ok()?),
            _ => return None,
        };
        let mut target = Self::for_arch(arch);
        if spec.base_type() == "CUDA"
            && let Some(device_id) = spec.device_id()
        {
            target.memory_bytes = svod_cuda::resolve_cuda_memory(device_id).ok().map(|b| b as u64);
            target.model = svod_cuda::resolve_cuda_name(device_id).ok().map(|name| model_of(&name));
        }
        if let Some(limits) = limits {
            target.smem_bytes = limits.shared_per_block_optin as usize;
            target.sms = Some(limits.sm_count);
            let lanes = target.occupancy.simds * limits.warp_size.max(1);
            if limits.registers_per_sm > 0 {
                target.occupancy.file = limits.registers_per_sm / lanes;
            }
            if limits.max_threads_per_sm > 0 {
                target.occupancy.waves = limits.max_threads_per_sm / lanes;
            }
            if limits.max_blocks_per_sm > 0 {
                target.occupancy.blocks = limits.max_blocks_per_sm;
            }
        }
        Some(target)
    }

    /// The blocks of `waves` waves an SM holds at once whatever their
    /// resources ([`Occupancy::blocks`]): on AMD a block of one wave takes
    /// no barrier and only the wave slots bound it.
    pub fn blocks_per_sm(&self, waves: usize) -> usize {
        let o = self.occupancy;
        match self.arch {
            TargetArch::Gpu(GpuArch::Amd(_)) if waves <= 1 => (o.simds * o.waves) as usize,
            _ => o.blocks as usize,
        }
    }

    /// Registers one lane of a block of `waves` warps may hold: the lane's
    /// limit, or less where the block's warps share a SIMD's file (sixteen
    /// warps over four SIMDs of 512 registers a lane: 128 each).
    pub fn lane_budget(&self, waves: u32) -> u32 {
        let o = self.occupancy;
        o.registers.min(o.file * o.simds / waves.max(1))
    }

    /// The matrix core for `dtype_in → dtype_out`, if the target has one.
    pub fn mma(&self, dtype_in: ScalarDType, dtype_out: ScalarDType) -> Option<&MmaAtom> {
        self.mma.iter().find(|a| a.dtype_in == dtype_in && a.dtype_out == dtype_out)
    }

    /// The warp-level atoms `core` issues on.
    fn atoms(&self, core: Core) -> &[MmaAtom] {
        if core == Core::Wide { &self.wide_mma } else { &self.mma }
    }

    /// [`Self::mma`] on `core`.
    pub fn mma_on(&self, core: Core, dtype_in: ScalarDType, dtype_out: ScalarDType) -> Option<&MmaAtom> {
        self.atoms(core).iter().find(|a| a.dtype_in == dtype_in && a.dtype_out == dtype_out)
    }

    /// [`Self::geometry`] on `core`.
    pub fn geometry_on(&self, core: Core) -> Option<&MmaAtom> {
        self.atoms(core).iter().find(|a| a.dtype_in.bytes() == 2)
    }

    /// The warp-level matrix core's geometry over 16-bit operands: its
    /// `m × n × k` and operand layouts, which every 16-bit input's atom
    /// shares (`test::unit::atoms::every_atom_of_a_target_shares_its_geometry`).
    /// The planner prices it; the lowering issues the dtype's own
    /// ([`Self::mma`]).
    pub fn geometry(&self) -> Option<&MmaAtom> {
        self.mma.iter().find(|a| a.dtype_in.bytes() == 2)
    }

    /// How deep two crews hold an operand's k-slices, one atom's k so a slice
    /// is one product's fragments; `None` where crews don't interleave.
    pub fn kslice(&self) -> Option<usize> {
        self.geometry().filter(|_| self.crews >= 2).map(|atom| atom.k as usize)
    }

    /// The warp-level matrix core over `dtype_in` into its accumulator (f32
    /// for a 16-bit float, i32 for an 8-bit integer): an 8-bit atom is as
    /// deep as its bytes allow (`k` 32 on NVIDIA and CDNA, 16 on RDNA).
    pub fn geometry_of(&self, dtype_in: ScalarDType) -> Option<&MmaAtom> {
        self.geometry_on_dtype(Core::Warp, dtype_in)
    }

    /// [`Self::geometry_of`] on `core`.
    pub fn geometry_on_dtype(&self, core: Core, dtype_in: ScalarDType) -> Option<&MmaAtom> {
        self.atoms(core).iter().find(|a| a.dtype_in == dtype_in)
    }

    /// The `[m, n] += [m, k] · [k, n]` product over `grid` on `core`'s
    /// [geometry](Self::geometry) as the planner prices it, issued direct;
    /// `None` where the target lacks the core or the product does not tile
    /// its atoms.
    pub fn issue(&self, core: Core, grid: WarpGrid, m: usize, n: usize, k: usize) -> Option<Issue> {
        match core {
            Core::Warp | Core::Wide => self.geometry_on(core)?.issue(Orient::Direct, grid, m, n, k).ok(),
            Core::Group => self.group_mma.first()?.issue(grid, m, n, k).ok(),
        }
    }

    /// The warpgroup instruction for `dtype_in → dtype_out`, if the target has one.
    pub fn group_mma(&self, dtype_in: ScalarDType, dtype_out: ScalarDType) -> Option<&GroupMmaAtom> {
        self.group_mma.iter().find(|a| a.dtype_in == dtype_in && a.dtype_out == dtype_out)
    }
}

/// A CUDA part: `cp.async` fills from sm_80, `ldmatrix` from sm_75, the
/// `mma.sync` m16n8k16 core and Hopper's warpgroup one; four schedulers over
/// 64K registers, 48 warps on sm_86, sm_89 and sm_120, 64 elsewhere.
fn cuda(c: CudaArch) -> Target {
    let renderer = Renderer::for_cuda_arch(c);
    let waves = if (c.major == 8 && c.minor >= 6) || c.major == 12 { 12 } else { 16 };
    let blocks = match (c.major, c.minor) {
        (7, 5) | (8, 6) | (8, 7) => 16,
        (8, 9) => 24,
        _ => 32,
    };
    let mut mma = mma_atoms(&renderer, (8, 16, 16), [frag::mma_sync_a(), frag::mma_sync_b(), frag::mma_sync_c()]);
    let bytes = [frag::mma_sync_a8(), frag::mma_sync_b8(), frag::mma_sync_c()];
    mma.extend(int8_atom(renderer.tensor_cores.iter(), renderer.device, (8, 16, 32), bytes));
    Target {
        arch: TargetArch::Gpu(GpuArch::Cuda(c)),
        wave: c.wave_size(),
        mma,
        wide_mma: vec![],
        group_mma: if c.major == 9 { group_mma_atoms(renderer.device) } else { vec![] },
        fill: if c.major >= 8 { Fill::CpAsync } else { Fill::Staged },
        ldmatrix: (c.major, c.minor) >= (7, 5),
        tr_load: false,
        dot2_bf16: false,
        atomic_add: true,
        smem_bytes: c.max_shared_per_block_optin(),
        sms: None,
        memory_bytes: None,
        model: None,
        crews: 1,
        xcds: 1,
        shared_banks: None,
        cache_swizzle: None,
        occupancy: Occupancy { simds: 4, file: 512, waves, registers: 255, acc_file: 0, blocks },
        sync: SyncCaps {
            warp_barrier: true,
            commit_fence: false,
            priority: false,
            split_barrier: false,
            slot_barrier: c.major == 9,
        },
        lane_move: LaneMove::Shuffle,
        hardware_exp2: true,
        approx_div: true,
    }
}

/// The workgroups of more than one wave a CU holds at once: one barrier
/// each, sixteen a CU.
const AMD_BARRIERS: u32 = 16;

/// An AMD part: register-staged fills into 64 KB of LDS a workgroup (160 KB
/// on gfx950), the 16×16×16 core, settable issue priority and the hardware
/// `exp2`. CDNA: MFMA on wave64, four SIMD16s over a unified file of 512
/// registers a lane (up to 256 vector and 256 accumulator ones a wave),
/// lane moves through the LDS crossbar, two crews. RDNA: WMMA on wave32,
/// two SIMD32s with 192 KB of registers each, DPP lane moves, the bf16 pair
/// dot product and a fenced commit; RDNA4 adds transposing loads.
fn amd(a: AmdArch) -> Target {
    let cdna = a.is_cdna();
    let (operand, accumulator) = if cdna {
        (frag::mfma_16x16x16(), frag::mfma_16x16x16().transpose())
    } else if a.is_rdna4() {
        (frag::wmma_gfx12(), frag::wmma_gfx12().transpose())
    } else {
        (frag::wmma_gfx11_input(), frag::wmma_gfx11_acc())
    };
    let layouts = [operand.clone(), operand.transpose(), accumulator.clone()];
    let renderer = Renderer::for_amd_arch(a);
    let mut mma = mma_atoms(&renderer, (16, 16, 16), layouts.clone());
    // CDNA's 8-bit core takes eight bytes a lane, twice the 16-bit depth (the
    // scheduler's table lists it only as fp8, so it is built here); RDNA's
    // `iu8` takes its 16-bit operands' layouts packed into fewer registers.
    let int8 = if cdna {
        let tc = svod_schedule::optimizer::renderer::AMD_CDNA_161632.build(DType::Int8, DType::Int32);
        let operand = frag::mfma_16x16x32_i8();
        int8_atom([tc].iter(), renderer.device, (16, 16, 32), [operand.clone(), operand.transpose(), accumulator])
    } else {
        int8_atom(renderer.tensor_cores.iter(), renderer.device, (16, 16, 16), layouts)
    };
    mma.extend(int8);
    let wide_mma = if cdna {
        // Only the operand layouts place data here, so the 16-bit core's
        // scheduler axes stand: no scheduler picks this atom.
        let operand = frag::mfma_32x32x8_a();
        let layouts = [operand.clone(), operand.transpose(), frag::mfma_32x32x8_c()];
        let narrow = renderer.tensor_cores.iter().filter(|tc| tc.dims == (16, 16, 16));
        narrow
            .filter(|tc| is_half(&tc.dtype_in) && tc.dtype_out == DType::Float32)
            .map(|tc| atom(&TensorCore { dims: (32, 32, 8), ..tc.clone() }, renderer.device, layouts.clone()))
            .collect()
    } else {
        vec![]
    };
    let occupancy = if cdna {
        Occupancy { simds: 4, file: 512, waves: 8, registers: 256, acc_file: 256, blocks: AMD_BARRIERS }
    } else {
        Occupancy { simds: 2, file: 1536, waves: 16, registers: 256, acc_file: 0, blocks: AMD_BARRIERS }
    };
    Target {
        arch: TargetArch::Gpu(GpuArch::Amd(a)),
        wave: a.wave_size(),
        mma,
        wide_mma,
        group_mma: vec![],
        fill: Fill::Staged,
        ldmatrix: false,
        tr_load: a.is_rdna4(),
        dot2_bf16: !cdna || a == AmdArch::Gfx950,
        atomic_add: true,
        smem_bytes: if a == AmdArch::Gfx950 { 160 << 10 } else { 64 << 10 },
        sms: None,
        memory_bytes: None,
        model: None,
        crews: if cdna { 2 } else { 1 },
        xcds: 1,
        shared_banks: (a == AmdArch::Gfx942).then_some(SharedBanks { count: 16, bytes: 8 }),
        cache_swizzle: (a == AmdArch::Gfx942).then_some(CacheSwizzle {
            min_row: 256,
            max_row: 16 << 10,
            max_stride: 8 << 10,
        }),
        occupancy,
        sync: SyncCaps {
            warp_barrier: false,
            commit_fence: !cdna,
            priority: true,
            split_barrier: a.gfx_major() == 12,
            slot_barrier: false,
        },
        lane_move: if cdna { LaneMove::Permute } else { LaneMove::Dpp },
        hardware_exp2: true,
        approx_div: false,
    }
}

/// An Apple part: `simdgroup_matrix` 8×8×8 products, no kernels yet.
fn metal(f: MetalFamily) -> Target {
    let s = frag::simdgroup_8x8();
    Target {
        arch: TargetArch::Gpu(GpuArch::Metal(f)),
        wave: 32,
        mma: mma_atoms(&Renderer::for_metal_family(f), (8, 8, 8), [s.transpose(), s.clone(), s]),
        wide_mma: vec![],
        group_mma: vec![],
        fill: Fill::Staged,
        ldmatrix: false,
        tr_load: false,
        dot2_bf16: false,
        atomic_add: false,
        smem_bytes: 32 << 10,
        sms: None,
        memory_bytes: None,
        model: None,
        crews: 1,
        xcds: 1,
        shared_banks: None,
        cache_swizzle: None,
        occupancy: Occupancy { simds: 4, file: 1024, waves: 8, registers: 128, acc_file: 0, blocks: 32 },
        sync: SyncCaps {
            warp_barrier: false,
            commit_fence: false,
            priority: false,
            split_barrier: false,
            slot_barrier: false,
        },
        lane_move: LaneMove::SimdShuffle,
        hardware_exp2: false,
        approx_div: false,
    }
}

/// Hopper's `wgmma.mma_async` over bf16 and f16 into f32.
fn group_mma_atoms(device: RendererDevice) -> Vec<GroupMmaAtom> {
    [ScalarDType::BFloat16, ScalarDType::Float16]
        .map(|dtype_in| GroupMmaAtom {
            n_max: 256,
            dtype_in,
            dtype_out: ScalarDType::Float32,
            residence: AccResidence::Registers,
            scope: IssueScope::Warpgroup,
            device,
        })
        .to_vec()
}

/// The scheduler's tensor-core descriptor as the IR metadata a hand-built
/// `Wmma` carries: `log2(elements_per_thread)` size-2 upcast axes per
/// operand, no reduce axes.
fn metadata(tc: &TensorCore, device: RendererDevice) -> WmmaMetadata {
    let axes = |ept: usize| -> Vec<(AxisId, usize)> {
        (0..ept.trailing_zeros() as usize).map(|i| (AxisId::Renumbered(4 - i), 2)).collect()
    };
    WmmaMetadata {
        name: tc.wmma_name(),
        dims: tc.dims,
        dtype_in: tc.dtype_in.clone(),
        dtype_out: tc.dtype_out.clone(),
        device,
        threads: tc.threads,
        upcast_axes: Some(WmmaUpcastAxes {
            a: axes(tc.elements_per_thread.0),
            b: axes(tc.elements_per_thread.1),
            c: axes(tc.elements_per_thread.2),
        }),
        reduce_axes: vec![],
    }
}

/// The renderer's 16-bit-in, f32-out tensor cores of shape `dims` (the
/// scheduler table's `(N, M, K)`), each with the operand layouts `[a, b, c]`
/// of that shape.
fn mma_atoms(renderer: &Renderer, dims: (usize, usize, usize), layouts: [Layout; 3]) -> Vec<MmaAtom> {
    renderer
        .tensor_cores
        .iter()
        .filter(|tc| tc.dims == dims && is_half(&tc.dtype_in) && tc.dtype_out == DType::Float32)
        .map(|tc| atom(tc, renderer.device, layouts.clone()))
        .collect()
}

/// The 8-bit integer core into i32 of shape `dims` among `cores`, if any,
/// with the operand layouts `[a, b, c]` of its bytes.
fn int8_atom<'a>(
    mut cores: impl Iterator<Item = &'a TensorCore>,
    device: RendererDevice,
    dims: (usize, usize, usize),
    layouts: [Layout; 3],
) -> Option<MmaAtom> {
    let tc = cores.find(|tc| tc.dims == dims && tc.dtype_in == DType::Int8 && tc.dtype_out == DType::Int32)?;
    Some(atom(tc, device, layouts))
}

/// The atom of the tensor core `tc` with the operand layouts `[a, b, c]`.
fn atom(tc: &TensorCore, device: RendererDevice, [a, b, c]: [Layout; 3]) -> MmaAtom {
    let scalar = |d: &DType| d.scalar().expect("a scalar operand dtype");
    MmaAtom {
        m: tc.dims.1 as u32,
        n: tc.dims.0 as u32,
        k: tc.dims.2 as u32,
        a,
        b,
        c,
        dtype_in: scalar(&tc.dtype_in),
        dtype_out: scalar(&tc.dtype_out),
        emit: AtomEmit::Wmma(Box::new(metadata(tc, device))),
    }
}

fn is_half(dtype: &DType) -> bool {
    matches!(dtype.scalar(), Some(ScalarDType::BFloat16 | ScalarDType::Float16))
}

/// A device as the planner and the lowering see it: its declared facts and
/// its measured costs.
#[derive(Clone, Debug)]
pub struct Device {
    pub target: Target,
    pub costs: Costs,
}

impl Device {
    /// Whether a relayout across lanes takes the lane exchange whatever the
    /// costs: on a target whose matrix atom for `dtype` cannot feed a
    /// product from its accumulator (RDNA3's probabilities), so that the
    /// shared memory a kernel declares is its config's alone
    /// ([`crate::kernels::attention::FaCfg::smem_bytes`]).
    pub fn pins_exchanges(&self, dtype: ScalarDType) -> bool {
        self.target.geometry_of(dtype).is_some_and(|atom| !atom.accumulator_feeds(self.target.wave))
    }
}

impl Costs {
    /// The waves a SIMD needs to hide a dependent chain of 16-bit steps,
    /// one at least; one where nothing measured their lone latency.
    pub fn hide(&self) -> f64 {
        if self.step > 0.0 && self.step_lone > 0.0 { (self.step_lone / self.step).max(1.0) } else { 1.0 }
    }

    /// One pipeline trip's fixed overhead over a ring `stages` deep that
    /// `fill` fills, `unroll`ed or not: a ring of one slot pays its barrier
    /// pair, a rolled register-staged ring of two recomputes its slot
    /// offsets every trip; a `cp.async` ring's offsets cost alike either way.
    pub fn trip(&self, fill: Fill, stages: usize, unroll: bool) -> f64 {
        match stages {
            ..=1 => self.trip_one,
            _ if !unroll && fill == Fill::Staged => self.trip_rolled,
            _ => self.trip,
        }
    }

    /// What one block-trip over a ring `stages` deep adds to its SM's time
    /// with `blocks` blocks at once, whose trip with the SM full costs
    /// `trip`: a lone block's trip ([`Self::trip_lone`],
    /// [`Self::trip_one_lone`]) over the blocks to the [`TRIP_HIDING`]
    /// power, never under `trip` (which stands in where the lone trip is
    /// unmeasured).
    pub fn trip_at(&self, stages: usize, trip: f64, blocks: usize) -> f64 {
        let lone = if stages <= 1 { self.trip_one_lone } else { self.trip_lone };
        trip.max(lone / (blocks.max(1) as f64).powi(TRIP_HIDING))
    }

    /// The power of the blocks an SM runs at once by which they hide one
    /// another's wait for a ring's loads, per block-trip: the power by which
    /// the trip probes' `full` blocks of a full SM hid a lone block's trip
    /// (`trip_lone / trip = full^power`; the one-slot pair where the ring is
    /// a `serial` one-slot `cp.async` one), a lone block's trip being that
    /// same wait at the barrier for its slot's loads. At least one: a round
    /// of resident blocks waits at least once; one where the lone trip is
    /// unmeasured.
    pub fn wait_hiding(&self, serial: bool, full: usize) -> f64 {
        let (lone, trip) = if serial { (self.trip_one_lone, self.trip_one) } else { (self.trip_lone, self.trip) };
        if trip <= 0.0 || lone <= trip || full <= 1 {
            return 1.0;
        }
        ((lone / trip).ln() / (full as f64).ln()).max(1.0)
    }
}

/// Model: the power of the blocks an SM runs at once by which a lone
/// block's trip overhead shrinks per block-trip: the blocks overlap one
/// another's waits and share out what a round still waits (`tk_bench trips` measures it).
pub(crate) const TRIP_HIDING: i32 = 2;

const fn sm(major: u8, minor: u8) -> GpuArch {
    GpuArch::Cuda(CudaArch { major, minor })
}

/// A driver's name for a card as the tune store spells it: its words in
/// lower case joined by `-`, the vendor's dropped (`NVIDIA H200 NVL` is
/// `h200-nvl`).
pub fn model_of(name: &str) -> String {
    let name = name.to_ascii_lowercase();
    let words = name.split(|c: char| !c.is_ascii_alphanumeric()).filter(|w| !w.is_empty());
    words.filter(|w| !matches!(*w, "nvidia" | "geforce")).collect::<Vec<_>>().join("-")
}

/// Cards as a device query reports them: name, architecture, SMs (CUs), dies
/// (CDNA's XCDs) and the driver's name for it ([`Target::model`]) where a
/// driver names it.
pub const CARDS: [(&str, GpuArch, u32, u32, Option<&str>); 11] = [
    ("rtx3060", sm(8, 6), 28, 1, Some("rtx-3060")),
    ("h100-pcie", sm(9, 0), 114, 1, Some("h100-pcie")),
    ("h100-sxm", sm(9, 0), 132, 1, Some("h100-80gb-hbm3")),
    ("h200-sxm", sm(9, 0), 132, 1, Some("h200")),
    ("h200-nvl", sm(9, 0), 132, 1, Some("h200-nvl")),
    ("rtx5070", sm(12, 0), 48, 1, Some("rtx-5070")),
    ("rtx5090", sm(12, 0), 170, 1, Some("rtx-5090")),
    ("mi300x", GpuArch::Amd(AmdArch::Gfx942), 304, 8, None),
    ("mi355x", GpuArch::Amd(AmdArch::Gfx950), 256, 8, None),
    ("rx9070xt", GpuArch::Amd(AmdArch::Gfx1201), 64, 1, None),
    ("strix-halo", GpuArch::Amd(AmdArch::Gfx1151), 40, 1, None),
];

/// The CUDA sm_86 target of the development machine's RTX 3060 (28 SMs):
/// the host tests' fixture.
#[cfg(test)]
pub fn sm86() -> Target {
    Target::card("rtx3060").expect("a listed card")
}
