//! From a tile program to a pre-linearized Svod program: fence the author's
//! shared-memory effects, expand the schedule template, give every register
//! tile a layout, then emit the instruction list in program order.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use snafu::{ResultExt, Snafu, ensure};
use svod_codegen::Renderer;
use svod_codegen::llvm::Location;
use svod_dtype::{AmdArch, DType, DeviceSpec, GpuArch};
use svod_ir::{Op, UOp, ops};

use crate::atoms::{Core, Device, Target, TargetArch};
use crate::ir::*;
use crate::layouts;
use crate::schedule;

pub mod bulk;
pub mod emit;
pub mod listing;
mod scopes;
pub mod sync;

#[derive(Debug, Snafu)]
pub enum Error {
    #[snafu(display("layout inference: {source}"))]
    Layout { source: layouts::Error },
    #[snafu(display("{what} is not lowered yet"))]
    Unsupported { what: String },
    #[snafu(display("program assembly: {source}"))]
    Program { source: svod_ir::Error },
    #[snafu(display("{warps} warps over a grid of {grid}: the grid takes them all, or whole grids run on their own"))]
    Grid { warps: u32, grid: u32 },
    #[snafu(display("rendering {name}: {source}"))]
    Render {
        name: String,
        #[snafu(source(from(svod_codegen::Error, Box::new)))]
        source: Box<svod_codegen::Error>,
    },
    #[snafu(display("the SOURCE of {name}: {source}"))]
    Source {
        name: String,
        #[snafu(source(from(svod_device::Error, Box::new)))]
        source: Box<svod_device::Error>,
    },
    #[snafu(display("{what} is a block barrier under a branch on the warp, which some warps skip"))]
    DivergentBarrier { what: &'static str },
    #[snafu(display("{name} emits {instructions} instructions, past the {most} a kernel may"))]
    TooLarge { name: String, instructions: usize, most: usize },
    #[snafu(display("{name} counts to {extent}, past the i32 a range, grid or variable holds"))]
    ExtentPastI32 { name: String, extent: i64 },
    #[snafu(display("a view of {name} reaches elements {from}..{to}, which holds {held}"))]
    SharedPast { name: String, from: i64, to: i64, held: usize },
    #[snafu(display("tile {value} of {defined} is read in {used}, which its definition does not dominate"))]
    Escaped { value: usize, defined: &'static str, used: &'static str },
}

pub type Result<T, E = Error> = std::result::Result<T, E>;

/// What the lowering is given beside the program: the target and its
/// costs, and the matrix instruction products issue on. The warp grid and
/// each ring's schedule are the program's own ([`Program::warp_grid`],
/// [`Pipeline`]).
#[derive(Clone, Debug)]
pub struct Lowering {
    /// The target and what its primitives cost: the costs decide each
    /// product's orientation and how a tile is re-held.
    pub device: Device,
    /// On the warpgroup atom ([`crate::atoms::GroupMmaAtom`]) the grid's
    /// rows are warpgroups of four warps, shared operands are read through
    /// descriptors (over the swizzled rows) and never loaded into registers.
    pub core: Core,
    /// Stamp the statements' cycles into the program's last parameter ([`crate::trace`]).
    pub trace: bool,
}

impl Lowering {
    /// `device`'s warp-level core.
    pub fn new(device: &Device) -> Self {
        Self { device: device.clone(), core: Core::Warp, trace: false }
    }
}

pub struct Lowered {
    pub program: Arc<UOp>,
    /// The instruction list `program` holds (its LINEAR stage).
    pub linear: Arc<UOp>,
    /// The tile program as emitted: laid, with every register value's layout.
    pub tile: Program<Laid>,
    /// Its rolled ranges, which [`Lowered::text`] hints, and each
    /// instruction's location ([`Self::locations`]).
    pub marks: emit::Marks,
}

/// `params` are the flat buffer UOps in `prog.params()` order (placeholders on
/// the graph path, `UOp::param`s on the direct one).
pub fn lower(mut prog: Program, lowering: &Lowering, params: Vec<Arc<UOp>>, device: DeviceSpec) -> Result<Lowered> {
    // An input is never stored to ([`crate::build::Kernel::input`]), which the backend may know.
    let params = params
        .iter()
        .zip(&prog.params)
        .map(|(u, p)| if p.kind == ParamKind::In { u.with_readonly() } else { u.clone() })
        .collect();
    let grid = prog.warp_grid.count();
    let lone = prog.walk().any(|(_, s)| matches!(s, Stmt::Warps { .. }));
    ensure!(prog.warps.is_multiple_of(grid) && (prog.warps == grid || lone), GridSnafu { warps: prog.warps, grid });
    scopes::check(&prog)?;
    within_shared(&prog)?;
    let target = &lowering.device.target;
    check_packed_operands(&prog, target, lowering.core)?;
    materialize_operands(&mut prog, target, lowering.core);
    sync::insert_barriers(&mut prog)?;
    let prog = schedule::expand(prog, target.fill, lowering.core, target.sync);
    let laid = layouts::infer(prog, &lowering.device, lowering.core).context(LayoutSnafu)?;
    let (program, linear, marks) = emit::emit(&laid, lowering, params, device)?;
    Ok(Lowered { program, linear, tile: laid, marks })
}

/// Every shared view within its allocation wherever its offset is bounded,
/// a loop's induction over its trips and a pipeline's slot over its ring:
/// a ring that holds fewer slots than its pipeline runs is refused here, not
/// read past on the device.
fn within_shared(prog: &Program) -> Result<()> {
    let mut ranges = std::collections::HashMap::new();
    for (_, stmt) in prog.walk() {
        let trips = |extent| prog.bounds(extent, &|iv| ranges.get(&iv).copied()).filter(|&(_, hi)| hi > 0);
        match stmt {
            Stmt::Loop(l) => {
                let start = prog.bounds(l.start, &|iv| ranges.get(&iv).copied());
                if let (Some((lo, hi)), Some((_, n))) = (start, trips(l.extent)) {
                    ranges.insert(l.iv, (lo, hi + n - 1));
                }
            }
            Stmt::Pipeline(p) => {
                if let Some((_, n)) = trips(p.extent) {
                    ranges.extend([(p.produce.step, (0, n - 1)), (p.consume.step, (0, n - 1))]);
                }
                let last = p.schedule.stages() as i64 - 1;
                ranges.extend([(p.produce.slot, (0, last)), (p.consume.slot, (0, last))]);
            }
            _ => {}
        }
    }
    for v in &prog.values {
        let Place::Smem { alloc, offset } = v.place else { continue };
        let a = &prog.smem[alloc.index()];
        let held = a.elems * a.dtype.bytes() / v.dtype.bytes();
        if let Some((from, hi)) = prog.bounds(offset, &|iv| ranges.get(&iv).copied()) {
            let to = hi + v.shape.elems() as i64;
            ensure!(from >= 0 && to <= held as i64, SharedPastSnafu { name: a.name.clone(), from, to, held });
        }
    }
    Ok(())
}

/// `prog` lowered for its lowering's target alone, its parameters declared
/// flat in their order: what a launch of a lowered body on the target's
/// device emits, with no graph and no device. A plain launch numbers them
/// `[out, ins...]` instead ([`crate::launch::graph_launch`]).
pub fn standalone(prog: Program, lowering: &Lowering) -> Result<Lowered> {
    let params =
        prog.params.iter().enumerate().map(|(i, p)| UOp::param(i, p.elems, DType::Scalar(p.dtype), None)).collect();
    lower(prog, lowering, params, standalone_device(lowering))
}

/// The first device of `lowering`'s target, which a [`standalone`] program
/// is lowered for.
pub(crate) fn standalone_device(lowering: &Lowering) -> DeviceSpec {
    match lowering.device.target.arch {
        TargetArch::Gpu(GpuArch::Cuda(_)) => DeviceSpec::cuda(0),
        TargetArch::Gpu(GpuArch::Amd(_)) => DeviceSpec::amd(0),
        TargetArch::Gpu(GpuArch::Metal(_)) => DeviceSpec::metal(0),
        TargetArch::Cpu(c) => DeviceSpec::cpu_node(c.numa_node as usize),
    }
}

/// The LLVM text of `prog` [`standalone`] ([`Lowered::text`]).
pub fn render(prog: Program, lowering: &Lowering) -> Result<String> {
    standalone(prog, lowering)?.text(&lowering.device.target)
}

impl Lowered {
    /// The instructions the program emitted (within
    /// [`Target::most_instructions`]).
    pub fn instructions(&self) -> usize {
        self.linear.op().sources().len()
    }

    /// The LLVM text of the program for `target`: what the backend's
    /// compiler is handed. Metal renders C, which has no text here.
    pub fn text(&self, target: &Target) -> Result<String> {
        let renderer = match target.arch {
            TargetArch::Gpu(GpuArch::Cuda(arch)) => svod_cuda::nvptx_renderer(arch),
            TargetArch::Gpu(GpuArch::Amd(arch)) => svod_amd::amd_renderer(arch),
            TargetArch::Cpu(_) => svod_codegen::llvm::LlvmTextRenderer::new(),
            TargetArch::Gpu(GpuArch::Metal(_)) => return UnsupportedSnafu { what: "Metal's LLVM text" }.fail(),
        }
        .rolled(self.marks.rolled.iter().copied());
        if svod_schedule::spec::spec_enabled() {
            let nodes = self.linear.op().sources();
            svod_schedule::spec::type_verify_list(&nodes, &svod_schedule::spec::spec_program()).expect("a valid list");
        }
        let name = &self.tile.name;
        Ok(renderer.render(&self.linear, Some(name)).context(RenderSnafu { name })?.code)
    }

    /// `kernel.tk`: one line per statement of [`Self::tile`] ([`listing::listing`]).
    pub fn listing(&self) -> String {
        listing::listing(&self.tile)
    }

    /// Each instruction's statement (its line in [`Self::listing`]) and
    /// unroll copy (the column, from 1; 0 outside an unrolled loop). One the
    /// statements did not list themselves (an operand the assembly listed
    /// before its user: a stack, a cast, a shuffle built in an expression)
    /// takes its first user's.
    pub fn locations(&self) -> HashMap<u64, Location> {
        let mut at: HashMap<u64, Location> = HashMap::with_capacity(self.marks.located.len());
        for &(id, location) in &self.marks.located {
            at.entry(id).or_insert(location);
        }
        let given: HashSet<u64> = at.keys().copied().collect();
        // Users follow their operands: walked backward, an earlier user overwrites a later one's.
        for u in self.linear.op().sources().iter().rev() {
            let Some(&location) = at.get(&u.id) else { continue };
            for src in u.op().sources().iter().filter(|s| !given.contains(&s.id)) {
                at.insert(src.id, location);
            }
        }
        at
    }

    /// The PROGRAM an AMD device of `arch` compiles: its SOURCE stage
    /// rendered here, by the device's renderer with a line table over
    /// [`Self::listing`] and the listing itself as `kernel.tk`'s DWARF 5
    /// source ([`svod_amd::LocatedAmd`]). The pipeline mints the
    /// stage ([`do_render`](svod_codegen::program_pipeline::do_render)), with
    /// the checks a device's render runs, and a device handed the PROGRAM
    /// renders nothing. The line table is not meant to change the code; a
    /// sweep over every tk kernel checks that (`a_line_table_leaves_every_kernel_alone`).
    pub fn source(&self, arch: AmdArch) -> Result<Arc<UOp>> {
        let Op::Program(ops::Program { info, .. }) = self.program.op() else { unreachable!("emit returns a PROGRAM") };
        let renderer = svod_amd::LocatedAmd::new(info.target, arch, self.locations(), self.listing());
        let rendered = svod_codegen::program_pipeline::do_render(&self.program, &renderer);
        Ok(rendered.context(SourceSnafu { name: &self.tile.name })?.0)
    }
}

/// Reject `Place::Global { packed: true, .. }` operands on MMAs whose chosen
/// atom cannot consume pre-packed panels directly (preventing silent misreads
/// or `unreachable!()` panics during emission).
fn check_packed_operands(prog: &Program, target: &Target, core: Core) -> Result<()> {
    for (_, stmt) in prog.walk() {
        let Stmt::Let { dst, op: TileOp::Mma { a, b, a_t, b_t, .. } } = stmt else { continue };
        let a_packed = matches!(prog.value(*a).place, Place::Global { packed: true, .. });
        let b_packed = matches!(prog.value(*b).place, Place::Global { packed: true, .. });
        if !a_packed && !b_packed {
            continue;
        }
        let va = prog.value(*a).dtype;
        let vd = prog.value(*dst).dtype;
        let c_shape = prog.value(*dst).shape;
        let k = if *a_t { prog.value(*a).shape.rows } else { prog.value(*a).shape.cols };
        let ok = a_packed
            && b_packed
            && target
                .mma_on(core, va, vd)
                .is_some_and(|atom| atom.reads_packed_global(prog.warp_grid, c_shape, k, *a_t, *b_t));
        ensure!(ok, UnsupportedSnafu { what: "pre-packed global MMA operands on this target or tile" });
    }
    Ok(())
}

/// An `Mma` reads registers: a shared or global operand becomes an explicit
/// load into a fresh register tile just before it, so the inference gives
/// that tile the operand layout and the emitter sees one copy op. A
/// warpgroup product ([`Core::Group`]) or CPU 2D matrix atom reads shared
/// operands in place; only explicitly pre-packed global panel views
/// (`Place::Global { packed: true, .. }`) are left unmaterialized when the
/// chosen atom supports them ([`crate::atoms::MmaAtom::reads_packed_global`]).
pub(crate) fn materialize_operands(prog: &mut Program, target: &Target, core: Core) {
    let body = std::mem::take(&mut prog.body);
    prog.body = materialize_block(prog, body, Scope::Block, target, core);
}

fn materialize_block(prog: &mut Program, block: Block, scope: Scope, target: &Target, core: Core) -> Block {
    let mut out = Vec::with_capacity(block.0.len());
    for mut stmt in block.0 {
        match &mut stmt {
            Stmt::Let { dst, op: TileOp::Mma { a, b, a_t, b_t, .. } } => {
                let va = prog.value(*a).dtype;
                let vd = prog.value(*dst).dtype;
                let c_shape = prog.value(*dst).shape;
                let k = if *a_t { prog.value(*a).shape.rows } else { prog.value(*a).shape.cols };
                let atom = target.mma_on(core, va, vd);
                let reads_smem = core == Core::Group || atom.is_some_and(crate::atoms::MmaAtom::reads_smem);
                let reads_packed_global = matches!(prog.value(*a).place, Place::Global { packed: true, .. })
                    && matches!(prog.value(*b).place, Place::Global { packed: true, .. })
                    && atom.is_some_and(|atom| atom.reads_packed_global(prog.warp_grid, c_shape, k, *a_t, *b_t));
                for operand in [a, b] {
                    let place = &prog.value(*operand).place;
                    let keep = *place == Place::Reg
                        || (reads_smem && matches!(place, Place::Smem { .. }))
                        || (reads_packed_global && matches!(place, Place::Global { packed: true, .. }));
                    if !keep {
                        let Value { dtype, shape, .. } = prog.value(*operand).clone();
                        prog.values.push(Value { dtype, shape, place: Place::Reg });
                        let tmp = ValId(prog.values.len() as u32 - 1);
                        out.push(Stmt::Copy { dst: tmp, src: *operand, mode: CopyMode::Sync, scope });
                        *operand = tmp;
                    }
                }
            }
            nested => {
                let scope = if matches!(nested, Stmt::Warps { .. }) { Scope::Warp } else { scope };
                for b in nested.blocks_mut() {
                    *b = materialize_block(prog, std::mem::take(b), scope, target, core);
                }
            }
        }
        out.push(stmt);
    }
    Block(out)
}
