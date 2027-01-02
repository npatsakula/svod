//! Statement-by-statement emission into a pre-linearized instruction list.
//! Register tiles are per-thread register buffers addressed by register
//! index; every statement's instructions are listed in program order, so no
//! toposort decides anything.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use smallvec::smallvec;
use svod_codegen::llvm::Location;
use svod_cuda::nvptx::ops::{shared_address, warp_barrier};
use svod_cuda::nvptx::smem::{
    bulk_store_wait, bulk_tensor_load, bulk_tensor_store, cp_async_commit, cp_async_wait, map_address, mbarrier_arrive,
    mbarrier_arrive_expect, mbarrier_init, mbarrier_wait, proxy_fence,
};
use svod_cuda::nvptx::wgmma;
use svod_dtype::{AddrSpace, DType, DeviceSpec, ScalarDType};
use svod_ir::{AxisId, AxisType, BarrierFence, ConstValue, KernelInfo, Op, UOp};

use crate::atoms::{Core, Fill, Target};
use crate::index::*;
use crate::ir::*;
use crate::layouts::{Moves, TileLayout};
use crate::lower::{ExtentPastI32Snafu, Lowering, ProgramSnafu, Result, TooLargeSnafu, UnsupportedSnafu};
use snafu::{ResultExt, ensure};

mod address;
mod amdgpu;
mod compute;
mod copy;
pub(crate) mod cpu;
mod nvptx;
mod trace;

/// What a renderer is told of an emitted program beside its instructions.
#[derive(Debug, Default)]
pub struct Marks {
    /// The ranges the program's own schedule kept rolled (a loop whose body
    /// holds a product), which every target is hinted against unrolling
    /// further.
    pub rolled: Vec<u64>,
    /// Each listed UOp's statement and unroll copy, first first; a node
    /// hash-consed into several statements keeps its first.
    pub located: Vec<(u64, Location)>,
}

/// The laid program as a pre-linearized Svod program, the instruction list
/// it holds, and its marks.
pub fn emit(
    prog: &Program<Laid>,
    low: &Lowering,
    params: Vec<Arc<UOp>>,
    device: DeviceSpec,
) -> Result<(Arc<UOp>, Arc<UOp>, Marks)> {
    // Parameters and buffers committed up front: the assembly rebuilds none
    // of the ops reading them to commit their shapes.
    let params = params.iter().map(UOp::committed_shape).collect();
    let params = amdgpu::swizzled(params, prog, &low.device.target);
    let mut e = Emit::new(prog, low, params);
    e.prologue()?;
    e.trace_open()?;
    if low.device.target.is_single_lane() {
        e.cpu_grid_body()?;
    } else {
        e.block(&prog.body)?;
    }
    e.trace_close();
    e.list.within(&prog.name)?;
    let list = e.list.listed();
    if std::env::var_os("TK_DUMP_LIST").is_some() {
        for (i, u) in list.iter().enumerate() {
            let srcs: Vec<u64> = u.op().sources().iter().map(|s| s.id).collect();
            eprintln!("[{i:4}] id={} {:?} {:?} <- {srcs:?}", u.id, u.op().as_ref(), u.dtype());
        }
    }
    let info = KernelInfo { name: Some(prog.name.clone()), ..Default::default() };
    let (program, linear) = UOp::listed_program(info, list, device).context(ProgramSnafu)?;
    Ok((program, linear, e.marks))
}

/// The instruction list cut at the insertion point of every nesting level
/// (the kernel's, then every open loop's body and branch of an `If`): a
/// value hoisted to a level appends to its segment, a statement to the
/// last one, the innermost level's body. It holds `most` instructions at
/// most ([`crate::atoms::Target::most_instructions`]): a statement listing
/// one past that refuses the program ([`Self::within`]), so a program far
/// past the bound is given up at the statement passing it rather than
/// emitted whole and then refused.
struct Listing {
    levels: Vec<Vec<Arc<UOp>>>,
    len: usize,
    most: usize,
}

impl Listing {
    fn new(most: usize) -> Self {
        Self { levels: vec![vec![], vec![]], len: 0, most }
    }

    /// The innermost open level.
    fn level(&self) -> usize {
        self.levels.len() - 2
    }

    fn push(&mut self, u: Arc<UOp>) {
        self.levels.last_mut().expect("a body").push(u);
        self.len += 1;
    }

    fn hoist(&mut self, level: usize, u: Arc<UOp>) {
        self.levels[level].push(u);
        self.len += 1;
    }

    /// A level opens here: what follows is its body.
    fn open(&mut self) {
        self.levels.push(vec![]);
    }

    /// The innermost level closes: its body joins the level around it.
    fn close(&mut self) {
        let body = self.levels.pop().expect("an open level");
        self.levels.last_mut().expect("a body").extend(body);
    }

    /// Whether the instructions listed so far are within the bound. The one
    /// bound that refuses a program by its own size fires a log line when it
    /// does (the plan log's debug level gates it; no modeled cost reaches
    /// the emitter, so the line carries the counts alone).
    fn within(&self, name: &str) -> Result<()> {
        if self.len > self.most {
            tracing::debug!(
                target: crate::ops::PLAN,
                "bound most_instructions dropped {name} at {} instructions (the target holds {})",
                self.len,
                self.most
            );
        }
        ensure!(self.len <= self.most, TooLargeSnafu { name, instructions: self.len, most: self.most });
        Ok(())
    }

    fn listed(self) -> Vec<Arc<UOp>> {
        self.levels.concat()
    }
}

/// Ranges and grids count in `i32` on every target, whatever the width of the
/// addresses they build (a bound variable's range does by construction,
/// [`crate::build::Kernel::var`]); a count past it is refused. A count without a
/// bound is a row coordinate read from memory, in `i32` already.
fn counted(name: &str, most: Option<i64>) -> Result<()> {
    let extent = most.unwrap_or(0);
    ensure!(extent <= i32::MAX as i64, ExtentPastI32Snafu { name, extent });
    Ok(())
}

struct Emit<'a> {
    prog: &'a Program<Laid>,
    /// The width this program's scalars count in: past `i32` where a
    /// parameter's elements are.
    index: DType,
    /// The program's layouts ([`Program::layouts`]).
    lay: &'a [Option<TileLayout>],
    low: &'a Lowering,
    params: Vec<Arc<UOp>>,
    vars: HashMap<String, Arc<UOp>>,
    list: Listing,
    /// The levels of the open branches, innermost last.
    guards: Vec<usize>,
    /// Open branches on the warp of the block's scope: some warps skip them.
    divergent: usize,
    /// The level every hoisted value sits at.
    levels: HashMap<u64, usize>,
    scalars: HashMap<ScalarId, (usize, Arc<UOp>)>,
    /// Scalars over [`Scalar::Row`], memoized per row value they were taken at.
    row_scalars: HashMap<(ScalarId, u64), (usize, Arc<UOp>)>,
    /// Whether each scalar reads [`Scalar::Row`].
    row_dep: Vec<bool>,
    inductions: HashMap<ScalarId, (usize, Arc<UOp>)>,
    /// Register buffer of every register value (carried values share one).
    regs: HashMap<ValId, Arc<UOp>>,
    alias: HashMap<ValId, ValId>,
    /// The carried values of every open loop, innermost last.
    carried: Vec<Vec<Carried>>,
    /// Per open block: carried values defined in it, moved at its end.
    pending: Vec<Vec<Carried>>,
    smem: Vec<Arc<UOp>>,
    /// The tensor-map parameters of the program's bulk fills, past its
    /// buffers and variables in slot order.
    maps: Vec<(svod_ir::TensorMap, Arc<UOp>)>,
    /// A shared allocation's buffer read under another type, per pair.
    typed: HashMap<(usize, ScalarDType), Arc<UOp>>,
    scratch: HashMap<ScalarDType, (Arc<UOp>, usize)>,
    /// Dedicated 64-byte-aligned L1d packing buffers for CPU 2D matrix atoms.
    matrix_scratch: HashMap<(u8, usize), Arc<UOp>>,
    /// Values that are known to be identically zero (`TileOp::Fill(0.0)`) and
    /// skipped from materialization when consumed solely by an ARM SME MMA.
    zero_tiles: HashSet<ValId>,
    /// All loop-carried `phi` values in `prog` (never aliased by identity casts).
    phis: HashSet<ValId>,
    /// Global program-wide use count for every `ValId` across all blocks,
    /// loops, branches, and `Scalar::Any` predicates.
    uses: HashMap<ValId, usize>,
    /// Whether `prog` executes any `TileOp::Mma` (controls whether CPU vector
    /// lowering uses the matrix core's streaming width or native SIMD width).
    has_mma: bool,
    /// The lane moves of every shift, flip and deal, by their layouts.
    moves: Moves,
    /// The value every register slot last held, and the nesting depth it was
    /// stored at: the fold's window. A region closing drops the slots filled
    /// inside it, so a value is folded only where its store still reaches.
    slots: HashMap<(u64, u32), Stored>,
    lane: Arc<UOp>,
    warp: Arc<UOp>,
    tid: Arc<UOp>,
    /// The block's index along each grid axis, once taken ([`Self::block_index`]).
    blocks: [Option<Arc<UOp>>; 3],
    /// Whose threads the statement being emitted belongs to: the block's, or
    /// one warp's own inside a [`Stmt::Warps`].
    scope: Scope,
    /// The block being emitted holds a [`Sync::WaitProducts`]: its warpgroup
    /// products issue without waiting, that statement is their wait.
    async_products: bool,
    /// The products whose shared operands the generic proxy wrote last
    /// ([`crate::lower::sync::proxy_fences`]).
    fenced: HashSet<ValId>,
    /// Whether the loop being emitted holds a product, innermost last: the
    /// ranges opened over one that does are the schedule's own decision to
    /// stay rolled, carried to the renderer ([`Marks::rolled`]).
    rolling: Vec<bool>,
    range_id: usize,
    reg_slot: usize,
    local_slot: usize,
    tag: u64,
    last: Arc<UOp>,
    /// Every statement's line in the listing ([`super::listing`]), by address.
    lines: HashMap<*const Stmt<Laid>, u32>,
    /// The location of the statement being emitted, if any.
    at: Option<Location>,
    marks: Marks,
    trace: Option<trace::Tracer>,
}

/// A register-side view of a tiled value for addressing shared/global memory.
struct View {
    buf: Arc<UOp>,
    /// Where the program holds the tile; `None` for the relayout scratch,
    /// no allocation of the program: a row-major tile at its start.
    place: Option<Place>,
    shape: Shape,
    dtype: ScalarDType,
    /// Added to a shared view's offset: a warp's region of the relayout
    /// scratch inside a [`Stmt::Warps`].
    region: Option<Arc<UOp>>,
}

/// What a register slot last held: the stored value, and the listing depth
/// (open regions) at which the store listed it.
struct Stored {
    value: Arc<UOp>,
    depth: usize,
}

/// A register's coordinate in its tile: the part the lane and warp decide,
/// and the constant the register adds to each dimension.
struct Coord {
    row: Arc<UOp>,
    col: Arc<UOp>,
    dr: i64,
    dc: i64,
}

impl Coord {
    fn plain(row: Arc<UOp>, col: Arc<UOp>) -> Self {
        Self { row, col, dr: 0, dc: 0 }
    }

    /// The coordinate with its constant added.
    fn full(&self) -> (Arc<UOp>, Arc<UOp>) {
        let shift = |v: &Arc<UOp>, d: i64| if d == 0 { v.clone() } else { add(v, &c32(d)) };
        (shift(&self.row, self.dr), shift(&self.col, self.dc))
    }
}

impl<'a> Emit<'a> {
    fn new(prog: &'a Program<Laid>, low: &'a Lowering, params: Vec<Arc<UOp>>) -> Self {
        let index = prog.index.dtype();
        let (tid, lane, warp) = if low.device.target.is_single_lane() {
            (c32(0), c32(0), c32(0))
        } else {
            let threads = prog.warps * low.device.target.wave;
            let tid = UOp::special_dtype(c32(threads as i64), "lidx0".to_string(), DType::Int32);
            let wave = c32(low.device.target.wave as i64);
            let lane = tid.try_cmod(&wave).expect("lane");
            let warp = tid.try_cdiv(&wave).expect("warp");
            (tid, lane, warp)
        };
        // `init` starts in place; `next` is moved into `phi` at the end of
        // every iteration (a body may read `phi` after computing `next`). A
        // value that starts several loops starts none in place: each copies
        // it in ([`Self::loop_`]).
        // A loop's `init` may share `phi`'s register buffer in place only when
        // that `init` has no other uses anywhere in the program (otherwise
        // mutating `phi` inside the loop would clobber a value still read in
        // the loop body, after the loop, or by another loop).
        let mut uses: HashMap<ValId, usize> = HashMap::new();
        let mut phis = HashSet::new();
        for s in &prog.scalars {
            if let Scalar::Any(v) = *s {
                *uses.entry(v).or_default() += 1;
            }
        }
        for (_, stmt) in prog.walk() {
            match stmt {
                Stmt::Let { op, .. } => {
                    for v in op.srcs() {
                        *uses.entry(v).or_default() += 1;
                    }
                }
                Stmt::Copy { src, .. } => {
                    *uses.entry(*src).or_default() += 1;
                }
                Stmt::Loop(l) => {
                    for c in &l.carried {
                        phis.insert(c.phi);
                        *uses.entry(c.init).or_default() += 1;
                        *uses.entry(c.next).or_default() += 1;
                    }
                }
                Stmt::If { results, .. } => {
                    for &(_, t, e) in results {
                        *uses.entry(t).or_default() += 1;
                        if let Some(e) = e {
                            *uses.entry(e).or_default() += 1;
                        }
                    }
                }
                Stmt::Warps { .. } | Stmt::Sync(_) => {}
                Stmt::Pipeline(never) => match *never {},
            }
        }
        // Collect each value's defining loop scope and whether it is the target
        // of an aliasing identity op (`Relayout` or same-dtype `Cast`), so a
        // loop's `init` aliases `phi` ONLY when defined in the exact same
        // enclosing loop scope (no intervening `Stmt::Loop`) and never targeted
        // by an aliasing op.
        #[allow(clippy::type_complexity)]
        fn collect_defs<'p>(
            block: &'p Block<Laid>,
            cur_loop: Option<usize>,
            next_loop: &mut usize,
            prog: &'p Program<Laid>,
            def_loop: &mut HashMap<ValId, Option<usize>>,
            aliasing_dsts: &mut HashSet<ValId>,
            loops: &mut Vec<(Option<usize>, &'p Loop<Laid>)>,
        ) {
            for stmt in &block.0 {
                match stmt {
                    Stmt::Let { dst, op } => {
                        def_loop.insert(*dst, cur_loop);
                        match op {
                            TileOp::Relayout { .. } => {
                                aliasing_dsts.insert(*dst);
                            }
                            TileOp::Cast { src, to, .. } if prog.value(*src).dtype == *to => {
                                aliasing_dsts.insert(*dst);
                            }
                            _ => {}
                        }
                    }
                    Stmt::Copy { dst, src, .. } => {
                        def_loop.insert(*dst, cur_loop);
                        if prog.value(*dst).tier() == Tier::Reg && prog.value(*src).tier() == Tier::Reg {
                            aliasing_dsts.insert(*dst);
                        }
                    }
                    Stmt::If { then, otherwise, results, .. } => {
                        for &(dst, ..) in results {
                            def_loop.insert(dst, cur_loop);
                        }
                        collect_defs(then, cur_loop, next_loop, prog, def_loop, aliasing_dsts, loops);
                        collect_defs(otherwise, cur_loop, next_loop, prog, def_loop, aliasing_dsts, loops);
                    }
                    Stmt::Warps { body } => {
                        collect_defs(body, cur_loop, next_loop, prog, def_loop, aliasing_dsts, loops);
                    }
                    Stmt::Loop(l) => {
                        let loop_id = *next_loop;
                        *next_loop += 1;
                        loops.push((cur_loop, l));
                        for c in &l.carried {
                            def_loop.insert(c.phi, Some(loop_id));
                        }
                        collect_defs(&l.body, Some(loop_id), next_loop, prog, def_loop, aliasing_dsts, loops);
                    }
                    Stmt::Sync(_) => {}
                    Stmt::Pipeline(never) => match *never {},
                }
            }
        }
        fn block_uses_val(prog: &Program<Laid>, stmts: &[Stmt<Laid>], target: ValId) -> bool {
            stmts.iter().any(|s| stmt_uses_val(prog, s, target))
        }
        fn stmt_uses_val(prog: &Program<Laid>, stmt: &Stmt<Laid>, target: ValId) -> bool {
            match stmt {
                Stmt::Let { op, .. } => op.srcs().into_iter().any(|v| v == target),
                Stmt::Copy { src, .. } => *src == target,
                Stmt::Loop(l) => {
                    l.carried.iter().any(|c| c.init == target || c.next == target)
                        || block_uses_val(prog, &l.body.0, target)
                }
                Stmt::If { pred, then, otherwise, results } => {
                    matches!(*prog.scalar(*pred), Scalar::Any(v) if v == target)
                        || results.iter().any(|&(_, t, e)| t == target || e == Some(target))
                        || block_uses_val(prog, &then.0, target)
                        || block_uses_val(prog, &otherwise.0, target)
                }
                Stmt::Warps { body } => block_uses_val(prog, &body.0, target),
                Stmt::Sync(_) => false,
                Stmt::Pipeline(never) => match *never {},
            }
        }
        fn op_inplace_safe(op: &TileOp<Laid>, phi: ValId) -> bool {
            match op {
                TileOp::Fill(_)
                | TileOp::Splat(_)
                | TileOp::Coord(_)
                | TileOp::Unary { .. }
                | TileOp::MulAdd { .. }
                | TileOp::Where { .. }
                | TileOp::Move { .. } => true,
                TileOp::Binary { b, f, .. } => *f != BinaryOp::Scale || *b != phi,
                TileOp::Mma { a, b, .. } => *a != phi && *b != phi,
                TileOp::Cast { src, .. }
                | TileOp::Reduce { src, .. }
                | TileOp::Transpose { src }
                | TileOp::Shift { src, .. }
                | TileOp::Flip { src, .. }
                | TileOp::Deal { src, .. }
                | TileOp::Relayout { src } => *src != phi,
            }
        }

        let mut def_loop = HashMap::new();
        let mut aliasing_dsts = HashSet::new();
        let mut loops = Vec::new();
        let mut next_loop = 0usize;
        collect_defs(&prog.body, None, &mut next_loop, prog, &mut def_loop, &mut aliasing_dsts, &mut loops);

        let mut alias = HashMap::new();
        for (loop_scope, l) in loops {
            for c in &l.carried {
                if uses.get(&c.init) == Some(&1)
                    && !phis.contains(&c.init)
                    && def_loop.get(&c.init) == Some(&loop_scope)
                    && !aliasing_dsts.contains(&c.init)
                {
                    alias.insert(c.init, c.phi);
                }
                // Safely alias `c.next -> c.phi` in place when `c.next` has no
                // other uses, is defined by an in-place-safe top-level `Let` in
                // `l.body`, and `c.phi` is never read afterwards in `l.body` or
                // copied into another carried `phi`.
                if uses.get(&c.next) == Some(&1)
                    && !phis.contains(&c.next)
                    && !aliasing_dsts.contains(&c.next)
                    && !alias.contains_key(&c.next)
                    && prog.value(c.next).tier() == Tier::Reg
                    && prog.value(c.phi).tier() == Tier::Reg
                    && prog.value(c.next).dtype == prog.value(c.phi).dtype
                    && prog.layouts[c.next.index()] == prog.layouts[c.phi.index()]
                    && !l.carried.iter().any(|other| other.next == c.phi)
                    && let Some((def_idx, op)) = l.body.0.iter().enumerate().find_map(|(idx, s)| match s {
                        Stmt::Let { dst, op } if *dst == c.next => Some((idx, op)),
                        _ => None,
                    })
                    && op_inplace_safe(op, c.phi)
                    && !block_uses_val(prog, &l.body.0[def_idx + 1..], c.phi)
                {
                    alias.insert(c.next, c.phi);
                }
            }
        }
        let mut row_dep = vec![None; prog.scalars.len()];
        for id in 0..prog.scalars.len() {
            reads_row(prog, ScalarId(id as u32), &mut row_dep);
        }
        let has_mma = prog.walk().any(|(_, s)| matches!(s, Stmt::Let { op: TileOp::Mma { .. }, .. }));
        // Decided once over the laid program: a product's fence follows what
        // the generic proxy wrote of its operands before it.
        let fenced = crate::lower::sync::proxy_fences(prog);
        Self {
            prog,
            index,
            lay: &prog.layouts,
            low,
            params,
            vars: HashMap::new(),
            list: Listing::new(low.device.target.most_instructions()),
            guards: vec![],
            divergent: 0,
            levels: HashMap::new(),
            scalars: HashMap::new(),
            row_scalars: HashMap::new(),
            row_dep: row_dep.into_iter().map(|d| d.expect("every scalar visited")).collect(),
            inductions: HashMap::new(),
            regs: HashMap::new(),
            alias,
            carried: vec![],
            pending: vec![],
            smem: vec![],
            maps: vec![],
            typed: HashMap::new(),
            scratch: HashMap::new(),
            matrix_scratch: HashMap::new(),
            zero_tiles: HashSet::new(),
            phis,
            uses,
            has_mma,
            moves: Moves::new(prog.warp_grid.count(), low.device.target.wave),
            slots: HashMap::new(),
            last: tid.clone(),
            lane,
            warp,
            tid,
            blocks: [None, None, None],
            scope: Scope::Block,
            async_products: false,
            fenced,
            rolling: vec![],
            range_id: 0,
            reg_slot: 0,
            local_slot: 0,
            tag: 0,
            lines: prog.walk().enumerate().map(|(i, (_, s))| (s as *const _, i as u32 + 1)).collect(),
            at: None,
            marks: Marks::default(),
            trace: None,
        }
    }

    fn locate(&mut self, id: u64) {
        if let Some(at) = self.at {
            self.marks.located.push((id, at));
        }
    }

    fn push(&mut self, u: Arc<UOp>) -> Arc<UOp> {
        self.locate(u.id);
        self.list.push(u.clone());
        self.levels.insert(u.id, self.level());
        self.last = u.clone();
        u
    }

    /// The nesting level a value belongs to: the deepest level among the
    /// listed values it reads (leaves and constants are level 0).
    fn level_of(&mut self, u: &Arc<UOp>) -> usize {
        if let Some(&l) = self.levels.get(&u.id) {
            return l;
        }
        match u.op() {
            Op::Const(..) | Op::Param(..) | Op::Buffer(..) | Op::DefineVar(..) | Op::VConst(..) => 0,
            _ => {
                let mut level = 0;
                for src in u.op().sources() {
                    level = level.max(self.level_of(&src));
                }
                level
            }
        }
    }

    /// List a pure value at the header of the level its inputs require, so
    /// every region that can reach those inputs can reach it too. Listed
    /// values stay where they are.
    fn hoist(&mut self, u: Arc<UOp>) -> Arc<UOp> {
        self.hoist_at(u, 0)
    }

    /// [`Self::hoist`] at level `floor` or deeper.
    fn hoist_at(&mut self, u: Arc<UOp>, floor: usize) -> Arc<UOp> {
        // Bare constants stay unlisted so `listed_program` places each one
        // before its first user rather than creating a `LinearForwardReference`
        // when a later expression folds to a constant already referenced above.
        if matches!(u.op(), Op::Const(..) | Op::VConst(..)) || self.levels.contains_key(&u.id) {
            return u;
        }
        let mut level = floor;
        for src in u.op().sources() {
            let pure = !matches!(
                src.op(),
                Op::Const(..) | Op::Param(..) | Op::Buffer(..) | Op::DefineVar(..) | Op::VConst(..)
            ) && !self.levels.contains_key(&src.id);
            if pure {
                self.hoist(src.clone());
            }
            level = level.max(self.level_of(&src));
        }
        self.locate(u.id);
        self.list.hoist(level, u.clone());
        self.levels.insert(u.id, level);
        u
    }

    fn level(&self) -> usize {
        self.list.level()
    }

    fn next_tag(&mut self) -> u64 {
        self.tag += 1;
        self.tag
    }

    fn prologue(&mut self) -> Result<()> {
        for &extent in &self.prog.grid {
            counted(&self.prog.name, self.prog.bounds(extent, &|_| None).map(|(_, hi)| hi))?;
        }
        let n = self.params.len();
        for (i, v) in self.prog.vars.iter().enumerate() {
            let p = UOp::scalar_param(n + i, Some(v.name.clone()), DType::Int32, v.min, v.max);
            let p = self.hoist(p);
            self.vars.insert(v.name.clone(), p);
        }
        if !self.low.device.target.is_single_lane() {
            self.hoist(self.tid.clone());
            self.hoist(self.lane.clone());
            self.hoist(self.warp.clone());
        }
        for (i, alloc) in self.prog.smem.iter().enumerate() {
            let buf = UOp::committed_buffer(i, alloc.elems, DType::Scalar(alloc.dtype), AddrSpace::Local);
            let buf = self.hoist(buf);
            self.smem.push(buf);
        }
        self.local_slot = self.prog.smem.len();
        Ok(())
    }

    /// Hoist `u` to level 0 unless it is a bare constant (constants are left
    /// unlisted so `listed_program` places them before their first user).
    fn hoist_value(&mut self, u: Arc<UOp>) -> Arc<UOp> {
        if matches!(u.op(), Op::Const(..) | Op::VConst(..)) { u } else { self.hoist(u) }
    }

    fn scalar(&mut self, id: ScalarId) -> (usize, Arc<UOp>) {
        self.scalar_at(id, None)
    }

    /// `id` with [`Scalar::Row`] bound to `row`. A row-dependent value is
    /// memoized per row value, so every chunk of a fill gets its own and
    /// whatever only depends on the row and the block is listed once, in the
    /// prologue.
    fn scalar_at(&mut self, id: ScalarId, row: Option<&Arc<UOp>>) -> (usize, Arc<UOp>) {
        let row = row.filter(|_| self.row_dep[id.index()]);
        let found = match row {
            Some(r) => self.row_scalars.get(&(id, r.id)),
            None => self.scalars.get(&id),
        };
        if let Some(found) = found {
            return found.clone();
        }
        let (level, u) = match self.prog.scalar(id) {
            Scalar::Row => {
                let row = row.expect("a row map is evaluated at a row").clone();
                return (self.level_of(&row), row);
            }
            // Constants have no position: an unlisted node lands before its first user.
            Scalar::Const(v) => {
                let u = UOp::const_(self.index.clone(), ConstValue::Int(*v));
                self.scalars.insert(id, (0, u.clone()));
                return (0, u);
            }
            Scalar::Var(name) => (0, self.widened(self.vars[name].clone())),
            Scalar::Special(Special::Block(axis)) => {
                let block = self.block_index(*axis as usize);
                let level = self.level_of(&block);
                (level, self.widened(block))
            }
            Scalar::Special(Special::Warp) => (0, self.widened(self.warp.clone())),
            Scalar::Induction => return self.inductions[&id].clone(),
            Scalar::Any(_) => unreachable!("a branch reads an any as its predicate, nothing else does"),
            Scalar::Bin(op, a, b) => {
                let ((la, a), (lb, b)) = (self.scalar_at(*a, row), self.scalar_at(*b, row));
                let u = match op {
                    BinOp::Add => a.try_add(&b),
                    BinOp::Sub => a.try_sub(&b),
                    BinOp::Mul => a.try_mul(&b),
                    BinOp::Div => a.try_cdiv(&b),
                    BinOp::Rem => a.try_cmod(&b),
                    BinOp::Min => minimum(&a, &b),
                    BinOp::Max => a.try_max(&b),
                    BinOp::Lt => a.try_cmplt(&b).map(|c| c.cast(self.index.clone())),
                    BinOp::Le => a.try_cmple(&b).map(|c| c.cast(self.index.clone())),
                    BinOp::Eq => a.try_cmpeq(&b).map(|c| c.cast(self.index.clone())),
                    BinOp::And => a.try_and_op(&b),
                    BinOp::Or => a.try_or_op(&b),
                };
                (la.max(lb), u.expect("a scalar"))
            }
            // The parameter is an input, so no store moves under its read; a
            // read whose index may leave the parameter stays under the
            // branches it is met in, where the index is in range.
            Scalar::Load { param, index: at } => {
                let (level, index) = self.scalar_at(*at, row);
                let buf = self.params[param.index()].clone();
                let idx = self.access(&buf, &index, 1);
                let tag = self.next_tag();
                let elems = self.prog.params[param.index()].elems as i64;
                // An induction is bounded as it is bound here: an unrolled
                // copy's trip, a peeled one.
                let bound = |iv| {
                    let (_, u) = self.inductions.get(&iv)?;
                    Some((u.vmin().try_int()?, u.vmax().try_int()?))
                };
                let inside = self.prog.bounds(*at, &bound).is_some_and(|(lo, hi)| lo >= 0 && hi < elems);
                let level = if inside { level } else { level.max(self.guards.last().copied().unwrap_or(0)) };
                let load = self.hoist_at(load_at(&idx, tag), level);
                (level, self.widened(load.cast(DType::Int32)))
            }
        };
        let u = self.hoist(u);
        match row {
            Some(r) => self.row_scalars.insert((id, r.id), (level, u.clone())),
            None => self.scalars.insert(id, (level, u.clone())),
        };
        (level, u)
    }

    /// `u` in the width this program's scalars count in.
    fn widened(&self, u: Arc<UOp>) -> Arc<UOp> {
        u.cast(self.index.clone())
    }

    fn sc(&mut self, id: ScalarId) -> Arc<UOp> {
        self.scalar(id).1
    }

    /// The block's index along grid `axis`: the hardware's, or on a target
    /// of several dies the index of the block that the hardware's linear
    /// position lands on when each die's share of the dispatch is laid end
    /// to end (the first `total % dies` dies a block more), so the blocks a
    /// kernel places next to each other (sharing a panel, a head's keys)
    /// share a die's L2.
    /// Every axis is derived at once and kept, listed in the prologue.
    fn block_index(&mut self, axis: usize) -> Arc<UOp> {
        if let Some(b) = &self.blocks[axis] {
            return b.clone();
        }
        let ends: Vec<Arc<UOp>> = (0..3).map(|a| self.scalar(self.prog.grid[a]).1).collect();
        let hw: Vec<Arc<UOp>> =
            (0..3).map(|a| UOp::special_dtype(ends[a].clone(), format!("gidx{a}"), DType::Int32)).collect();
        let dies = self.low.device.target.xcds as i64;
        let blocks = if dies > 1 {
            let linear = add(&hw[0], &mul(&ends[0], &add(&hw[1], &mul(&ends[1], &hw[2]))));
            let total = mul(&ends[0], &mul(&ends[1], &ends[2]));
            let dies_of = total.const_like(dies);
            let (base, tall) = (total.try_cdiv(&dies_of).expect("base"), total.try_cmod(&dies_of).expect("tall"));
            let (die, local) = (linear.try_cmod(&dies_of).expect("die"), linear.try_cdiv(&dies_of).expect("local"));
            // `min(die, tall)`: the dies before `tall` hold a block more.
            let extra = add(&die, &tall).try_sub(&die.try_max(&tall).expect("max")).expect("min");
            let ordered = self.hoist(add(&add(&mul(&die, &base), &extra), &local));
            let per_plane = mul(&ends[0], &ends[1]);
            [
                ordered.try_cmod(&ends[0]).expect("x"),
                ordered.try_cdiv(&ends[0]).expect("row").try_cmod(&ends[1]).expect("y"),
                ordered.try_cdiv(&per_plane).expect("z"),
            ]
        } else {
            [hw[0].clone(), hw[1].clone(), hw[2].clone()]
        };
        for (a, b) in blocks.into_iter().enumerate() {
            self.blocks[a] = Some(self.hoist(b));
        }
        self.blocks[axis].clone().expect("just taken")
    }

    /// The value of a scalar that is arithmetic over constants.
    fn constant(&self, id: ScalarId) -> Option<i64> {
        match self.prog.scalar(id) {
            Scalar::Const(v) => Some(*v),
            Scalar::Bin(op, a, b) => {
                let (a, b) = (self.constant(*a)?, self.constant(*b)?);
                match op {
                    BinOp::Add => Some(a + b),
                    BinOp::Sub => Some(a - b),
                    BinOp::Mul => Some(a * b),
                    BinOp::Min => Some(a.min(b)),
                    BinOp::Max => Some(a.max(b)),
                    BinOp::Lt => Some(i64::from(a < b)),
                    BinOp::Le => Some(i64::from(a <= b)),
                    BinOp::Eq => Some(i64::from(a == b)),
                    BinOp::Div | BinOp::Rem | BinOp::And | BinOp::Or => None,
                }
            }
            _ => None,
        }
    }

    fn layout(&self, v: ValId) -> &TileLayout {
        self.lay[v.index()].as_ref().expect("every register value has a layout")
    }

    fn value(&self, v: ValId) -> &Value {
        self.prog.value(v)
    }

    fn root(&self, v: ValId) -> ValId {
        let mut r = v;
        while let Some(&next) = self.alias.get(&r) {
            if next == r {
                break;
            }
            r = next;
        }
        r
    }

    fn reg_buf(&mut self, v: ValId) -> Arc<UOp> {
        let root = self.root(v);
        if let Some(buf) = self.regs.get(&root) {
            return buf.clone();
        }
        let regs = self.layout(root).regs() as usize;
        let dtype = DType::Scalar(self.value(root).dtype);
        let buf = UOp::committed_buffer(self.reg_slot, regs, dtype, AddrSpace::Reg);
        self.reg_slot += 1;
        let buf = self.hoist(buf);
        self.regs.insert(root, buf.clone());
        buf
    }

    /// Registers are scalar accesses (the coalescer never widens them).
    fn reg_load(&mut self, v: ValId, j: u32) -> Arc<UOp> {
        let buf = self.reg_buf(v);
        let idx = self.access(&buf, &c32(j as i64), 1);
        let tag = self.next_tag();
        self.push(load_at(&idx, tag))
    }

    fn reg_loads(&mut self, v: ValId, j: u32, w: u32) -> Vec<Arc<UOp>> {
        (0..w).map(|e| self.reg_load(v, j + e)).collect()
    }

    /// Registers `j..j + w` of `v` as one `w`-wide value (one for `w` = 1):
    /// a fragment read whole, so a loop carries it as one vector and the
    /// backend keeps it in the core's register file (gfx942's AGPRs) instead
    /// of moving each element through a vector register every trip.
    fn reg_load_vec(&mut self, v: ValId, j: u32, w: u32) -> Arc<UOp> {
        if w == 1 {
            return self.reg_load(v, j);
        }
        let buf = self.reg_buf(v);
        let idx = self.access(&buf, &c32(j as i64), w);
        let tag = self.next_tag();
        self.push(load_at(&idx, tag))
    }

    /// The `w`-wide `val` stored whole to registers `j..j + w` of `v`.
    fn reg_store_vec(&mut self, v: ValId, j: u32, w: u32, val: Arc<UOp>) {
        if w == 1 {
            return self.reg_store(v, j, vec![val]);
        }
        let buf = self.reg_buf(v);
        let idx = self.access(&buf, &c32(j as i64), w);
        self.push(idx.store(val.clone()));
        self.filled(&buf, j, (0..w as usize).map(|e| elem(&val, e, w as usize)));
    }

    fn reg_store(&mut self, v: ValId, j: u32, vals: Vec<Arc<UOp>>) {
        let buf = self.reg_buf(v);
        let depth = self.list.levels.len();
        for (e, val) in vals.into_iter().enumerate() {
            let idx = self.access(&buf, &c32(j as i64 + e as i64), 1);
            self.push(store_at(&idx, vec![val.clone()]));
            self.slots.insert((buf.id, j + e as u32), Stored { value: val, depth });
        }
    }

    /// Registers `j..j + w` of `v` as one `w`-wide value, where the slots were
    /// all filled from one visible wide value — the value itself where its
    /// lanes land in order, else one shuffle of it — else the scalar loads
    /// stacked. This is the whole of the wide-load fold: an extract chain
    /// (`elem(load, k)`) stored to the slots and consumed right here folds
    /// back to the load, so the register buffer is written and never read for
    /// this consumer; a slot filled any other way (a lane move, a select, a
    /// re-store) keeps the loads, and SLP stays the backstop under them.
    fn stacked(&mut self, v: ValId, j: u32, w: u32) -> Arc<UOp> {
        if w == 1 {
            return self.reg_load(v, j);
        }
        /// The lane each slot of a fold reads: one shared source and its index.
        type Lanes = Vec<(Arc<UOp>, u32)>;
        let buf = self.reg_buf(v);
        let lanes: Option<Lanes> = (0..w)
            .map(|e| {
                let stored = self.slots.get(&(buf.id, j + e))?;
                let (src, lane) = lane_of(&stored.value)?;
                Some((src.clone(), lane))
            })
            .collect();
        if let Some(lanes) = lanes
            && w > 1
            && lanes.iter().all(|(src, _)| Arc::ptr_eq(src, &lanes[0].0))
        {
            let mask: smallvec::SmallVec<[u32; 8]> = lanes.iter().map(|(_, lane)| *lane).collect();
            // One shuffle a use: the tag keeps two stacks over one source in
            // sibling regions two nodes, each listed where it is used.
            let tag = self.next_tag();
            return UOp::shuffle(lanes[0].0.clone(), mask).rtag(Some(smallvec![tag as usize]));
        }
        UOp::stack(self.reg_loads(v, j, w).into_iter().collect())
    }

    /// Record registers `j..j + w` of `v` as holding `vals`.
    fn filled(&mut self, buf: &Arc<UOp>, j: u32, vals: impl Iterator<Item = Arc<UOp>>) {
        let depth = self.list.levels.len();
        for (e, val) in vals.enumerate() {
            self.slots.insert((buf.id, j + e as u32), Stored { value: val, depth });
        }
    }

    /// Native f32 vector lanes for this program on CPU: uses the matrix core's
    /// streaming lane width only when the program contains an MMA, else the
    /// CPU's non-streaming architectural SIMD lane width.
    pub(super) fn cpu_vec_lanes(&self) -> Option<u32> {
        let target = &self.low.device.target;
        if self.has_mma {
            target.cpu_vec_lanes_on(self.low.core)
        } else {
            target.cpu_info().map(crate::atoms::CpuTargetInfo::vec_lanes)
        }
    }

    /// Preferred contiguous memory access width in bytes for this target and program.
    pub(super) fn access_bytes(&self) -> u32 {
        let target = &self.low.device.target;
        if self.has_mma {
            target.cpu_access_bytes_on(self.low.core).unwrap_or(16)
        } else {
            target.cpu_info().map_or(16, |c| u32::from(c.simd_bytes).clamp(4, 64))
        }
    }

    /// Vector width for moving a carried register tile: fragment width on GPU,
    /// capped at native SIMD vector lanes on CPU so accumulators stay in SIMD
    /// registers without oversized `<64 x f32>` loads/stores.
    fn carried_vec_width(&self, v: ValId) -> u32 {
        let w = self.layout(v).frag_regs().max(1);
        match self.cpu_vec_lanes() {
            Some(cap) => w.min(cap.max(1)),
            None => w,
        }
    }

    /// Move carried register tile `src -> dst` in vector chunks of width `w`.
    fn move_carried(&mut self, dst: ValId, src: ValId) {
        if self.try_cpu_move_carried(dst, src) {
            return;
        }
        let regs = self.layout(dst).regs();
        let w = self.carried_vec_width(dst);
        for j in (0..regs).step_by(w as usize) {
            let x = self.reg_load_vec(src, j, w);
            self.reg_store_vec(dst, j, w, x);
        }
    }

    fn block(&mut self, block: &Block<Laid>) -> Result<()> {
        self.pending.push(vec![]);
        let waited = block.waits_products();
        let outer = std::mem::replace(&mut self.async_products, waited);
        let stmts = &block.0;
        let mut i = 0;
        while i < stmts.len() {
            if let Some(step) = self.try_cpu_block_peephole(stmts, i)? {
                i += step;
                continue;
            }
            self.stmt(&stmts[i])?;
            self.list.within(&self.prog.name)?;
            i += 1;
        }
        self.trace_flush();
        self.async_products = outer;
        // A carried tile moves a fragment at a time, as the products read
        // it, so the backend carries vectors and never unpacks them.
        for c in self.pending.pop().expect("the block just opened") {
            self.move_carried(c.phi, c.next);
        }
        Ok(())
    }

    fn stmt(&mut self, stmt: &Stmt<Laid>) -> Result<()> {
        let line = self.lines[&(stmt as *const _)];
        let column = self.at.map_or(0, |at| at.column);
        let outer = self.at.replace(Location { line, column });
        let lone = !crate::trace::shared(stmt, self.async_products);
        if lone {
            self.trace_flush();
        }
        let out = self.stmt_inner(stmt);
        if matches!(stmt, Stmt::Let { .. } | Stmt::Copy { .. } | Stmt::Sync(_)) {
            self.trace_after(line, lone);
        }
        self.at = outer;
        out
    }

    fn stmt_inner(&mut self, stmt: &Stmt<Laid>) -> Result<()> {
        match stmt {
            Stmt::Let { dst, op } => {
                self.let_(*dst, op)?;
                self.advance(*dst);
                Ok(())
            }
            Stmt::Copy { dst, src, mode, scope } => {
                self.copy(*dst, *src, *mode, *scope)?;
                self.advance(*dst);
                Ok(())
            }
            Stmt::Loop(l) => self.loop_(l),
            Stmt::Pipeline(never) => match *never {},
            Stmt::Warps { body } => {
                let outer = std::mem::replace(&mut self.scope, Scope::Warp);
                let out = self.block(body);
                self.scope = outer;
                out
            }
            Stmt::If { pred, then, otherwise, results } => {
                let divergent = usize::from(self.scope == Scope::Block && self.prog.varies_by_warp(*pred));
                let (cond, not) = if let Scalar::Any(v) = *self.prog.scalar(*pred) {
                    // Listed here, after the tile it reads, never hoisted.
                    let cond = self.vote_any(v);
                    (cond.clone(), self.push(cond.not()))
                } else {
                    let pred = self.sc(*pred);
                    // Listed like any scalar: a compare left to its first user
                    // would land inside whichever branch meets it first and not
                    // reach a later `if` on the same predicate outside it.
                    let cond = self.hoist(pred.try_cmpne(&pred.const_like(0)).expect("predicate"));
                    (cond.clone(), self.hoist(cond.not()))
                };
                self.divergent += divergent;
                // A branch ends in its merges: the moves of the results whose
                // source it computed, the last thing it does.
                let merge = |e: &mut Self, srcs: Vec<Option<ValId>>| -> Result<()> {
                    for (&(dst, ..), src) in results.iter().zip(srcs) {
                        let Some(src) = src else { continue };
                        e.let_(dst, &TileOp::Move { src })?;
                        e.advance(dst);
                    }
                    Ok(())
                };
                let then_srcs: Vec<Option<ValId>> = results.iter().map(|&(_, t, ..)| Some(t)).collect();
                let else_srcs: Vec<Option<ValId>> = results.iter().map(|&(.., e)| e).collect();
                for (branch, cond, merges) in [(then, cond, then_srcs), (otherwise, not, else_srcs)] {
                    if branch.0.is_empty() && merges.iter().all(Option::is_none) {
                        continue;
                    }
                    let tag = self.next_tag();
                    let if_ = self.push(UOp::if_(cond, smallvec![]).rtag(Some(smallvec![tag as usize])));
                    self.list.open();
                    self.guards.push(self.level());
                    self.block(branch)?;
                    merge(self, merges)?;
                    let level = self.guards.pop().expect("the branch just opened");
                    self.list.close();
                    let open = self.list.levels.len();
                    self.slots.retain(|_, s| s.depth <= open);
                    // What was listed under the branch is out of reach past it.
                    self.scalars.retain(|_, (l, _)| *l < level);
                    self.row_scalars.retain(|_, (l, _)| *l < level);
                    self.push(UOp::endif(if_));
                }
                self.divergent -= divergent;
                Ok(())
            }
            Stmt::Sync(sync) => self.sync(*sync),
        }
    }

    /// A rolled loop, or `unroll` copies of the body per iteration followed by
    /// a rolled remainder (skipped when a constant extent divides evenly).
    /// Whether any statement of `block`, at any depth, is a product.
    fn holds_product(block: &Block<Laid>) -> bool {
        block.walk().any(|(_, s)| matches!(s, Stmt::Let { op: TileOp::Mma { .. }, .. }))
    }

    fn loop_(&mut self, l: &Loop<Laid>) -> Result<()> {
        self.rolling.push(Self::holds_product(&l.body));
        let out = self.loop_inner(l);
        self.rolling.pop();
        out
    }

    fn loop_inner(&mut self, l: &Loop<Laid>) -> Result<()> {
        let copied: Vec<Carried> =
            l.carried.iter().filter(|c| self.root(c.init) != self.root(c.phi)).copied().collect();
        for c in copied {
            self.move_carried(c.phi, c.init);
        }
        // Invalidate any pre-loop slot-fold cache entries on carried `phi`
        // buffers before entering the loop so `stacked(phi)` never folds a
        // pre-loop `init` store across iterations.
        for c in &l.carried {
            if self.value(c.phi).tier() == Tier::Reg {
                let phi_buf = self.reg_buf(c.phi);
                self.slots.retain(|&(id, _), _| id != phi_buf.id);
            }
        }
        let (start, mut extent) = (self.sc(l.start), self.sc(l.extent));
        // An extent below zero runs no trip, as the interpreter runs none: a
        // range's end is unsigned to the backend, so where the bounds say it
        // may fall below zero (a share of steps past the last) it is floored.
        let bound = |iv| {
            let (_, u) = self.inductions.get(&iv)?;
            Some((u.vmin().try_int()?, u.vmax().try_int()?))
        };
        let bounds = self.prog.bounds(l.extent, &bound);
        counted(&self.prog.name, bounds.map(|(_, hi)| hi))?;
        if bounds.is_some_and(|(lo, _)| lo < 0) {
            extent = self.hoist(extent.try_max(&extent.const_like(0)).expect("a floored extent"));
        }
        let u = l.unroll.max(1) as i64;
        let constant = self.constant(l.extent);
        if u == 1 {
            return self.loop_rolled(l, extent, |_, range| add(&start, &range));
        }
        let main = self.hoist(extent.try_cdiv(&extent.const_like(u)).expect("trips"));
        let rem = self.hoist(extent.try_cmod(&extent.const_like(u)).expect("remainder"));
        if constant.is_none_or(|e| e / u > 0) {
            self.loop_unrolled(l, main.clone(), u)?;
        }
        if constant.is_none_or(|e| e % u != 0) {
            let base = self.hoist(add(&start, &mul(&main, &main.const_like(u))));
            self.loop_rolled(l, rem, move |_, range| add(&base, &range))?;
        }
        Ok(())
    }

    fn open_range(&mut self, end: Arc<UOp>) -> Arc<UOp> {
        let range = UOp::range_axis_dtype(end, AxisId::Renumbered(self.range_id), AxisType::Loop, DType::Int32);
        self.range_id += 1;
        if self.rolling.last() == Some(&true) {
            self.marks.rolled.push(range.id);
        }
        let range = self.push(range);
        self.list.open();
        // The induction variable belongs to the level it opens.
        self.levels.insert(range.id, self.level());
        range
    }

    fn open_unrollable_range(&mut self, end: Arc<UOp>) -> Arc<UOp> {
        let range = UOp::range_axis_dtype(end, AxisId::Renumbered(self.range_id), AxisType::Loop, DType::Int32);
        self.range_id += 1;
        let range = self.push(range);
        self.list.open();
        self.levels.insert(range.id, self.level());
        range
    }

    fn close_range(&mut self, range: Arc<UOp>) {
        self.list.close();
        let open = self.list.levels.len();
        self.slots.retain(|_, s| s.depth <= open);
        let end = self.last.clone().end(smallvec![range]);
        self.push(end);
    }

    /// Bind the induction variable for one copy of a body: memoized scalars
    /// of this level or deeper were computed for the previous binding.
    fn bind(&mut self, iv: ScalarId, level: usize, value: Arc<UOp>) {
        let value = self.hoist(self.widened(value));
        self.levels.insert(value.id, level);
        self.inductions.insert(iv, (level, value));
        self.scalars.retain(|_, (l, _)| *l < level);
        self.row_scalars.retain(|_, (l, _)| *l < level);
    }

    /// One iteration's body; a carried value's move into its `phi` is
    /// scheduled for the end of the block that defines its `next` (see
    /// [`Self::advance`]).
    fn body(&mut self, l: &Loop<Laid>) -> Result<()> {
        self.carried.push(l.carried.clone());
        self.block(&l.body)?;
        self.carried.pop();
        Ok(())
    }

    /// After the statement defining `v`: if `v` is the `next` of an open loop,
    /// schedule its move into that loop's `phi` for the end of the block that
    /// defines it (so the body may still read `phi`, and a guarded body moves
    /// only on the iterations that run the guard).
    fn advance(&mut self, v: ValId) {
        let moves: Vec<Carried> = self
            .carried
            .iter()
            .flatten()
            .filter(|c| c.next == v && self.root(c.next) != self.root(c.phi))
            .copied()
            .collect();
        self.pending.last_mut().expect("an open block").extend(moves);
    }

    fn loop_rolled(
        &mut self,
        l: &Loop<Laid>,
        end: Arc<UOp>,
        iv: impl Fn(&mut Self, Arc<UOp>) -> Arc<UOp>,
    ) -> Result<()> {
        let range = self.open_range(end);
        let level = self.level();
        let value = iv(self, range.clone());
        self.bind(l.iv, level, value);
        self.body(l)?;
        self.close_range(range);
        Ok(())
    }

    fn loop_unrolled(&mut self, l: &Loop<Laid>, trips: Arc<UOp>, u: i64) -> Result<()> {
        let start = self.sc(l.start);
        let range = self.open_range(trips);
        let level = self.level();
        let wide_range = self.widened(range.clone());
        let base = add(&start, &mul(&wide_range, &wide_range.const_like(u)));
        let outer = self.at;
        for copy in 0..u {
            // Column: the copy among the innermost unrolled loop's, from 1.
            self.at = outer.map(|at| Location { column: copy as u32 + 1, ..at });
            self.bind(l.iv, level, add(&base, &base.const_like(copy)));
            self.body(l)?;
        }
        self.at = outer;
        self.close_range(range);
        Ok(())
    }

    fn sync(&mut self, sync: Sync) -> Result<()> {
        let target = &self.low.device.target;
        if target.is_single_lane() {
            return Ok(());
        }
        let u = match sync {
            // A tk barrier orders shared memory only (`Sync::Barrier`).
            Sync::Barrier { scope: Scope::Block } => {
                let tag = self.next_tag();
                self.last.clone().fenced_barrier(smallvec![], BarrierFence::Local).rtag(Some(smallvec![tag as usize]))
            }
            Sync::Barrier { scope: Scope::Warp } if target.sync.warp_barrier => warp_barrier(&self.last),
            Sync::Barrier { scope: Scope::Warp } => return Ok(()),
            Sync::Arrive if target.sync.split_barrier => {
                let tag = self.next_tag();
                amdgpu::barrier_signal(&self.last).rtag(Some(smallvec![tag as usize]))
            }
            Sync::Await if target.sync.split_barrier => {
                let tag = self.next_tag();
                amdgpu::barrier_wait(&self.last).rtag(Some(smallvec![tag as usize]))
            }
            // Unsplit, the whole barrier waits where the second half does.
            Sync::Arrive => return Ok(()),
            Sync::Await => return self.sync(Sync::Barrier { scope: Scope::Block }),
            Sync::CommitAsync if target.fill == Fill::CpAsync => cp_async_commit(smallvec![]),
            Sync::WaitAsync { pending } if target.fill == Fill::CpAsync => cp_async_wait(pending, smallvec![]),
            // Without `cp.async` the copies were synchronous: nothing to wait for.
            Sync::CommitAsync | Sync::WaitAsync { .. } => return Ok(()),
            Sync::Fence if target.sync.commit_fence => amdgpu::sched_barrier(&self.last),
            Sync::Fence => return Ok(()),
            // After the last of this thread's shared stores, in every thread;
            // the block barrier the sync pass lands after it orders every
            // fence before the one thread's bulk copy.
            Sync::ProxyFence if target.sync.slot_barrier => proxy_fence(&self.last),
            Sync::ProxyFence => return Ok(()),
            Sync::WaitProducts { pending } if self.low.core == Core::Group => wgmma::wait(pending),
            Sync::WaitProducts { .. } => return Ok(()),
            Sync::Prio { level } if target.sync.priority => amdgpu::setprio(level),
            Sync::Prio { .. } => return Ok(()),
            Sync::SlotInit { bar } if target.sync.slot_barrier => {
                let bar = self.slot_bar(bar);
                return self.elected(mbarrier_init(&bar, 1));
            }
            Sync::SlotArrive { bar, bytes } if target.sync.slot_barrier => {
                let bar = self.slot_bar(bar);
                return self.elected(mbarrier_arrive_expect(&bar, bytes));
            }
            Sync::SlotWait { bar, phase } if target.sync.slot_barrier => {
                let (bar, phase) = (self.slot_bar(bar), self.sc(phase));
                mbarrier_wait(&bar, &phase.cast(DType::Int32))
            }
            Sync::SlotOpen { bar } if target.sync.slot_barrier => {
                let (bar, warps) = (self.slot_bar(bar), self.prog.warps);
                return self.elected(mbarrier_init(&bar, warps));
            }
            // A warp's lanes read in step: its first arrives for them all.
            Sync::SlotLeave { bar } if target.sync.slot_barrier => {
                let (arrive, first) = (mbarrier_arrive(&self.slot_bar(bar)), self.lane.clone());
                return self.only(first, vec![arrive]);
            }
            Sync::SlotVacant { bar, phase } if target.sync.slot_barrier => {
                let (bar, phase) = (self.slot_bar(bar), self.sc(phase));
                return self.elected(mbarrier_wait(&bar, &phase.cast(DType::Int32)));
            }
            Sync::SlotInit { .. }
            | Sync::SlotArrive { .. }
            | Sync::SlotWait { .. }
            | Sync::SlotOpen { .. }
            | Sync::SlotLeave { .. }
            | Sync::SlotVacant { .. } => return Ok(()),
        };
        self.push(u);
        Ok(())
    }

    /// The tensor-map parameter of `map`, one per distinct map, its address
    /// for the bulk copies listed with it: a parameter's, so the prologue's.
    fn tensor_map(&mut self, map: svod_ir::TensorMap) -> Arc<UOp> {
        if let Some((_, param)) = self.maps.iter().find(|(known, _)| *known == map) {
            return param.clone();
        }
        let slot = self.params.len() + self.prog.vars.len() + self.maps.len();
        let param = self.hoist(UOp::tensor_map_param(slot, map.clone()));
        self.hoist(map_address(&param));
        self.maps.push((map, param.clone()));
        param
    }

    /// The barrier object `bar` names, its shared address listed where the
    /// object's inputs live: one node a slot, read by every asm naming it
    /// (the arrive, each copy completing on it, the wait), so listed ahead
    /// of the branches that elect a thread or guard a trip, none of which
    /// dominates its siblings.
    fn slot_bar(&mut self, bar: SlotBar) -> Arc<UOp> {
        let slot = self.sc(bar.slot);
        let bars = self.smem[bar.bars.index()].clone();
        let object = self.access(&bars, &slot, 1);
        self.hoist(shared_address(&object));
        object
    }

    /// `u` on the block's first thread alone.
    fn elected(&mut self, u: Arc<UOp>) -> Result<()> {
        self.elected_all(vec![u])
    }

    /// `us` in order on the block's first thread alone.
    fn elected_all(&mut self, us: Vec<Arc<UOp>>) -> Result<()> {
        self.only(self.tid.clone(), us)
    }

    /// `us` in order on the threads whose `index` is zero.
    fn only(&mut self, index: Arc<UOp>, us: Vec<Arc<UOp>>) -> Result<()> {
        // Hoisted: every election compares the thread, and a compare left under a branch dominates no later one.
        let first = self.hoist(index.try_cmpeq(&c32(0)).expect("thread compare"));
        let tag = self.next_tag();
        let if_ = self.push(UOp::if_(first, smallvec![]).rtag(Some(smallvec![tag as usize])));
        for u in us {
            self.push(u);
        }
        self.push(UOp::endif(if_));
        Ok(())
    }
}

/// The block that hardware position `linear` of `total` runs on a target of
/// `dies` dies, each taking every `dies`th block of a dispatch: the dies'
/// shares laid end to end (the first `total % dies` dies hold a block more),
/// so a die runs a contiguous range of the kernel's block order.
#[cfg(test)]
pub(crate) fn die_order(linear: u64, total: u64, dies: u64) -> u64 {
    let (base, tall) = (total / dies, total % dies);
    let (die, local) = (linear % dies, linear / dies);
    die * base + die.min(tall) + local
}

/// `min(x, y)`, which the IR has no node for: `-max(-x, -y)`. A float's is
/// exact at infinities and NaN-ignoring as `max` is. An integer's range is
/// exact, `[min(x₀, y₀), min(x₁, y₁)]`, where `x + y - max(x, y)` loses the
/// correlation of its terms; its negation wraps, so a side of `i32::MIN`
/// yields the other side. Only a scalar read from memory can hold
/// `i32::MIN`, a length no valid input has: every other operand is a size, a
/// coordinate or a variable in its range.
pub(crate) fn minimum(x: &Arc<UOp>, y: &Arc<UOp>) -> svod_ir::Result<Arc<UOp>> {
    Ok(x.neg().try_max(&y.neg())?.neg())
}

/// The lane `u` reads of one vector value, where `u` is an extract of one
/// (`elem`): the value and the lane's index.
fn lane_of(u: &Arc<UOp>) -> Option<(&Arc<UOp>, u32)> {
    let Op::Index(svod_ir::ops::Index { buffer, indices }) = u.op() else { return None };
    let [index] = indices.as_slice() else { return None };
    let Op::Const(value) = index.op() else { return None };
    Some((buffer, u32::try_from(value.0.try_int()?).ok()?))
}

/// Whether scalar `id` is a multiple of `m` whatever its inputs.
fn multiple_of(prog: &Program<Laid>, id: ScalarId, m: i64) -> bool {
    match prog.scalar(id) {
        Scalar::Const(v) => v % m == 0,
        Scalar::Bin(BinOp::Add | BinOp::Sub | BinOp::Min | BinOp::Max, a, b) => {
            multiple_of(prog, *a, m) && multiple_of(prog, *b, m)
        }
        Scalar::Bin(BinOp::Mul, a, b) => multiple_of(prog, *a, m) || multiple_of(prog, *b, m),
        _ => false,
    }
}

/// Whether scalar `id` reads [`Scalar::Row`], memoized in `memo`.
fn reads_row(prog: &Program<Laid>, id: ScalarId, memo: &mut Vec<Option<bool>>) -> bool {
    if let Some(known) = memo[id.index()] {
        return known;
    }
    let dep = match prog.scalar(id) {
        Scalar::Row => true,
        Scalar::Bin(_, a, b) => reads_row(prog, *a, memo) | reads_row(prog, *b, memo),
        Scalar::Load { index, .. } => reads_row(prog, *index, memo),
        Scalar::Const(_) | Scalar::Var(_) | Scalar::Special(_) | Scalar::Induction | Scalar::Any(_) => false,
    };
    memo[id.index()] = Some(dep);
    dep
}
