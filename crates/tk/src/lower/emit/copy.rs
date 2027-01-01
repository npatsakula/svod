//! Copies between the tiers: fills of shared memory, register loads from
//! shared and global memory, stores, and relayouts between register layouts.

use svod_codegen::llvm::common::ldt;
use svod_cuda::nvptx::smem::{cp_async_16, cp_async_16_zfill};
use svod_dtype::GpuArch;
use svod_ir::ConstValue;

use crate::atoms::TargetArch;
use crate::layout as frag;
use crate::layouts::{Move, Pick, Relayout};
use crate::lower::DivergentBarrierSnafu;
use snafu::OptionExt;

use super::*;

impl Emit<'_> {
    pub(super) fn copy(&mut self, dst: ValId, src: ValId, mode: CopyMode, scope: Scope) -> Result<()> {
        if let Place::Global { param, .. } = self.value(dst).place
            && self.prog.params[param.index()].kind == ParamKind::Accum
        {
            return self.atomic_add_regs(dst, src, scope);
        }
        match (self.value(dst).tier(), self.value(src).tier()) {
            (Tier::Smem, Tier::Global) => self.fill(dst, src, mode, scope),
            (Tier::Reg, Tier::Smem) => self.gather(dst, src),
            (Tier::Reg, Tier::Global) => self.load_regs(dst, src, mode),
            (Tier::Smem | Tier::Global, Tier::Reg) => self.store_regs(dst, src),
            (Tier::Global, Tier::Smem) => self.store_bulk(dst, src),
            (Tier::Global, Tier::Global) if matches!(mode, CopyMode::Pack(_)) => {
                let CopyMode::Pack(role) = mode else { unreachable!() };
                self.cpu_pack_panel(dst, src, role)
            }
            (Tier::Reg, Tier::Reg) => self.relayout(dst, src),
            (d, s) => UnsupportedSnafu { what: format!("a {s:?} → {d:?} copy") }.fail(),
        }
    }

    /// The warps a register tile is spread over: the lowering's grid, which
    /// key warps sharing a block's tiles are not part of.
    pub(super) fn grid_warps(&self) -> u32 {
        self.prog.warp_grid.count()
    }

    /// Global → shared, every thread of the copy's scope (the block's, or
    /// one warp's own) moving 16-byte chunks.
    pub(super) fn fill(&mut self, dst: ValId, src: ValId, mode: CopyMode, scope: Scope) -> Result<()> {
        if let CopyMode::Bulk { bar } = mode {
            return self.fill_bulk(dst, src, bar);
        }
        let (d, s) = (self.view(dst), self.view(src));
        let chunk = 16 / d.dtype.bytes() as i64;
        let cols = d.shape.cols as i64;
        let (warps, tid) = match scope {
            Scope::Block => (self.prog.warps, self.tid.clone()),
            Scope::Warp => (1, self.lane.clone()),
        };
        let threads = (warps * self.low.device.target.wave) as i64;
        let chunks = d.shape.rows as i64 * cols / chunk;
        snafu::ensure!(
            crate::layouts::fills_in_chunks(d.shape, d.dtype.bytes(), threads as usize),
            UnsupportedSnafu { what: format!("a {}×{} fill by {threads} threads", d.shape.rows, cols) }
        );
        snafu::ensure!(self.along(&d).0 == Axis::Col, UnsupportedSnafu { what: "a chunk fill of a column-major tile" });
        let Some(Place::Global { stride, bounds, .. }) = &s.place else { unreachable!() };
        snafu::ensure!(
            matches!(self.prog.scalar(stride[1]), Scalar::Const(1)),
            UnsupportedSnafu { what: "a fill from a column-strided view" }
        );
        let bounds = *bounds;
        if self.try_cpu_fill_chunks(&d, &s, cols, bounds, threads) {
            return Ok(());
        }
        let cpr = cols / chunk;
        for t in 0..chunks / threads {
            let c = add(&tid, &c32(t * threads));
            let (row, cc) = (c.try_cdiv(&c32(cpr)).expect("row"), c.try_cmod(&c32(cpr)).expect("chunk"));
            let (row, col) = (self.hoist(row), self.hoist(mul(&cc, &c32(chunk))));
            // Rows past a bound address the last valid one (the first, under
            // an empty bound) and land as zeros (below); the consumer masks.
            let src_row = match bounds[0] {
                Some(b) => {
                    let bound = self.sc(b);
                    let last = bound
                        .try_sub(&bound.const_like(1))
                        .expect("bound")
                        .try_max(&bound.const_like(0))
                        .expect("floor");
                    let over = row.try_cmplt(&last).expect("cmp");
                    self.hoist(UOp::try_where(over, self.widened(row.clone()), last).expect("clamp"))
                }
                None => row.clone(),
            };
            let (src_off, _) = self.address(&s, &Coord::plain(src_row, col.clone()));
            // A plain view's fill lands a row past its bound, and a chunk
            // starting past a column bound, as zeros from element 0 of the
            // operand, as a gathered row outside its map does; the row gate
            // is taken at the unclamped row, the address's own being always
            // true at the clamped one.
            let gate = self.inside(&s, &Coord::plain(row.clone(), col.clone()));
            let src_off = match &gate {
                Some(g) => {
                    let zero = src_off.const_like(0);
                    self.hoist(UOp::try_where(g.clone(), src_off, zero).expect("safe offset"))
                }
                None => src_off,
            };
            let (hi_row, hi_col) = (row.clone(), col.clone());
            let (dst_off, _) = self.address(&d, &Coord::plain(row, col));
            if mode == CopyMode::Async && self.low.device.target.fill == Fill::CpAsync {
                let (dst, src) = (self.access(&d.buf, &dst_off, 1), self.access(&s.buf, &src_off, 1));
                match gate {
                    Some(g) => {
                        let bytes = self.hoist(UOp::try_where(g, c32(16), c32(0)).expect("source size"));
                        self.push(cp_async_16_zfill(&dst, &src, &bytes))
                    }
                    None => self.push(cp_async_16(&dst, &src)),
                };
            } else {
                let v = self.mem_load(&s.buf, &src_off, chunk as u32, None);
                let v = match gate {
                    Some(g) => self.zeroed(&g, v),
                    None => v,
                };
                let vals: Vec<_> = (0..chunk as usize).map(|e| elem(&v, e, chunk as usize)).collect();
                if self.halves(&d).is_some() {
                    let half = chunk as usize / 2;
                    let (hi_off, _) = self.address(&d, &Coord::plain(hi_row, add(&hi_col, &c32(half as i64))));
                    self.mem_store(&d.buf, &dst_off, vals[..half].to_vec());
                    self.mem_store(&d.buf, &hi_off, vals[half..].to_vec());
                } else {
                    self.mem_store(&d.buf, &dst_off, vals);
                }
            }
        }
        Ok(())
    }

    /// Global → shared in bulk: the block's first thread issues one bulk
    /// copy a panel of the tile ([`crate::lower::bulk::frame`]), addressed
    /// by the tile's column and row in the parameter, completing on `bar`.
    fn fill_bulk(&mut self, dst: ValId, src: ValId, bar: SlotBar) -> Result<()> {
        let frame = crate::lower::bulk::frame(self.prog, self.low.core, dst, src)
            .map_err(|why| UnsupportedSnafu { what: format!("a bulk fill of a view where {why}") }.build())?;
        let bar = self.slot_bar(bar);
        let (map, buffer, panels) = self.bulk_panels(&frame, dst, src)?;
        let copies = panels.iter().map(|(shared, at)| bulk_tensor_load(shared, &bar, &map, [&at[0], &at[1]], &buffer));
        self.elected_all(copies.collect())
    }

    /// Shared → global, the whole tile one thread's bulk copies, complete
    /// before the next statement. No fence among them: the statement before
    /// the copy authors it for every thread ([`crate::build::Kernel::flush`]),
    /// ahead of the barrier the sync pass lands.
    fn store_bulk(&mut self, dst: ValId, src: ValId) -> Result<()> {
        let frame = crate::lower::bulk::stored(self.prog, self.low.core, dst, src)
            .map_err(|why| UnsupportedSnafu { what: format!("a bulk store into a view where {why}") }.build())?;
        let (map, _, panels) = self.bulk_panels(&frame, src, dst)?;
        // The output is written through its map: the statement names it.
        let d = self.view(dst);
        let (first, _) = self.address(&d, &Coord::plain(c32(0), c32(0)));
        let written = self.access(&d.buf, &first, 1);
        self.hoist(written.clone());
        let mut copies = vec![];
        for (shared, at) in &panels {
            copies.push(bulk_tensor_store(shared, &map, [&at[0], &at[1]], &written));
        }
        copies.push(bulk_store_wait(copies.last().expect("a copy")));
        self.elected_all(copies)
    }

    /// The tensor map and parameter of the bulk copy `frame` between shared
    /// tile `shared` and global view `global`, and each panel's shared
    /// address with its column and row in the tensor. The tile is row-major
    /// without exchanged halves by [`crate::layouts::infer`]'s rule for a
    /// tile a bulk copy moves, and a target without slot barriers expands
    /// none: the refusal guards that, nothing more.
    #[allow(clippy::type_complexity)]
    fn bulk_panels(
        &mut self,
        frame: &crate::lower::bulk::Frame,
        shared: ValId,
        global: ValId,
    ) -> Result<(Arc<UOp>, Arc<UOp>, Vec<(Arc<UOp>, [Arc<UOp>; 2])>)> {
        let (d, s) = (self.view(shared), self.view(global));
        snafu::ensure!(
            self.low.device.target.sync.slot_barrier && self.along(&d).0 == Axis::Col && self.halves(&d).is_none(),
            UnsupportedSnafu { what: "a bulk copy of other than a row-major tile on a target with slot barriers" }
        );
        let Some(Place::Global { param, offset, .. }) = &s.place else { unreachable!("a global view") };
        let (_, offset) = self.scalar(*offset);
        let row = offset.const_like(frame.row as i64);
        let x = self.hoist(offset.try_cmod(&row).expect("column").cast(DType::Int32));
        let y = self.hoist(offset.try_cdiv(&row).expect("row").cast(DType::Int32));
        // The kernel numbers its buffers as the launch hands them, which is
        // the program's parameter order only standalone.
        let buffer = self.params[param.index()].clone();
        let base = buffer.base();
        let Op::Param(svod_ir::ops::Param { arg, .. }) = base.op() else { unreachable!("a parameter") };
        let panel = i64::from(frame.map.tile[0]);
        let map = self.tensor_map(svod_ir::TensorMap { buffer: arg.slot, ..frame.map.clone() });
        let panels = (0..frame.panels as i64)
            .map(|p| {
                let (at, _) = self.address(&d, &Coord::plain(c32(0), c32(p * panel)));
                let to = self.access(&d.buf, &at, 1);
                // The panel's shared address, listed where the panel's offset
                // lives: every copy of the tile reads it, under its own election.
                self.hoist(shared_address(&to));
                let x = self.hoist(add(&x, &c32(p * panel)));
                (to, [x, y.clone()])
            })
            .collect();
        Ok((map, buffer, panels))
    }

    /// Shared → registers under the destination's layout: `ldmatrix.x4` per
    /// 16×16 block of 16-bit elements (16×32 of 8-bit ones, untransposed)
    /// when the layout is a register permutation of what it produces, else
    /// vector loads per register run.
    pub(super) fn gather(&mut self, dst: ValId, src: ValId) -> Result<()> {
        let l = self.layout(dst).clone();
        let s = self.view(src);
        let [sub_r, sub_c] = l.sub_shape();
        // `ldmatrix` reads 16-byte memory rows: a row-major tile only.
        let rows = self.along(&s).0 == Axis::Col;
        let bytes = s.dtype.bytes() as u32;
        let cols = 16 * 2 / bytes;
        if self.low.device.target.ldmatrix && rows && matches!(bytes, 1 | 2) && sub_r % 16 == 0 && sub_c % cols == 0 {
            let forms: &[bool] = if bytes == 2 { &[false, true] } else { &[false] };
            for &trans in forms {
                let frag = if bytes == 2 { frag::ldmatrix_x4(trans) } else { frag::ldmatrix_x4_bytes() };
                let produced = TileLayout { frag, reps: [sub_r / 16, sub_c / cols], warps: l.warps.clone() };
                if let Some(perm) = l.as_permutation_of(&produced, self.grid_warps(), self.low.device.target.wave) {
                    return self.ldmatrix_gather(dst, &s, &l, trans, &perm);
                }
            }
        }
        self.gather_view(dst, &s)
    }

    /// Global → registers: past a plain bound the load is gated; a gathered
    /// row outside its map reads element 0 and one select zeroes the run.
    /// Where the target loads transposed, [`Self::tr_load_regs`] takes over.
    /// The register half of a fill ([`CopyMode::Staged`])
    /// reads as the kernel's fills read: where those are `cp.async.cg`
    /// copies, its 16-byte runs load at L2 only, bypassing L1 as the copies
    /// do; under register staging, as plain loads.
    pub(super) fn load_regs(&mut self, dst: ValId, src: ValId, mode: CopyMode) -> Result<()> {
        let l = self.layout(dst).clone();
        let s = self.view(src);
        if let Some(perm) = self.transposing(&l, &s) {
            return self.tr_load_regs(dst, &s, &l, &perm);
        }
        let gathered = matches!(s.place, Some(Place::Global { rows: Some(_), .. }));
        let l2_only = mode == CopyMode::Staged && self.low.device.target.fill == Fill::CpAsync;
        if self.try_cpu_load_regs(dst, &s, &l, l2_only) {
            return Ok(());
        }
        let ragged = |w: u32| match &s.place {
            Some(Place::Global { bounds: [_, Some(b)], .. }) => {
                self.along(&s).0 == Axis::Col && !multiple_of(self.prog, *b, i64::from(w))
            }
            _ => false,
        };
        let runs: Vec<(u32, u32)> = self
            .runs(&l, &s)
            .into_iter()
            .flat_map(|(j, w)| if w > 1 && ragged(w) { (j..j + w).map(|e| (e, 1)).collect() } else { vec![(j, w)] })
            .collect();
        for (j, w) in runs {
            let c = self.coord(&l, j);
            let (off, gate) = self.address(&s, &c);
            if l2_only && w as usize * s.dtype.bytes() == 16 {
                let vals = self.load_l2_only(&s, off, gate, w as usize);
                self.reg_store(dst, j, vals);
                continue;
            }
            let v = match gate {
                Some(g) if gathered => {
                    let zero = off.const_like(0);
                    let safe = self.hoist(UOp::try_where(g.clone(), off, zero).expect("safe offset"));
                    let v = self.mem_load(&s.buf, &safe, w, None);
                    self.zeroed(&g, v)
                }
                gate => self.mem_load(&s.buf, &off, w, gate.as_ref()),
            };
            let vals = (0..w as usize).map(|e| elem(&v, e, w as usize)).collect();
            self.reg_store(dst, j, vals);
        }
        Ok(())
    }

    /// The register permutation under which `l` is what transposing 16×16
    /// loads leave a row-major 16-bit `view` in, where the target has them
    /// and a column bound ends a 16-byte run, which such a load reads whole.
    pub(super) fn transposing(&self, l: &TileLayout, view: &View) -> Option<Vec<u32>> {
        let [sub_r, sub_c] = l.sub_shape();
        let Some(Place::Global { bounds, period: None, .. }) = view.place else { return None };
        let runs = bounds[1].is_none_or(|b| multiple_of(self.prog, b, 16 / view.dtype.bytes() as i64));
        let global = self.along(view) == (Axis::Col, true) && runs;
        if !self.low.device.target.tr_load || !global || view.dtype.bytes() != 2 || sub_r % 16 != 0 || sub_c % 16 != 0 {
            return None;
        }
        let produced =
            TileLayout { frag: frag::global_tr_b128(), reps: [sub_r / 16, sub_c / 16], warps: l.warps.clone() };
        l.as_permutation_of(&produced, self.grid_warps(), self.low.device.target.wave)
    }

    /// Registers → memory in the runs [`Self::runs`] gives, gated by the
    /// view's bounds; a run that a column bound may end inside (one not
    /// known to be a multiple of its width) is stored element by element,
    /// each gated, so nothing past the bound is written.
    pub(super) fn store_regs(&mut self, dst: ValId, src: ValId) -> Result<()> {
        let l = self.layout(src).clone();
        let d = self.view(dst);
        if self.try_cpu_store_regs(&d, src, &l) {
            return Ok(());
        }
        let ragged = |w: u32| match &d.place {
            Some(Place::Global { bounds: [_, Some(b)], .. }) => {
                self.along(&d).0 == Axis::Col && !multiple_of(self.prog, *b, i64::from(w))
            }
            _ => false,
        };
        let runs: Vec<(u32, u32)> = self
            .runs(&l, &d)
            .into_iter()
            .flat_map(|(j, w)| if w > 1 && ragged(w) { (j..j + w).map(|e| (e, 1)).collect() } else { vec![(j, w)] })
            .collect();
        for (j, w) in runs {
            let c = self.coord(&l, j);
            let (off, gate) = self.address(&d, &c);
            let val = self.stacked(src, j, w);
            match gate {
                Some(gate) => {
                    let tag = self.next_tag();
                    let if_ = self.push(UOp::if_(gate, smallvec![]).rtag(Some(smallvec![tag as usize])));
                    self.mem_store_wide(&d.buf, &off, w, val);
                    self.push(UOp::endif(if_));
                }
                None => self.mem_store_wide(&d.buf, &off, w, val),
            }
        }
        Ok(())
    }

    /// Registers added into an accumulator one element at a time (a vector
    /// add would be a compare-and-swap loop), each under its row's gate. Every
    /// element of the tile must be one lane's alone, every warp's to add: a
    /// layout replicating an element, or a warp skipping its share, would add
    /// a different sum than the program says. Both depend on the layout and
    /// the branches the lowering meets, so they are refused here.
    fn atomic_add_regs(&mut self, dst: ValId, src: ValId, scope: Scope) -> Result<()> {
        let target = &self.low.device.target;
        let ordering = match target.arch {
            TargetArch::Gpu(GpuArch::Cuda(_)) if target.atomic_add => "syncscope(\"device\") monotonic",
            // At AMD's agent scope `monotonic` is a plain `global_atomic`, on
            // every die of a part; the metadata (its braces escaped for the
            // template) states the memory is the device's own, which lets the
            // backend issue the instruction rather than a compare-and-swap loop.
            TargetArch::Gpu(GpuArch::Amd(_)) if target.atomic_add => {
                "syncscope(\"agent\") monotonic, !amdgpu.no.fine.grained.memory !{{}}"
            }
            _ => return UnsupportedSnafu { what: format!("an atomic add on {}", target.arch.target_name()) }.fail(),
        };
        let wave = target.wave;
        let l = self.layout(src).clone();
        let d = self.view(dst);
        snafu::ensure!(
            scope == Scope::Block && self.divergent == 0 && self.prog.warps == self.grid_warps(),
            UnsupportedSnafu { what: "an atomic add some of the block's warps skip" }
        );
        snafu::ensure!(
            (l.regs() * wave * self.grid_warps()) as usize == d.shape.elems(),
            UnsupportedSnafu {
                what: format!("an atomic add of a {}×{} tile a layout replicates", d.shape.rows, d.shape.cols)
            }
        );
        let dtype = DType::Scalar(d.dtype);
        let op = if d.dtype == ScalarDType::Float32 { "fadd" } else { "add" };
        let code = format!("atomicrmw {op} ptr {{0}}, {} {{1}} {ordering}", ldt(&dtype));
        for j in 0..l.regs() {
            let c = self.coord(&l, j);
            let (off, gate) = self.address(&d, &c);
            let gate = gate.expect("an accumulator's rows are gated");
            let val = self.reg_load(src, j);
            let at = self.access(&d.buf, &off, 1);
            let tag = self.next_tag();
            let if_ = self.push(UOp::if_(gate, smallvec![]).rtag(Some(smallvec![tag as usize])));
            self.push(UOp::custom(smallvec![at, val], code.clone(), DType::Void));
            self.push(UOp::endif(if_));
        }
        Ok(())
    }

    pub(super) fn relayout(&mut self, dst: ValId, src: ValId) -> Result<()> {
        let (ls, ld) = (self.layout(src).clone(), self.layout(dst).clone());
        // A layout the program pins is its author's call (a probe's forced
        // pair); the inference's relayouts alone are pinned.
        let pinned = self.prog.pins.iter().any(|(p, _)| p == &src);
        let pin = !pinned && self.low.device.pins_exchanges(self.value(src).dtype);
        match ls.relayout(&ld, self.grid_warps(), self.low.device.target.wave, &self.low.device.costs, pin) {
            Relayout::Identity => {
                let (r_src, r_dst) = (self.root(src), self.root(dst));
                if !self.phis.contains(&r_src) && !self.phis.contains(&r_dst) {
                    let buf = self.reg_buf(src);
                    self.regs.insert(r_dst, buf);
                } else {
                    self.let_(dst, &TileOp::Move { src })?;
                }
                Ok(())
            }
            Relayout::RegPermute(perm) => {
                if self.low.device.target.is_single_lane() {
                    self.cpu_reg_permute(dst, src, &perm);
                } else {
                    for (jd, &js) in perm.iter().enumerate() {
                        let v = self.reg_load(src, js);
                        self.reg_store(dst, jd as u32, vec![v]);
                    }
                }
                Ok(())
            }
            // Every lane has a source: a shift's moves with nothing to fill.
            Relayout::Exchange(picks) => {
                let moves = picks.into_iter().map(|p| (p, 0)).collect();
                self.moved(dst, moves, None, false, |e, reg| e.reg_load(src, reg));
                Ok(())
            }
            Relayout::ViaSmem => self.relayout_via_smem(dst, src),
        }
    }

    /// `dst = src` one step on along `axis`, `fill` first: in-lane where a
    /// lane holds the predecessor, else the lane moves of
    /// [`TileLayout::shift`], selected by lane as an exchange's.
    pub(super) fn shift(&mut self, dst: ValId, src: ValId, axis: Axis, fill: Const) -> Result<()> {
        let moves = self
            .moves_of(dst, src, Move::Shift(axis))
            .context(UnsupportedSnafu { what: "a shift whose predecessors are in another warp" })?;
        let dtype = DType::Scalar(self.value(dst).dtype);
        let fill = match fill {
            Const::Int(i) => UOp::const_(dtype, ConstValue::Int(i)),
            Const::Float(f) => UOp::const_(dtype, ConstValue::Float(f)),
        };
        self.moved(dst, moves, Some(fill), false, |e, reg| e.reg_load(src, reg));
        Ok(())
    }

    /// `dst = src` exchanged across the bits of `mask` along `axis`: a
    /// register renaming where a lane holds the partner, else the lane moves
    /// of [`TileLayout::flip`].
    pub(super) fn flip(&mut self, dst: ValId, src: ValId, axis: Axis, mask: u32) -> Result<()> {
        let moves = self
            .moves_of(dst, src, Move::Flip(axis, mask))
            .context(UnsupportedSnafu { what: "a flip whose partners are in another warp" })?;
        if self.try_cpu_moved_permute(dst, src, &moves) {
            return Ok(());
        }
        self.moved(dst, moves, None, false, |e, reg| e.reg_load(src, reg));
        Ok(())
    }

    /// `dst` the `j`th of the columns each lane holds of `src`'s rows (with
    /// `col`, their columns): a renaming where the lane holds it, else the
    /// lane moves of [`TileLayout::deal`].
    pub(super) fn deal(&mut self, dst: ValId, src: ValId, j: u32, col: bool) -> Result<()> {
        let ls = self.layout(src).clone();
        let moves = self
            .moves_of(dst, src, Move::Deal(j))
            .context(UnsupportedSnafu { what: "a deal of columns another warp holds" })?;
        if !col && self.try_cpu_moved_permute(dst, src, &moves) {
            return Ok(());
        }
        match col {
            false => self.moved(dst, moves, None, false, |e, reg| e.reg_load(src, reg)),
            true => self.moved(dst, moves, None, true, |e, reg| {
                let (_, c) = e.coord(&ls, reg).full();
                e.hoist(c)
            }),
        }
        Ok(())
    }

    /// The moves of `how` from `src`'s layout into `dst`'s.
    fn moves_of(&mut self, dst: ValId, src: ValId, how: Move) -> Option<Vec<(Vec<Pick>, u64)>> {
        let lay = self.lay;
        let at = |v: ValId| lay[v.index()].as_ref().expect("every register value has a layout");
        self.moves.get(at(src), at(dst), how).cloned()
    }

    /// Each register of `dst` from the `moves` of the source registers
    /// `load` reads per lane, `fill` in the lanes without one. A `pure`
    /// source (what `load` reads is listed nowhere: a lane's coordinate) is
    /// moved by values hoisted as it is, which every branch reaching it may
    /// share.
    fn moved(
        &mut self,
        dst: ValId,
        moves: Vec<(Vec<Pick>, u64)>,
        fill: Option<Arc<UOp>>,
        pure: bool,
        load: impl Fn(&mut Self, u32) -> Arc<UOp>,
    ) {
        let place = |e: &mut Self, u: Arc<UOp>| if pure { e.hoist(u) } else { u };
        let mut moved: HashMap<(u32, u32), Arc<UOp>> = HashMap::new();
        for (jd, (picks, first)) in moves.into_iter().enumerate() {
            let mut out = (first != 0).then(|| fill.clone().expect("a fill where a lane has no source"));
            for p in picks.into_iter().rev() {
                let v = moved
                    .entry((p.mask, p.reg))
                    .or_insert_with(|| {
                        let x = load(self, p.reg);
                        if p.mask == 0 {
                            return x;
                        }
                        let moved = self.shuffle_xor(&x, p.mask);
                        place(self, moved)
                    })
                    .clone();
                out = Some(match out {
                    None => v,
                    Some(rest) => {
                        let mine = self.hoist(self.lane_in(p.lanes));
                        place(self, UOp::try_where(mine, v, rest).expect("shift select"))
                    }
                });
            }
            self.reg_store(dst, jd as u32, vec![out.expect("a source per register")]);
        }
    }

    /// Whether this lane is one of `lanes`: a 32-bit word on a wave of 32,
    /// a 64-bit one on a wave64.
    pub(super) fn lane_in(&self, lanes: u64) -> Arc<UOp> {
        let (dtype, word, lane) = match self.low.device.target.wave {
            ..=32 => (DType::Int32, lanes as u32 as i32 as i64, self.lane.clone()),
            _ => (DType::Int64, lanes as i64, self.lane.cast(DType::Int64)),
        };
        let c = |v: i64| UOp::const_(dtype.clone(), ConstValue::Int(v));
        let bit = and(&c(word).try_shr_op(&lane).expect("lane bit"), &c(1));
        bit.try_cmpne(&c(0)).expect("lane predicate")
    }

    /// A tile re-held through a scratch of shared memory, its columns read
    /// back xor `flip`; inside a [`Stmt::Warps`] every warp takes its own
    /// region of it.
    pub(super) fn relayout_via_smem(&mut self, dst: ValId, src: ValId) -> Result<()> {
        let Value { dtype, shape, .. } = self.value(src).clone();
        let elems = shape.elems();
        let regions = if self.scope == Scope::Warp { self.prog.warps as usize } else { 1 };
        let scratch = match self.scratch.get(&dtype) {
            Some((buf, size)) if *size >= elems * regions => buf.clone(),
            _ => {
                let buf =
                    UOp::committed_buffer(self.local_slot, elems * regions, DType::Scalar(dtype), AddrSpace::Local);
                self.local_slot += 1;
                let buf = self.hoist(buf);
                self.scratch.insert(dtype, (buf.clone(), elems * regions));
                buf
            }
        };
        // A warp's region starts at its index's multiple of the tile: an
        // offset of every access, never a crop of the scratch, since an
        // access of a crop is folded into the buffer at the summed offset
        // once the program's placeholders are bound, and the sum is listed
        // nowhere.
        let region = (regions > 1).then(|| self.hoist(mul(&self.warp, &c32(elems as i64))));
        let view = View { buf: scratch, place: None, shape, dtype, region };
        snafu::ensure!(
            self.scope == Scope::Warp || self.divergent == 0,
            DivergentBarrierSnafu { what: "a relayout through shared memory" }
        );
        self.sync(Sync::Barrier { scope: self.scope })?;
        self.store_view(&view, src)?;
        self.sync(Sync::Barrier { scope: self.scope })?;
        self.gather_view(dst, &view)
    }

    /// Registers → a view without bounds (a shared tile, the scratch), in
    /// the runs [`Self::runs`] gives.
    pub(super) fn store_view(&mut self, d: &View, src: ValId) -> Result<()> {
        let l = self.layout(src).clone();
        for (j, w) in self.runs(&l, d) {
            let c = self.coord(&l, j);
            let (off, _) = self.address(d, &c);
            let val = self.stacked(src, j, w);
            self.mem_store_wide(&d.buf, &off, w, val);
        }
        Ok(())
    }

    /// A view without bounds → registers, in the runs [`Self::runs`] gives.
    pub(super) fn gather_view(&mut self, dst: ValId, s: &View) -> Result<()> {
        let l = self.layout(dst).clone();
        for (j, w) in self.runs(&l, s) {
            let c = self.coord(&l, j);
            let (off, _) = self.address(s, &c);
            let v = self.mem_load(&s.buf, &off, w, None);
            let vals = (0..w as usize).map(|e| elem(&v, e, w as usize)).collect();
            self.reg_store(dst, j, vals);
        }
        Ok(())
    }

    /// `v` where `gate` holds, else zeros: one select over the whole run (a
    /// multiply would turn an Inf read in its place into NaN).
    pub(super) fn zeroed(&mut self, gate: &Arc<UOp>, v: Arc<UOp>) -> Arc<UOp> {
        let zero = self.hoist_zero(v.vconst_like(0));
        UOp::try_where(gate.clone(), v, zero).expect("zero fill")
    }

    /// A zero is one hash-consed node per type: a vector of them (rendered as
    /// an instruction chain) is listed in the prologue rather than at its
    /// first use, which another branch would not reach; a scalar is a literal.
    pub(super) fn hoist_zero(&mut self, zero: Arc<UOp>) -> Arc<UOp> {
        if matches!(zero.op(), Op::Const(..) | Op::VConst(..)) { zero } else { self.hoist(zero) }
    }
}
